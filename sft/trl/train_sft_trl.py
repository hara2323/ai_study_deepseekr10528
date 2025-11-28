#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
TRL-based Supervised Fine-Tuning (SFT) script with DeepSpeed support
"""

import os
import sys
import yaml
import logging
from pathlib import Path
from typing import Dict, Optional, Any
from dataclasses import dataclass, field

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    HfArgumentParser,
    set_seed,
    BitsAndBytesConfig,
)
from datasets import load_dataset, Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM
import wandb

# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


@dataclass
class ScriptArguments:
    """Arguments for the training script"""
    config_file: str = field(
        default="config_trl.yaml",
        metadata={"help": "Path to the YAML configuration file"}
    )
    local_rank: int = field(
        default=-1,
        metadata={"help": "Local rank for distributed training"}
    )


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def prepare_model(config: Dict[str, Any]):
    """Prepare model with optional quantization and LoRA"""
    model_config = config['model']
    peft_config = config['peft']
    
    # Prepare quantization config if needed
    bnb_config = None
    if model_config.get('load_in_4bit', False):
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=getattr(torch, model_config.get('torch_dtype', 'bfloat16')),
            bnb_4bit_use_double_quant=True,
        )
    elif model_config.get('load_in_8bit', False):
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )
    
    # Load model
    model_kwargs = {
        "pretrained_model_name_or_path": model_config['name_or_path'],
        "trust_remote_code": model_config.get('trust_remote_code', True),
        "torch_dtype": getattr(torch, model_config.get('torch_dtype', 'bfloat16')),
        "device_map": "auto" if bnb_config else None,
        "quantization_config": bnb_config,
    }
    
    # Add flash attention if specified
    if model_config.get('use_flash_attention_2', False):
        model_kwargs["attn_implementation"] = model_config.get('attn_implementation', 'flash_attention_2')
    
    model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
    
    # Prepare model for training
    if bnb_config:
        model = prepare_model_for_kbit_training(model)
    
    # Apply LoRA if enabled
    if peft_config.get('use_peft', False):
        lora_config = LoraConfig(
            r=peft_config.get('lora_r', 64),
            lora_alpha=peft_config.get('lora_alpha', 128),
            target_modules=peft_config.get('lora_target_modules'),
            lora_dropout=peft_config.get('lora_dropout', 0.1),
            bias=peft_config.get('bias', 'none'),
            task_type=TaskType.CAUSAL_LM,
            modules_to_save=peft_config.get('lora_modules_to_save'),
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
    
    return model


def prepare_dataset(tokenizer, config: Dict[str, Any]):
    """Prepare and preprocess the dataset"""
    dataset_config = config['dataset']
    
    # Load dataset
    if dataset_config.get('custom_dataset_path'):
        dataset = load_dataset('json', data_files=dataset_config['custom_dataset_path'])
    else:
        dataset = load_dataset(
            dataset_config['name'],
            split=dataset_config['train_split']
        )
    
    # Load evaluation dataset if specified
    eval_dataset = None
    if dataset_config.get('eval_split'):
        if dataset_config.get('custom_dataset_path'):
            eval_dataset = load_dataset(
                'json', 
                data_files=dataset_config['custom_dataset_path'],
                split=dataset_config['eval_split']
            )
        else:
            eval_dataset = load_dataset(
                dataset_config['name'],
                split=dataset_config['eval_split']
            )
    
    # Format function for the dataset
    def format_instruction(example):
        if 'instruction' in example and 'output' in example:
            # Alpaca-style format
            text = f"{dataset_config.get('instruction_template', '### Instruction:')} {example['instruction']}\n"
            if example.get('input', ''):
                text += f"### Input: {example['input']}\n"
            text += f"{dataset_config.get('response_template', '### Response:')} {example['output']}"
            return {"text": text}
        elif 'prompt' in example and 'response' in example:
            # General prompt-response format
            text = f"{dataset_config.get('instruction_template', '### Instruction:')} {example['prompt']}\n"
            text += f"{dataset_config.get('response_template', '### Response:')} {example['response']}"
            return {"text": text}
        else:
            # Assume the text field exists
            return {"text": example.get(dataset_config.get('dataset_text_field', 'text'), '')}
    
    # Apply formatting
    dataset = dataset.map(format_instruction, remove_columns=dataset.column_names)
    if eval_dataset:
        eval_dataset = eval_dataset.map(format_instruction, remove_columns=eval_dataset.column_names)
    
    return dataset, eval_dataset


def main():
    # Parse arguments
    parser = HfArgumentParser(ScriptArguments)
    script_args = parser.parse_args_into_dataclasses()[0]
    
    # Load configuration
    config = load_config(script_args.config_file)
    
    # Set seed for reproducibility
    set_seed(config['training'].get('seed', 42))
    
    # Setup logging
    logger.setLevel(logging.INFO)
    transformers.logging.set_verbosity_info()
    transformers.logging.enable_default_handler()
    transformers.logging.enable_explicit_format()
    
    # Initialize wandb if specified
    if 'wandb' in config['training'].get('report_to', []):
        wandb.init(
            project=config['wandb'].get('project', 'sft-training'),
            entity=config['wandb'].get('entity'),
            name=config['wandb'].get('name'),
            tags=config['wandb'].get('tags', ['sft']),
            notes=config['wandb'].get('notes'),
        )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config['model']['name_or_path'],
        trust_remote_code=config['model'].get('trust_remote_code', True),
        padding_side="right",
        truncation_side="right",
    )
    
    # Set padding token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Prepare model
    model = prepare_model(config)
    
    # Prepare dataset
    train_dataset, eval_dataset = prepare_dataset(tokenizer, config)
    
    # Prepare data collator for completion only if specified
    data_collator = None
    if config['training'].get('use_completion_only_data_collator', False):
        response_template = config['dataset'].get('response_template', '### Response:')
        instruction_template = config['dataset'].get('instruction_template', '### Instruction:')
        
        data_collator = DataCollatorForCompletionOnlyLM(
            tokenizer=tokenizer,
            response_template=response_template,
            instruction_template=instruction_template,
        )
    
    # Setup training arguments
    training_config = config['training']
    training_args = TrainingArguments(
        output_dir=training_config['output_dir'],
        num_train_epochs=training_config['num_train_epochs'],
        max_steps=training_config.get('max_steps', -1),
        per_device_train_batch_size=training_config['per_device_train_batch_size'],
        per_device_eval_batch_size=training_config['per_device_eval_batch_size'],
        gradient_accumulation_steps=training_config['gradient_accumulation_steps'],
        gradient_checkpointing=training_config.get('gradient_checkpointing', True),
        gradient_checkpointing_kwargs=training_config.get('gradient_checkpointing_kwargs', {'use_reentrant': False}),
        learning_rate=training_config['learning_rate'],
        lr_scheduler_type=training_config['lr_scheduler_type'],
        warmup_ratio=training_config.get('warmup_ratio', 0.03),
        warmup_steps=training_config.get('warmup_steps', 0),
        optim=training_config.get('optim', 'adamw_torch'),
        adam_beta1=training_config.get('adam_beta1', 0.9),
        adam_beta2=training_config.get('adam_beta2', 0.999),
        adam_epsilon=training_config.get('adam_epsilon', 1e-8),
        weight_decay=training_config.get('weight_decay', 0.01),
        max_grad_norm=training_config.get('max_grad_norm', 1.0),
        bf16=training_config.get('bf16', True),
        fp16=training_config.get('fp16', False),
        tf32=training_config.get('tf32', True),
        logging_dir=training_config.get('logging_dir', './logs'),
        logging_steps=training_config.get('logging_steps', 10),
        logging_first_step=training_config.get('logging_first_step', True),
        save_strategy=training_config.get('save_strategy', 'steps'),
        save_steps=training_config.get('save_steps', 500),
        save_total_limit=training_config.get('save_total_limit', 3),
        save_safetensors=training_config.get('save_safetensors', True),
        save_only_model=training_config.get('save_only_model', False),
        evaluation_strategy=training_config.get('evaluation_strategy', 'steps'),
        eval_steps=training_config.get('eval_steps', 100),
        eval_delay=training_config.get('eval_delay', 0),
        metric_for_best_model=training_config.get('metric_for_best_model', 'eval_loss'),
        greater_is_better=training_config.get('greater_is_better', False),
        load_best_model_at_end=training_config.get('load_best_model_at_end', False),
        seed=training_config.get('seed', 42),
        data_seed=training_config.get('data_seed', 42),
        ddp_find_unused_parameters=training_config.get('ddp_find_unused_parameters', False),
        ddp_bucket_cap_mb=training_config.get('ddp_bucket_cap_mb', 25),
        ddp_broadcast_buffers=training_config.get('ddp_broadcast_buffers', False),
        dataloader_drop_last=training_config.get('dataloader_drop_last', False),
        dataloader_num_workers=training_config.get('dataloader_num_workers', 0),
        dataloader_pin_memory=training_config.get('dataloader_pin_memory', True),
        remove_unused_columns=training_config.get('remove_unused_columns', True),
        report_to=training_config.get('report_to', ['wandb', 'tensorboard']),
        deepspeed=config['deepspeed'].get('config_file'),
        local_rank=script_args.local_rank,
    )
    
    # Initialize SFT trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        max_seq_length=config['dataset'].get('max_seq_length', 2048),
        packing=config['dataset'].get('packing', True),
        neftune_noise_alpha=training_config.get('neftune_noise_alpha', 5.0),
        dataset_kwargs=training_config.get('dataset_kwargs', {'add_special_tokens': True}),
    )
    
    # Start training
    logger.info("Starting training...")
    trainer.train()
    
    # Save final model
    logger.info("Saving final model...")
    trainer.save_model()
    
    # Save tokenizer
    tokenizer.save_pretrained(training_config['output_dir'])
    
    # Cleanup
    if 'wandb' in training_config.get('report_to', []):
        wandb.finish()
    
    logger.info("Training completed!")


if __name__ == "__main__":
    main()