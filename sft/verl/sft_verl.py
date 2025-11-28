#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
VERL-based Supervised Fine-Tuning with Reinforcement Learning
Note: This uses standard RL approaches as VERL is not a standard library.
This implementation uses PPO from trl for RL-based fine-tuning.
"""

import os
import sys
import yaml
import logging
from pathlib import Path
from typing import Dict, Optional, Any, List
from dataclasses import dataclass, field
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    HfArgumentParser,
    set_seed,
    BitsAndBytesConfig,
)
from datasets import load_dataset, Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from trl.core import LengthSampler
import wandb
import numpy as np
from collections import deque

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
        default="config_verl.yaml",
        metadata={"help": "Path to the YAML configuration file"}
    )
    local_rank: int = field(
        default=-1,
        metadata={"help": "Local rank for distributed training"}
    )


class RewardModel:
    """Wrapper for reward model"""
    def __init__(self, model_name_or_path: str, device: str = 'cuda'):
        self.device = device
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        ).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.model.eval()
    
    def compute_rewards(self, texts: List[str]) -> List[float]:
        """Compute rewards for a batch of texts"""
        with torch.no_grad():
            inputs = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(self.device)
            
            outputs = self.model(**inputs)
            rewards = outputs.logits.squeeze().cpu().numpy()
            
            # Normalize rewards to [-1, 1] range
            rewards = np.tanh(rewards / 2.0)
            
        return rewards.tolist() if len(rewards.shape) > 0 else [float(rewards)]


class ExperienceBuffer:
    """Experience buffer for storing and sampling experiences"""
    def __init__(self, buffer_size: int = 1000):
        self.buffer = deque(maxlen=buffer_size)
    
    def add(self, experience: Dict):
        """Add experience to buffer"""
        self.buffer.append(experience)
    
    def sample(self, batch_size: int):
        """Sample batch from buffer"""
        if len(self.buffer) < batch_size:
            return list(self.buffer)
        
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[i] for i in indices]
    
    def __len__(self):
        return len(self.buffer)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def prepare_model_and_tokenizer(config: Dict[str, Any]):
    """Prepare model with optional quantization and LoRA"""
    model_config = config['model']
    peft_config = config['peft']
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_config['name_or_path'],
        trust_remote_code=model_config.get('trust_remote_code', True),
        padding_side="left",  # Important for generation
        truncation_side="left",
    )
    
    # Set padding token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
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
    
    # Wrap model with value head for PPO
    model = AutoModelForCausalLMWithValueHead.from_pretrained(model)
    
    # Reference model for KL penalty
    ref_model = None
    if not model_config.get('load_in_4bit', False) and not model_config.get('load_in_8bit', False):
        ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(model)
        ref_model.eval()
    
    return model, ref_model, tokenizer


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
    
    # Format function for the dataset  
    def format_prompt(example):
        if 'instruction' in example:
            # Alpaca-style format
            prompt = f"{dataset_config.get('instruction_template', '### Instruction:')} {example['instruction']}\n"
            if example.get('input', ''):
                prompt += f"### Input: {example['input']}\n"
            prompt += f"{dataset_config.get('response_template', '### Response:')}"
            return {"prompt": prompt, "reference": example.get('output', '')}
        elif 'prompt' in example:
            return {"prompt": example['prompt'], "reference": example.get('response', '')}
        else:
            # Assume text field exists
            text = example.get(dataset_config.get('dataset_text_field', 'text'), '')
            # Split at response template if present
            response_template = dataset_config.get('response_template', '### Response:')
            if response_template in text:
                parts = text.split(response_template)
                return {"prompt": parts[0] + response_template, "reference": parts[1] if len(parts) > 1 else ''}
            return {"prompt": text, "reference": ''}
    
    # Apply formatting
    dataset = dataset.map(format_prompt)
    
    # Filter out empty prompts
    dataset = dataset.filter(lambda x: len(x['prompt']) > 0)
    
    return dataset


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
    
    # Initialize wandb if specified
    if 'wandb' in config['training'].get('report_to', []):
        wandb.init(
            project=config['wandb'].get('project', 'verl-sft-training'),
            entity=config['wandb'].get('entity'),
            name=config['wandb'].get('name', 'verl-sft'),
            tags=config['wandb'].get('tags', ['verl', 'sft', 'ppo']),
            notes=config['wandb'].get('notes'),
        )
    
    # Prepare model and tokenizer
    model, ref_model, tokenizer = prepare_model_and_tokenizer(config)
    
    # Prepare dataset
    dataset = prepare_dataset(tokenizer, config)
    
    # Initialize reward model
    verl_config = config.get('verl', {})
    reward_config = verl_config.get('reward_model', {})
    reward_model = RewardModel(
        model_name_or_path=reward_config.get('model_name_or_path', 'OpenAssistant/reward-model-deberta-v3-large-v2'),
        device=reward_config.get('device', 'cuda')
    )
    
    # Initialize experience buffer
    buffer_config = verl_config.get('experience_buffer', {})
    experience_buffer = ExperienceBuffer(
        buffer_size=buffer_config.get('buffer_size', 1000)
    )
    
    # Setup PPO configuration
    ppo_config_dict = verl_config.get('ppo', {})
    generation_config = verl_config.get('generation', {})
    
    ppo_config = PPOConfig(
        model_name=config['model']['name_or_path'],
        learning_rate=ppo_config_dict.get('learning_rate', 1e-5),
        batch_size=ppo_config_dict.get('batch_size', 128),
        mini_batch_size=ppo_config_dict.get('mini_batch_size', 1),
        gradient_accumulation_steps=ppo_config_dict.get('gradient_accumulation_steps', 8),
        ppo_epochs=ppo_config_dict.get('num_ppo_epochs', 4),
        cliprange=ppo_config_dict.get('cliprange', 0.2),
        cliprange_value=ppo_config_dict.get('cliprange_value', 0.2),
        vf_coef=ppo_config_dict.get('vf_coef', 0.1),
        max_grad_norm=ppo_config_dict.get('max_grad_norm', 1.0),
        target_kl=ppo_config_dict.get('target_kl', 0.01),
        seed=config['training'].get('seed', 42),
        use_score_scaling=True,
        use_score_norm=True,
        score_clip=10.0,
    )
    
    # Initialize PPO trainer
    ppo_trainer = PPOTrainer(
        config=ppo_config,
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=dataset,
        data_collator=lambda data: dict((key, [d[key] for d in data]) for key in data[0]),
    )
    
    # Generation kwargs
    generation_kwargs = {
        "max_new_tokens": generation_config.get('max_new_tokens', 512),
        "min_new_tokens": generation_config.get('min_new_tokens', 8),
        "temperature": generation_config.get('temperature', 0.7),
        "top_k": generation_config.get('top_k', 50),
        "top_p": generation_config.get('top_p', 0.95),
        "do_sample": generation_config.get('do_sample', True),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    
    # Training loop
    training_config = config['training']
    num_epochs = training_config.get('num_train_epochs', 3)
    save_steps = training_config.get('save_steps', 500)
    logging_steps = training_config.get('logging_steps', 10)
    output_dir = Path(training_config.get('output_dir', './outputs/verl_sft'))
    output_dir.mkdir(parents=True, exist_ok=True)
    
    global_step = 0
    best_reward = -float('inf')
    
    logger.info("Starting VERL training...")
    
    for epoch in range(num_epochs):
        logger.info(f"Epoch {epoch + 1}/{num_epochs}")
        
        # Create dataloader
        dataloader = DataLoader(
            dataset,
            batch_size=ppo_config.batch_size,
            shuffle=True,
            collate_fn=lambda data: dict((key, [d[key] for d in data]) for key in data[0])
        )
        
        for batch_idx, batch in enumerate(dataloader):
            prompts = batch['prompt']
            references = batch.get('reference', [''] * len(prompts))
            
            # Tokenize prompts
            prompt_tensors = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=config['dataset'].get('max_seq_length', 2048) - generation_config.get('max_new_tokens', 512)
            ).input_ids
            
            # Generate responses
            response_tensors = ppo_trainer.generate(
                prompt_tensors,
                return_prompt=False,
                **generation_kwargs
            )
            
            # Decode responses
            responses = tokenizer.batch_decode(response_tensors, skip_special_tokens=True)
            
            # Combine prompts and responses for reward computation
            full_texts = [p + r for p, r in zip(prompts, responses)]
            
            # Compute rewards
            rewards = reward_model.compute_rewards(full_texts)
            rewards = [torch.tensor(r) for r in rewards]
            
            # Add experiences to buffer
            for i in range(len(prompts)):
                experience = {
                    'prompt': prompts[i],
                    'response': responses[i],
                    'reference': references[i],
                    'reward': rewards[i].item(),
                }
                experience_buffer.add(experience)
            
            # Run PPO step
            stats = ppo_trainer.step(prompt_tensors, response_tensors, rewards)
            
            # Update global step
            global_step += 1
            
            # Log statistics
            if global_step % logging_steps == 0:
                avg_reward = np.mean([r.item() for r in rewards])
                logger.info(f"Step {global_step}: Average Reward = {avg_reward:.4f}")
                
                if 'wandb' in training_config.get('report_to', []):
                    wandb.log({
                        'train/reward': avg_reward,
                        'train/kl': stats['objective/kl'],
                        'train/entropy': stats['objective/entropy'],
                        'train/policy_loss': stats['ppo/loss/policy'],
                        'train/value_loss': stats['ppo/loss/value'],
                        'train/total_loss': stats['ppo/loss/total'],
                        'epoch': epoch,
                        'global_step': global_step,
                    })
                
                # Track best model
                if avg_reward > best_reward:
                    best_reward = avg_reward
                    logger.info(f"New best reward: {best_reward:.4f}")
            
            # Save checkpoint
            if global_step % save_steps == 0:
                checkpoint_dir = output_dir / f"checkpoint-{global_step}"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                
                # Save model
                ppo_trainer.save_model(str(checkpoint_dir))
                
                # Save tokenizer
                tokenizer.save_pretrained(str(checkpoint_dir))
                
                # Save training state
                state = {
                    'global_step': global_step,
                    'epoch': epoch,
                    'best_reward': best_reward,
                }
                with open(checkpoint_dir / 'training_state.json', 'w') as f:
                    json.dump(state, f)
                
                logger.info(f"Saved checkpoint to {checkpoint_dir}")
    
    # Save final model
    logger.info("Saving final model...")
    final_dir = output_dir / "final_model"
    final_dir.mkdir(parents=True, exist_ok=True)
    ppo_trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    
    # Save training summary
    summary = {
        'total_steps': global_step,
        'best_reward': best_reward,
        'num_epochs': num_epochs,
        'final_buffer_size': len(experience_buffer),
    }
    with open(final_dir / 'training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Cleanup
    if 'wandb' in training_config.get('report_to', []):
        wandb.finish()
    
    logger.info("VERL training completed!")


if __name__ == "__main__":
    main()