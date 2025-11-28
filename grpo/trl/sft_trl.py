#!/usr/bin/env python3
"""
GRPO (Group Relative Policy Optimization) implementation for TRL
"""

import argparse
import os
import yaml
import torch
import torch.distributed as dist
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig
)
from trl import (
    PPOConfig,
    PPOTrainer,
    AutoModelForCausalLMWithValueHead,
    create_reference_model
)
from peft import LoraConfig, TaskType, get_peft_model
import deepspeed
from accelerate import Accelerator


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


class GRPOTrainer(PPOTrainer):
    """Custom PPO Trainer for GRPO implementation"""
    
    def compute_grpo_rewards(self, responses, rewards, group_size=4):
        """
        Compute GRPO rewards using group relative comparison
        """
        batch_size = len(responses) // group_size
        grpo_rewards = []
        
        for i in range(batch_size):
            group_start = i * group_size
            group_end = group_start + group_size
            group_rewards = rewards[group_start:group_end]
            
            # Normalize rewards within group
            mean_reward = torch.mean(group_rewards)
            std_reward = torch.std(group_rewards) + 1e-8
            normalized_rewards = (group_rewards - mean_reward) / std_reward
            
            # Apply group relative bonus
            max_idx = torch.argmax(group_rewards)
            relative_rewards = torch.zeros_like(group_rewards)
            relative_rewards[max_idx] = 1.0
            
            # Combine normalized and relative rewards
            final_rewards = 0.5 * normalized_rewards + 0.5 * relative_rewards
            grpo_rewards.extend(final_rewards)
        
        return torch.stack(grpo_rewards)
    
    def grpo_step(self, queries, responses, rewards, group_size=4):
        """
        Perform GRPO training step
        """
        # Compute GRPO rewards
        grpo_rewards = self.compute_grpo_rewards(responses, rewards, group_size)
        
        # Standard PPO step with GRPO rewards
        stats = self.step(queries, responses, grpo_rewards)
        
        return stats


def main():
    parser = argparse.ArgumentParser(description='GRPO Training with TRL')
    parser.add_argument('--config', type=str, default='config_trl.yaml',
                       help='Path to configuration file')
    parser.add_argument('--local_rank', type=int, default=0,
                       help='Local rank for distributed training')
    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Initialize accelerator
    accelerator = Accelerator(
        mixed_precision='fp16' if config['training']['fp16'] else 'no',
        gradient_accumulation_steps=config['training']['gradient_accumulation_steps']
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config['model']['tokenizer_path'],
        padding_side='left',
        truncation_side='left'
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Configure LoRA if enabled
    peft_config = None
    if config['model'].get('use_lora', False):
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config['model']['lora_rank'],
            lora_alpha=config['model']['lora_alpha'],
            lora_dropout=config['model'].get('lora_dropout', 0.1),
            target_modules=config['model']['target_modules']
        )
    
    # Configure quantization if enabled
    quantization_config = None
    if config['model'].get('load_in_4bit', False):
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
    
    # Load model
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        config['model']['model_path'],
        quantization_config=quantization_config,
        device_map="auto" if quantization_config else None,
        peft_config=peft_config,
        trust_remote_code=True
    )
    
    # Create reference model
    ref_model = create_reference_model(model)
    
    # Load reward model
    reward_model = AutoModelForCausalLM.from_pretrained(
        config['model']['reward_model_path'],
        quantization_config=quantization_config,
        device_map="auto" if quantization_config else None,
        trust_remote_code=True
    )
    
    # Load dataset
    dataset = load_dataset(
        config['dataset']['name'],
        split=config['dataset']['train_split']
    )
    
    # Filter and prepare dataset
    def prepare_dataset(examples):
        return {
            'query': tokenizer(
                examples['prompt'],
                truncation=True,
                max_length=config['dataset']['max_prompt_len'],
                padding='max_length',
                return_tensors='pt'
            )['input_ids'],
            'input_ids': tokenizer(
                examples['prompt'],
                truncation=True,
                max_length=config['dataset']['max_prompt_len'],
                padding='max_length',
                return_tensors='pt'
            )['input_ids']
        }
    
    dataset = dataset.map(
        prepare_dataset,
        batched=True,
        batch_size=config['training']['train_batch_size']
    )
    
    # Configure PPO training
    ppo_config = PPOConfig(
        model_name=config['model']['model_path'],
        learning_rate=config['training']['learning_rate'],
        batch_size=config['training']['train_batch_size'],
        mini_batch_size=config['grpo']['mini_batch_size'],
        gradient_accumulation_steps=config['training']['gradient_accumulation_steps'],
        optimize_cuda_cache=True,
        early_stopping=False,
        target_kl=config['grpo']['target_kl'],
        ppo_epochs=config['grpo']['ppo_epochs'],
        seed=config['training']['seed'],
        init_kl_coef=config['grpo']['kl_coef'],
        adap_kl_ctrl=config['grpo']['adaptive_kl'],
        cliprange=config['grpo']['cliprange'],
        cliprange_value=config['grpo']['cliprange_value'],
        vf_coef=config['grpo']['vf_coef'],
        use_score_scaling=True,
        use_score_norm=True,
        score_clip=None
    )
    
    # Initialize GRPO trainer
    trainer = GRPOTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        dataset=dataset,
        config=ppo_config,
        data_collator=None,
        num_shared_layers=None,
        lr_scheduler=None,
        optimizers=None
    )
    
    # Training loop
    global_step = 0
    num_epochs = config['training']['num_epochs']
    group_size = config['grpo']['group_size']
    num_return_sequences = config['grpo']['num_return_sequences']
    
    generation_kwargs = {
        'max_new_tokens': config['generation']['max_new_tokens'],
        'temperature': config['generation']['temperature'],
        'top_k': config['generation']['top_k'],
        'top_p': config['generation']['top_p'],
        'do_sample': config['generation']['do_sample'],
        'pad_token_id': tokenizer.pad_token_id,
        'eos_token_id': tokenizer.eos_token_id
    }
    
    for epoch in range(num_epochs):
        print(f"Starting epoch {epoch + 1}/{num_epochs}")
        
        for batch_idx, batch in enumerate(trainer.dataloader):
            queries = batch['input_ids']
            
            # Generate multiple responses per query for GRPO
            all_responses = []
            all_rewards = []
            
            for query in queries:
                responses = []
                for _ in range(num_return_sequences):
                    response = trainer.generate(
                        query.unsqueeze(0),
                        **generation_kwargs
                    ).squeeze()
                    responses.append(response)
                
                # Get rewards from reward model
                with torch.no_grad():
                    rewards = []
                    for response in responses:
                        reward_input = response.unsqueeze(0)
                        reward_output = reward_model(reward_input)
                        reward = reward_output.logits[:, -1, :].mean()
                        rewards.append(reward)
                
                all_responses.extend(responses)
                all_rewards.extend(rewards)
            
            # Convert to tensors
            responses_tensor = torch.stack(all_responses)
            rewards_tensor = torch.stack(all_rewards)
            
            # Expand queries to match responses
            queries_expanded = queries.repeat_interleave(num_return_sequences, dim=0)
            
            # GRPO training step
            stats = trainer.grpo_step(
                queries_expanded,
                responses_tensor,
                rewards_tensor,
                group_size=group_size
            )
            
            global_step += 1
            
            # Logging
            if global_step % config['training']['logging_steps'] == 0:
                print(f"Step {global_step}:")
                for key, value in stats.items():
                    if isinstance(value, torch.Tensor):
                        value = value.mean().item()
                    print(f"  {key}: {value:.4f}")
            
            # Save checkpoint
            if global_step % config['training']['save_steps'] == 0:
                save_dir = os.path.join(
                    config['training']['output_dir'],
                    f"checkpoint-{global_step}"
                )
                trainer.save_pretrained(save_dir)
                tokenizer.save_pretrained(save_dir)
    
    # Save final model
    final_save_dir = os.path.join(config['training']['output_dir'], "final_model")
    trainer.save_pretrained(final_save_dir)
    tokenizer.save_pretrained(final_save_dir)
    
    print("Training completed!")


if __name__ == "__main__":
    main()