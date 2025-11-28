#!/usr/bin/env python3
"""
GRPO (Group Relative Policy Optimization) implementation for OpenRLHF
"""

import argparse
import os
import yaml
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
import deepspeed
from openrlhf.trainer import GRPOTrainer
from openrlhf.models import Actor, Critic, RewardModel
from openrlhf.datasets import PromptDataset
from openrlhf.utils import blending_datasets, get_tokenizer


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def setup_distributed():
    """Setup distributed training"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank = 0
        world_size = 1
        local_rank = 0
    
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl', rank=rank, world_size=world_size)
    return rank, world_size, local_rank


def main():
    parser = argparse.ArgumentParser(description='GRPO Training with OpenRLHF')
    parser.add_argument('--config', type=str, default='config_openrlhf.yaml',
                       help='Path to configuration file')
    parser.add_argument('--local_rank', type=int, default=0,
                       help='Local rank for distributed training')
    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Setup distributed training
    rank, world_size, local_rank = setup_distributed()
    
    # Initialize tokenizer
    tokenizer = get_tokenizer(
        config['model']['tokenizer_path'],
        config['model']['model_path'],
        'left',
        use_fast=True
    )
    
    # Initialize models
    actor = Actor(
        config['model']['model_path'],
        use_flash_attention_2=config['model'].get('use_flash_attention', False),
        bf16=config['training'].get('bf16', False),
        load_in_4bit=config['model'].get('load_in_4bit', False),
        lora_rank=config['model'].get('lora_rank', 0),
        lora_alpha=config['model'].get('lora_alpha', 16),
        target_modules=config['model'].get('target_modules', None),
        ds_config=config.get('deepspeed', None)
    )
    
    critic = Critic(
        config['model']['critic_model_path'],
        use_flash_attention_2=config['model'].get('use_flash_attention', False),
        bf16=config['training'].get('bf16', False),
        load_in_4bit=config['model'].get('load_in_4bit', False),
        lora_rank=config['model'].get('lora_rank', 0),
        lora_alpha=config['model'].get('lora_alpha', 16),
        ds_config=config.get('deepspeed', None)
    )
    
    reward_model = RewardModel(
        config['model']['reward_model_path'],
        use_flash_attention_2=config['model'].get('use_flash_attention', False),
        bf16=config['training'].get('bf16', False),
        load_in_4bit=config['model'].get('load_in_4bit', False),
        ds_config=config.get('deepspeed', None)
    )
    
    # Initialize reference model
    ref_model = Actor(
        config['model']['model_path'],
        use_flash_attention_2=config['model'].get('use_flash_attention', False),
        bf16=config['training'].get('bf16', False),
        load_in_4bit=config['model'].get('load_in_4bit', False),
        ds_config=config.get('deepspeed', None)
    )
    ref_model.eval()
    
    # Load dataset
    prompts_data = blending_datasets(
        config['dataset']['train_datasets'],
        config['dataset']['train_data_probs'],
        seed=config['training']['seed'],
        return_eval=False,
        train_split=config['dataset'].get('train_split', 'train')
    )
    
    prompt_dataset = PromptDataset(
        prompts_data,
        tokenizer,
        config['dataset']['max_prompt_len'],
        padding_side='left'
    )
    
    prompt_dataloader = DataLoader(
        prompt_dataset,
        batch_size=config['training']['train_batch_size'] // world_size,
        shuffle=True,
        drop_last=True,
        collate_fn=prompt_dataset.collate_fn
    )
    
    # Initialize GRPO trainer
    trainer = GRPOTrainer(
        actor=actor,
        critic=critic,
        reward_model=reward_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        actor_optim=None,  # Will be created by DeepSpeed
        critic_optim=None,  # Will be created by DeepSpeed
        kl_coef=config['grpo']['kl_coef'],
        cliprange=config['grpo']['cliprange'],
        cliprange_value=config['grpo']['cliprange_value'],
        gamma=config['grpo']['gamma'],
        lam=config['grpo']['lam'],
        generate_kwargs={
            'max_new_tokens': config['generation']['max_new_tokens'],
            'temperature': config['generation']['temperature'],
            'top_k': config['generation']['top_k'],
            'top_p': config['generation']['top_p'],
            'do_sample': config['generation']['do_sample']
        }
    )
    
    # Training loop
    global_step = 0
    for epoch in range(config['training']['num_epochs']):
        for batch_idx, batch in enumerate(prompt_dataloader):
            batch = {k: v.to(local_rank) for k, v in batch.items()}
            
            # GRPO training step
            stats = trainer.grpo_step(
                prompts=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                num_return_sequences=config['grpo']['num_return_sequences'],
                group_size=config['grpo']['group_size']
            )
            
            global_step += 1
            
            # Logging
            if rank == 0 and global_step % config['training']['logging_steps'] == 0:
                print(f"Epoch: {epoch}, Step: {global_step}")
                for key, value in stats.items():
                    print(f"  {key}: {value:.4f}")
            
            # Checkpointing
            if global_step % config['training']['save_steps'] == 0:
                if rank == 0:
                    save_dir = os.path.join(
                        config['training']['output_dir'],
                        f"checkpoint-{global_step}"
                    )
                    os.makedirs(save_dir, exist_ok=True)
                    trainer.save_checkpoint(save_dir)
    
    # Save final model
    if rank == 0:
        final_save_dir = os.path.join(config['training']['output_dir'], "final_model")
        os.makedirs(final_save_dir, exist_ok=True)
        trainer.save_checkpoint(final_save_dir)
    
    dist.destroy_process_group()


if __name__ == "__main__":
    main()