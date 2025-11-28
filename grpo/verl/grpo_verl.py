#!/usr/bin/env python3
"""
GRPO (Group Relative Policy Optimization) implementation for Verl
"""

import argparse
import os
import yaml
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import DataLoader
import deepspeed
import ray
from verl import DataProducer
from verl.trainer.ppo import PPOTrainer
from verl.utils import set_random_seed
from verl.models import AutoPolicy, AutoRewardModel
from verl.data import RLHFDataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Dict, List, Tuple, Optional


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


class GRPORewardShaper:
    """Reward shaper for GRPO that implements group relative rewards"""
    
    def __init__(self, group_size: int = 4, alpha: float = 0.5):
        self.group_size = group_size
        self.alpha = alpha
    
    def shape_rewards(
        self,
        rewards: torch.Tensor,
        responses: List[str],
        queries: List[str]
    ) -> torch.Tensor:
        """
        Shape rewards using group relative comparison
        
        Args:
            rewards: Raw rewards from reward model
            responses: Generated responses
            queries: Input queries
        
        Returns:
            Shaped rewards with group relative bonus
        """
        batch_size = len(rewards) // self.group_size
        shaped_rewards = []
        
        for i in range(batch_size):
            group_start = i * self.group_size
            group_end = group_start + self.group_size
            group_rewards = rewards[group_start:group_end]
            
            # Normalize rewards within group
            mean_reward = torch.mean(group_rewards)
            std_reward = torch.std(group_rewards) + 1e-8
            normalized_rewards = (group_rewards - mean_reward) / std_reward
            
            # Find best response in group
            max_idx = torch.argmax(group_rewards)
            
            # Apply group relative bonus
            relative_bonus = torch.zeros_like(group_rewards)
            relative_bonus[max_idx] = 1.0
            
            # Combine normalized rewards with relative bonus
            final_rewards = self.alpha * normalized_rewards + (1 - self.alpha) * relative_bonus
            shaped_rewards.append(final_rewards)
        
        return torch.cat(shaped_rewards)


class VerlGRPOTrainer:
    """GRPO Trainer for Verl framework"""
    
    def __init__(
        self,
        config: Dict,
        tokenizer: AutoTokenizer,
        policy_model: AutoPolicy,
        ref_model: AutoPolicy,
        reward_model: AutoRewardModel,
        critic_model: Optional[nn.Module] = None
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.policy_model = policy_model
        self.ref_model = ref_model
        self.reward_model = reward_model
        self.critic_model = critic_model
        
        # Initialize reward shaper
        self.reward_shaper = GRPORewardShaper(
            group_size=config['grpo']['group_size'],
            alpha=config['grpo'].get('reward_alpha', 0.5)
        )
        
        # Initialize PPO trainer
        self.ppo_trainer = PPOTrainer(
            policy=self.policy_model,
            critic=self.critic_model,
            ref_policy=self.ref_model,
            reward_model=self.reward_model,
            kl_coef=config['grpo']['kl_coef'],
            cliprange=config['grpo']['cliprange'],
            cliprange_value=config['grpo']['cliprange_value'],
            vf_coef=config['grpo']['vf_coef'],
            gamma=config['grpo']['gamma'],
            lam=config['grpo']['lam']
        )
    
    def generate_responses(
        self,
        queries: torch.Tensor,
        num_return_sequences: int = 4
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate multiple responses per query for GRPO
        
        Args:
            queries: Input query tensors
            num_return_sequences: Number of responses to generate per query
        
        Returns:
            Generated responses and their log probabilities
        """
        all_responses = []
        all_logprobs = []
        
        generation_config = {
            'max_new_tokens': self.config['generation']['max_new_tokens'],
            'temperature': self.config['generation']['temperature'],
            'top_k': self.config['generation']['top_k'],
            'top_p': self.config['generation']['top_p'],
            'do_sample': self.config['generation']['do_sample'],
            'pad_token_id': self.tokenizer.pad_token_id,
            'eos_token_id': self.tokenizer.eos_token_id
        }
        
        with torch.no_grad():
            for query in queries:
                query_expanded = query.unsqueeze(0).repeat(num_return_sequences, 1)
                
                outputs = self.policy_model.generate(
                    query_expanded,
                    return_dict_in_generate=True,
                    output_scores=True,
                    **generation_config
                )
                
                responses = outputs.sequences
                
                # Calculate log probabilities
                logprobs = self.policy_model.compute_logprobs(
                    responses,
                    outputs.scores
                )
                
                all_responses.append(responses)
                all_logprobs.append(logprobs)
        
        return torch.cat(all_responses), torch.cat(all_logprobs)
    
    def compute_rewards(
        self,
        queries: torch.Tensor,
        responses: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute rewards for generated responses
        
        Args:
            queries: Input queries
            responses: Generated responses
        
        Returns:
            Reward scores
        """
        with torch.no_grad():
            rewards = self.reward_model(queries, responses)
        
        # Apply GRPO reward shaping
        responses_text = self.tokenizer.batch_decode(responses, skip_special_tokens=True)
        queries_text = self.tokenizer.batch_decode(queries, skip_special_tokens=True)
        
        shaped_rewards = self.reward_shaper.shape_rewards(
            rewards,
            responses_text,
            queries_text
        )
        
        return shaped_rewards
    
    def train_step(self, batch: Dict) -> Dict:
        """
        Perform one GRPO training step
        
        Args:
            batch: Training batch
        
        Returns:
            Training statistics
        """
        queries = batch['input_ids']
        attention_mask = batch['attention_mask']
        
        # Generate multiple responses per query
        responses, logprobs = self.generate_responses(
            queries,
            num_return_sequences=self.config['grpo']['num_return_sequences']
        )
        
        # Expand queries to match responses
        queries_expanded = queries.repeat_interleave(
            self.config['grpo']['num_return_sequences'],
            dim=0
        )
        
        # Compute rewards
        rewards = self.compute_rewards(queries_expanded, responses)
        
        # PPO update with GRPO rewards
        stats = self.ppo_trainer.step(
            queries_expanded,
            responses,
            rewards,
            logprobs
        )
        
        return stats


def main():
    parser = argparse.ArgumentParser(description='GRPO Training with Verl')
    parser.add_argument('--config', type=str, default='config_verl.yaml',
                       help='Path to configuration file')
    parser.add_argument('--local_rank', type=int, default=0,
                       help='Local rank for distributed training')
    parser = deepspeed.add_config_arguments(parser)
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Set random seed
    set_random_seed(config['training']['seed'])
    
    # Initialize Ray for distributed training
    if config['distributed']['use_ray']:
        ray.init(
            address=config['distributed'].get('ray_address', 'auto'),
            num_cpus=config['distributed'].get('num_cpus', None),
            num_gpus=config['distributed'].get('num_gpus', None)
        )
    
    # Setup distributed training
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
    
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config['model']['tokenizer_path'],
        padding_side='left',
        truncation_side='left'
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Initialize models
    policy_model = AutoPolicy.from_pretrained(
        config['model']['model_path'],
        torch_dtype=torch.float16 if config['training']['fp16'] else torch.float32,
        device_map="auto" if config['model'].get('device_map_auto', False) else None
    )
    
    ref_model = AutoPolicy.from_pretrained(
        config['model']['model_path'],
        torch_dtype=torch.float16 if config['training']['fp16'] else torch.float32,
        device_map="auto" if config['model'].get('device_map_auto', False) else None
    )
    ref_model.eval()
    
    reward_model = AutoRewardModel.from_pretrained(
        config['model']['reward_model_path'],
        torch_dtype=torch.float16 if config['training']['fp16'] else torch.float32,
        device_map="auto" if config['model'].get('device_map_auto', False) else None
    )
    
    # Initialize critic model if specified
    critic_model = None
    if config['model'].get('use_critic', True):
        critic_model = AutoModelForCausalLM.from_pretrained(
            config['model'].get('critic_model_path', config['model']['model_path']),
            torch_dtype=torch.float16 if config['training']['fp16'] else torch.float32,
            device_map="auto" if config['model'].get('device_map_auto', False) else None
        )
    
    # Load dataset
    dataset = RLHFDataset(
        dataset_name=config['dataset']['name'],
        tokenizer=tokenizer,
        max_length=config['dataset']['max_prompt_len'],
        split=config['dataset']['train_split']
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=config['training']['train_batch_size'] // world_size,
        shuffle=True,
        num_workers=config['training'].get('dataloader_num_workers', 4),
        pin_memory=True
    )
    
    # Initialize trainer
    trainer = VerlGRPOTrainer(
        config=config,
        tokenizer=tokenizer,
        policy_model=policy_model,
        ref_model=ref_model,
        reward_model=reward_model,
        critic_model=critic_model
    )
    
    # Initialize DeepSpeed
    if config.get('deepspeed', {}).get('enabled', True):
        ds_config = config['deepspeed']['config_file']
        policy_model, optimizer, _, _ = deepspeed.initialize(
            model=policy_model,
            config=ds_config,
            model_parameters=policy_model.parameters()
        )
        if critic_model is not None:
            critic_model, critic_optimizer, _, _ = deepspeed.initialize(
                model=critic_model,
                config=ds_config,
                model_parameters=critic_model.parameters()
            )
    
    # Training loop
    global_step = 0
    for epoch in range(config['training']['num_epochs']):
        print(f"Starting epoch {epoch + 1}/{config['training']['num_epochs']}")
        
        for batch_idx, batch in enumerate(dataloader):
            # Move batch to device
            batch = {k: v.to(local_rank) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Training step
            stats = trainer.train_step(batch)
            
            global_step += 1
            
            # Logging
            if rank == 0 and global_step % config['training']['logging_steps'] == 0:
                print(f"Step {global_step}:")
                for key, value in stats.items():
                    if isinstance(value, torch.Tensor):
                        value = value.mean().item()
                    print(f"  {key}: {value:.4f}")
            
            # Checkpointing
            if global_step % config['training']['save_steps'] == 0:
                if rank == 0:
                    save_dir = os.path.join(
                        config['training']['output_dir'],
                        f"checkpoint-{global_step}"
                    )
                    os.makedirs(save_dir, exist_ok=True)
                    
                    # Save models
                    policy_model.save_pretrained(save_dir)
                    tokenizer.save_pretrained(save_dir)
                    
                    if critic_model is not None:
                        critic_save_dir = os.path.join(save_dir, "critic")
                        critic_model.save_pretrained(critic_save_dir)
                    
                    # Save training state
                    torch.save({
                        'epoch': epoch,
                        'global_step': global_step,
                        'config': config
                    }, os.path.join(save_dir, 'training_state.pt'))
    
    # Save final model
    if rank == 0:
        final_save_dir = os.path.join(config['training']['output_dir'], "final_model")
        os.makedirs(final_save_dir, exist_ok=True)
        policy_model.save_pretrained(final_save_dir)
        tokenizer.save_pretrained(final_save_dir)
        
        if critic_model is not None:
            critic_save_dir = os.path.join(final_save_dir, "critic")
            critic_model.save_pretrained(critic_save_dir)
    
    # Cleanup
    dist.destroy_process_group()
    if config['distributed']['use_ray']:
        ray.shutdown()
    
    print("Training completed!")


if __name__ == "__main__":
    main()