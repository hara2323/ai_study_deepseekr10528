#!/bin/bash
#SBATCH --job-name=training_sft
#SBATCH -p P05
#SBATCH --nodelist=osk-gpu[63,64,65]
#SBATCH --nodes=3
#SBATCH --gpus-per-node=8
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

export NCCL_SOCKET_IFNAME=enp25s0np0
export NVTE_DEBUG=1
export NVTE_DEBUG_LEVEL=1

# conda 環境の設定
# source activate your_conda_env

# Set environment
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TOKENIZERS_PARALLELISM=false
export TRANSFORMERS_NO_ADVISORY_WARNINGS=true
export WANDB_PROJECT="trl-sft-training"
export TQDM_DISABLE=1  # Disable tqdm for cleaner logs in multi-node

# Node configuration
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-29500}
NUM_NODES=${NUM_NODES:-4}
NUM_GPUS_PER_NODE=${NUM_GPUS_PER_NODE:-8}

# Training script
TRAINING_SCRIPT="train_sft_trl.py"
CONFIG_FILE="config_trl_sft.json"

# Launch with DeepSpeed using hostfile (multi-node)
deepspeed \
    --hostfile hostfile \
    --num_nodes $NUM_NODES \
    --num_gpus $NUM_GPUS_PER_NODE \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT \
    --no_local_rank \
    $TRAINING_SCRIPT \
    --deepspeed deepspeed_config.json

# Alternative 1: Single node with config file
# deepspeed --num_gpus 8 $TRAINING_SCRIPT $CONFIG_FILE

# Alternative 2: Single node with command line arguments
# deepspeed --num_gpus 8 $TRAINING_SCRIPT \
#     --model_name_or_path mistralai/Mixtral-8x7B-v0.1 \
#     --dataset_name tatsu-lab/alpaca \
#     --output_dir ./outputs/trl_sft \
#     --deepspeed deepspeed_config.json

# Alternative 3: Using accelerate launch (for debugging)
# accelerate launch \
#     --config_file accelerate_config.yaml \
#     --num_processes 8 \
#     $TRAINING_SCRIPT $CONFIG_FILE
"""