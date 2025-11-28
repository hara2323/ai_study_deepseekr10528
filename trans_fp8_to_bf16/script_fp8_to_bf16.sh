#!/bin/bash
#SBATCH --job-name=trans_fp8_to_bf16
#SBATCH -p P05
#SBATCH --nodelist=osk-gpu64
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --output=/home/%u/training/multinode/sft/logs/%x-%j.out
#SBATCH --error=/home/%u/training/multinode/sft/logs/%x-%j.err

# FP8モデルのパス（ダウンロード済みのモデル）
FP8_MODEL_DIR="/home/Competition2025/P05/shareP05/models/deepseek-r1-0528"
# BF16変換後の保存先
BF16_MODEL_DIR="/home/Competition2025/P05/shareP05/models/deepseek-r1-0528-bf16"

echo "FP8モデルパス: $FP8_MODEL_DIR"
echo "BF16保存先: $BF16_MODEL_DIR"

# モデル保存先ディレクトリを作成
mkdir -p "$BF16_MODEL_DIR"

# Pythonスクリプトを実行
python fp8_cast_bf16.py --input-fp8-hf-path "$FP8_MODEL_DIR" --output-bf16-hf-path "$BF16_MODEL_DIR"