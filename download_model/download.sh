#!/bin/bash
#SBATCH --job-name=download_model_deepseek
#SBATCH -p P05
#SBATCH --nodelist=osk-gpu64
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --output=./logs/%x-%j.out
#SBATCH --error=./logs/%x-%j.err

MODEL_DIR="/home/Competition2025/P05/shareP05/models/deepseek-r1-0528"
MODEL_NAME="deepseek-ai/DeepSeek-R1-0528"

echo "DeepSeek-R1-0528 モデルのダウンロードを開始します..."
echo "保存先: $MODEL_DIR"

# 環境変数を設定
export MODEL_NAME="$MODEL_NAME"
export MODEL_DIR="$MODEL_DIR"

# モデル保存先ディレクトリを作成
mkdir -p "$MODEL_DIR"

# Pythonスクリプトを実行
python hf_download.py