import os
from huggingface_hub import snapshot_download

model_name = os.environ.get('MODEL_NAME', 'deepseek-ai/DeepSeek-R1-0528')
local_dir = os.environ.get('MODEL_DIR', '/home/Competition2025/P05/shareP05/models/deepseek-r1-0528')

print(f'Downloading {model_name} to {local_dir}...')

try:
    snapshot_download(
        repo_id=model_name,
        local_dir=local_dir,
        local_dir_use_symlinks=False,
        resume_download=True
    )
    print('モデルのダウンロードが正常に完了しました')
except Exception as e:
    print(f'エラー: {e}')
    exit(1)