# 概要
DeepSeekR1-0528で公開されているものはfp8であり、推論設定であり学習できないためbf16に変換する

# 環境
requirements.txtからinstall

# 実行
1. モデルダウンロード
以下を指定
- MODEL_DIRはダウンロードしたい場所
```
cd download_model
sbatch download.sh
```
2. オリジナルモデルをBF16形式に変換する
以下を指定
- FP8_MODEL_DIRはダウンロードした場所
- BF16_MODEL_DIRは出力される場所
```
cd trans_fp8_to_bf16
sbatch script_fp8_to_bf16.sh
```