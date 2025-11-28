# Deepspeedのconfig.json一例
"""
DeepSpeed設定: 分散学習の最適化のみに集中
VeRLに干渉しない最小限の設定
"""
```
DEEPSPEED_CONFIG = {
    # バッチサイズはVeRL側で管理するため、"auto"を使用
    "train_batch_size": "auto",
    "train_micro_batch_size_per_gpu": "auto",
    "gradient_accumulation_steps": "auto",
    
    # 勾配クリッピング（VeRLのSFTConfigでも設定可能）
    "gradient_clipping": 1.0,
    
    # FP16/BF16設定
    "fp16": {
        "enabled": True,
        "auto_cast": False,  # VeRLが管理
        "loss_scale": 0,
        "initial_scale_power": 16,
        "loss_scale_window": 1000,
        "hysteresis": 2,
        "min_loss_scale": 1
    },
    
    # BF16使用時（A100/H100など）
    "bf16": {
        "enabled": False  # FP16と排他
    },
    
    # オプティマイザはVeRLが管理するため無効化
    "optimizer": None,  # VeRLのSFTConfigで設定
    "scheduler": None,  # VeRLのSFTConfigで設定
    
    # ZeRO最適化（メモリ最適化の核心）
    "zero_optimization": {
        "stage": 3,  # MoEモデルにはStage3推奨
        
        # オプティマイザのオフロード
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": True,
            "buffer_count": 4,
            "fast_init": False
        },
        
        # パラメータのオフロード
        "offload_param": {
            "device": "cpu",
            "pin_memory": True,
            "buffer_count": 5,
            "buffer_size": 1e8,
            "max_in_cpu": 1e9
        },
        
        # 通信最適化
        "overlap_comm": True,
        "contiguous_gradients": True,
        "sub_group_size": 1e9,
        "reduce_bucket_size": 5e8,
        
        # Stage3特有の設定
        "stage3_prefetch_bucket_size": 5e7,
        "stage3_param_persistence_threshold": 1e5,
        "stage3_max_live_parameters": 1e9,
        "stage3_max_reuse_distance": 1e9,
        "stage3_gather_16bit_weights_on_model_save": True,
        "round_robin_gradients": True
    },
    
    # MoE最適化
    "moe": {
        "enabled": True,
        "expert_parallel_size": 1,
        "type": "standard",
        "top_k": 2,  # モデルに依存
        "min_capacity": 0,
        "noisy_gate_policy": None,  # VeRLが管理
        "moe_param_group": True
    },
    
    # 通信設定
    "communication_data_type": "fp16",
    "prescale_gradients": False,
    "gradient_predivide_factor": 1.0,
    
    # アクティベーションチェックポイント
    "activation_checkpointing": {
        "partition_activations": True,
        "cpu_checkpointing": False,
        "contiguous_memory_optimization": False,
        "number_checkpoints": None,
        "synchronize_checkpoint_boundary": False,
        "profile": False
    },
    
    # モニタリング（VeRLと重複しない設定）
    "tensorboard": {
        "enabled": False  # VeRLのTensorBoardを使用
    },
    
    "wandb": {
        "enabled": False  # VeRLのWandBを使用
    },
    
    # プロファイリング
    "flops_profiler": {
        "enabled": False,
        "profile_step": 1,
        "module_depth": -1,
        "top_modules": 1,
        "detailed": True
    },
    
    # その他の設定
    "wall_clock_breakdown": False,
    "dump_state": False,
    "communication_log": {
        "enabled": False,
        "verbose": False,
        "prof_all": False,
        "debug": False
    }
}
```