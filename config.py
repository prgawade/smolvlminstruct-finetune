"""
Configuration file for SmolVLM-Instruct fine-tuning
"""

import os
import torch
from dataclasses import dataclass
from typing import Optional, List

@dataclass
class TrainingConfig:
    """Training configuration"""
    # Model settings
    model_name: str = "HuggingFaceTB/SmolVLM-Instruct"  # Correct SmolVLM-Instruct model
    smolvlminstruct_model: str = "HuggingFaceTB/SmolVLM-Instruct"  # SmolVLM-Instruct model
    
    # Training hyperparameters
    learning_rate: float = 5e-5
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4  # Optimized for GPU
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 2  # Reduced for GPU
    warmup_steps: int = 100
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    
    # LoRA settings
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: List[str] = None
    
    # Data settings
    max_seq_length: int = 1024  # Optimized for GPU
    image_size: int = 1536  # SmolVLM-Instruct default image size
    num_workers: int = 4  # Optimized for GPU
    
    # Output settings
    output_dir: str = "outputs"
    logging_dir: str = "logs"
    save_steps: int = 500
    eval_steps: int = 500
    save_total_limit: int = 3
    
    # Optimization - GPU optimized
    fp16: bool = True  # Enable for GPU acceleration
    bf16: bool = False  # Keep disabled for compatibility
    gradient_checkpointing: bool = True  # Enable for GPU memory efficiency
    dataloader_pin_memory: bool = True  # Enable for GPU
    
    # Evaluation
    eval_strategy: str = "steps"
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    load_best_model_at_end: bool = True
    
    # Logging
    logging_steps: int = 10
    report_to: List[str] = None  # ["wandb", "tensorboard"]
    
    # Vision-language specific settings
    group_by_length: bool = False  # Disabled due to sampler issues with vision-language data
    remove_unused_columns: bool = False
    
    def __post_init__(self):
        if self.target_modules is None:
            # Updated target modules for SmolVLM-Instruct
            self.target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"]
        
        if self.report_to is None:
            self.report_to = ["tensorboard"]

@dataclass
class DataConfig:
    """Data configuration"""
    train_data_path: str = "data/train.json"
    eval_data_path: str = "data/eval.json"
    test_data_path: str = "data/test.json"
    image_dir: str = "data/images"
    
    # Data preprocessing
    image_mean: List[float] = None
    image_std: List[float] = None
    do_resize: bool = True
    do_center_crop: bool = True
    do_normalize: bool = True
    
    # SmolVLM-Instruct specific image settings
    image_patch_size: int = 384  # SmolVLM-Instruct patch size
    num_visual_tokens: int = 81  # SmolVLM-Instruct visual tokens
    
    def __post_init__(self):
        if self.image_mean is None:
            # SmolVLM-Instruct image normalization
            self.image_mean = [0.48145466, 0.4578275, 0.40821073]
        if self.image_std is None:
            self.image_std = [0.26862954, 0.26130258, 0.27577711]

@dataclass
class ModelConfig:
    """Model configuration"""
    # Vision encoder settings
    vision_config_name: str = "openai/clip-vit-base-patch32"
    vision_feature_select_strategy: str = "default"
    vision_attn_implementation: str = "eager"
    
    # Language model settings
    text_config_name: str = "HuggingFaceTB/SmolLM2-1.7B"  # SmolVLM-Instruct base
    use_fast_tokenizer: bool = True
    
    # Cross-modal settings
    cross_attention_frequency: int = 2
    use_media_placement_augmentation: bool = True
    
    # Generation settings
    max_new_tokens: int = 512
    do_sample: bool = True
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    
    # Apple Silicon specific settings
    use_flash_attention: bool = False  # MPS doesn't support flash attention yet
    torch_dtype: str = "float16"  # Use float16 for Apple Silicon

@dataclass
class Config:
    """Main configuration class"""
    training: TrainingConfig = None
    data: DataConfig = None
    model: ModelConfig = None
    
    def __post_init__(self):
        if self.training is None:
            self.training = TrainingConfig()
        if self.data is None:
            self.data = DataConfig()
        if self.model is None:
            self.model = ModelConfig()
    
    def create_directories(self):
        """Create necessary directories"""
        os.makedirs(self.training.output_dir, exist_ok=True)
        os.makedirs(self.training.logging_dir, exist_ok=True)
        os.makedirs(self.data.image_dir, exist_ok=True)

# Default configuration
config = Config()

if __name__ == "__main__":
    # Create directories
    config.create_directories()
    print("Configuration loaded successfully!")
    print(f"Output directory: {config.training.output_dir}")
    print(f"Logging directory: {config.training.logging_dir}")
