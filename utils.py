"""
Utility functions for SmolVLM-Instruct fine-tuning
"""

import os
import logging
import json
import torch
import numpy as np
from typing import Dict, List, Optional, Any
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import cv2

def setup_logging(log_dir: str, level: str = "INFO"):
    """Setup logging configuration"""
    os.makedirs(log_dir, exist_ok=True)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Setup file handler
    file_handler = logging.FileHandler(os.path.join(log_dir, "training.log"))
    file_handler.setFormatter(formatter)
    
    # Setup console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    # Setup root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    return root_logger

def log_training_info(trainer, config, model_info: Dict):
    """Log training information"""
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 50)
    logger.info("TRAINING CONFIGURATION")
    logger.info("=" * 50)
    logger.info(f"Model: {config.training.smolvlminstruct_model}")
    logger.info(f"Learning rate: {config.training.learning_rate}")
    logger.info(f"Epochs: {config.training.num_train_epochs}")
    logger.info(f"Batch size: {config.training.per_device_train_batch_size}")
    logger.info(f"Gradient accumulation steps: {config.training.gradient_accumulation_steps}")
    logger.info(f"Max sequence length: {config.training.max_seq_length}")
    logger.info(f"LoRA enabled: {config.training.use_lora}")
    if config.training.use_lora:
        logger.info(f"LoRA r: {config.training.lora_r}")
        logger.info(f"LoRA alpha: {config.training.lora_alpha}")
    
    logger.info("=" * 50)
    logger.info("MODEL INFORMATION")
    logger.info("=" * 50)
    logger.info(f"Total parameters: {model_info.get('total_parameters', 0):,}")
    logger.info(f"Trainable parameters: {model_info.get('trainable_parameters', 0):,}")
    logger.info(f"Trainable percentage: {model_info.get('trainable_percentage', 0):.2f}%")
    
    logger.info("=" * 50)
    logger.info("DATASET INFORMATION")
    logger.info("=" * 50)
    logger.info(f"Train dataset size: {len(trainer.train_dataset)}")
    if trainer.eval_dataset:
        logger.info(f"Eval dataset size: {len(trainer.eval_dataset)}")
    
    logger.info("=" * 50)

def save_training_config(config, output_dir: str):
    """Save training configuration to JSON file"""
    config_dict = {
        "training": {
            "model_name": config.training.smolvlminstruct_model,
            "learning_rate": config.training.learning_rate,
            "num_train_epochs": config.training.num_train_epochs,
            "per_device_train_batch_size": config.training.per_device_train_batch_size,
            "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
            "max_seq_length": config.training.max_seq_length,
            "use_lora": config.training.use_lora,
            "lora_r": config.training.lora_r,
            "lora_alpha": config.training.lora_alpha,
        },
        "data": {
            "train_data_path": config.data.train_data_path,
            "eval_data_path": config.data.eval_data_path,
            "image_dir": config.data.image_dir,
        }
    }
    
    config_path = os.path.join(output_dir, "training_config.json")
    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    return config_path

def calculate_metrics(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Calculate evaluation metrics"""
    # Simple metrics - can be extended with more sophisticated ones
    exact_matches = sum(1 for pred, ref in zip(predictions, references) if pred.strip() == ref.strip())
    exact_match_ratio = exact_matches / len(predictions) if predictions else 0
    
    # Calculate average length
    avg_pred_length = np.mean([len(pred.split()) for pred in predictions]) if predictions else 0
    avg_ref_length = np.mean([len(ref.split()) for ref in references]) if references else 0
    
    return {
        "exact_match_ratio": exact_match_ratio,
        "avg_prediction_length": avg_pred_length,
        "avg_reference_length": avg_ref_length,
    }

def visualize_predictions(
    images: List[Image.Image],
    predictions: List[str],
    references: List[str],
    save_path: str,
    max_images: int = 8
):
    """Visualize model predictions"""
    n_images = min(len(images), max_images)
    
    fig, axes = plt.subplots(n_images, 1, figsize=(12, 4 * n_images))
    if n_images == 1:
        axes = [axes]
    
    for i in range(n_images):
        # Display image
        axes[i].imshow(images[i])
        axes[i].axis('off')
        
        # Add text
        pred_text = f"Prediction: {predictions[i][:100]}..."
        ref_text = f"Reference: {references[i][:100]}..."
        
        axes[i].text(
            0.02, 0.98, pred_text,
            transform=axes[i].transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
        )
        axes[i].text(
            0.02, 0.85, ref_text,
            transform=axes[i].transAxes,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8)
        )
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def create_sample_dataset(output_dir: str, num_samples: int = 5):
    """Create a sample dataset for testing"""
    sample_data = []
    
    for i in range(num_samples):
        sample_data.append({
            "id": f"sample_{i+1}",
            "image": f"sample_image_{i+1}.jpg",
            "conversations": [
                {
                    "from": "human",
                    "value": f"What do you see in image {i+1}?"
                },
                {
                    "from": "gpt",
                    "value": f"This is a sample response for image {i+1}. It shows various objects and scenes."
                }
            ]
        })
    
    # Save sample data
    data_dir = os.path.join(output_dir, "data")
    os.makedirs(data_dir, exist_ok=True)
    
    train_path = os.path.join(data_dir, "train.json")
    eval_path = os.path.join(data_dir, "eval.json")
    
    # Split data
    train_data = sample_data[:3]
    eval_data = sample_data[3:]
    
    with open(train_path, 'w') as f:
        json.dump(train_data, f, indent=2)
    
    with open(eval_path, 'w') as f:
        json.dump(eval_data, f, indent=2)
    
    print(f"Sample dataset created:")
    print(f"  Train: {train_path}")
    print(f"  Eval: {eval_path}")
    print("Please add actual images to data/images/ directory")

def check_gpu_memory():
    """Check GPU memory usage"""
    if torch.cuda.is_available():
        gpu_props = torch.cuda.get_device_properties(0)
        total_memory = gpu_props.total_memory / 1e9
        allocated_memory = torch.cuda.memory_allocated(0) / 1e9
        cached_memory = torch.cuda.memory_reserved(0) / 1e9
        
        return {
            "total_gb": total_memory,
            "allocated_gb": allocated_memory,
            "cached_gb": cached_memory,
            "free_gb": total_memory - allocated_memory
        }
    return None

def format_time(seconds: float) -> str:
    """Format time in seconds to human readable string"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"

def create_directory_structure(base_dir: str):
    """Create the complete directory structure for the project"""
    directories = [
        "data/images",
        "outputs",
        "logs",
        "checkpoints"
    ]
    
    for dir_path in directories:
        full_path = os.path.join(base_dir, dir_path)
        os.makedirs(full_path, exist_ok=True)
        print(f"Created directory: {full_path}")

if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Create directory structure
    create_directory_structure(".")
    
    # Create sample dataset
    create_sample_dataset(".")
    
    # Check GPU memory
    gpu_info = check_gpu_memory()
    if gpu_info:
        print(f"GPU Memory: {gpu_info}")
    
    print("Utility functions test completed!")
