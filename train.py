"""
Main training script for SmolVLM-Instruct fine-tuning
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import torch
from transformers import Trainer
from trl import SFTTrainer
import wandb

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config
from dataset import create_dataset, create_data_collator
from model import create_model
from utils import setup_logging, log_training_info

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Fine-tune SmolVLM-Instruct model")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.py",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        default="smolvlminstruct-finetune",
        help="Weights & Biases project name"
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        default=None,
        help="Weights & Biases run name"
    )
    return parser.parse_args()

def setup_wandb(args):
    """Setup Weights & Biases logging"""
    if "wandb" in config.training.report_to:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config={
                "model_name": config.training.smolvlminstruct_model,
                "learning_rate": config.training.learning_rate,
                "num_epochs": config.training.num_train_epochs,
                "batch_size": config.training.per_device_train_batch_size,
                "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
                "lora_r": config.training.lora_r,
                "lora_alpha": config.training.lora_alpha,
                "max_seq_length": config.training.max_seq_length,
                "image_size": config.training.image_size,
            }
        )

def main():
    """Main training function"""
    args = parse_args()
    
    # Setup logging
    setup_logging(config.training.logging_dir)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting SmolVLM-Instruct fine-tuning")
    logger.info(f"Configuration: {config}")
    
    # Create directories
    config.create_directories()
    
    # Setup Weights & Biases
    setup_wandb(args)
    
    # Check for GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name()}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    try:
        # Create model
        logger.info("Creating model...")
        model_wrapper = create_model(
            model_name=config.training.smolvlminstruct_model,
            use_4bit=config.training.fp16,
            use_lora=config.training.use_lora,
            lora_r=config.training.lora_r,
            lora_alpha=config.training.lora_alpha,
            lora_dropout=config.training.lora_dropout,
            target_modules=config.training.target_modules
        )
        
        # Load model
        model = model_wrapper.load_model()
        
        # Load processor and tokenizer
        processor, tokenizer = model_wrapper.load_processor_and_tokenizer()
        
        # Log model info
        model_info = model_wrapper.get_model_info()
        logger.info(f"Model info: {model_info}")
        
        # Create datasets
        logger.info("Creating datasets...")
        train_dataset = create_dataset(
            data_path=config.data.train_data_path,
            processor=processor,
            tokenizer=tokenizer,
            image_dir=config.data.image_dir,
            max_length=config.training.max_seq_length,
            image_size=config.training.image_size,
            split="train"
        )
        
        eval_dataset = None
        if os.path.exists(config.data.eval_data_path):
            eval_dataset = create_dataset(
                data_path=config.data.eval_data_path,
                processor=processor,
                tokenizer=tokenizer,
                image_dir=config.data.image_dir,
                max_length=config.training.max_seq_length,
                image_size=config.training.image_size,
                split="eval"
            )
        
        # Create data collator
        data_collator = create_data_collator(processor, tokenizer)
        
        # Setup training arguments
        training_args = model_wrapper.setup_training_arguments(config)
        
        # Create trainer - using regular Trainer for vision-language models
        logger.info("Creating trainer...")
        
        # For vision-language models, we'll use the regular Trainer instead of SFTTrainer
        # as SFTTrainer is designed for text-only models
        trainer = Trainer(
            model=model,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            args=training_args,
            data_collator=data_collator,
        )
        
        # Log training info
        log_training_info(trainer, config, model_info)
        
        # Start training
        logger.info("Starting training...")
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        
        # Save final model
        logger.info("Saving final model...")
        final_output_dir = os.path.join(config.training.output_dir, "final")
        model_wrapper.save_model(final_output_dir)
        
        # Evaluate final model
        if eval_dataset is not None:
            logger.info("Evaluating final model...")
            eval_results = trainer.evaluate()
            logger.info(f"Final evaluation results: {eval_results}")
            
            if wandb.run is not None:
                wandb.log({"final_eval_loss": eval_results.get("eval_loss", 0)})
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise
    
    finally:
        # Cleanup
        if wandb.run is not None:
            wandb.finish()

if __name__ == "__main__":
    main()
