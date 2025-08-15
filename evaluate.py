"""
Evaluation script for SmolVLM-Instruct fine-tuned model
"""

import os
import sys
import argparse
import logging
import json
import torch
import numpy as np
from typing import Dict, List, Optional
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
import nltk

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config
from dataset import create_dataset
from model import create_model
from utils import setup_logging

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Evaluate SmolVLM-Instruct model")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the fine-tuned model"
    )
    parser.add_argument(
        "--test_data_path",
        type=str,
        default="data/test.json",
        help="Path to test dataset"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="evaluation_results",
        help="Directory to save evaluation results"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=100,
        help="Maximum number of samples to evaluate"
    )
    parser.add_argument(
        "--generate_kwargs",
        type=str,
        default='{"max_new_tokens": 512, "do_sample": True, "temperature": 0.7}',
        help="Generation parameters as JSON string"
    )
    return parser.parse_args()

def calculate_bleu_score(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Calculate BLEU scores"""
    smoothing = SmoothingFunction().method1
    
    # Tokenize predictions and references
    tokenized_preds = [word_tokenize(pred.lower()) for pred in predictions]
    tokenized_refs = [[word_tokenize(ref.lower())] for ref in references]
    
    # Calculate BLEU scores
    bleu_1 = np.mean([sentence_bleu(ref, pred, weights=(1, 0, 0, 0), smoothing_function=smoothing) 
                     for pred, ref in zip(tokenized_preds, tokenized_refs)])
    bleu_2 = np.mean([sentence_bleu(ref, pred, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothing) 
                     for pred, ref in zip(tokenized_preds, tokenized_refs)])
    bleu_3 = np.mean([sentence_bleu(ref, pred, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothing) 
                     for pred, ref in zip(tokenized_preds, tokenized_refs)])
    bleu_4 = np.mean([sentence_bleu(ref, pred, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothing) 
                     for pred, ref in zip(tokenized_preds, tokenized_refs)])
    
    return {
        "bleu_1": bleu_1,
        "bleu_2": bleu_2,
        "bleu_3": bleu_3,
        "bleu_4": bleu_4
    }

def calculate_exact_match(predictions: List[str], references: List[str]) -> float:
    """Calculate exact match ratio"""
    exact_matches = sum(1 for pred, ref in zip(predictions, references) 
                       if pred.strip().lower() == ref.strip().lower())
    return exact_matches / len(predictions) if predictions else 0

def calculate_length_metrics(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Calculate length-based metrics"""
    pred_lengths = [len(pred.split()) for pred in predictions]
    ref_lengths = [len(ref.split()) for ref in references]
    
    return {
        "avg_prediction_length": np.mean(pred_lengths),
        "avg_reference_length": np.mean(ref_lengths),
        "length_ratio": np.mean(pred_lengths) / np.mean(ref_lengths) if np.mean(ref_lengths) > 0 else 0
    }

def evaluate_model(model, processor, tokenizer, test_dataset, generate_kwargs: Dict, max_samples: int):
    """Evaluate the model on test dataset"""
    model.eval()
    
    predictions = []
    references = []
    samples = []
    
    # Limit number of samples
    num_samples = min(len(test_dataset), max_samples)
    
    with torch.no_grad():
        for i in range(num_samples):
            try:
                # Get sample
                sample = test_dataset[i]
                
                # Prepare inputs
                inputs = {
                    'pixel_values': sample['pixel_values'].unsqueeze(0),
                    'input_ids': sample['input_ids'].unsqueeze(0),
                    'attention_mask': sample['attention_mask'].unsqueeze(0)
                }
                
                # Move to device
                device = next(model.parameters()).device
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                # Generate
                generated_ids = model.generate(
                    **inputs,
                    **generate_kwargs
                )
                
                # Decode
                generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
                
                # Extract the generated part (after the input)
                input_length = inputs['input_ids'].shape[1]
                generated_part = generated_text[input_length:].strip()
                
                # Get reference (this would need to be extracted from the dataset)
                # For now, we'll use a placeholder
                reference = "Sample reference text"  # This should be extracted from the dataset
                
                predictions.append(generated_part)
                references.append(reference)
                
                # Store sample for visualization
                samples.append({
                    'id': i,
                    'prediction': generated_part,
                    'reference': reference,
                    'input_length': input_length
                })
                
                if (i + 1) % 10 == 0:
                    print(f"Evaluated {i + 1}/{num_samples} samples")
                    
            except Exception as e:
                print(f"Error evaluating sample {i}: {e}")
                continue
    
    return predictions, references, samples

def save_evaluation_results(results: Dict, output_dir: str):
    """Save evaluation results"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save metrics
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(results['metrics'], f, indent=2)
    
    # Save predictions
    predictions_path = os.path.join(output_dir, "predictions.json")
    with open(predictions_path, 'w') as f:
        json.dump(results['samples'], f, indent=2)
    
    print(f"Evaluation results saved to {output_dir}")

def main():
    """Main evaluation function"""
    args = parse_args()
    
    # Setup logging
    setup_logging("logs")
    logger = logging.getLogger(__name__)
    
    logger.info("Starting SmolVLM-Instruct evaluation")
    logger.info(f"Model path: {args.model_path}")
    logger.info(f"Test data path: {args.test_data_path}")
    
    # Parse generation kwargs
    generate_kwargs = json.loads(args.generate_kwargs)
    
    try:
        # Load model
        logger.info("Loading model...")
        model_wrapper = create_model()
        model = model_wrapper.load_model()
        
        # Load processor and tokenizer
        processor, tokenizer = model_wrapper.load_processor_and_tokenizer()
        
        # Load test dataset
        logger.info("Loading test dataset...")
        test_dataset = create_dataset(
            data_path=args.test_data_path,
            processor=processor,
            tokenizer=tokenizer,
            image_dir=config.data.image_dir,
            max_length=config.training.max_seq_length,
            image_size=config.training.image_size,
            split="test"
        )
        
        logger.info(f"Test dataset size: {len(test_dataset)}")
        
        # Evaluate model
        logger.info("Evaluating model...")
        predictions, references, samples = evaluate_model(
            model, processor, tokenizer, test_dataset, generate_kwargs, args.max_samples
        )
        
        # Calculate metrics
        logger.info("Calculating metrics...")
        bleu_scores = calculate_bleu_score(predictions, references)
        exact_match = calculate_exact_match(predictions, references)
        length_metrics = calculate_length_metrics(predictions, references)
        
        # Combine metrics
        metrics = {
            **bleu_scores,
            "exact_match": exact_match,
            **length_metrics,
            "num_samples": len(predictions)
        }
        
        # Create results
        results = {
            "metrics": metrics,
            "samples": samples
        }
        
        # Save results
        save_evaluation_results(results, args.output_dir)
        
        # Print summary
        logger.info("Evaluation Results:")
        logger.info(f"BLEU-1: {metrics['bleu_1']:.4f}")
        logger.info(f"BLEU-2: {metrics['bleu_2']:.4f}")
        logger.info(f"BLEU-3: {metrics['bleu_3']:.4f}")
        logger.info(f"BLEU-4: {metrics['bleu_4']:.4f}")
        logger.info(f"Exact Match: {metrics['exact_match']:.4f}")
        logger.info(f"Average Prediction Length: {metrics['avg_prediction_length']:.2f}")
        logger.info(f"Average Reference Length: {metrics['avg_reference_length']:.2f}")
        
        logger.info("Evaluation completed successfully!")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
