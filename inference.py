"""
Inference script for SmolVLM-Instruct fine-tuned model
"""

import os
import sys
import argparse
import logging
import json
import torch
from typing import Dict, List, Optional
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config
from model import create_model
from utils import setup_logging

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Inference with SmolVLM-Instruct model")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the fine-tuned model"
    )
    parser.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="Path to input image"
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="What do you see in this image?",
        help="Text prompt for the model"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="Path to save output (optional)"
    )
    parser.add_argument(
        "--generate_kwargs",
        type=str,
        default='{"max_new_tokens": 512, "do_sample": True, "temperature": 0.7, "top_p": 0.9}',
        help="Generation parameters as JSON string"
    )
    return parser.parse_args()

def load_image(image_path: str) -> Image.Image:
    """Load and preprocess image"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    image = Image.open(image_path).convert('RGB')
    return image

def create_messages(prompt: str) -> List[Dict]:
    """Create messages in SmolVLM-Instruct format"""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt}
            ]
        }
    ]

def generate_response(model, processor, tokenizer, image: Image.Image, prompt: str, generate_kwargs: Dict) -> str:
    """Generate response from the model"""
    model.eval()
    
    # Create messages
    messages = create_messages(prompt)
    
    # Apply chat template
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    
    # Process inputs
    inputs = processor(
        images=image,
        text=text,
        return_tensors="pt",
        size={"longest_edge": config.training.image_size}
    )
    
    # Move to device
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Generate
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            **generate_kwargs
        )
    
    # Decode
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    
    # Extract the generated part (after the input)
    input_length = inputs['input_ids'].shape[1]
    generated_part = generated_text[input_length:].strip()
    
    return generated_part

def save_output(output: Dict, output_file: str):
    """Save output to file"""
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"Output saved to {output_file}")

def main():
    """Main inference function"""
    args = parse_args()
    
    # Setup logging
    setup_logging("logs")
    logger = logging.getLogger(__name__)
    
    logger.info("Starting SmolVLM-Instruct inference")
    logger.info(f"Model path: {args.model_path}")
    logger.info(f"Image path: {args.image_path}")
    logger.info(f"Prompt: {args.prompt}")
    
    # Parse generation kwargs
    generate_kwargs = json.loads(args.generate_kwargs)
    
    try:
        # Load model
        logger.info("Loading model...")
        model_wrapper = create_model(model_name=args.model_path)
        model = model_wrapper.load_model()
        
        # Load processor and tokenizer
        processor, tokenizer = model_wrapper.load_processor_and_tokenizer()
        
        # Load image
        logger.info("Loading image...")
        image = load_image(args.image_path)
        
        # Generate response
        logger.info("Generating response...")
        response = generate_response(
            model, processor, tokenizer, image, args.prompt, generate_kwargs
        )
        
        # Create output
        output = {
            "model_path": args.model_path,
            "image_path": args.image_path,
            "prompt": args.prompt,
            "response": response,
            "generation_kwargs": generate_kwargs
        }
        
        # Print results
        print("\n" + "="*50)
        print("INFERENCE RESULTS")
        print("="*50)
        print(f"Image: {args.image_path}")
        print(f"Prompt: {args.prompt}")
        print(f"Response: {response}")
        print("="*50)
        
        # Save output if requested
        if args.output_file:
            save_output(output, args.output_file)
        
        logger.info("Inference completed successfully!")
        
    except Exception as e:
        logger.error(f"Inference failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
