#!/usr/bin/env python3
"""
Test script to verify GPU setup for SmolVLM-Instruct fine-tuning
"""

import torch
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config
from model import create_model

def test_gpu_setup():
    """Test GPU setup and model loading"""
    print("=== GPU Setup Test ===")
    
    # Check CUDA availability
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"GPU {i} memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
    
    # Check MPS availability
    print(f"MPS available: {torch.backends.mps.is_available()}")
    
    # Test model creation
    print("\n=== Model Creation Test ===")
    try:
        model_wrapper = create_model()
        print("Model wrapper created successfully")
        
        # Test model loading
        print("Loading model...")
        model = model_wrapper.load_model()
        print("Model loaded successfully")
        
        # Get model info
        info = model_wrapper.get_model_info()
        print(f"Model info: {info}")
        
        # Test processor and tokenizer loading
        print("Loading processor and tokenizer...")
        processor, tokenizer = model_wrapper.load_processor_and_tokenizer()
        print("Processor and tokenizer loaded successfully")
        
        print("\n=== GPU Setup Test PASSED ===")
        return True
        
    except Exception as e:
        print(f"Error during model setup: {e}")
        print("\n=== GPU Setup Test FAILED ===")
        return False

if __name__ == "__main__":
    success = test_gpu_setup()
    sys.exit(0 if success else 1)
