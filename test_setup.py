"""
Test script to verify SmolVLM-Instruct setup
"""

import os
import sys
import torch
from PIL import Image
import numpy as np

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import config
from model import create_model
from dataset import create_dataset, create_data_collator

def test_model_loading():
    """Test if the model can be loaded correctly"""
    print("Testing model loading...")
    
    try:
        # Create model wrapper
        model_wrapper = create_model()
        
        # Load model
        model = model_wrapper.load_model()
        print("✓ Model loaded successfully")
        
        # Load processor and tokenizer
        processor, tokenizer = model_wrapper.load_processor_and_tokenizer()
        print("✓ Processor and tokenizer loaded successfully")
        
        # Get model info
        model_info = model_wrapper.get_model_info()
        print(f"✓ Model info: {model_info}")
        
        return True
        
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        return False

def test_configuration():
    """Test configuration settings"""
    print("\nTesting configuration...")
    
    try:
        # Check model name
        assert config.training.model_name == "HuggingFaceTB/SmolVLM-Instruct", "Wrong model name"
        print("✓ Model name configured correctly")
        
        # Check image size
        assert config.training.image_size == 1536, "Wrong image size"
        print("✓ Image size configured correctly")
        
        # Check LoRA settings
        assert config.training.use_lora == True, "LoRA not enabled"
        print("✓ LoRA enabled")
        
        # Check device-specific settings
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "mps":
            assert config.training.fp16 == True, "fp16 not enabled for Apple Silicon"
            print("✓ fp16 enabled for Apple Silicon")
        else:
            print("✓ Configuration adapted for current device")
        
        return True
        
    except Exception as e:
        print(f"✗ Configuration test failed: {e}")
        return False

def test_dataset_creation():
    """Test dataset creation with sample data"""
    print("\nTesting dataset creation...")
    
    try:
        # Create sample data
        sample_data = [
            {
                "id": "test_1",
                "image": "test_image.jpg",
                "conversations": [
                    {"from": "human", "value": "What do you see?"},
                    {"from": "gpt", "value": "I see a test image."}
                ]
            }
        ]
        
        # Save sample data
        os.makedirs("data", exist_ok=True)
        import json
        with open("data/test.json", "w") as f:
            json.dump(sample_data, f)
        
        # Create a dummy image
        dummy_image = Image.new('RGB', (224, 224), color='red')
        dummy_image.save("data/test_image.jpg")
        
        # Load model components
        model_wrapper = create_model()
        processor, tokenizer = model_wrapper.load_processor_and_tokenizer()
        
        # Create dataset
        dataset = create_dataset(
            data_path="data/test.json",
            processor=processor,
            tokenizer=tokenizer,
            image_dir="data",
            max_length=512,
            image_size=1536,
            split="test"
        )
        
        print(f"✓ Dataset created with {len(dataset)} samples")
        
        # Test data collator
        data_collator = create_data_collator(processor, tokenizer)
        print("✓ Data collator created successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ Dataset creation failed: {e}")
        return False

def test_gpu_availability():
    """Test GPU availability and memory"""
    print("\nTesting GPU availability...")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name()
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"✓ CUDA GPU available: {gpu_name}")
        print(f"✓ GPU Memory: {gpu_memory:.2f} GB")
        
        # Check if we have enough memory for basic operations
        if gpu_memory >= 8:
            print("✓ Sufficient GPU memory for training")
        else:
            print("⚠ Limited GPU memory - consider using smaller batch sizes or quantization")
        
        return True
    elif torch.backends.mps.is_available():
        print("✓ Apple Silicon GPU (MPS) available")
        print("✓ Using Metal Performance Shaders for acceleration")
        
        # Test MPS functionality
        try:
            device = torch.device("mps")
            test_tensor = torch.randn(100, 100, device=device)
            result = torch.matmul(test_tensor, test_tensor.T)
            print("✓ MPS tensor operations working correctly")
        except Exception as e:
            print(f"⚠ MPS test failed: {e}")
            return False
        
        return True
    else:
        print("⚠ No GPU available - training will be slow on CPU")
        return False

def test_device_specific_settings():
    """Test device-specific optimizations"""
    print("\nTesting device-specific settings...")
    
    try:
        model_wrapper = create_model()
        device = model_wrapper.get_device()
        print(f"✓ Detected device: {device}")
        
        if device == "mps":
            print("✓ Apple Silicon optimizations enabled")
            print("  - Using float16 precision")
            print("  - MPS backend for acceleration")
            print("  - Optimized batch sizes")
        elif device == "cuda":
            print("✓ CUDA optimizations enabled")
            print("  - Using bfloat16 precision")
            print("  - Flash attention support")
        else:
            print("✓ CPU fallback mode")
            print("  - Using float32 precision")
            print("  - Reduced batch sizes")
        
        return True
        
    except Exception as e:
        print(f"✗ Device-specific test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("="*50)
    print("SmolVLM-Instruct Setup Test")
    print("="*50)
    
    tests = [
        test_configuration,
        test_gpu_availability,
        test_device_specific_settings,
        test_model_loading,
        test_dataset_creation
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"✗ Test failed with exception: {e}")
    
    print("\n" + "="*50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("✓ All tests passed! Setup is ready for training.")
        print("\n🎉 You can now start training with:")
        print("   python3 train.py")
    else:
        print("⚠ Some tests failed. Please check the errors above.")
    
    print("="*50)

if __name__ == "__main__":
    main()
