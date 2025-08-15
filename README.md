# SmolVLM-Instruct Fine-tuning Project

This project fine-tunes the SmolVLM-Instruct vision language model using Hugging Face Transformers and TRL (Transformer Reinforcement Learning).

## Overview

SmolVLM-Instruct is a lightweight vision language model that can understand images and generate text responses. This project demonstrates how to fine-tune it on custom datasets for specific tasks.

## Features

- Fine-tuning with Parameter Efficient Fine-Tuning (PEFT) using LoRA
- Support for custom vision-language datasets
- Integration with Weights & Biases for experiment tracking
- Gradient checkpointing for memory efficiency
- Mixed precision training (bfloat16)
- Comprehensive evaluation metrics (BLEU, exact match, length metrics)
- Proper SmolVLM-Instruct model architecture support

## Project Structure

```
smolvlminstruct-finetune/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── config.py                 # Configuration settings
├── dataset.py               # Dataset loading and preprocessing
├── model.py                 # Model setup and configuration
├── train.py                 # Main training script
├── evaluate.py              # Evaluation script with vision-language metrics
├── inference.py             # Inference script for testing
├── utils.py                 # Utility functions
├── data/                    # Dataset directory
├── outputs/                 # Model outputs and checkpoints
└── logs/                    # Training logs
```

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up environment variables:**
   ```bash
   export WANDB_API_KEY="your_wandb_api_key"  # Optional, for experiment tracking
   ```

3. **Prepare your dataset:**
   - Place your images in `data/images/`
   - Create a JSON file with annotations in the following format:

## Dataset Format

The expected dataset format is a JSON file with the following structure:

```json
[
  {
    "id": "unique_id",
    "image": "path/to/image.jpg",
    "conversations": [
      {
        "from": "human",
        "value": "Describe this image."
      },
      {
        "from": "gpt",
        "value": "This image shows..."
      }
    ]
  }
]
```

## Usage

### Training

```bash
python train.py --config config.py
```

### Evaluation

```bash
python evaluate.py --model_path outputs/final --test_data_path data/test.json
```

### Inference

```bash
python inference.py --model_path outputs/final --image_path path/to/image.jpg --prompt "What do you see in this image?"
```

## Configuration

Edit `config.py` to customize:
- Model parameters (SmolVLM-Instruct specific settings)
- Training hyperparameters
- Dataset paths
- Output directories
- LoRA settings
- Image processing parameters

## Model Architecture

This project uses the SmolVLM-Instruct model, which combines:
- Vision encoder (SigLIP-based)
- Language model (SmolLM2-1.7B)
- Cross-modal attention mechanisms
- 81 visual tokens for image encoding
- 384×384 patch size for image processing

## Key Features

### SmolVLM-Instruct Specific Optimizations
- **Image Processing**: Uses 1536×1536 default image size with 384×384 patches
- **Visual Tokens**: 81 visual tokens for efficient image encoding
- **Memory Efficiency**: bfloat16 precision and gradient checkpointing
- **LoRA Integration**: Parameter-efficient fine-tuning with customizable target modules

### Training Optimizations
- **Mixed Precision**: bfloat16 training for better performance
- **Gradient Checkpointing**: Memory-efficient training
- **Flash Attention**: Faster attention computation on supported hardware
- **Group by Length**: Efficient batching for variable length sequences

## Training Tips

1. **Memory Management:**
   - Use gradient checkpointing (enabled by default)
   - Enable mixed precision training (bfloat16)
   - Use LoRA for parameter efficiency
   - Adjust batch size based on your GPU memory

2. **Data Quality:**
   - Ensure high-quality image-text pairs
   - Balance dataset diversity
   - Use appropriate image resolutions (1536×1536 recommended)

3. **Hyperparameters:**
   - Start with small learning rates (5e-5 to 1e-4)
   - Use warmup and cosine scheduling
   - Monitor validation metrics
   - Adjust LoRA rank (r) based on your task complexity

4. **Model-Specific Settings:**
   - Use bfloat16 precision for better performance
   - Enable flash attention if available
   - Set appropriate image size for your use case

## Evaluation Metrics

The evaluation script provides:
- **BLEU Scores**: BLEU-1, BLEU-2, BLEU-3, BLEU-4
- **Exact Match**: Perfect prediction ratio
- **Length Metrics**: Average prediction and reference lengths
- **Length Ratio**: Prediction to reference length ratio

## Troubleshooting

### Common Issues

1. **Out of Memory Errors:**
   - Reduce batch size
   - Enable gradient checkpointing
   - Use 4-bit quantization
   - Reduce image size

2. **Model Loading Issues:**
   - Ensure you have the correct model name: `HuggingFaceTB/SmolVLM-Instruct`
   - Check that all dependencies are installed
   - Verify GPU memory availability

3. **Dataset Issues:**
   - Ensure images exist in the specified directory
   - Check JSON format matches the expected structure
   - Validate image file formats (JPEG, PNG)

## License

This project is for educational and research purposes. Please ensure compliance with the original model licenses.

## Contributing

Feel free to submit issues and enhancement requests!

## References

- [SmolVLM-Instruct Model](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct)
- [SmolVLM Paper](https://arxiv.org/abs/2504.05299)
- [TRL Documentation](https://huggingface.co/docs/trl)
- [PEFT Documentation](https://huggingface.co/docs/peft)
