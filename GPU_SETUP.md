# GPU Setup Guide for SmolVLM-Instruct Fine-tuning

This guide helps you set up the environment for running SmolVLM-Instruct fine-tuning on a GPU machine.

## Prerequisites

1. **NVIDIA GPU** with CUDA support
2. **CUDA Toolkit** (version 11.8 or higher recommended)
3. **Python 3.8+**

## Installation

### 1. Install CUDA Toolkit

Download and install CUDA Toolkit from [NVIDIA's website](https://developer.nvidia.com/cuda-downloads).

### 2. Install PyTorch with CUDA support

```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Install project dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Flash Attention (optional but recommended)

```bash
pip install flash-attn --no-build-isolation
```

## Configuration

The project is now configured for GPU usage with the following optimizations:

- **4-bit quantization** enabled for memory efficiency
- **Flash Attention 2** for faster training
- **Mixed precision training** (fp16) enabled
- **Gradient checkpointing** for memory efficiency
- **Optimized batch sizes** for GPU memory

## Testing GPU Setup

Run the GPU setup test:

```bash
python3 test_gpu_setup.py
```

This will verify:
- CUDA availability
- GPU information
- Model loading capabilities
- Memory requirements

## Training

Start training with:

```bash
python3 train.py
```

## GPU Memory Requirements

- **Minimum**: 8GB GPU memory
- **Recommended**: 16GB+ GPU memory
- **Optimal**: 24GB+ GPU memory

## Troubleshooting

### Out of Memory Errors

If you encounter GPU memory issues:

1. Reduce batch size in `config.py`:
   ```python
   per_device_train_batch_size: int = 2  # Reduce from 4
   ```

2. Reduce image size:
   ```python
   image_size: int = 1024  # Reduce from 1536
   ```

3. Reduce sequence length:
   ```python
   max_seq_length: int = 512  # Reduce from 1024
   ```

### CUDA Version Mismatch

If you get CUDA version errors:

1. Check your CUDA version:
   ```bash
   nvidia-smi
   ```

2. Install the matching PyTorch version:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

### Flash Attention Installation Issues

If Flash Attention fails to install:

1. Try without Flash Attention:
   ```python
   # In model.py, change:
   attn_implementation = "eager"  # Instead of "flash_attention_2"
   ```

2. Or install with specific CUDA version:
   ```bash
   pip install flash-attn --no-build-isolation --extra-index-url https://download.pytorch.org/whl/cu118
   ```

## Performance Tips

1. **Use multiple GPUs** if available by setting `device_map="auto"`
2. **Enable gradient accumulation** for larger effective batch sizes
3. **Use mixed precision training** (already enabled)
4. **Monitor GPU memory** with `nvidia-smi` during training

## Monitoring

Monitor GPU usage during training:

```bash
# In another terminal
watch -n 1 nvidia-smi
```

The training script will also log GPU information at startup.
