"""
Model setup and configuration for SmolVLM-Instruct fine-tuning
"""

import torch
from transformers import (
    AutoModelForImageTextToText,  # Updated to new class name
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
import os

class SmolVLMInstructModel:
    """SmolVLM-Instruct model wrapper with PEFT configuration"""
    
    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolVLM-Instruct",  # Updated default
        use_4bit: bool = True,  # Enable for GPU memory efficiency
        use_nested_quant: bool = True,
        bnb_4bit_compute_dtype: torch.dtype = torch.float16,  # Use float16 for GPU
        use_lora: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        target_modules: list = None,
        device_map: str = "auto"
    ):
        self.model_name = model_name
        self.use_4bit = use_4bit
        self.use_nested_quant = use_nested_quant
        self.bnb_4bit_compute_dtype = bnb_4bit_compute_dtype
        self.use_lora = use_lora
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules or [
            "q_proj", "v_proj", "k_proj", "o_proj", 
            "gate_proj", "up_proj", "down_proj", "lm_head"  # Added lm_head
        ]
        self.device_map = device_map
        
        self.model = None
        self.processor = None
        self.tokenizer = None
        
    def setup_quantization(self):
        """Setup quantization configuration"""
        # Enable 4-bit quantization for GPU memory efficiency
        if self.use_4bit and torch.cuda.is_available():
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=self.use_nested_quant,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=self.bnb_4bit_compute_dtype,
            )
        return None
    
    def setup_lora_config(self):
        """Setup LoRA configuration"""
        if not self.use_lora:
            return None
            
        return LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=self.target_modules,
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
    
    def get_device(self):
        """Get the best available device"""
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    
    def load_model(self):
        """Load the model with quantization and LoRA"""
        print(f"Loading model: {self.model_name}")
        
        # Setup quantization
        quantization_config = self.setup_quantization()
        
        # Determine device and attention implementation
        device = self.get_device()
        print(f"Using device: {device}")
        
        # Set attention implementation based on device
        if device == "cuda":
            attn_implementation = "flash_attention_2"
        else:
            attn_implementation = "eager"
        
        # Set torch dtype based on device
        if device == "cuda":
            torch_dtype = torch.bfloat16  # CUDA optimized
        else:
            torch_dtype = torch.float32  # CPU fallback
        
        # Load model with correct architecture for SmolVLM-Instruct
        # For Apple Silicon, we'll load without device_map to avoid meta tensor issues
        if device == "mps":
            # Load without device_map for MPS to avoid meta tensor issues
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_name,
                quantization_config=quantization_config,
                torch_dtype=torch_dtype,
                _attn_implementation=attn_implementation,
                trust_remote_code=True
            )
            # Move to device after loading
            self.model = self.model.to(device)
        else:
            # Use device_map for other devices
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_name,
                quantization_config=quantization_config,
                device_map=self.device_map,
                torch_dtype=torch_dtype,
                _attn_implementation=attn_implementation,
                trust_remote_code=True
            )
        
        # Prepare model for k-bit training (only for CUDA)
        if self.use_4bit and torch.cuda.is_available():
            self.model = prepare_model_for_kbit_training(self.model)
        
        # Setup LoRA
        if self.use_lora:
            lora_config = self.setup_lora_config()
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()
        
        return self.model
    
    def load_processor_and_tokenizer(self):
        """Load processor and tokenizer"""
        print("Loading processor and tokenizer...")
        
        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )
        
        # Set pad token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        return self.processor, self.tokenizer
    
    def setup_training_arguments(self, config):
        """Setup training arguments"""
        device = self.get_device()
        
        # Adjust settings based on device
        if device == "cuda":
            # CUDA optimized settings
            fp16 = config.training.fp16
            bf16 = config.training.bf16
            dataloader_pin_memory = config.training.dataloader_pin_memory
        else:
            # CPU settings
            fp16 = False
            bf16 = False
            dataloader_pin_memory = False
        
        return TrainingArguments(
            output_dir=config.training.output_dir,
            logging_dir=config.training.logging_dir,
            num_train_epochs=config.training.num_train_epochs,
            per_device_train_batch_size=config.training.per_device_train_batch_size,
            per_device_eval_batch_size=config.training.per_device_eval_batch_size,
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            learning_rate=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            warmup_steps=config.training.warmup_steps,
            max_grad_norm=config.training.max_grad_norm,
            fp16=fp16,
            bf16=bf16,
            gradient_checkpointing=config.training.gradient_checkpointing,
            dataloader_pin_memory=dataloader_pin_memory,
            eval_strategy=config.training.eval_strategy,  # Fixed parameter name
            eval_steps=config.training.eval_steps,
            save_steps=config.training.save_steps,
            save_total_limit=config.training.save_total_limit,
            logging_steps=config.training.logging_steps,
            report_to=config.training.report_to,
            metric_for_best_model=config.training.metric_for_best_model,
            greater_is_better=config.training.greater_is_better,
            load_best_model_at_end=config.training.load_best_model_at_end,
            remove_unused_columns=config.training.remove_unused_columns,
            push_to_hub=False,
            dataloader_num_workers=config.training.num_workers,
            group_by_length=config.training.group_by_length,
        )
    
    def save_model(self, output_dir: str):
        """Save the fine-tuned model"""
        if self.model is not None:
            print(f"Saving model to {output_dir}")
            self.model.save_pretrained(output_dir)
            
        if self.tokenizer is not None:
            print(f"Saving tokenizer to {output_dir}")
            self.tokenizer.save_pretrained(output_dir)
            
        if self.processor is not None:
            print(f"Saving processor to {output_dir}")
            self.processor.save_pretrained(output_dir)
    
    def get_model_info(self):
        """Get model information"""
        if self.model is None:
            return "Model not loaded"
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "trainable_percentage": (trainable_params / total_params) * 100 if total_params > 0 else 0
        }

def create_model(
    model_name: str = "HuggingFaceTB/SmolVLM-Instruct",  # Updated default
    use_4bit: bool = False,  # Disabled for Apple Silicon
    use_lora: bool = True,
    **kwargs
) -> SmolVLMInstructModel:
    """Create SmolVLM-Instruct model instance"""
    return SmolVLMInstructModel(
        model_name=model_name,
        use_4bit=use_4bit,
        use_lora=use_lora,
        **kwargs
    )

# Example usage
if __name__ == "__main__":
    # Create model instance
    model_wrapper = create_model()
    
    # Load model
    model = model_wrapper.load_model()
    
    # Load processor and tokenizer
    processor, tokenizer = model_wrapper.load_processor_and_tokenizer()
    
    # Print model info
    info = model_wrapper.get_model_info()
    print(f"Model Info: {info}")
    
    print("Model setup completed successfully!")
