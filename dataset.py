"""
Dataset loading and preprocessing for SmolVLM-Instruct fine-tuning
"""

import json
import os
from typing import Dict, List, Optional, Union
from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import AutoProcessor, AutoTokenizer
import numpy as np

class VisionLanguageDataset(Dataset):
    """Dataset class for vision-language data"""
    
    def __init__(
        self,
        data_path: str,
        processor: AutoProcessor,
        tokenizer: AutoTokenizer,
        image_dir: str,
        max_length: int = 512,
        image_size: int = 1536,  # Updated to SmolVLM-Instruct default
        split: str = "train"
    ):
        self.data_path = data_path
        self.processor = processor
        self.tokenizer = tokenizer
        self.image_dir = image_dir
        self.max_length = max_length
        self.image_size = image_size
        self.split = split
        
        # Load data
        self.data = self._load_data()
        
    def _load_data(self) -> List[Dict]:
        """Load data from JSON file"""
        if not os.path.exists(self.data_path):
            print(f"Warning: {self.data_path} not found. Creating empty dataset.")
            return []
            
        with open(self.data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Validate data format
        validated_data = []
        for item in data:
            if self._validate_item(item):
                validated_data.append(item)
        
        print(f"Loaded {len(validated_data)} valid samples from {self.data_path}")
        return validated_data
    
    def _validate_item(self, item: Dict) -> bool:
        """Validate data item format"""
        required_keys = ['id', 'image', 'conversations']
        if not all(key in item for key in required_keys):
            return False
        
        # Check if image file exists
        image_path = os.path.join(self.image_dir, item['image'])
        if not os.path.exists(image_path):
            print(f"Warning: Image {image_path} not found")
            return False
        
        # Check conversations format
        if not isinstance(item['conversations'], list) or len(item['conversations']) < 2:
            return False
        
        return True
    
    def _load_image(self, image_path: str) -> Image.Image:
        """Load and preprocess image for SmolVLM-Instruct"""
        full_path = os.path.join(self.image_dir, image_path)
        image = Image.open(full_path).convert('RGB')
        
        # SmolVLM-Instruct expects images to be processed by the processor
        # The processor will handle resizing and normalization
        return image
    
    def _process_conversations(self, conversations: List[Dict]) -> str:
        """Process conversations into SmolVLM-Instruct chat format"""
        # For SmolVLM-Instruct, we'll use a simpler format
        # The processor will handle the image placement
        text_parts = []
        
        for i, conv in enumerate(conversations):
            if conv['from'] == 'human':
                if i == 0:  # First message - will include image
                    text_parts.append(f"<image>\n{conv['value']}")
                else:
                    text_parts.append(conv['value'])
            elif conv['from'] == 'gpt':
                text_parts.append(conv['value'])
        
        # Join with newlines
        return "\n".join(text_parts)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str]]:
        item = self.data[idx]
        
        # Load image
        image = self._load_image(item['image'])
        
        # Process conversations into proper format
        text = self._process_conversations(item['conversations'])
        
        # Process with processor for SmolVLM-Instruct
        # For SmolVLM-Instruct, we need to handle image placement differently
        try:
            inputs = self.processor(
                images=image,
                text=text,
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True,
                padding=True,
                size={"longest_edge": self.image_size},  # SmolVLM-Instruct image size setting
                add_special_tokens=True
            )
        except ValueError as e:
            # If there's a token mismatch, try without truncation
            print(f"Warning: Token mismatch for item {idx}, trying without truncation")
            inputs = self.processor(
                images=image,
                text=text,
                return_tensors="pt",
                padding=True,
                size={"longest_edge": self.image_size},
                add_special_tokens=True
            )
        
        # Remove batch dimension
        for key, value in inputs.items():
            if isinstance(value, torch.Tensor):
                inputs[key] = value.squeeze(0)
        
        return inputs

class VisionLanguageDataCollator:
    """Data collator for vision-language data"""
    
    def __init__(self, processor: AutoProcessor, tokenizer: AutoTokenizer):
        self.processor = processor
        self.tokenizer = tokenizer
    
    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """Collate batch of data"""
        # Separate images and texts
        images = [item['pixel_values'] for item in batch]
        texts = [item['input_ids'] for item in batch]
        attention_masks = [item['attention_mask'] for item in batch]
        
        # Pad texts
        max_length = max(len(text) for text in texts)
        padded_texts = []
        padded_attention_masks = []
        
        for text, attention_mask in zip(texts, attention_masks):
            padding_length = max_length - len(text)
            padded_text = torch.cat([text, torch.zeros(padding_length, dtype=text.dtype)])
            padded_attention_mask = torch.cat([attention_mask, torch.zeros(padding_length, dtype=attention_mask.dtype)])
            
            padded_texts.append(padded_text)
            padded_attention_masks.append(padded_attention_mask)
        
        # Stack tensors
        batch_dict = {
            'pixel_values': torch.stack(images),
            'input_ids': torch.stack(padded_texts),
            'attention_mask': torch.stack(padded_attention_masks)
        }
        
        return batch_dict

def create_dataset(
    data_path: str,
    processor: AutoProcessor,
    tokenizer: AutoTokenizer,
    image_dir: str,
    max_length: int = 512,
    image_size: int = 1536,  # Updated default
    split: str = "train"
) -> VisionLanguageDataset:
    """Create dataset instance"""
    return VisionLanguageDataset(
        data_path=data_path,
        processor=processor,
        tokenizer=tokenizer,
        image_dir=image_dir,
        max_length=max_length,
        image_size=image_size,
        split=split
    )

def create_data_collator(
    processor: AutoProcessor,
    tokenizer: AutoTokenizer
) -> VisionLanguageDataCollator:
    """Create data collator instance"""
    return VisionLanguageDataCollator(processor, tokenizer)

# Example usage and testing
if __name__ == "__main__":
    from transformers import AutoProcessor, AutoTokenizer
    
    # Load processor and tokenizer for SmolVLM-Instruct
    processor = AutoProcessor.from_pretrained("HuggingFaceTB/SmolVLM-Instruct")
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolVLM-Instruct")
    
    # Create sample data in SmolVLM-Instruct format
    sample_data = [
        {
            "id": "sample_1",
            "image": "sample_image.jpg",
            "conversations": [
                {"from": "human", "value": "What do you see in this image?"},
                {"from": "gpt", "value": "I can see a beautiful landscape with mountains and trees."}
            ]
        }
    ]
    
    # Save sample data
    os.makedirs("data", exist_ok=True)
    with open("data/sample.json", "w") as f:
        json.dump(sample_data, f, indent=2)
    
    print("Sample dataset created at data/sample.json")
    print("Please add your actual images to data/images/ directory")
