"""
Data preparation script for SmolVLM-Instruct fine-tuning
Downloads and formats NVIDIA Llama-Nemotron-VLM-Dataset-v1 for training
"""

import os
import json
import requests
import zipfile
from pathlib import Path
from datasets import load_dataset
from PIL import Image
import random
from typing import List, Dict, Any
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreparator:
    """Data preparation class for SmolVLM-Instruct training"""
    
    def __init__(self, output_dir: str = "data"):
        self.output_dir = Path(output_dir)
        self.images_dir = self.output_dir / "images"
        self.output_dir.mkdir(exist_ok=True)
        self.images_dir.mkdir(exist_ok=True)
        
    def prepare_nvidia_nemotron_dataset(self, max_samples: int = 1000) -> List[Dict]:
        """Prepare NVIDIA Llama-Nemotron-VLM-Dataset-v1"""
        logger.info("Loading NVIDIA Llama-Nemotron-VLM-Dataset-v1...")
        
        try:
            # Try to load smaller splits first
            splits_to_try = [
                "captioning_1",  # 22k samples
                "vqa_5",         # 971 samples
                "vqa_6",         # 199 samples
                "ocr_1",         # 14.5k samples
            ]
            
            all_data = []
            
            for split_name in splits_to_try:
                try:
                    logger.info(f"Trying to load split: {split_name}")
                    split_dataset = load_dataset("nvidia/Llama-Nemotron-VLM-Dataset-v1", split=split_name)
                    
                    logger.info(f"Successfully loaded {len(split_dataset)} samples from {split_name}")
                    
                    # Sample from this split
                    samples_to_take = min(max_samples // len(splits_to_try), len(split_dataset))
                    if samples_to_take > 0:
                        sampled_dataset = split_dataset.shuffle(seed=42).select(range(samples_to_take))
                        
                        for i, item in enumerate(sampled_dataset):
                            try:
                                formatted_item = self._format_nemotron_item(item, f"{split_name}_{i:06d}")
                                if formatted_item:
                                    all_data.append(formatted_item)
                                    
                            except Exception as e:
                                logger.warning(f"Failed to process item {i} from {split_name}: {e}")
                                continue
                        
                        logger.info(f"Processed {len(sampled_dataset)} samples from {split_name}")
                        
                        # If we have enough data, break
                        if len(all_data) >= max_samples:
                            break
                    
                except Exception as e:
                    logger.warning(f"Failed to load split {split_name}: {e}")
                    continue
            
            logger.info(f"Successfully prepared {len(all_data)} samples from NVIDIA dataset")
            return all_data
            
        except Exception as e:
            logger.error(f"Failed to load NVIDIA dataset: {e}")
            return []
    
    def _format_nemotron_item(self, item: Dict, item_id: str) -> Dict:
        """Format a Nemotron dataset item for SmolVLM-Instruct"""
        try:
            # Extract conversations
            conversations = item.get('conversations', [])
            if not conversations or len(conversations) < 2:
                return None
            
            # Get image filename
            image_filename = item.get('image', '')
            if not image_filename:
                return None
            
            # Create formatted item
            formatted_item = {
                "id": item_id,
                "image": image_filename,
                "conversations": []
            }
            
            # Process conversations
            for conv in conversations:
                if isinstance(conv, dict) and 'from' in conv and 'value' in conv:
                    # Clean up the value - remove <image> tag and extra whitespace
                    value = conv['value']
                    if isinstance(value, str):
                        # Remove <image> tag
                        value = value.replace('<image>', '').strip()
                        # Remove extra newlines and whitespace
                        value = ' '.join(value.split())
                        
                        if value:  # Only add if not empty
                            formatted_item['conversations'].append({
                                "from": conv['from'],
                                "value": value
                            })
            
            # Only return if we have valid conversations
            if len(formatted_item['conversations']) >= 2:
                return formatted_item
            else:
                return None
                
        except Exception as e:
            logger.warning(f"Failed to format item {item_id}: {e}")
            return None
    
    def create_enhanced_sample_dataset(self, max_samples: int = 1000) -> List[Dict]:
        """Create an enhanced sample dataset with more realistic conversations"""
        logger.info("Creating enhanced sample dataset...")
        
        # Define different types of conversations
        conversation_templates = [
            {
                "human": "Describe this image in detail.",
                "gpt": "This image shows a {color} colored square with a clean, minimalist design. The {color} color is vibrant and fills the entire frame, creating a bold visual statement."
            },
            {
                "human": "What color is this image?",
                "gpt": "This image is {color} in color."
            },
            {
                "human": "What do you see in this image?",
                "gpt": "I can see a {color} colored square that takes up most of the image. It appears to be a simple geometric shape with a solid color background."
            },
            {
                "human": "Can you describe the visual elements in this picture?",
                "gpt": "The main visual element is a {color} colored square. The image has a clean, geometric composition with the square as the focal point."
            },
            {
                "human": "What is the primary color in this image?",
                "gpt": "The primary color in this image is {color}."
            }
        ]
        
        sample_data = []
        colors = ['red', 'green', 'blue', 'yellow', 'purple', 'orange', 'pink', 'cyan', 'brown', 'gray']
        
        for i in range(min(max_samples, 1000)):
            # Create a simple colored image
            image_filename = f"sample_{i:06d}.jpg"
            image_path = self.images_dir / image_filename
            
            if not image_path.exists():
                # Create a simple colored image
                color = random.choice(colors)
                img = Image.new('RGB', (224, 224), color=color)
                img.save(image_path)
            
            # Select a random conversation template
            template = random.choice(conversation_templates)
            color = random.choice(colors)
            
            # Create conversations
            conversations = [
                {
                    "from": "human",
                    "value": template["human"]
                },
                {
                    "from": "gpt",
                    "value": template["gpt"].format(color=color)
                }
            ]
            
            sample_data.append({
                "id": f"sample_{i:06d}",
                "image": image_filename,
                "conversations": conversations
            })
        
        logger.info(f"Created {len(sample_data)} enhanced sample items")
        return sample_data
    
    def create_sample_dataset(self, max_samples: int = 1000) -> List[Dict]:
        """Create a sample dataset for testing"""
        logger.info("Creating sample dataset...")
        
        sample_data = []
        for i in range(min(max_samples, 100)):
            # Create a simple colored image
            image_filename = f"sample_{i:06d}.jpg"
            image_path = self.images_dir / image_filename
            
            if not image_path.exists():
                # Create a simple colored image
                colors = ['red', 'green', 'blue', 'yellow', 'purple', 'orange']
                color = random.choice(colors)
                img = Image.new('RGB', (224, 224), color=color)
                img.save(image_path)
            
            # Create sample conversations
            conversations = [
                {
                    "from": "human",
                    "value": random.choice([
                        "What color is this image?",
                        "Describe what you see in this image.",
                        "What is the main color in this picture?",
                        "Can you tell me about this image?"
                    ])
                },
                {
                    "from": "gpt",
                    "value": f"This is a {color} colored square image."
                }
            ]
            
            sample_data.append({
                "id": f"sample_{i:06d}",
                "image": image_filename,
                "conversations": conversations
            })
        
        logger.info(f"Created {len(sample_data)} sample items")
        return sample_data
    
    def prepare_training_data(self, max_samples: int = 1000):
        """Prepare all training data using NVIDIA dataset"""
        logger.info(f"Preparing training data with {max_samples} samples from NVIDIA dataset...")
        
        # Try to load NVIDIA dataset
        all_data = self.prepare_nvidia_nemotron_dataset(max_samples)
        
        # If we don't have enough data from NVIDIA dataset, add enhanced sample data
        if len(all_data) < max_samples:
            remaining_samples = max_samples - len(all_data)
            logger.info(f"Adding {remaining_samples} enhanced sample data items...")
            sample_data = self.create_enhanced_sample_dataset(remaining_samples)
            all_data.extend(sample_data)
        
        # Shuffle and limit to max_samples
        random.shuffle(all_data)
        all_data = all_data[:max_samples]
        
        # Split into train/eval/test
        train_size = int(0.8 * len(all_data))
        eval_size = int(0.1 * len(all_data))
        
        train_data = all_data[:train_size]
        eval_data = all_data[train_size:train_size + eval_size]
        test_data = all_data[train_size + eval_size:]
        
        # Save datasets
        train_path = self.output_dir / "train.json"
        eval_path = self.output_dir / "eval.json"
        test_path = self.output_dir / "test.json"
        
        with open(train_path, 'w') as f:
            json.dump(train_data, f, indent=2)
        
        with open(eval_path, 'w') as f:
            json.dump(eval_data, f, indent=2)
        
        with open(test_path, 'w') as f:
            json.dump(test_data, f, indent=2)
        
        logger.info(f"Data preparation completed!")
        logger.info(f"Train: {len(train_data)} samples")
        logger.info(f"Eval: {len(eval_data)} samples")
        logger.info(f"Test: {len(test_data)} samples")
        logger.info(f"Total images: {len(list(self.images_dir.glob('*.jpg')))}")
        
        # Print some sample data for verification
        logger.info("\nSample training data:")
        if train_data:
            sample = train_data[0]
            logger.info(f"ID: {sample['id']}")
            logger.info(f"Image: {sample['image']}")
            logger.info(f"Conversations: {sample['conversations']}")
        
        return {
            "train": train_data,
            "eval": eval_data,
            "test": test_data
        }

def main():
    """Main function to prepare data"""
    logger.info("Starting data preparation for SmolVLM-Instruct...")
    logger.info("Using NVIDIA Llama-Nemotron-VLM-Dataset-v1")
    
    # Create data preparator
    preparator = DataPreparator()
    
    # Prepare data with 1000 samples
    datasets = preparator.prepare_training_data(max_samples=1000)
    
    logger.info("Data preparation completed successfully!")
    logger.info("You can now start training with: python3 train.py")

if __name__ == "__main__":
    main()
