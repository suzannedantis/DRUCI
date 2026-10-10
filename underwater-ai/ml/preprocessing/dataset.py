# ml/preprocessing/dataset.py
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path
import cv2
import numpy as np

class UnderwaterDataset(Dataset):
    """
    Unpaired dataset for CycleGAN self-supervised training.
    Domain A = hazy underwater images
    Domain B = clear (in-air or reference) images
    """
    def __init__(self, root_dir: str, domain: str = 'A',
                 image_size: int = 256, augment: bool = True):
        self.root = Path(root_dir) / f"train{domain}"
        self.image_paths = sorted(list(self.root.glob("*.jpg")) + 
                                   list(self.root.glob("*.png")))
        self.augment = augment
        
        base_transforms = [
            A.Resize(image_size, image_size),
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ToTensorV2()
        ]
        
        aug_transforms = [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.HueSaturationValue(hue_shift_limit=10, p=0.3),
            A.GaussNoise(p=0.1),
        ] + base_transforms if augment else base_transforms
        
        self.transform = A.Compose(aug_transforms)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = cv2.imread(str(self.image_paths[idx]))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        augmented = self.transform(image=image)
        return augmented["image"], str(self.image_paths[idx])