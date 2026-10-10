import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

def get_train_transforms(image_size: int = 256) -> A.Compose:
    return A.Compose([
        A.RandomResizedCrop(image_size, image_size, scale=(0.8, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.4),
        A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=15, p=0.4),
        A.GaussNoise(var_limit=(5, 30), p=0.2),
        A.GaussianBlur(blur_limit=(3, 5), p=0.1),
        A.CLAHE(clip_limit=3.0, tile_grid_size=(8, 8), p=0.3),  # Boosts underwater contrast
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2()
    ])

def get_val_transforms(image_size: int = 256) -> A.Compose:
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2()
    ])

def get_detection_transforms(image_size: int = 640) -> A.Compose:
    """Augmentations safe for bounding box annotations."""
    return A.Compose([
        A.RandomResizedCrop(image_size, image_size, scale=(0.5, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.HueSaturationValue(p=0.3),
        A.GaussNoise(p=0.1),
        A.CLAHE(p=0.2),
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))