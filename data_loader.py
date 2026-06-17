import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2

class WaterDataset(Dataset):
    """
    Custom PyTorch Dataset for Water Body Semantic Segmentation.
    """
    def __init__(self, image_dir, mask_dir, transform=None):
        """
        Args:
            image_dir (str): Directory containing the satellite images.
            mask_dir (str): Directory containing the corresponding binary masks.
            transform (albumentations.Compose): Optional transform to be applied on a sample.
        """
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        
        # 1. List all valid image files in the directory
        self.images = [f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg', '.tif'))]
        
    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.images)
        
    def __getitem__(self, idx):
        """Fetches and returns a single (image, mask) pair based on the index."""
        # 2. Get file names
        img_name = self.images[idx]
        
        # Assuming masks have the exact same filename as the images.
        # (e.g., image.png -> image.png). If masks have a suffix like image_mask.png, 
        # you would modify this logic here (e.g., img_name.replace('.png', '_mask.png'))
        mask_name = img_name 
        
        # Construct full file paths
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        # 3. Load Image using OpenCV
        image = cv2.imread(img_path)
        # OpenCV loads images in BGR format by default. We convert it to RGB format
        # which is standard for PyTorch pre-trained models.
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) 
        
        # 4. Load Mask using OpenCV
        # We load the mask as a grayscale image (single channel)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE) 
        
        # Convert mask to strictly binary format (0 for background, 1 for water)
        # Thresholding ensures pixel values are exactly 0 or 1.
        # 127 is the midpoint threshold (anything above 127 becomes 1)
        _, mask = cv2.threshold(mask, 127, 1, cv2.THRESH_BINARY)
        
        # 5. Apply Albumentations Transforms (resizing, normalization, etc.)
        if self.transform is not None:
            # Albumentations takes both image and mask together so spatial 
            # transformations (like flipping) are applied identically to both.
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]
            
        # 6. Format Mask for PyTorch
        # segmentation_models_pytorch usually requires the mask to have an explicit 
        # channel dimension: Shape becomes (1, Height, Width) instead of (Height, Width)
        # Since albumentations ToTensorV2() doesn't add channel dims to masks automatically, we do it.
        if not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, dtype=torch.float32)
        else:
            mask = mask.float()

        mask = torch.unsqueeze(mask, 0)
        
        return image, mask

def get_transforms(is_train=True):
    """
    Defines Albumentations transformations for resizing, normalization, and augmentation.
    """
    if is_train:
        # Training Pipeline: Includes data augmentation to prevent overfitting
        return A.Compose([
            A.Resize(height=256, width=256),       # Resize both image and mask to 256x256
            
            # --- Spatial Augmentations ---
            # These alter the geometry. Albumentations automatically applies 
            # the EXACT same transformation to both the image and the mask.
            A.HorizontalFlip(p=0.5),               # 50% chance to flip horizontally
            A.VerticalFlip(p=0.5),                 # 50% chance to flip vertically
            A.Rotate(limit=45, p=0.5),             # Random rotation between -45 and 45 degrees
            
            # --- Pixel-level Augmentations ---
            # These alter colors/lighting. Albumentations applies these 
            # ONLY to the image, leaving the binary mask completely untouched.
            A.RandomBrightnessContrast(
                brightness_limit=0.2,              # Adjust brightness by +/- 20%
                contrast_limit=0.2,                # Adjust contrast by +/- 20%
                p=0.5                              # 50% chance to apply
            ),
            
            A.Normalize(                           # Normalize pixel values
                mean=[0.485, 0.456, 0.406],        # ImageNet mean (standard for ResNet encoders)
                std=[0.229, 0.224, 0.225],         # ImageNet standard deviation
                max_pixel_value=255.0,             # Scale pixels from 0-255 to 0-1 before standardizing
            ),
            ToTensorV2()                           # Convert numpy arrays to PyTorch Tensors (C, H, W)
        ])
    else:
        # Validation Pipeline: No random augmentations, only deterministic processing
        return A.Compose([
            A.Resize(height=256, width=256),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
            ),
            ToTensorV2()
        ])

def create_data_loaders(train_img_dir, train_mask_dir, val_img_dir, val_mask_dir, batch_size=8, num_workers=0):
    """
    Creates and returns PyTorch DataLoaders for the train and validation sets.
    """
    # Initialize the Datasets
    train_dataset = WaterDataset(
        image_dir=train_img_dir, 
        mask_dir=train_mask_dir, 
        transform=get_transforms(is_train=True)
    )
    
    val_dataset = WaterDataset(
        image_dir=val_img_dir, 
        mask_dir=val_mask_dir, 
        transform=get_transforms(is_train=False)
    )
    
    # Initialize the DataLoaders
    # DataLoaders handle batching, parallel data loading (num_workers), and shuffling
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,           # Shuffle training data to improve model generalization
        num_workers=num_workers,
        pin_memory=True         # Speeds up memory transfer from CPU to GPU
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,          # Do not shuffle validation data
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader
