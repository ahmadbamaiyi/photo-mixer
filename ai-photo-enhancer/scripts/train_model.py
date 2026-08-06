"""
Training script for the super-resolution model
Trains the model on a dataset of high-quality images
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from PIL import Image
import os
from tqdm import tqdm
import cv2

# Import our model
import sys
sys.path.append('..')
from models.sr_model import MultiImageSuperResolution, EnhancedMultiImageSR

class ImageDataset(Dataset):
    """
    Custom dataset for super-resolution training
    Creates low-resolution images from high-resolution ones
    """
    
    def __init__(self, image_dir, upscale_factor=2, patch_size=64):
        """
        Args:
            image_dir: Directory containing high-resolution images
            upscale_factor: How much to downscale
            patch_size: Size of random crops
        """
        self.image_paths = [
            os.path.join(image_dir, f) 
            for f in os.listdir(image_dir) 
            if f.endswith(('.jpg', '.png', '.jpeg', '.bmp'))
        ]
        self.upscale_factor = upscale_factor
        self.patch_size = patch_size
        
        print(f"Loaded {len(self.image_paths)} images")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """
        Get a training sample
        
        Returns:
            low_res: Low-resolution image patch
            high_res: Corresponding high-resolution patch
        """
        # Load image
        img = Image.open(self.image_paths[idx]).convert('RGB')
        img_np = np.array(img)
        
        # Random crop for training
        h, w = img_np.shape[:2]
        
        # Ensure crop fits
        patch_h = min(self.patch_size * self.upscale_factor, h)
        patch_w = min(self.patch_size * self.upscale_factor, w)
        
        # Random position
        x = np.random.randint(0, h - patch_h + 1) if h > patch_h else 0
        y = np.random.randint(0, w - patch_w + 1) if w > patch_w else 0
        
        # Extract high-resolution patch
        hr_patch = img_np[x:x+patch_h, y:y+patch_w]
        
        # Create low-resolution version
        lr_patch = hr_patch[::self.upscale_factor, ::self.upscale_factor]
        
        # Convert to tensors
        hr_tensor = torch.from_numpy(hr_patch).float().permute(2, 0, 1) / 255.0
        lr_tensor = torch.from_numpy(lr_patch).float().permute(2, 0, 1) / 255.0
        
        return lr_tensor, hr_tensor

def train_model(
    model,
    train_loader,
    val_loader=None,
    num_epochs=50,
    lr=1e-4,
    device='cuda'
):
    """
    Train the super-resolution model
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader (optional)
        num_epochs: Number of training epochs
        lr: Learning rate
        device: 'cuda' or 'cpu'
    """
    # Move model to device
    model = model.to(device)
    
    # Loss function and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5, 
        patience=5
    )
    
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        
        with tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]") as pbar:
            for lr_imgs, hr_imgs in pbar:
                lr_imgs = lr_imgs.to(device)
                hr_imgs = hr_imgs.to(device)
                
                # Forward pass
                outputs = model([lr_imgs])
                loss = criterion(outputs, hr_imgs)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation phase
        if val_loader:
            model.eval()
            val_loss = 0.0
            
            with torch.no_grad():
                with tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]") as pbar:
                    for lr_imgs, hr_imgs in pbar:
                        lr_imgs = lr_imgs.to(device)
                        hr_imgs = hr_imgs.to(device)
                        
                        outputs = model([lr_imgs])
                        loss = criterion(outputs, hr_imgs)
                        
                        val_loss += loss.item()
                        pbar.set_postfix({'loss': loss.item()})
            
            avg_val_loss = val_loss / len(val_loader)
            print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}")
            
            # Save best model
            if avg_val_loss < best_loss:
                best_loss = avg_val_loss
                torch.save(model.state_dict(), 'best_model.pth')
                print(f"Saved best model with loss: {best_loss:.6f}")
            
            # Adjust learning rate
            scheduler.step(avg_val_loss)
        else:
            print(f"Epoch {epoch+1}: Train Loss: {avg_train_loss:.6f}")
    
    return model

def main():
    """Main training function"""
    # Configuration
    DATA_DIR = "data/train"  # Directory with high-quality images
    VAL_DIR = "data/val"     # Directory with validation images (optional)
    BATCH_SIZE = 16
    NUM_EPOCHS = 50
    UPSCALE_FACTOR = 2
    PATCH_SIZE = 64
    MODEL_TYPE = "enhanced"  # "basic" or "enhanced"
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create datasets
    train_dataset = ImageDataset(
        DATA_DIR,
        upscale_factor=UPSCALE_FACTOR,
        patch_size=PATCH_SIZE
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    # Validation loader (optional)
    val_loader = None
    if os.path.exists(VAL_DIR):
        val_dataset = ImageDataset(
            VAL_DIR,
            upscale_factor=UPSCALE_FACTOR,
            patch_size=PATCH_SIZE
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
    
    # Create model
    if MODEL_TYPE == "basic":
        model = MultiImageSuperResolution(upscale_factor=UPSCALE_FACTOR)
    else:
        model = EnhancedMultiImageSR(upscale_factor=UPSCALE_FACTOR)
    
    print(f"Model type: {MODEL_TYPE}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Train
    trained_model = train_model(
        model,
        train_loader,
        val_loader,
        num_epochs=NUM_EPOCHS,
        lr=1e-4,
        device=device
    )
    
    # Save final model
    torch.save(trained_model.state_dict(), 'models/pretrained_sr.pth')
    print("Model saved to models/pretrained_sr.pth")

if __name__ == "__main__":
    main()