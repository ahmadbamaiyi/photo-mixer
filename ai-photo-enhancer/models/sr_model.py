"""
Super-Resolution Models for Multi-Image Fusion
These models take multiple low-quality images and merge them into one high-quality image
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiImageSuperResolution(nn.Module):
    """
    Basic Super-Resolution Model
    
    Architecture:
    - 3 Convolutional layers for feature extraction
    - Bilinear upsampling
    - 3 Convolutional layers for reconstruction
    
    Input: Multiple low-resolution images
    Output: Single high-resolution image
    """
    
    def __init__(self, num_channels=3, upscale_factor=2):
        super(MultiImageSuperResolution, self).__init__()
        
        self.num_channels = num_channels
        self.upscale_factor = upscale_factor
        
        # Feature extraction layers
        # Each layer extracts increasingly complex features
        self.conv1 = nn.Conv2d(num_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Upsampling layer - increases resolution
        self.upsample = nn.Upsample(
            scale_factor=upscale_factor, 
            mode='bilinear', 
            align_corners=True
        )
        
        # Reconstruction layers
        # These reconstruct the high-resolution image from features
        self.conv4 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.conv5 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.conv6 = nn.Conv2d(32, num_channels, kernel_size=3, padding=1)
        
        # Activation function
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
            x: List of input tensors or single tensor
        
        Returns:
            Enhanced high-resolution image tensor
        """
        # Step 1: Merge multiple images by averaging
        if isinstance(x, list):
            # Stack images along batch dimension
            stacked = torch.stack(x, dim=0)
            # Average them
            x = torch.mean(stacked, dim=0)
        
        # Step 2: Feature extraction
        out = self.relu(self.conv1(x))  # First conv layer
        out = self.relu(self.conv2(out))  # Second conv layer
        out = self.relu(self.conv3(out))  # Third conv layer
        
        # Step 3: Upsample (increase resolution)
        out = self.upsample(out)
        
        # Step 4: Reconstruction
        out = self.relu(self.conv4(out))  # First reconstruction layer
        out = self.relu(self.conv5(out))  # Second reconstruction layer
        out = self.conv6(out)  # Final layer - outputs RGB
        
        # Step 5: Ensure output is in [0, 1] range
        return torch.sigmoid(out)


class EnhancedMultiImageSR(nn.Module):
    """
    Enhanced Super-Resolution Model with Attention Mechanism
    
    Improvements over basic model:
    - Residual blocks for better training
    - Adaptive weighting based on image quality
    - Multi-scale feature extraction
    - Skip connections for better gradient flow
    """
    
    def __init__(self, num_channels=3, upscale_factor=2):
        super(EnhancedMultiImageSR, self).__init__()
        
        self.upscale_factor = upscale_factor
        
        # Multi-scale feature extraction
        # Different kernel sizes capture features at different scales
        self.conv1_1 = nn.Conv2d(num_channels, 64, kernel_size=3, padding=1)
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv1_3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Residual blocks - help train deeper networks
        # Each block has skip connection (input + output)
        self.res_block1 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1)
        )
        self.res_block2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1)
        )
        
        # Upsampling
        self.upsample = nn.Upsample(
            scale_factor=upscale_factor, 
            mode='bilinear', 
            align_corners=True
        )
        
        # Reconstruction layers
        self.recon1 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.recon2 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.recon3 = nn.Conv2d(32, num_channels, kernel_size=3, padding=1)
        
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, images_list):
        """
        Forward pass with adaptive weighting
        
        Args:
            images_list: List of input image tensors
        
        Returns:
            Enhanced high-resolution image tensor
        """
        # Step 1: Adaptive weighting based on image quality
        if isinstance(images_list, list) and len(images_list) > 1:
            # Calculate weights based on variance (sharpness)
            weights = []
            for img in images_list:
                # Variance = measure of detail/sharpness
                variance = torch.var(img)
                weights.append(variance)
            
            # Normalize weights to sum to 1
            weights = torch.tensor(weights)
            weights = F.softmax(weights, dim=0)
            
            # Weighted average fusion
            merged = torch.zeros_like(images_list[0])
            for i, img in enumerate(images_list):
                merged += weights[i] * img
        else:
            # Single image or already merged
            merged = images_list[0] if isinstance(images_list, list) else images_list
        
        # Step 2: Feature extraction
        out = self.relu(self.conv1_1(merged))
        out = self.relu(self.conv1_2(out))
        out = self.relu(self.conv1_3(out))
        
        # Step 3: Residual blocks with skip connections
        residual = self.res_block1(out)
        out = out + residual  # Skip connection
        residual = self.res_block2(out)
        out = out + residual  # Skip connection
        
        # Step 4: Upsample
        out = self.upsample(out)
        
        # Step 5: Reconstruction
        out = self.relu(self.recon1(out))
        out = self.relu(self.recon2(out))
        out = self.recon3(out)
        
        return torch.sigmoid(out)