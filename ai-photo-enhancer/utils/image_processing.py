"""
Image Processing Utilities
Handles loading, preprocessing, and postprocessing of images
"""

import numpy as np
from PIL import Image
import torch
import cv2
from typing import List, Union, Tuple

def load_image(image_input: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
    """
    Load image from various input types
    
    Args:
        image_input: File path, numpy array, or PIL Image
    
    Returns:
        numpy array of shape (H, W, 3) in RGB format
    """
    if isinstance(image_input, str):
        # Load from file path
        img = Image.open(image_input).convert('RGB')
        return np.array(img)
    elif isinstance(image_input, np.ndarray):
        # Already a numpy array
        if image_input.shape[-1] == 4:  # RGBA to RGB
            return cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
        return image_input
    elif isinstance(image_input, Image.Image):
        # PIL Image
        return np.array(image_input.convert('RGB'))
    else:
        raise TypeError(f"Unsupported image type: {type(image_input)}")

def preprocess_image(
    image_np: np.ndarray, 
    target_size: Tuple[int, int] = None,
    normalize: bool = True
) -> torch.Tensor:
    """
    Preprocess image for model input
    
    Args:
        image_np: Input image as numpy array
        target_size: Optional (width, height) to resize to
        normalize: Whether to normalize to [0, 1] range
    
    Returns:
        torch tensor of shape (1, C, H, W)
    """
    # Resize if needed
    if target_size:
        img_pil = Image.fromarray(image_np)
        img_pil = img_pil.resize(target_size, Image.Resampling.LANCZOS)
        image_np = np.array(img_pil)
    
    # Convert to float and normalize
    if normalize:
        image_np = image_np.astype(np.float32) / 255.0
    
    # Convert to tensor and add batch dimension
    # (H, W, C) -> (C, H, W) -> (1, C, H, W)
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
    
    return image_tensor

def postprocess_image(
    tensor: torch.Tensor, 
    denoise: bool = False,
    denoise_strength: int = 5
) -> np.ndarray:
    """
    Convert model output back to image
    
    Args:
        tensor: Output tensor from model
        denoise: Whether to apply denoising
        denoise_strength: Strength of denoising (higher = stronger)
    
    Returns:
        numpy array of shape (H, W, 3) in uint8 format
    """
    # Remove batch dimension and permute
    # (1, C, H, W) -> (C, H, W) -> (H, W, C)
    img = tensor.squeeze(0).permute(1, 2, 0).detach().numpy()
    
    # Clip and convert to uint8
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    
    # Apply denoising if requested
    if denoise:
        img = cv2.medianBlur(img, denoise_strength)
    
    return img

def merge_images_ai(
    images_list: List[np.ndarray],
    model: torch.nn.Module,
    upscale_factor: int = 2,
    denoise: bool = True,
    denoise_strength: int = 5
) -> np.ndarray:
    """
    Merge multiple images using AI model
    
    Args:
        images_list: List of input images as numpy arrays
        model: Trained super-resolution model
        upscale_factor: How much to upscale (2x, 3x, 4x)
        denoise: Whether to apply denoising
        denoise_strength: Strength of denoising
    
    Returns:
        Merged and enhanced image as numpy array
    """
    # Step 1: Get dimensions of first image
    first_img = images_list[0]
    h, w = first_img.shape[:2]
    
    # Step 2: Preprocess all images
    target_size = (w * upscale_factor, h * upscale_factor)
    tensors = []
    
    for img in images_list:
        # Preprocess each image
        tensor = preprocess_image(img, target_size=target_size)
        tensors.append(tensor)
    
    # Step 3: Run model inference
    with torch.no_grad():
        output = model(tensors)
    
    # Step 4: Postprocess output
    result = postprocess_image(output, denoise=denoise, denoise_strength=denoise_strength)
    
    return result

def merge_images_traditional(
    images_list: List[np.ndarray],
    method: str = 'average',
    denoise: bool = True,
    denoise_strength: int = 5
) -> np.ndarray:
    """
    Merge images using traditional methods (no AI)
    
    Args:
        images_list: List of input images
        method: 'average', 'median', or 'max'
        denoise: Whether to apply denoising
        denoise_strength: Strength of denoising
    
    Returns:
        Merged image as numpy array
    """
    # Convert to float for computation
    images_float = [img.astype(np.float32) / 255.0 for img in images_list]
    
    # Apply chosen method
    if method == 'average':
        merged = np.mean(images_float, axis=0)
    elif method == 'median':
        merged = np.median(images_float, axis=0)
    elif method == 'max':
        merged = np.max(images_float, axis=0)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Convert back to uint8
    result = np.clip(merged * 255, 0, 255).astype(np.uint8)
    
    # Apply denoising if requested
    if denoise:
        result = cv2.medianBlur(result, denoise_strength)
    
    return result

def enhance_with_sharpening(
    image: np.ndarray,
    strength: float = 1.0
) -> np.ndarray:
    """
    Apply sharpening to enhance details
    
    Args:
        image: Input image
        strength: Sharpening strength (0.5 - 2.0)
    
    Returns:
        Sharpened image
    """
    # Create sharpening kernel
    kernel = np.array([
        [-1, -1, -1],
        [-1, 9 + strength, -1],
        [-1, -1, -1]
    ])
    
    # Apply sharpening
    sharpened = cv2.filter2D(image, -1, kernel)
    
    return sharpened