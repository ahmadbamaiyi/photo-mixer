"""
Image Quality Metrics
Calculate PSNR and SSIM to measure enhancement quality
"""

import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculate Peak Signal-to-Noise Ratio
    
    Higher PSNR = Better quality (less noise)
    Typical values: 20-40 dB
    
    Args:
        img1: Reference image
        img2: Enhanced image
    
    Returns:
        PSNR value in dB
    """
    # Resize if dimensions don't match
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    
    # Calculate PSNR
    return peak_signal_noise_ratio(img1, img2, data_range=255)

def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculate Structural Similarity Index
    
    SSIM ranges from 0 to 1
    Closer to 1 = More structurally similar
    
    Args:
        img1: Reference image
        img2: Enhanced image
    
    Returns:
        SSIM value between 0 and 1
    """
    # Resize if dimensions don't match
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
    
    # Convert to grayscale for SSIM (which works on single channel)
    if len(img1.shape) == 3:
        img1_gray = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
        img2_gray = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
    else:
        img1_gray = img1
        img2_gray = img2
    
    # Calculate SSIM
    return structural_similarity(img1_gray, img2_gray, data_range=255)

def calculate_metrics(
    original: np.ndarray,
    enhanced: np.ndarray
) -> Tuple[float, float]:
    """
    Calculate both PSNR and SSIM
    
    Args:
        original: Original/reference image
        enhanced: Enhanced image
    
    Returns:
        Tuple of (PSNR, SSIM)
    """
    psnr_val = calculate_psnr(original, enhanced)
    ssim_val = calculate_ssim(original, enhanced)
    return psnr_val, ssim_val

def calculate_enhancement_factor(
    original: np.ndarray,
    enhanced: np.ndarray
) -> float:
    """
    Calculate how much the image was enhanced
    
    Returns:
        Enhancement factor (1.0 = no change, >1.0 = enhanced)
    """
    # Use variance as a measure of detail
    orig_var = np.var(original)
    enh_var = np.var(enhanced)
    
    # Enhancement factor = ratio of variances
    if orig_var > 0:
        return enh_var / orig_var
    return 1.0