"""
Image Alignment Utilities
Aligns multiple images so they can be properly merged
"""

import cv2
import numpy as np
from typing import List, Tuple

def detect_features(image: np.ndarray) -> Tuple[List, np.ndarray]:
    """
    Detect ORB features in an image
    
    Args:
        image: Input image (RGB)
    
    Returns:
        keypoints: List of keypoints
        descriptors: Feature descriptors
    """
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Create ORB detector
    orb = cv2.ORB_create(nfeatures=2000)
    
    # Detect and compute features
    keypoints, descriptors = orb.detectAndCompute(gray, None)
    
    return keypoints, descriptors

def match_features(
    desc1: np.ndarray,
    desc2: np.ndarray,
    ratio_thresh: float = 0.75
) -> List[cv2.DMatch]:
    """
    Match features between two images using FLANN
    
    Args:
        desc1: Descriptors from first image
        desc2: Descriptors from second image
        ratio_thresh: Lowe's ratio test threshold
    
    Returns:
        List of good matches
    """
    if desc1 is None or desc2 is None:
        return []
    
    # Use FLANN matcher
    FLANN_INDEX_LSH = 6
    index_params = dict(
        algorithm=FLANN_INDEX_LSH,
        table_number=6,
        key_size=12,
        multi_probe_level=1
    )
    search_params = dict(checks=50)
    
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    # Find matches
    matches = flann.knnMatch(desc1, desc2, k=2)
    
    # Apply Lowe's ratio test
    good_matches = []
    for m, n in matches:
        if m.distance < ratio_thresh * n.distance:
            good_matches.append(m)
    
    return good_matches

def align_images(
    img1: np.ndarray,
    img2: np.ndarray,
    min_matches: int = 10
) -> np.ndarray:
    """
    Align img2 to img1 using homography
    
    Args:
        img1: Reference image
        img2: Image to align
        min_matches: Minimum matches required for alignment
    
    Returns:
        Aligned image
    """
    # Detect features
    kp1, desc1 = detect_features(img1)
    kp2, desc2 = detect_features(img2)
    
    # Match features
    matches = match_features(desc1, desc2)
    
    # Check if we have enough matches
    if len(matches) < min_matches:
        print(f"Warning: Only {len(matches)} matches found. Returning original image.")
        return img2
    
    # Get matching points
    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    
    # Find homography matrix
    H, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
    
    # Warp image to align with reference
    height, width = img1.shape[:2]
    aligned = cv2.warpPerspective(img2, H, (width, height))
    
    return aligned

def align_multiple_images(
    images: List[np.ndarray],
    reference_idx: int = 0
) -> List[np.ndarray]:
    """
    Align multiple images to a reference image
    
    Args:
        images: List of images to align
        reference_idx: Index of reference image (default: first image)
    
    Returns:
        List of aligned images
    """
    if len(images) < 2:
        return images
    
    # Get reference image
    reference = images[reference_idx]
    aligned_images = [reference]  # Reference stays same
    
    # Align each image to reference
    for i, img in enumerate(images):
        if i == reference_idx:
            continue
        
        aligned = align_images(reference, img)
        aligned_images.append(aligned)
    
    return aligned_images