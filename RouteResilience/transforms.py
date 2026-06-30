from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger("RouteResilience")


def detect_bit_depth(image: np.ndarray) -> int:
    """
    Auto-detect bit depth from image values.
    
    Returns:
        10, 12, or 14 for LISS-4 (10-bit) or Sentinel-2 L1C (12-bit) or L2A (14-bit equivalent)
    """
    max_val = image.max()
    
    if max_val <= 1023:
        return 10  # LISS-4
    elif max_val <= 4095:
        return 12  # Sentinel-2 L1C
    else:
        return 14  # Sentinel-2 L2A (reflectance 0-10000)


def normalize_tile(
    image: np.ndarray,
    sensor: Optional[str] = None,
    bit_depth: Optional[int] = None,
) -> np.ndarray:
    """
    Normalize bands to [0, 1] with sensor-aware scaling.
    
    LISS-4: 10-bit (DN 0-1023)
    Sentinel-2 L1C: 12-bit (DN 0-4095)
    Sentinel-2 L2A: Reflectance (0-10000)
    
    Args:
        image: Input image array
        sensor: "liss4", "sentinel2", or None for auto-detect
        bit_depth: Override bit depth (10, 12, 14). If None, auto-detect.
    
    Returns:
        Normalized image in [0, 1]
    """
    img = image.astype(np.float32)
    
    # Auto-detect bit depth if not provided
    if bit_depth is None:
        bit_depth = detect_bit_depth(img)
    
    # Scale based on bit depth
    if bit_depth == 10:  # LISS-4
        img = np.clip(img / 1023.0, 0, 1)
    elif bit_depth == 12:  # Sentinel-2 L1C
        img = np.clip(img / 4095.0, 0, 1)
    elif bit_depth == 14:  # Sentinel-2 L2A (reflectance)
        img = np.clip(img / 10000.0, 0, 1)
    else:
        # Fallback: dynamic normalization
        logger.warning("Unknown bit depth %d, using dynamic normalization", bit_depth)
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        else:
            img = np.zeros_like(img)
    
    return np.clip(img, 0, 1)


def apply_contrast_stretching(
    image: np.ndarray,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> np.ndarray:
    """
    Apply contrast stretching to [2%, 98%] percentile range.
    
    Helps with hazy images or extreme histogram distributions.
    """
    if image.ndim == 2:
        low = np.percentile(image, low_percentile)
        high = np.percentile(image, high_percentile)
        if high > low:
            return np.clip((image - low) / (high - low), 0, 1)
        return image

    result = np.zeros_like(image, dtype=np.float32)
    for c in range(image.shape[-1] if image.ndim == 3 else 1):
        if image.ndim == 3:
            channel = image[..., c]
        else:
            channel = image
        low = np.percentile(channel, low_percentile)
        high = np.percentile(channel, high_percentile)
        if high > low:
            result[..., c] = np.clip((channel - low) / (high - low), 0, 1)
        else:
            result[..., c] = channel
    
    return result


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization.
    
    Good for enhancing local contrast in hazy or low-contrast regions.
    """
    if image.ndim == 2:
        img_uint8 = (image * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        return clahe.apply(img_uint8).astype(np.float32) / 255.0

    result = np.zeros_like(image, dtype=np.float32)
    for c in range(image.shape[-1]):
        img_uint8 = (image[..., c] * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        result[..., c] = clahe.apply(img_uint8).astype(np.float32) / 255.0
    return result


def apply_histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization."""
    if image.ndim == 2:
        img_uint8 = (image * 255).astype(np.uint8)
        eq = cv2.equalizeHist(img_uint8)
        return eq.astype(np.float32) / 255.0

    result = np.zeros_like(image, dtype=np.float32)
    for c in range(image.shape[-1]):
        img_uint8 = (image[..., c] * 255).astype(np.uint8)
        result[..., c] = cv2.equalizeHist(img_uint8).astype(np.float32) / 255.0
    return result


def preprocess_tile(
    image: np.ndarray,
    sensor: Optional[str] = None,
    normalize: bool = True,
    histogram_equalization: bool = False,
    clahe: bool = False,
    contrast_stretching: bool = False,
    contrast_stretching_low: float = 2.0,
    contrast_stretching_high: float = 98.0,
) -> np.ndarray:
    """
    Complete preprocessing pipeline for a tile.
    
    Order:
    1. Normalize to [0, 1] (sensor-aware)
    2. Contrast stretching (optional)
    3. CLAHE (optional)
    4. Histogram equalization (optional)
    """
    result = image.astype(np.float32)
    
    if normalize:
        result = normalize_tile(result, sensor=sensor)
    
    if contrast_stretching:
        result = apply_contrast_stretching(
            result,
            low_percentile=contrast_stretching_low,
            high_percentile=contrast_stretching_high,
        )
    
    if clahe:
        result = apply_clahe(result)
    
    if histogram_equalization:
        result = apply_histogram_equalization(result)
    
    return np.clip(result, 0, 1).astype(np.float32)