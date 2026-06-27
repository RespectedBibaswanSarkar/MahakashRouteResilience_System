from __future__ import annotations

import logging

import cv2
import numpy as np

logger = logging.getLogger("RouteResilience")


def normalize_tile(image: np.ndarray) -> np.ndarray:
    img = image.astype(np.float32)
    if img.max() == img.min():
        return np.zeros_like(img)
    img = (img - img.min()) / (img.max() - img.min())
    return img


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    if image.ndim == 2:
        img_uint8 = (image * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        return clahe.apply(img_uint8).astype(np.float32) / 255.0

    result = np.zeros_like(image)
    for c in range(image.shape[-1]):
        img_uint8 = (image[..., c] * 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        result[..., c] = clahe.apply(img_uint8).astype(np.float32) / 255.0
    return result


def apply_histogram_equalization(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        img_uint8 = (image * 255).astype(np.uint8)
        eq = cv2.equalizeHist(img_uint8)
        return eq.astype(np.float32) / 255.0

    result = np.zeros_like(image)
    for c in range(image.shape[-1]):
        img_uint8 = (image[..., c] * 255).astype(np.uint8)
        result[..., c] = cv2.equalizeHist(img_uint8).astype(np.float32) / 255.0
    return result


def apply_contrast_stretching(
    image: np.ndarray,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> np.ndarray:
    if image.ndim == 2:
        low = np.percentile(image, low_percentile)
        high = np.percentile(image, high_percentile)
        return np.clip((image - low) / (high - low + 1e-8), 0, 1)

    result = np.zeros_like(image)
    for c in range(image.shape[-1]):
        low = np.percentile(image[..., c], low_percentile)
        high = np.percentile(image[..., c], high_percentile)
        result[..., c] = np.clip((image[..., c] - low) / (high - low + 1e-8), 0, 1)
    return result
