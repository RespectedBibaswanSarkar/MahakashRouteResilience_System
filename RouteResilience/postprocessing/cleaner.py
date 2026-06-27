from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import morphology as morph
from skimage.measure import label as connected_components


def apply_morphological_opening(
    mask: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask.squeeze()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)


def apply_morphological_closing(
    mask: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask.squeeze()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)


def remove_noise(
    mask: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    opened = apply_morphological_opening(mask, kernel_size)
    return apply_morphological_closing(opened, kernel_size)


def connected_component_filter(
    mask: np.ndarray,
    min_area: int = 50,
    max_area: Optional[int] = None,
) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask.squeeze()
    labeled = connected_components(mask.astype(np.uint8))
    if max_area is None:
        max_area = labeled.size
    output = np.zeros_like(mask, dtype=np.uint8)
    for region_id in range(1, labeled.max() + 1):
        area = np.sum(labeled == region_id)
        if min_area <= area <= max_area:
            output[labeled == region_id] = 1
    return output


def fill_holes(
    mask: np.ndarray,
    max_area: Optional[int] = None,
) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask.squeeze()
    result = mask.astype(bool)
    result = ndi.binary_fill_holes(result)
    if max_area is not None:
        result = connected_component_filter(result.astype(np.uint8), min_area=1, max_area=max_area)
    return result.astype(np.uint8)


def smooth_edges(
    mask: np.ndarray,
    kernel_size: int = 5,
) -> np.ndarray:
    blurred = cv2.GaussianBlur(mask.astype(np.float32), (kernel_size, kernel_size), 0)
    return (blurred > 0.5).astype(np.uint8)


def refine_boundaries(
    mask: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:
    closed = apply_morphological_closing(mask, kernel_size)
    opened = apply_morphological_opening(closed, kernel_size)
    return smooth_edges(opened, kernel_size)


def clean_mask(
    mask: np.ndarray,
    min_component_area: int = 50,
    opening_kernel: int = 3,
    closing_kernel: int = 3,
    fill_hole_max_area: Optional[int] = None,
    smooth_kernel: int = 5,
) -> np.ndarray:
    result = remove_noise(mask, kernel_size=opening_kernel)
    result = connected_component_filter(result, min_area=min_component_area)
    result = fill_holes(result, max_area=fill_hole_max_area)
    result = apply_morphological_closing(result, kernel_size=closing_kernel)
    result = refine_boundaries(result, kernel_size=smooth_kernel)
    return result
