from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from skimage.morphology import medial_axis, skeletonize


def skeletonize_image(
    mask: np.ndarray,
    method: str = "skeletonize",
) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask.squeeze()
    binary = (mask > 0).astype(np.uint8)
    if method == "medial_axis":
        skel = medial_axis(binary).astype(np.uint8)
    else:
        skel = skeletonize(binary).astype(np.uint8)
    return skel


def compute_medial_axis(
    mask: np.ndarray,
    return_distance: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    if mask.ndim == 3:
        mask = mask.squeeze()
    binary = (mask > 0).astype(np.uint8)
    if return_distance:
        skel, dist = medial_axis(binary, return_distance=True)
        return skel.astype(np.uint8), dist
    skel = medial_axis(binary, return_distance=False)
    return skel.astype(np.uint8), None


def save_skeleton(
    skeleton: np.ndarray,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), (skeleton * 255).astype(np.uint8))
