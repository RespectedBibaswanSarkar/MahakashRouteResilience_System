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


def prune_skeleton(
    skeleton: np.ndarray,
    min_branch_length: int = 10,
) -> np.ndarray:
    """Remove short dead-end spurs from a skeleton (FilFinder role, §3).

    Spurs are short branches that terminate in a degree-1 endpoint — typically
    texture artifacts from a noisy mask. Branches shorter than
    ``min_branch_length`` pixels that end in an endpoint are deleted. Branches
    between two junctions (real road segments) are always kept.

    Falls back to the unpruned skeleton if ``skan`` is unavailable or the
    skeleton is empty, so this never hard-fails the pipeline.
    """
    binary = (skeleton > 0)
    if binary.sum() == 0:
        return skeleton.astype(np.uint8)

    try:
        from skan import Skeleton, summarize
    except Exception:
        return skeleton.astype(np.uint8)

    try:
        skel_obj = Skeleton(binary.astype(np.uint8))
        # separator kwarg added in skan 0.12+; tolerate older versions.
        try:
            branch_data = summarize(skel_obj, separator="_")
        except TypeError:
            branch_data = summarize(skel_obj)
    except Exception:
        return skeleton.astype(np.uint8)

    # branch-type: 1 == junction-to-endpoint (a spur); 0 == endpoint-to-endpoint;
    # 2 == junction-to-junction (real segment, keep). Column name varies by version.
    def _col(row, *names, default=None):
        for n in names:
            if hasattr(row, n):
                return getattr(row, n)
        return default

    pruned = binary.copy()
    removed = 0
    for i, row in enumerate(branch_data.itertuples()):
        btype = _col(row, "branch_type", "branch_distance_type", default=2)
        blen = _col(row, "branch_distance", "euclidean_distance", default=1e9)
        if btype == 1 and blen < min_branch_length:
            # delete this spur's pixels
            try:
                coords = skel_obj.path_coordinates(i)
            except Exception:
                continue
            for y, x in coords.astype(int):
                if 0 <= y < pruned.shape[0] and 0 <= x < pruned.shape[1]:
                    pruned[y, x] = False
            removed += 1

    if removed == 0:
        return skeleton.astype(np.uint8)

    # re-skeletonize to repair any 1px gaps the deletion may have opened
    return skeletonize(pruned).astype(np.uint8)


def save_skeleton(
    skeleton: np.ndarray,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), (skeleton * 255).astype(np.uint8))