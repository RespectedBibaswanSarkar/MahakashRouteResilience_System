from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.windows import Window, transform as window_transform

from RouteResilience.config import DatasetConfig
from RouteResilience.transforms import (
    apply_clahe,
    apply_contrast_stretching,
    apply_histogram_equalization,
    normalize_tile,
)

logger = logging.getLogger("RouteResilience")


@dataclass
class TileInfo:
    tile_path: Path
    mask_path: Optional[Path] = None
    metadata_path: Optional[Path] = None
    row: int = 0
    col: int = 0
    x_offset: int = 0
    y_offset: int = 0
    width: int = 0
    height: int = 0
    crs: Optional[str] = None            # BUG 7: scene CRS as string (e.g. "EPSG:32643")
    transform: Optional[tuple] = None    # BUG 7: per-tile affine (a, b, c, d, e, f)


def _is_empty(tile: np.ndarray, threshold: float) -> bool:
    if tile.size == 0:
        return True
    if tile.ndim == 3:
        gray = np.mean(tile, axis=-1)
    else:
        gray = tile
    total = gray.size
    if total == 0:
        return True
    near_zero = np.sum(gray < 0.01)
    return (near_zero / total) > threshold


def _read_mask_window(mask: np.ndarray, y: int, x: int, tile_size: int) -> np.ndarray:
    h, w = mask.shape[:2]
    y_end = min(y + tile_size, h)
    x_end = min(x + tile_size, w)
    return mask[y:y_end, x:x_end]


def generate_tiles(
    band2_path: Path,
    band3_path: Path,
    band4_path: Path,
    scene_name: str,
    output_dir: Path,
    config: DatasetConfig,
    mask_array: Optional[np.ndarray] = None,
) -> list[TileInfo]:
    tile_size = config.tile_size
    stride = config.stride
    empty_threshold = config.empty_threshold

    src2 = rasterio.open(band2_path)
    src3 = rasterio.open(band3_path)
    src4 = rasterio.open(band4_path)

    try:
        full_w = src2.width
        full_h = src2.height

        # BUG 7: capture scene georeferencing once (available on the rasterio source).
        scene_crs = src2.crs.to_string() if src2.crs else None
        scene_transform = src2.transform

        tiles_dir = output_dir / scene_name / "tiles"
        masks_dir = output_dir / scene_name / "masks"
        meta_dir = output_dir / scene_name / "metadata"
        tiles_dir.mkdir(parents=True, exist_ok=True)
        masks_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)

        tiles: list[TileInfo] = []

        for y in range(0, full_h, stride):
            for x in range(0, full_w, stride):
                if x + tile_size > full_w or y + tile_size > full_h:
                    continue

                window = Window(x, y, tile_size, tile_size)

                # BUG 7: per-tile affine = scene transform shifted to this window's origin.
                tile_transform = window_transform(window, scene_transform)

                b2 = src2.read(1, window=window).astype(np.float32)
                b3 = src3.read(1, window=window).astype(np.float32)
                b4 = src4.read(1, window=window).astype(np.float32)

                tile = np.stack([b4, b3, b2], axis=-1)

                if config.normalize:
                    tile = normalize_tile(tile)

                if config.contrast_stretching:
                    tile = apply_contrast_stretching(tile)

                if config.histogram_equalization:
                    tile = apply_histogram_equalization(tile)

                if config.clahe:
                    tile = apply_clahe(tile)

                if config.target_dtype == "float32":
                    tile = tile.astype(np.float32)

                if _is_empty(tile, empty_threshold):
                    continue

                tile_name = f"tile_{y:06d}_{x:06d}"
                tile_path = tiles_dir / f"{tile_name}.npy"
                np.save(tile_path, tile)

                tile_transform_tuple = tuple(tile_transform)[:6]

                tile_info = TileInfo(
                    tile_path=tile_path,
                    row=y // stride,
                    col=x // stride,
                    x_offset=x,
                    y_offset=y,
                    width=tile_size,
                    height=tile_size,
                    crs=scene_crs,                     # BUG 7
                    transform=tile_transform_tuple,    # BUG 7
                )

                if mask_array is not None:
                    mask_tile = _read_mask_window(mask_array, y, x, tile_size)
                    if mask_tile.size > 0:
                        mask_path = masks_dir / f"{tile_name}.npy"
                        if mask_tile.ndim == 3 and mask_tile.shape[-1] == 1:
                            mask_tile = mask_tile.squeeze(-1)
                        np.save(mask_path, mask_tile)
                        tile_info.mask_path = mask_path

                meta = {
                    "scene": scene_name,
                    "tile": tile_name,
                    "row": y // stride,
                    "col": x // stride,
                    "x_offset": int(x),
                    "y_offset": int(y),
                    "width": tile_size,
                    "height": tile_size,
                    "has_mask": tile_info.mask_path is not None,
                    "crs": scene_crs,                              # BUG 7
                    "transform": list(tile_transform_tuple),       # BUG 7
                }
                meta_path = meta_dir / f"{tile_name}.json"
                with open(meta_path, "w") as f:
                    json.dump(meta, f, indent=2)
                tile_info.metadata_path = meta_path

                tiles.append(tile_info)

        logger.info(
            "Generated %d tiles for '%s' (%dx%d)",
            len(tiles),
            scene_name,
            full_w,
            full_h,
        )

        return tiles
    finally:
        src2.close()
        src3.close()
        src4.close()