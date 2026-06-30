from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np

from RouteResilience.config import DatasetConfig
from RouteResilience.discovery import SceneInfo
from RouteResilience.tiling import TileInfo

logger = logging.getLogger("RouteResilience")


def _scene_cache_key(scene: SceneInfo, config: DatasetConfig) -> str:
    parts = [
        scene.scene_name,
        str(scene.band2_path),
        str(scene.band3_path),
        str(scene.band4_path),
        str(config.tile_size),
        str(config.stride),
        str(config.target_dtype),
        str(config.normalize),
        str(config.histogram_equalization),
        str(config.clahe),
        str(config.contrast_stretching),
        str(getattr(config, "label_dilation", 0)),  # dilation changes bust the cache
        "georefv1",                                   # BUG 7: bump invalidates pre-georef caches
    ]
    raw = "|".join(parts)
    return hashlib.md5(raw.encode()).hexdigest()


def _cache_dir_for_scene(scene: SceneInfo, config: DatasetConfig) -> Path:
    key = _scene_cache_key(scene, config)
    return config.cache_dir / key


def cache_exists(scene: SceneInfo, config: DatasetConfig) -> bool:
    if not config.cache_enabled:
        return False
    cache_dir = _cache_dir_for_scene(scene, config)
    marker = cache_dir / "CACHE_COMPLETE"
    return marker.exists()


def save_to_cache(
    scene: SceneInfo,
    config: DatasetConfig,
    mask: Optional[np.ndarray] = None,
    tiles: Optional[list[TileInfo]] = None,
) -> None:
    if not config.cache_enabled:
        return

    cache_dir = _cache_dir_for_scene(scene, config)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if mask is not None:
        np.save(cache_dir / "mask.npy", mask)

    if tiles is not None:
        tile_meta = []
        for t in tiles:
            tile_meta.append(
                {
                    "row": t.row,
                    "col": t.col,
                    "x_offset": t.x_offset,
                    "y_offset": t.y_offset,
                    "width": t.width,
                    "height": t.height,
                    "tile_path": str(t.tile_path),
                    "mask_path": str(t.mask_path) if t.mask_path else None,
                    "metadata_path": str(t.metadata_path) if t.metadata_path else None,
                    "crs": t.crs,  # BUG 7: persist scene CRS
                    "transform": list(t.transform) if t.transform else None,  # BUG 7: persist per-tile affine
                }
            )
        with open(cache_dir / "tiles.json", "w") as f:
            json.dump(tile_meta, f, indent=2)

    meta = {
        "scene_name": scene.scene_name,
        "scene_path": str(scene.scene_path),
        "width": scene.width,
        "height": scene.height,
        "crs": str(scene.crs),
        "resolution": scene.resolution,
        "bounding_box": scene.bounding_box,
        "projection": scene.projection,
    }
    with open(cache_dir / "scene_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    (cache_dir / "CACHE_COMPLETE").write_text("done")

    logger.info("Cached scene '%s' to %s", scene.scene_name, cache_dir)


def load_from_cache(scene: SceneInfo, config: DatasetConfig) -> Optional[dict[str, Any]]:
    if not config.cache_enabled:
        return None
    if not cache_exists(scene, config):
        return None

    cache_dir = _cache_dir_for_scene(scene, config)

    result: dict[str, Any] = {}

    mask_path = cache_dir / "mask.npy"
    if mask_path.exists():
        result["mask"] = np.load(mask_path)

    tiles_path = cache_dir / "tiles.json"
    if tiles_path.exists():
        with open(tiles_path) as f:
            result["tiles"] = json.load(f)

    meta_path = cache_dir / "scene_meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            result["scene_meta"] = json.load(f)

    logger.info("Loaded cached data for scene '%s'", scene.scene_name)
    return result