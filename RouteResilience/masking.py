from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from shapely.geometry import shape

from RouteResilience.discovery import SceneInfo

logger = logging.getLogger("RouteResilience")


def _load_geojson_mask(mask_path: Path, scene: SceneInfo) -> Optional[np.ndarray]:
    try:
        with open(mask_path) as f:
            data = json.load(f)
    except Exception as e:
        logger.warning("Failed to parse GeoJSON %s: %s", mask_path, e)
        return None

    features = data.get("features", [])
    if not features:
        logger.warning("No features in GeoJSON: %s", mask_path)
        return None

    if scene.transform is None or scene.width is None or scene.height is None:
        logger.warning("No transform info for scene %s, cannot rasterize", scene.scene_name)
        return None

    geometries = []
    for feat in features:
        geom = feat.get("geometry")
        if geom:
            try:
                geometries.append(shape(geom))
            except Exception:
                pass

    if not geometries:
        logger.warning("No valid geometries in %s", mask_path)
        return None

    transform = scene.transform
    out_shape = (scene.height, scene.width)

    try:
        mask = rasterize(
            geometries,
            out_shape=out_shape,
            transform=transform,
            fill=0,
            default_value=1,
            dtype=np.uint8,
        )
        return mask
    except Exception as e:
        logger.warning("Failed to rasterize GeoJSON %s: %s", mask_path, e)
        return None


def _load_shapefile_mask(mask_path: Path, scene: SceneInfo) -> Optional[np.ndarray]:
    try:
        import shapefile
    except ImportError:
        logger.warning(
            "pyshp not installed. Install with: pip install pyshp"
        )
        return None

    try:
        sf = shapefile.Reader(str(mask_path))
    except Exception as e:
        logger.warning("Failed to read shapefile %s: %s", mask_path, e)
        return None

    if scene.transform is None or scene.width is None or scene.height is None:
        logger.warning("No transform info for scene %s", scene.scene_name)
        return None

    shapes = sf.shapes()
    if not shapes:
        logger.warning("No shapes in shapefile: %s", mask_path)
        return None

    try:
        from shapely.geometry import Polygon

        geometries = []
        for s in shapes:
            points = s.points
            if len(points) < 3:
                continue
            geometries.append(Polygon(points))

        if not geometries:
            logger.warning("No valid polygons in %s", mask_path)
            return None

        transform = scene.transform
        out_shape = (scene.height, scene.width)

        mask = rasterize(
            geometries,
            out_shape=out_shape,
            transform=transform,
            fill=0,
            default_value=1,
            dtype=np.uint8,
        )
        return mask
    except Exception as e:
        logger.warning("Failed to rasterize shapefile %s: %s", mask_path, e)
        return None


def _load_raster_mask(mask_path: Path) -> Optional[np.ndarray]:
    try:
        with rasterio.open(mask_path) as src:
            mask = src.read(1)
            if mask.dtype != np.uint8:
                mask = (mask > 0).astype(np.uint8)
            return mask
    except Exception as e:
        logger.warning("Failed to read raster mask %s: %s", mask_path, e)
        return None


def discover_and_load_mask(scene: SceneInfo) -> Optional[np.ndarray]:
    scene_dir = scene.scene_path
    mask_extensions = (".png", ".tif", ".tiff", ".geojson", ".json", ".shp")

    for ext in mask_extensions:
        for mask_path in scene_dir.glob(f"*{ext}"):
            lower_name = mask_path.stem.lower()
            if "band" in lower_name or lower_name.startswith("acc_") or lower_name.startswith("band_"):
                continue

            if ext in (".tif", ".tiff", ".png"):
                try:
                    mask = _load_raster_mask(mask_path)
                    if mask is not None:
                        logger.info("Loaded raster mask: %s", mask_path)
                        return mask
                except Exception:
                    continue

            elif ext in (".geojson", ".json"):
                try:
                    mask = _load_geojson_mask(mask_path, scene)
                    if mask is not None:
                        logger.info("Loaded and rasterized GeoJSON mask: %s", mask_path)
                        return mask
                except Exception:
                    continue

            elif ext == ".shp":
                try:
                    mask = _load_shapefile_mask(mask_path, scene)
                    if mask is not None:
                        logger.info("Loaded and rasterized shapefile mask: %s", mask_path)
                        return mask
                except Exception:
                    continue

    logger.info("No mask found for scene '%s' — entering inference mode", scene.scene_name)
    return None
