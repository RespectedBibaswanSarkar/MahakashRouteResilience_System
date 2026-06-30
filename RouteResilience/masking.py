from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import calculate_default_transform, reproject
from rasterio.crs import CRS
from shapely.geometry import shape

from RouteResilience.discovery import SceneInfo

logger = logging.getLogger("RouteResilience")


def _load_cloud_mask_from_scl(scl_path: Path, scene: SceneInfo) -> Optional[np.ndarray]:
    """
    Load Sentinel-2 Scene Classification Layer (SCL) and create cloud mask.
    
    SCL classes:
    - 0: NoData
    - 1: Defective pixel
    - 2: Dark area pixels
    - 3: Cloud shadow
    - 4: Vegetation
    - 5: Not vegetated
    - 6: Water
    - 7: Unclassified
    - 8: Cloud (medium probability)
    - 9: Cloud (high probability)
    - 10: Thin cirrus
    
    Cloud-related classes: 3 (shadow), 8, 9, 10
    
    Args:
        scl_path: Path to SCL band
        scene: SceneInfo with georeferencing
    
    Returns:
        Binary mask where 1 = cloud/shadow, 0 = clear
    """
    try:
        with rasterio.open(scl_path) as src:
            scl = src.read(1).astype(np.uint8)
        
        # Classes that should be masked (clouds + shadows)
        cloud_classes = {3, 8, 9, 10}
        cloud_mask = np.isin(scl, list(cloud_classes)).astype(np.uint8)
        
        logger.info("Loaded cloud mask from SCL: %d cloud pixels", np.sum(cloud_mask > 0))
        return cloud_mask
    except Exception as e:
        logger.warning("Failed to load SCL from %s: %s", scl_path, e)
        return None


def _reproject_geojson_to_scene_crs(
    geometries: list,
    source_crs: CRS,
    target_crs: CRS,
    target_transform,
    target_bounds,
) -> list:
    """Reproject GeoJSON geometries from source CRS to target CRS (BUG 27 fix)."""
    try:
        from pyproj import Transformer
        from shapely.ops import transform as shapely_transform

        if source_crs == target_crs:
            logger.info("Source and target CRS match, no reprojection needed")
            return geometries

        logger.info("Reprojecting geometries from %s to %s", source_crs, target_crs)

        transformer = Transformer.from_crs(
            source_crs.to_string() if hasattr(source_crs, "to_string") else str(source_crs),
            target_crs.to_string() if hasattr(target_crs, "to_string") else str(target_crs),
            always_xy=True,
        )

        def _tx(x, y, z=None):
            xn, yn = transformer.transform(x, y)
            return (xn, yn)

        reprojected = []
        for geom in geometries:
            try:
                reprojected.append(shapely_transform(_tx, geom))
            except Exception as e:
                logger.warning("Failed to reproject one geometry: %s", e)
                continue

        logger.info("Reprojected %d/%d geometries", len(reprojected), len(geometries))
        return reprojected
    except Exception as e:
        logger.warning("CRS reprojection failed: %s. Proceeding without reprojection.", e)
        return geometries


def _load_geojson_mask(mask_path: Path, scene: SceneInfo) -> Optional[np.ndarray]:
    """
    Load GeoJSON mask and rasterize with proper CRS handling.
    
    BUG 27: Now includes CRS reprojection! If GeoJSON is in EPSG:4326 (OSM)
    but scene is UTM, geometries are reprojected before rasterization.
    """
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

    # Extract geometries and detect CRS
    geometries = []
    source_crs = None
    
    for feat in features:
        geom = feat.get("geometry")
        if geom:
            try:
                geometries.append(shape(geom))
            except Exception:
                pass
        
        # Try to detect CRS from FeatureCollection
        if source_crs is None and feat.get("properties", {}).get("crs"):
            source_crs = CRS.from_string(feat["properties"]["crs"])

    # Default to EPSG:4326 (OSM standard)
    if source_crs is None:
        source_crs = CRS.from_epsg(4326)

    if not geometries:
        logger.warning("No valid geometries in %s", mask_path)
        return None

    # BUG 27 FIX: Reproject if necessary
    if scene.crs and source_crs != scene.crs:
        logger.info("Reprojecting geometries: %s → %s", source_crs, scene.crs)
        geometries = _reproject_geojson_to_scene_crs(
            geometries,
            source_crs,
            scene.crs,
            scene.transform,
            scene.bounding_box,
        )
        if not geometries:
            logger.warning("Reprojection removed all geometries!")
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
            all_touched=True,  # thin road lines rarely hit pixel centers; without this they drop out
            dtype=np.uint8,
        )
        logger.info("Rasterized GeoJSON to %dx%d mask", *out_shape)
        return mask
    except Exception as e:
        logger.warning("Failed to rasterize GeoJSON %s: %s", mask_path, e)
        return None


def _load_shapefile_mask(mask_path: Path, scene: SceneInfo) -> Optional[np.ndarray]:
    """Load and rasterize shapefile mask with CRS handling."""
    try:
        import shapefile
    except ImportError:
        logger.warning(
            "pyshp not installed. "
            "Install with: pip install pyshp"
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

        # Note: Shapefile CRS detection is not straightforward; assume same as scene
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
    """Load pre-rasterized mask (GeoTIFF or PNG)."""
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
    """
    Discover and load mask for scene.
    
    Supports: GeoTIFF, PNG, GeoJSON, Shapefile
    Automatically handles CRS reprojection for GeoJSON (BUG 27 fix).
    """
    scene_dir = scene.scene_path
    mask_extensions = (".png", ".tif", ".tiff", ".geojson", ".json", ".shp")

    for ext in mask_extensions:
        for mask_path in scene_dir.glob(f"*{ext}"):
            lower_name = mask_path.stem.lower()
            # Skip band files and metadata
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
                        logger.info("Loaded and rasterized GeoJSON mask: %s (with CRS handling)", mask_path)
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