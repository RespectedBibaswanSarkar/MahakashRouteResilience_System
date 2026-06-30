from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import rasterio

if TYPE_CHECKING:
    from RouteResilience.discovery import SceneInfo

logger = logging.getLogger("RouteResilience")


def _check_file_exists(path: Optional[Path], label: str, messages: list[str]) -> bool:
    """Check if file exists."""
    if path is None or not path.exists():
        messages.append(f"Missing {label}")
        return False
    return True


def _check_band_properties(scene: "SceneInfo", messages: list[str]) -> bool:
    """
    Check that all required bands have matching properties.
    
    For LISS-4: BAND2, BAND3, BAND4 must match in CRS, transform, resolution, dimensions
    For Sentinel-2: B2, B3, B4, B8 must match (SCL is optional for cloud masking)
    """
    if scene.sensor_type == "liss4":
        band_paths = [scene.band2_path, scene.band3_path, scene.band4_path]
    elif scene.sensor_type == "sentinel2":
        # B2, B3, B4, B8 are required; SCL is optional for cloud masking
        band_paths = [scene.band2_path, scene.band3_path, scene.band4_path, scene.nir_path]
    else:
        messages.append(f"Unknown sensor type: {scene.sensor_type}")
        return False
    
    if any(p is None for p in band_paths):
        return False

    ref_path = scene.band2_path
    try:
        with rasterio.open(ref_path) as ref_src:
            ref_width = ref_src.width
            ref_height = ref_src.height
            ref_crs = ref_src.crs
            ref_transform = ref_src.transform
            ref_res = ref_src.res
    except Exception as e:
        messages.append(f"Cannot open reference band {ref_path}: {e}")
        return False

    all_ok = True
    
    # Check other bands match reference
    check_bands = [scene.band3_path, scene.band4_path]
    if scene.sensor_type == "sentinel2":
        check_bands.append(scene.nir_path)
    
    for band_path in check_bands:
        if band_path is None:
            continue
        
        try:
            with rasterio.open(band_path) as src:
                if src.width != ref_width or src.height != ref_height:
                    messages.append(
                        f"Dimension mismatch: {band_path.name} ({src.width}x{src.height}) "
                        f"vs {ref_path.name} ({ref_width}x{ref_height})"
                    )
                    all_ok = False

                if src.crs != ref_crs:
                    messages.append(
                        f"CRS mismatch: {band_path.name} ({src.crs}) vs {ref_path.name} ({ref_crs})"
                    )
                    all_ok = False

                if src.transform != ref_transform:
                    messages.append(
                        f"Transform mismatch: {band_path.name} ({src.transform}) "
                        f"vs {ref_path.name} ({ref_transform})"
                    )
                    all_ok = False

                if abs(src.res[0] - ref_res[0]) > 1e-6 or abs(src.res[1] - ref_res[1]) > 1e-6:
                    messages.append(
                        f"Resolution mismatch: {band_path.name} ({src.res}) "
                        f"vs {ref_path.name} ({ref_res})"
                    )
                    all_ok = False
        except Exception as e:
            messages.append(f"Cannot open band {band_path}: {e}")
            all_ok = False

    return all_ok


def validate_scene(scene: "SceneInfo") -> bool:
    """
    Validate scene for processing.
    
    Checks:
    1. Sensor type is recognized
    2. Required bands exist
    3. All bands have matching georeferencing
    """
    messages: list[str] = []

    # Check sensor type
    if scene.sensor_type not in ("liss4", "sentinel2"):
        messages.append(f"Unknown sensor type: {scene.sensor_type}")
        scene.validation_message = "; ".join(messages)
        return False

    # Check required bands exist
    if scene.sensor_type == "liss4":
        _check_file_exists(scene.band2_path, "BAND2", messages)
        _check_file_exists(scene.band3_path, "BAND3", messages)
        _check_file_exists(scene.band4_path, "BAND4", messages)
    elif scene.sensor_type == "sentinel2":
        _check_file_exists(scene.band2_path, "B2 (Blue)", messages)
        _check_file_exists(scene.band3_path, "B3 (Green)", messages)
        _check_file_exists(scene.band4_path, "B4 (Red)", messages)
        _check_file_exists(scene.nir_path, "B8 (NIR)", messages)
        # SCL is optional but recommended

    # Check band properties
    if scene.band2_path and scene.band2_path.exists():
        if not _check_band_properties(scene, messages):
            pass

    if messages:
        scene.validation_message = "; ".join(messages)
        return False

    logger.info("Scene '%s' passed validation", scene.scene_name)
    return True