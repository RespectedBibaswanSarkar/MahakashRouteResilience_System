from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine

from RouteResilience.validation import validate_scene

logger = logging.getLogger("RouteResilience")

_SUB_DIR_NAMES = {"ACC_REP", "BAND_META"}


@dataclass
class SceneInfo:
    """Scene metadata with multi-sensor support."""
    scene_name: str
    scene_path: Path
    
    # LISS-4 bands (10-bit, 5.8m resolution)
    band2_path: Optional[Path] = None  # Green
    band3_path: Optional[Path] = None  # Red
    band4_path: Optional[Path] = None  # NIR
    
    # Sentinel-2 bands (12-bit L1C, 10m resolution)
    # We reuse band2/3/4 for B2/B3/B4, add B8 separately
    nir_path: Optional[Path] = None  # B8 (Sentinel-2) or BAND4 (LISS-4)
    scl_path: Optional[Path] = None  # Scene Classification Layer (Sentinel-2 cloud mask)
    
    # Metadata
    meta_path: Optional[Path] = None
    preview_image_path: Optional[Path] = None
    acc_rep_path: Optional[Path] = None
    band_meta_path: Optional[Path] = None

    # Georeferencing
    projection: Optional[str] = None
    resolution: Optional[tuple[float, float]] = None
    bounding_box: Optional[tuple[float, float, float, float]] = None
    crs: Optional[CRS] = None
    width: Optional[int] = None
    height: Optional[int] = None
    transform: Optional[Affine] = None

    # Sensor detection
    sensor_type: Optional[str] = None  # "liss4" or "sentinel2"
    cloud_mask: Optional[Path] = None  # Path to precomputed cloud mask for Sentinel-2

    # Validation
    valid: bool = False
    validation_message: str = ""


def _is_band_filename(name: str) -> bool:
    """Check if filename matches any known band naming scheme."""
    upper = name.upper()
    # LISS-4: BAND2.tif, BAND3.tif, BAND4.tif
    if upper.startswith("BAND") and upper.endswith(".TIF"):
        return True
    # Sentinel-2: B2.tif, B3.tif, B4.tif, B8.tif, SCL.tif
    stem = upper.replace(".TIF", "").replace(".TIFF", "")
    if stem in ("B2", "B3", "B4", "B8", "B8A", "B11", "SCL"):
        return True
    return False


def _band_number(name: str) -> Optional[str]:
    """Extract band number/code (e.g., "2" from "BAND2", "B8" from "B8.tif")."""
    stem = Path(name).stem.upper()
    
    # LISS-4: BAND2 -> "2"
    if stem.startswith("BAND") and len(stem) > 4:
        return stem[4:]
    
    # Sentinel-2: B2 -> "B2", SCL -> "SCL"
    if stem in ("B2", "B3", "B4", "B8", "B8A", "B11", "SCL"):
        return stem
    
    return None


def _find_files_and_dirs(directory: Path) -> dict[str, list[Path]]:
    """Recursively find all recognized files in directory."""
    result: dict[str, list[Path]] = {
        "bands": [],
        "meta": [],
        "images": [],
        "acc_rep": [],
        "band_meta": [],
        "masks": [],
    }
    try:
        for item in directory.iterdir():
            name = item.name
            lower = name.lower()

            if item.is_dir():
                upper_name = name.upper()
                if upper_name == "ACC_REP":
                    result["acc_rep"].append(item)
                elif upper_name == "BAND_META":
                    result["band_meta"].append(item)
                continue

            if _is_band_filename(name):
                result["bands"].append(item)
            elif lower.endswith(".meta"):
                result["meta"].append(item)
            elif lower.endswith((".jpg", ".jpeg", ".png")):
                result["images"].append(item)
            elif lower in ("acc_rep.txt", "acc_rep"):
                result["acc_rep"].append(item)
            elif lower in ("band_meta.txt", "band_meta"):
                result["band_meta"].append(item)
            elif lower.endswith((".tif", ".tiff", ".geojson", ".json", ".shp", ".png")):
                result["masks"].append(item)
    except PermissionError:
        logger.warning("Permission denied reading directory: %s", directory)
    return result


def _should_skip(directory: Path) -> bool:
    """Check if directory should be skipped."""
    upper = directory.name.upper()
    if upper in _SUB_DIR_NAMES:
        return True
    return False


def _detect_sensor_type(band_paths: list[Path]) -> Optional[str]:
    """Detect sensor type from band filenames."""
    if not band_paths:
        return None
    
    band_names_upper = [Path(b).stem.upper() for b in band_paths]
    
    # Check for LISS-4 pattern
    if any(name.startswith("BAND") for name in band_names_upper):
        return "liss4"
    
    # Check for Sentinel-2 pattern
    sentinel2_bands = {"B2", "B3", "B4", "B8", "B8A", "B11", "SCL"}
    if any(name in sentinel2_bands for name in band_names_upper):
        return "sentinel2"
    
    return None


def _identify_scene(directory: Path) -> Optional[SceneInfo]:
    """Identify and catalog a scene from directory contents."""
    if _should_skip(directory):
        return None

    files = _find_files_and_dirs(directory)
    bands = files["bands"]

    if not bands:
        return None

    # Detect sensor type
    sensor_type = _detect_sensor_type(bands)
    if sensor_type is None:
        return None

    scene = SceneInfo(
        scene_name=directory.name,
        scene_path=directory,
        sensor_type=sensor_type,
    )

    # Assign bands based on sensor type
    for band_path in bands:
        band_code = _band_number(band_path.name)
        if band_code is None:
            continue

        if sensor_type == "liss4":
            # LISS-4: BAND2, BAND3, BAND4
            if band_code == "2":
                scene.band2_path = band_path
            elif band_code == "3":
                scene.band3_path = band_path
            elif band_code == "4":
                scene.band4_path = band_path

        elif sensor_type == "sentinel2":
            # Sentinel-2: B2, B3, B4, B8, SCL
            if band_code == "B2":
                scene.band2_path = band_path  # Blue
            elif band_code == "B3":
                scene.band3_path = band_path  # Green
            elif band_code == "B4":
                scene.band4_path = band_path  # Red
            elif band_code == "B8":
                scene.nir_path = band_path  # NIR
            elif band_code == "SCL":
                scene.scl_path = band_path  # Cloud mask

    # Find other metadata
    meta_files = files["meta"]
    if meta_files:
        scene.meta_path = meta_files[0]

    images = files["images"]
    if images:
        jpgs = [p for p in images if p.suffix.lower() in (".jpg", ".jpeg")]
        if jpgs:
            scene.preview_image_path = jpgs[0]
        else:
            scene.preview_image_path = images[0]

    acc_rep_items = files["acc_rep"]
    if acc_rep_items:
        scene.acc_rep_path = acc_rep_items[0]

    band_meta_items = files["band_meta"]
    if band_meta_items:
        scene.band_meta_path = band_meta_items[0]

    # Extract georeferencing from BAND2 (LISS-4) or B2 (Sentinel-2)
    ref_band = scene.band2_path
    if ref_band and ref_band.exists():
        try:
            with rasterio.open(ref_band) as src:
                scene.crs = src.crs
                scene.transform = src.transform
                scene.width = src.width
                scene.height = src.height
                scene.bounding_box = (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
                scene.resolution = (src.res[0], src.res[1])
                scene.projection = str(src.crs)
        except Exception as e:
            logger.warning("Failed to read metadata from %s: %s", ref_band, e)

    return scene


def discover_scenes(dataset_root: Path) -> list[SceneInfo]:
    """Discover all scenes in dataset root."""
    dataset_root = Path(dataset_root).resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    scenes: list[SceneInfo] = []

    # Check dataset_root itself + all subdirectories
    candidates = [dataset_root] + [d for d in dataset_root.rglob("*") if d.is_dir()]

    for candidate in candidates:
        scene = _identify_scene(candidate)
        if scene is None:
            continue

        if not validate_scene(scene):
            logger.warning(
                "Scene '%s' failed validation: %s",
                scene.scene_name,
                scene.validation_message,
            )
            scenes.append(scene)
            continue

        scene.valid = True
        scenes.append(scene)
        logger.info(
            "Discovered valid scene: %s (sensor: %s, crs: %s)",
            scene.scene_name,
            scene.sensor_type,
            scene.projection,
        )

    logger.info("Discovered %d scenes in %s", len(scenes), dataset_root)
    return scenes