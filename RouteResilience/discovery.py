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
    scene_name: str
    scene_path: Path
    band2_path: Optional[Path] = None
    band3_path: Optional[Path] = None
    band4_path: Optional[Path] = None
    meta_path: Optional[Path] = None
    preview_image_path: Optional[Path] = None
    acc_rep_path: Optional[Path] = None
    band_meta_path: Optional[Path] = None

    projection: Optional[str] = None
    resolution: Optional[tuple[float, float]] = None
    bounding_box: Optional[tuple[float, float, float, float]] = None
    crs: Optional[CRS] = None
    width: Optional[int] = None
    height: Optional[int] = None
    transform: Optional[Affine] = None

    valid: bool = False
    validation_message: str = ""


def _is_band_filename(name: str) -> bool:
    upper = name.upper()
    return upper.startswith("BAND") and upper.endswith(".TIF")


def _band_number(name: str) -> Optional[str]:
    stem = Path(name).stem.upper()
    if stem.startswith("BAND") and len(stem) > 4:
        return stem[4:]
    return None


def _find_files_and_dirs(directory: Path) -> dict[str, list[Path]]:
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
    upper = directory.name.upper()
    if upper in _SUB_DIR_NAMES:
        return True
    return False


def _identify_scene(directory: Path) -> Optional[SceneInfo]:
    if _should_skip(directory):
        return None

    files = _find_files_and_dirs(directory)
    bands = files["bands"]

    if not bands:
        return None

    scene = SceneInfo(
        scene_name=directory.name,
        scene_path=directory,
    )

    for band_path in bands:
        num = _band_number(band_path.name)
        if num == "2":
            scene.band2_path = band_path
        elif num == "3":
            scene.band3_path = band_path
        elif num == "4":
            scene.band4_path = band_path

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

    if scene.band2_path:
        try:
            with rasterio.open(scene.band2_path) as src:
                scene.crs = src.crs
                scene.transform = src.transform
                scene.width = src.width
                scene.height = src.height
                scene.bounding_box = (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
                scene.resolution = (src.res[0], src.res[1])
                scene.projection = str(src.crs)
        except Exception as e:
            logger.warning("Failed to read metadata from %s: %s", scene.band2_path, e)

    return scene


def discover_scenes(dataset_root: Path) -> list[SceneInfo]:
    dataset_root = Path(dataset_root).resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    scenes: list[SceneInfo] = []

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

    logger.info("Discovered %d scenes in %s", len(scenes), dataset_root)
    return scenes
