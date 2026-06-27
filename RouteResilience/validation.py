from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import rasterio

if TYPE_CHECKING:
    from RouteResilience.discovery import SceneInfo

logger = logging.getLogger("RouteResilience")


def _check_file_exists(path: Optional[Path], label: str, messages: list[str]) -> bool:
    if path is None or not path.exists():
        messages.append(f"Missing {label}")
        return False
    return True


def _check_band_properties(scene: "SceneInfo", messages: list[str]) -> bool:
    band_paths = [scene.band2_path, scene.band3_path, scene.band4_path]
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
    for band_path in [scene.band3_path, scene.band4_path]:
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
    messages: list[str] = []

    _check_file_exists(scene.band2_path, "BAND2", messages)
    _check_file_exists(scene.band3_path, "BAND3", messages)
    _check_file_exists(scene.band4_path, "BAND4", messages)

    if scene.band2_path and scene.band2_path.exists():
        if not _check_band_properties(scene, messages):
            pass

    if messages:
        scene.validation_message = "; ".join(messages)
        return False

    return True
