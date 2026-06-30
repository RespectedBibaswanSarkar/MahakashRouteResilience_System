from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)

    root = logging.getLogger("RouteResilience")
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(handler)


def print_dataset_summary(
    dataset_root: Path,
    total_scenes: int,
    valid_scenes: int,
    skipped_scenes: int,
    missing_bands: int,
    total_tiles: int,
    total_masks: int,
    train_samples: int,
    val_samples: int,
    test_samples: int,
    total_disk_gb: Optional[float] = None,
) -> None:
    sep = "-" * 55
    lines = [
        sep,
        f"{'Dataset Summary':^55}",
        sep,
        f"  Dataset Root          : {dataset_root}",
        f"  Scenes Found          : {total_scenes}",
        f"  Valid Scenes          : {valid_scenes}",
        f"  Skipped Scenes        : {skipped_scenes}",
        f"  Scenes With Missing   : {missing_bands}",
        f"  Generated Tiles       : {total_tiles}",
        f"  Generated Masks       : {total_masks}",
        sep,
        f"  Training Samples      : {train_samples}",
        f"  Validation Samples    : {val_samples}",
        f"  Testing Samples       : {test_samples}",
    ]
    if total_disk_gb is not None:
        lines.append(f"  Dataset Size (approx) : {total_disk_gb:.2f} GB")
    lines.append(sep)

    logger = logging.getLogger("RouteResilience")
    for line in lines:
        logger.info(line)
