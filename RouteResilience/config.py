from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class DatasetConfig:
    dataset_root: Path = Path("dataset_ISRO_LISS 4")
    output_root: Path = Path("output")

    tile_size: int = 512
    stride: int = 256
    empty_threshold: float = 0.95
    padding_mode: str = "reflect"

    band_names: tuple = ("BAND2", "BAND3", "BAND4")
    fcc_composition: dict = field(default_factory=lambda: {"R": "BAND4", "G": "BAND3", "B": "BAND2"})

    target_dtype: str = "float32"
    normalize: bool = True
    histogram_equalization: bool = False
    clahe: bool = False
    contrast_stretching: bool = False

    mask_extensions: tuple = (".png", ".tif", ".tiff", ".geojson", ".json", ".shp")
    cache_enabled: bool = True
    cache_dir: Path = Path("cache")

    split_mode: Literal["random", "spatial", "city"] = "random"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42

    num_workers: int = 4
    batch_size: int = 8
    pin_memory: bool = True
    prefetch_factor: int = 2

    augment: bool = True
    augmentation_prob: float = 0.5
