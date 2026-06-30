from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional


@dataclass
class DatasetConfig:
    """Configuration for LISS-4 and Sentinel-2 dataset processing."""
    
    # Paths
    dataset_root: Path = Path("dataset_train")
    output_root: Path = Path("output")
    cache_dir: Path = Path("cache")

    # Tiling parameters
    tile_size: int = 512
    stride: int = 128
    empty_threshold: float = 0.95  # Skip tiles that are >95% empty/cloudy
    padding_mode: str = "reflect"
    label_dilation: int = 0  # Dilate 1px centerline labels by N px before tiling (0 = off)

    # ========== MULTI-SENSOR SUPPORT ==========
    # Sensor detection: "auto" = detect from filenames, else specify "liss4" or "sentinel2"
    sensor_type: str = "auto"
    
    # LISS-4 band configuration (5.8m resolution, 10-bit DN 0-1023)
    liss4_bands: dict = field(default_factory=lambda: {
        "blue": "BAND2",    # Green actually
        "green": "BAND3",   # Red actually
        "red": "BAND3",     # Red
        "nir": "BAND4",     # NIR
    })
    
    # Sentinel-2 band configuration (10m resolution, 12-bit DN 0-4095 for L1C)
    sentinel2_bands: dict = field(default_factory=lambda: {
        "blue": "B2",       # Blue (490 nm)
        "green": "B3",      # Green (560 nm)
        "red": "B4",        # Red (665 nm)
        "nir": "B8",        # NIR (842 nm)
        "scl": "SCL",       # Scene Classification (cloud mask)
    })
    
    # Dynamic FCC composition (will use appropriate bands for detected sensor)
    fcc_composition: dict = field(default_factory=lambda: {
        "R": "nir",     # NIR in red channel (vegetation shows red)
        "G": "red",     # Red in green channel
        "B": "blue",    # Blue in blue channel
    })
    
    # Bit depth settings (auto-detect or specify manually)
    liss4_bit_depth: int = 10        # LISS-4: 10-bit (0-1023)
    sentinel2_l1c_bit_depth: int = 12  # Sentinel-2 L1C: 12-bit (0-4095)
    sentinel2_l2a_bit_depth: int = 14  # Sentinel-2 L2A: reflectance (0-10000)
    # ==========================================

    # Normalization & preprocessing
    target_dtype: str = "float32"
    normalize: bool = True
    histogram_equalization: bool = False
    clahe: bool = False
    contrast_stretching: bool = False
    contrast_stretching_low_percentile: float = 2.0
    contrast_stretching_high_percentile: float = 98.0

    # Cloud masking (Sentinel-2 specific)
    apply_cloud_mask: bool = True  # Use SCL band to mask clouds
    cloud_mask_classes: set = field(default_factory=lambda: {3, 8, 9, 10})  # SCL classes for clouds

    # Mask discovery
    mask_extensions: tuple = (".png", ".tif", ".tiff", ".geojson", ".json", ".shp")
    cache_enabled: bool = True

    # Dataset splits
    split_mode: Literal["random", "spatial", "city"] = "spatial"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42

    # DataLoader parameters
    num_workers: int = 4
    batch_size: int = 8
    pin_memory: bool = True
    prefetch_factor: int = 2

    # Augmentation
    augment: bool = True
    augmentation_prob: float = 0.5
    augment_geometric: bool = True  # Flip, rotate, transpose
    augment_photometric: bool = True  # Noise, brightness, blur

    def get_band_config(self, sensor: Optional[str] = None) -> dict:
        """Get band configuration for specified sensor."""
        if sensor is None:
            sensor = self.sensor_type
        
        if sensor == "sentinel2":
            return self.sentinel2_bands
        else:  # liss4 or auto
            return self.liss4_bands

    def get_bit_depth(self, sensor: Optional[str] = None, l2a: bool = False) -> int:
        """Get bit depth for specified sensor."""
        if sensor is None:
            sensor = self.sensor_type
        
        if sensor == "sentinel2":
            return self.sentinel2_l2a_bit_depth if l2a else self.sentinel2_l1c_bit_depth
        else:  # liss4
            return self.liss4_bit_depth