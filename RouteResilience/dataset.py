from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, random_split

from RouteResilience.cache import cache_exists, load_from_cache, save_to_cache
from RouteResilience.config import DatasetConfig
from RouteResilience.discovery import SceneInfo, discover_scenes
from RouteResilience.masking import discover_and_load_mask
from RouteResilience.tiling import TileInfo, generate_tiles
from RouteResilience.utils import print_dataset_summary, setup_logging

logger = logging.getLogger("RouteResilience")


class ISROLISSScene:
    def __init__(
        self,
        scene_info: SceneInfo,
        config: DatasetConfig,
    ) -> None:
        self.info = scene_info
        self.config = config
        self.mask: Optional[np.ndarray] = None
        self.tiles: list[TileInfo] = []
        self.processed = False

    def process(self) -> None:
        if self.processed:
            return

        cached = load_from_cache(self.info, self.config)
        if cached is not None:
            tiles_meta = cached.get("tiles")
            if tiles_meta:
                self.tiles = []
                for tm in tiles_meta:
                    tile_path = Path(tm["tile_path"]) if tm.get("tile_path") else None
                    mask_path = Path(tm["mask_path"]) if tm.get("mask_path") else None
                    meta_path = Path(tm["metadata_path"]) if tm.get("metadata_path") else None
                    self.tiles.append(
                        TileInfo(
                            tile_path=tile_path,
                            mask_path=mask_path,
                            metadata_path=meta_path,
                            row=tm.get("row", 0),
                            col=tm.get("col", 0),
                            x_offset=tm.get("x_offset", 0),
                            y_offset=tm.get("y_offset", 0),
                            width=tm.get("width", 0),
                            height=tm.get("height", 0),
                            crs=tm.get("crs"),  # BUG 7: restore scene CRS from cache
                            transform=(
                                tuple(tm["transform"])  # BUG 7: restore per-tile affine
                                if tm.get("transform")
                                else None
                            ),
                        )
                    )
            self.mask = cached.get("mask")
            self.processed = True
            return

        self.mask = discover_and_load_mask(self.info)

        # Dilate 1px centerline labels so the task is learnable and IoU is measurable.
        # Training aid only — report relaxed_iou against centerlines as the honest metric.
        if self.mask is not None and getattr(self.config, "label_dilation", 0) > 0:
            from scipy.ndimage import binary_dilation
            before = int(self.mask.sum())
            self.mask = binary_dilation(
                self.mask, iterations=self.config.label_dilation
            ).astype(np.uint8)
            after = int(self.mask.sum())
            logger.info(
                "Dilated labels by %dpx: %d -> %d road px (%.2f%% -> %.2f%%)",
                self.config.label_dilation,
                before,
                after,
                100.0 * before / self.mask.size,
                100.0 * after / self.mask.size,
            )

        self.tiles = generate_tiles(
            band2_path=self.info.band2_path,
            band3_path=self.info.band3_path,
            band4_path=self.info.band4_path,
            scene_name=self.info.scene_name,
            output_dir=self.config.output_root,
            config=self.config,
            mask_array=self.mask,
        )

        save_to_cache(self.info, self.config, self.mask, self.tiles)
        self.processed = True

    @property
    def num_tiles(self) -> int:
        return len(self.tiles)

    @property
    def has_mask(self) -> bool:
        return self.mask is not None


class ISROLISSDataset(Dataset):
    def __init__(
        self,
        config: Optional[DatasetConfig] = None,
        split: str = "train",
        transform: Optional[Callable] = None,
        augment: Optional[Callable] = None,
        verbose: bool = True,
    ) -> None:
        self.config = config or DatasetConfig()
        self.split = split
        self.transform = transform
        self.augment = augment
        self.verbose = verbose

        if verbose:
            setup_logging()

        self.scenes: list[ISROLISSScene] = []
        self.tiles: list[tuple[int, TileInfo]] = []

        self._discover_and_process()
        self._create_split()

        if verbose:
            self._print_summary()

    def _discover_and_process(self) -> None:
        dataset_root = self.config.dataset_root.resolve()
        scene_infos = discover_scenes(dataset_root)

        for info in scene_infos:
            if not info.valid:
                continue

            scene = ISROLISSScene(info, self.config)
            scene.process()
            self.scenes.append(scene)

        logger.info(
            "Processed %d valid scenes", len(self.scenes),
        )

    def _create_split(self) -> None:
        all_tiles: list[tuple[int, TileInfo]] = []

        for scene_idx, scene in enumerate(self.scenes):
            for tile in scene.tiles:
                all_tiles.append((scene_idx, tile))

        total = len(all_tiles)
        if total == 0:
            logger.warning("No tiles found in dataset")
            return

        rng = random.Random(self.config.random_seed)

        if self.config.split_mode == "city":
            scene_names = list(dict.fromkeys(s.info.scene_name for s in self.scenes))
            rng.shuffle(scene_names)
            train_end = int(len(scene_names) * self.config.train_ratio)
            val_end = train_end + int(len(scene_names) * self.config.val_ratio)
            train_scenes_set = set(scene_names[:train_end])
            val_scenes_set = set(scene_names[train_end:val_end])
            test_scenes_set = set(scene_names[val_end:])

            if self.split == "train":
                self.tiles = [(si, t) for si, t in all_tiles if self.scenes[si].info.scene_name in train_scenes_set]
            elif self.split == "val":
                self.tiles = [(si, t) for si, t in all_tiles if self.scenes[si].info.scene_name in val_scenes_set]
            else:
                self.tiles = [(si, t) for si, t in all_tiles if self.scenes[si].info.scene_name in test_scenes_set]
            return

        if self.config.split_mode == "spatial":
            # Split spatially WITHIN each scene, then combine. Keeps every city in
            # every split and prevents overlapping neighbors leaking across splits
            # (a global sort would interleave scenes by identical pixel offsets).
            train_tiles: list[tuple[int, TileInfo]] = []
            val_tiles: list[tuple[int, TileInfo]] = []
            test_tiles: list[tuple[int, TileInfo]] = []

            for scene_idx in range(len(self.scenes)):
                scene_tiles = [(si, t) for si, t in all_tiles if si == scene_idx]
                scene_tiles.sort(key=lambda t: (t[1].y_offset, t[1].x_offset))
                n = len(scene_tiles)
                tr_end = int(n * self.config.train_ratio)
                va_end = tr_end + int(n * self.config.val_ratio)
                train_tiles += scene_tiles[:tr_end]
                val_tiles += scene_tiles[tr_end:va_end]
                test_tiles += scene_tiles[va_end:]

            self.tiles = {"train": train_tiles, "val": val_tiles, "test": test_tiles}[self.split]
            return

        # Random split: shuffle all tiles together and slice.
        rng.shuffle(all_tiles)
        train_end = int(total * self.config.train_ratio)
        val_end = train_end + int(total * self.config.val_ratio)

        if self.split == "train":
            self.tiles = all_tiles[:train_end]
        elif self.split == "val":
            self.tiles = all_tiles[train_end:val_end]
        else:
            self.tiles = all_tiles[val_end:]

    def __len__(self) -> int:
        return len(self.tiles)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        scene_idx, tile_info = self.tiles[idx]
        scene = self.scenes[scene_idx]

        tile = np.load(tile_info.tile_path)
        if tile.ndim == 3 and tile.shape[-1] == 3:
            tile = np.transpose(tile, (2, 0, 1))  # HWC -> CHW

        if tile_info.mask_path and tile_info.mask_path.exists():
            mask = np.load(tile_info.mask_path)
        else:
            mask = np.zeros((tile_info.height, tile_info.width), dtype=np.uint8)
        if mask.ndim == 2:
            mask = mask[None, ...]  # -> [1, H, W]

        # Synchronized geometric augmentation (train split only).
        if self.split == "train" and getattr(self.config, "augment", False) \
                and getattr(self.config, "augment_geometric", True):
            p = getattr(self.config, "augmentation_prob", 0.5)
            if random.random() < p:                       # horizontal flip
                tile = tile[:, :, ::-1]
                mask = mask[:, :, ::-1]
            if random.random() < p:                       # vertical flip
                tile = tile[:, ::-1, :]
                mask = mask[:, ::-1, :]
            k = random.randint(0, 3)                       # rot90 x k (square tiles)
            if k:
                tile = np.rot90(tile, k, axes=(1, 2))
                mask = np.rot90(mask, k, axes=(1, 2))
            # torch can't take negative-stride / rotated views
            tile = np.ascontiguousarray(tile)
            mask = np.ascontiguousarray(mask)

        return {
            "image": torch.from_numpy(tile.astype(np.float32)),
            "mask": torch.from_numpy(mask.astype(np.int64)),
            "scene_name": scene.info.scene_name,
            "x_offset": tile_info.x_offset,
            "y_offset": tile_info.y_offset,
            "crs": tile_info.crs,            # BUG 7: scene CRS (e.g. "EPSG:32643")
            "transform": tile_info.transform,  # BUG 7: per-tile affine (6 floats) or None
        }

    @property
    def total_tiles(self) -> int:
        return sum(s.num_tiles for s in self.scenes)

    @property
    def total_masks(self) -> int:
        return sum(s.num_tiles for s in self.scenes if s.has_mask)

    def _print_summary(self) -> None:
        valid_scenes = len(self.scenes)
        all_infos = [s.info for s in self.scenes]
        total_scenes = valid_scenes + sum(1 for s in all_infos if not s.valid)
        missing_bands = sum(1 for s in all_infos if not s.valid)
        skipped = total_scenes - valid_scenes
        total_tiles = self.total_tiles
        total_masks = self.total_masks

        train_samples = val_samples = test_samples = 0
        if self.split == "train":
            train_samples = len(self.tiles)
        elif self.split == "val":
            val_samples = len(self.tiles)
        elif self.split == "test":
            test_samples = len(self.tiles)

        print_dataset_summary(
            dataset_root=self.config.dataset_root,
            total_scenes=total_scenes,
            valid_scenes=valid_scenes,
            skipped_scenes=skipped,
            missing_bands=missing_bands,
            total_tiles=total_tiles,
            total_masks=total_masks,
            train_samples=train_samples,
            val_samples=val_samples,
            test_samples=test_samples,
        )


def create_datasets(
    config: Optional[DatasetConfig] = None,
    transform: Optional[Callable] = None,
    augment: Optional[Callable] = None,
) -> dict[str, ISROLISSDataset]:
    cfg = config or DatasetConfig()
    return {
        "train": ISROLISSDataset(cfg, split="train", transform=transform, augment=augment),
        "val": ISROLISSDataset(cfg, split="val", transform=transform),
        "test": ISROLISSDataset(cfg, split="test", transform=transform),
    }