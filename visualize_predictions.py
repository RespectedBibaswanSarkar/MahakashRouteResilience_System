"""Visualize road predictions from the trained U-Net on test tiles."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from RouteResilience.config import DatasetConfig
from RouteResilience.dataset import create_datasets
from RouteResilience.segmentation.model import UNet


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    p.add_argument("--dataset-root", default="dataset_bengaluru")
    p.add_argument("--num", type=int, default=4)
    p.add_argument("--min-road-px", type=int, default=2000)
    p.add_argument("--output", default="road_predictions.png")
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt.get("config", {"in_channels": 3, "out_channels": 1, "base": 32})
    model = UNet(**cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded model — val IoU {ckpt.get('val_iou', float('nan')):.4f} (epoch {ckpt.get('epoch', '?')})")

    test_ds = create_datasets(DatasetConfig(dataset_root=Path(args.dataset_root)))["test"]
    print(f"Test tiles: {len(test_ds)}")

    road_tiles = []
    for i in range(len(test_ds)):
        if test_ds[i]["mask"].sum() > args.min_road_px:
            road_tiles.append(i)
        if len(road_tiles) >= args.num:
            break

    if not road_tiles:
        print(f"No tiles with >{args.min_road_px} road px found. Try lowering --min-road-px (e.g. 500).")
        return
    print(f"Found {len(road_tiles)} road tiles: {road_tiles}")

    @torch.no_grad()
    def predict(img_tensor):
        logits = model(img_tensor.unsqueeze(0).to(device))
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        return (prob > args.threshold).astype(np.uint8)

    n = len(road_tiles)
    fig, axes = plt.subplots(n, 3, figsize=(12, 4 * n))
    if n == 1:
        axes = axes[None, :]

    for row, idx in enumerate(road_tiles):
        sample = test_ds[idx]
        img = sample["image"].numpy()
        true_mask = sample["mask"].numpy()[0]
        pred_mask = predict(sample["image"])

        rgb = np.clip(np.transpose(img, (1, 2, 0)), 0, 1)
        axes[row, 0].imshow(rgb);                    axes[row, 0].set_title(f"Tile {idx} — input (FCC)")
        axes[row, 1].imshow(true_mask, cmap="gray"); axes[row, 1].set_title("Ground truth roads")
        axes[row, 2].imshow(pred_mask, cmap="gray"); axes[row, 2].set_title("Predicted roads")
        for c in range(3):
            axes[row, c].axis("off")

    plt.tight_layout()
    plt.savefig(args.output, dpi=120, bbox_inches="tight")
    print(f"Saved figure to {args.output}")


if __name__ == "__main__":
    main()
