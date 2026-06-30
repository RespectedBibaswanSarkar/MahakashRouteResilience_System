from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from RouteResilience.segmentation.model import UNet

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("segmentation.inference")


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(checkpoint_path: Path, device: torch.device) -> UNet:
    """Load a trained U-Net from a checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg = ckpt.get("config", {"in_channels": 3, "out_channels": 1, "base": 32})
    model = UNet(**cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    logger.info(
        "Loaded checkpoint from %s (epoch %s, val IoU %.4f)",
        checkpoint_path, ckpt.get("epoch", "?"), ckpt.get("val_iou", float("nan")),
    )
    return model


@torch.no_grad()
def predict_tile(model: UNet, image: np.ndarray, device: torch.device,
                 threshold: float = 0.5) -> np.ndarray:
    """
    Run inference on a single image tile.

    Args:
        image: (3, H, W) or (H, W, 3) float array, normalized [0,1]
        threshold: probability threshold for binary mask

    Returns:
        (H, W) uint8 binary road mask
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3 and img.shape[-1] == 3:  # HWC -> CHW
        img = np.transpose(img, (2, 0, 1))

    tensor = torch.from_numpy(img).unsqueeze(0).to(device)  # (1, 3, H, W)
    logits = model(tensor)
    probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
    return (probs > threshold).astype(np.uint8)


@torch.no_grad()
def predict_proba_tile(model: UNet, image: np.ndarray, device: torch.device) -> np.ndarray:
    """Same as predict_tile but returns the raw probability map (H, W) float32."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3 and img.shape[-1] == 3:
        img = np.transpose(img, (2, 0, 1))
    tensor = torch.from_numpy(img).unsqueeze(0).to(device)
    logits = model(tensor)
    return torch.sigmoid(logits)[0, 0].cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Run road segmentation inference")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--tile", type=str, required=True,
                        help="Path to a .npy image tile (3,512,512)")
    parser.add_argument("--output", type=str, default="prediction.npy")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = get_device()
    logger.info("Using device: %s", device)

    model = load_model(Path(args.checkpoint), device)

    image = np.load(args.tile)
    logger.info("Loaded tile %s with shape %s", args.tile, image.shape)

    mask = predict_tile(model, image, device, threshold=args.threshold)
    np.save(args.output, mask)

    road_px = int(mask.sum())
    pct = 100.0 * road_px / mask.size
    logger.info("Predicted %d road pixels (%.2f%%)", road_px, pct)
    logger.info("Saved prediction to %s", args.output)


if __name__ == "__main__":
    main()
