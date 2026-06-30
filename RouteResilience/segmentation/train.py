from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from RouteResilience.config import DatasetConfig
from RouteResilience.dataset import create_datasets
from RouteResilience.segmentation.model import UNet, count_parameters
from RouteResilience.segmentation.losses import DiceBCELoss  # metrics computed locally below

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("segmentation.train")


def get_device(choice: str = "auto") -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "mps":
        return torch.device("mps")
    if choice == "cuda":
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def compute_road_weights(dataset, min_road_px=50, road_weight=10.0):
    weights = []
    n_road = 0
    for i in range(len(dataset)):
        m = dataset[i]["mask"]
        has_road = (m.sum().item() > min_road_px)
        weights.append(road_weight if has_road else 1.0)
        if has_road:
            n_road += 1
    logger.info("Oversampling: %d/%d tiles contain roads (weight %.1fx)",
                n_road, len(dataset), road_weight)
    return weights


def _seg_metrics(logits, mask, threshold=0.5, relax_tol=3):
    """Per-sample strict IoU, Dice, and relaxed IoU (tensors of shape [B]).

    Strict IoU / Dice: standard at the given probability threshold.
    Relaxed IoU: intersection of prediction with a dilated target over union
    with the *original* target — the correct metric for 1px centerline labels.
    Empty-target samples return NaN so torch.nanmean skips them (no free 1.0s).
    """
    pred = (torch.sigmoid(logits) > threshold).float()
    tgt = (mask > 0.5).float()
    dims = (1, 2, 3)

    inter = (pred * tgt).sum(dims)
    psum = pred.sum(dims)
    tsum = tgt.sum(dims)
    union = (psum + tsum - inter)

    iou = inter / union
    iou[union == 0] = float("nan")

    dice = (2.0 * inter) / (psum + tsum)
    dice[(psum + tsum) == 0] = float("nan")

    if relax_tol > 0:
        k = 2 * relax_tol + 1
        tgt_dil = F.max_pool2d(tgt, kernel_size=k, stride=1, padding=relax_tol)
    else:
        tgt_dil = tgt
    rinter = (pred * tgt_dil).sum(dims)
    riou = rinter / union
    riou[union == 0] = float("nan")

    return iou, dice, riou


def run_epoch(model, loader, criterion, optimizer, device, train,
              log_every=25, epoch_label="", threshold=0.5, relax_tol=3):
    model.train() if train else model.eval()
    total_loss = 0.0
    iou_vals = []
    dice_vals = []
    riou_vals = []
    n = 0
    n_batches = len(loader)
    t_start = time.time()

    for bi, batch in enumerate(loader):
        image = batch["image"].to(device, dtype=torch.float32)
        mask = batch["mask"].to(device, dtype=torch.float32)
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)

        with torch.set_grad_enabled(train):
            logits = model(image)
            loss = criterion(logits, mask)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.detach().item()
        iou, dice, riou = _seg_metrics(logits.detach(), mask, threshold, relax_tol)
        iou_vals.append(iou.cpu())
        dice_vals.append(dice.cpu())
        riou_vals.append(riou.cpu())
        n += 1

        if train and (bi % log_every == 0):
            rate = (bi + 1) / max(time.time() - t_start, 1e-6)
            cur = torch.cat(iou_vals)
            cur_r = torch.cat(riou_vals)
            cur_iou = torch.nanmean(cur).item() if cur.numel() else float("nan")
            cur_riou = torch.nanmean(cur_r).item() if cur_r.numel() else float("nan")
            logger.info("  %s batch %d/%d (%.1f batches/s) loss %.4f IoU %.4f relIoU %.4f",
                        epoch_label, bi, n_batches, rate, total_loss / n, cur_iou, cur_riou)

    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    all_iou = torch.cat(iou_vals)
    all_dice = torch.cat(dice_vals)
    all_riou = torch.cat(riou_vals)
    mean_iou = torch.nanmean(all_iou).item() if all_iou.numel() else 0.0
    mean_dice = torch.nanmean(all_dice).item() if all_dice.numel() else 0.0
    mean_riou = torch.nanmean(all_riou).item() if all_riou.numel() else 0.0
    return total_loss / n, mean_iou, mean_dice, mean_riou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, default="dataset_bengaluru/liss4_hyd_crop")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--pos-weight", type=float, default=6.0)
    parser.add_argument("--cldice-weight", type=float, default=0.5)
    parser.add_argument("--oversample", type=float, default=1.0,
                        help="sampling weight for road tiles (1.0 = off)")
    parser.add_argument("--label-dilation", type=int, default=0,
                        help="dilate 1px centerline labels by N px before tiling (training aid)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="probability threshold for binarizing predictions in metrics")
    parser.add_argument("--relax-tol", type=int, default=3,
                        help="tolerance (px) for relaxed IoU; the tracked val metric")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--device", type=str, default="auto",
                        choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    device = get_device(args.device)
    logger.info("Using device: %s", device)

    config = DatasetConfig(
        dataset_root=Path(args.dataset_root),
        label_dilation=args.label_dilation,
    )
    datasets = create_datasets(config)
    train_ds, val_ds = datasets["train"], datasets["val"]
    logger.info("Train tiles: %d | Val tiles: %d", len(train_ds), len(val_ds))

    if args.smoke_test:
        from torch.utils.data import Subset
        train_ds = Subset(train_ds, list(range(min(40, len(train_ds)))))
        val_ds = Subset(val_ds, list(range(min(16, len(val_ds)))))
        args.epochs = 1
        logger.info("SMOKE TEST: %d train, %d val, 1 epoch", len(train_ds), len(val_ds))

    sampler = None
    shuffle = True
    if args.oversample > 1.0:
        weights = compute_road_weights(train_ds, road_weight=args.oversample)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        shuffle = False

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=shuffle, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = UNet(in_channels=3, out_channels=1, base=args.base).to(device)
    logger.info("Model parameters: %s", f"{count_parameters(model):,}")

    criterion = DiceBCELoss(pos_weight=args.pos_weight,
                            cldice_weight=args.cldice_weight).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_val_riou = -1.0

    logger.info("Starting training. pos_weight=%.1f cldice=%.2f oversample=%.1fx "
                "label_dilation=%dpx threshold=%.2f relax_tol=%dpx. "
                "First epoch %d batches; progress every %d.",
                args.pos_weight, args.cldice_weight, args.oversample,
                args.label_dilation, args.threshold, args.relax_tol,
                len(train_loader), args.log_every)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_iou, train_dice, train_riou = run_epoch(
            model, train_loader, criterion, optimizer, device,
            train=True, log_every=args.log_every, epoch_label=f"E{epoch}",
            threshold=args.threshold, relax_tol=args.relax_tol)
        val_loss, val_iou, val_dice, val_riou = run_epoch(
            model, val_loader, criterion, optimizer, device, train=False,
            threshold=args.threshold, relax_tol=args.relax_tol)
        scheduler.step(val_riou)
        dt = time.time() - t0

        logger.info("Epoch %d/%d (%.1fs) | train loss %.4f IoU %.4f relIoU %.4f | "
                    "val loss %.4f IoU %.4f relIoU %.4f Dice %.4f",
                    epoch, args.epochs, dt,
                    train_loss, train_iou, train_riou,
                    val_loss, val_iou, val_riou, val_dice)

        if val_riou > best_val_riou:
            best_val_riou = val_riou
            ckpt_path = ckpt_dir / "best_model.pt"
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "val_iou": val_iou,
                "val_relaxed_iou": val_riou,
                "val_dice": val_dice,
                "threshold": args.threshold,
                "relax_tol": args.relax_tol,
                "config": {"in_channels": 3, "out_channels": 1, "base": args.base},
            }, ckpt_path)
            logger.info("  -> saved best model (val relaxed-IoU %.4f, strict %.4f) to %s",
                        val_riou, val_iou, ckpt_path)

    logger.info("Training complete. Best val relaxed-IoU (tol=%dpx): %.4f",
                args.relax_tol, best_val_riou)


if __name__ == "__main__":
    main()