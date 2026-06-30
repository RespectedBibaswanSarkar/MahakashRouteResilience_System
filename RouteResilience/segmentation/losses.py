from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits).view(logits.size(0), -1)
        targets = targets.view(targets.size(0), -1).float()
        inter = (probs * targets).sum(dim=1)
        union = probs.sum(dim=1) + targets.sum(dim=1)
        dice = (2.0 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


def soft_skeletonize(x, iters: int = 10):
    for _ in range(iters):
        eroded = -F.max_pool2d(-x, 3, 1, 1)
        opened = F.max_pool2d(eroded, 3, 1, 1)
        x = x - F.relu(x - opened)
    return x


class SoftClDiceLoss(nn.Module):
    def __init__(self, iters: int = 10, smooth: float = 1.0):
        super().__init__()
        self.iters = iters
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        targets = targets.float()
        sk_p = soft_skeletonize(probs, self.iters)
        sk_t = soft_skeletonize(targets, self.iters)
        tprec = (sk_p * targets).sum() + self.smooth
        tprec = tprec / (sk_p.sum() + self.smooth)
        tsens = (sk_t * probs).sum() + self.smooth
        tsens = tsens / (sk_t.sum() + self.smooth)
        cldice = 2.0 * tprec * tsens / (tprec + tsens)
        return 1.0 - cldice


class DiceBCEClDiceLoss(nn.Module):
    def __init__(self, dice_weight=1.0, bce_weight=1.0, cldice_weight=0.5,
                 pos_weight=50.0, cldice_iters=10):
        super().__init__()
        self.dice = DiceLoss()
        self.cldice = SoftClDiceLoss(iters=cldice_iters)
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.cldice_weight = cldice_weight
        self.register_buffer("pos_weight", torch.tensor([pos_weight]))

    def forward(self, logits, targets):
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight.to(logits.device))
        dice = self.dice(logits, targets)
        loss = self.bce_weight * bce + self.dice_weight * dice
        if self.cldice_weight > 0:
            loss = loss + self.cldice_weight * self.cldice(logits, targets)
        return loss


class DiceBCELoss(DiceBCEClDiceLoss):
    def __init__(self, dice_weight=1.0, bce_weight=1.0, pos_weight=50.0,
                 cldice_weight=0.5, cldice_iters=10):
        super().__init__(dice_weight=dice_weight, bce_weight=bce_weight,
                         cldice_weight=cldice_weight, pos_weight=pos_weight,
                         cldice_iters=cldice_iters)


@torch.no_grad()
def iou_score(logits, targets, threshold=0.5, ignore_empty=True):
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    targets = targets.float()
    dims = tuple(range(1, preds.dim()))
    inter = (preds * targets).sum(dim=dims)
    union = preds.sum(dim=dims) + targets.sum(dim=dims) - inter
    iou = torch.where(union > 0, inter / union,
                      torch.full_like(union, float("nan") if ignore_empty else 1.0))
    return iou


@torch.no_grad()
def dice_score(logits, targets, threshold=0.5, ignore_empty=True):
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    targets = targets.float()
    dims = tuple(range(1, preds.dim()))
    inter = (preds * targets).sum(dim=dims)
    total = preds.sum(dim=dims) + targets.sum(dim=dims)
    dice = torch.where(total > 0, 2.0 * inter / total,
                       torch.full_like(total, float("nan") if ignore_empty else 1.0))
    return dice
