"""Road segmentation module (GAP-A): U-Net model, losses, training, inference."""

from RouteResilience.segmentation.model import UNet, count_parameters
from RouteResilience.segmentation.losses import (
    DiceLoss,
    DiceBCELoss,
    iou_score,
    dice_score,
)

__all__ = [
    "UNet",
    "count_parameters",
    "DiceLoss",
    "DiceBCELoss",
    "iou_score",
    "dice_score",
]
