from __future__ import annotations

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by BatchNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """
    U-Net for binary road segmentation.

    Input:  (B, in_channels, H, W)  — FCC image, default 3 channels
    Output: (B, 1, H, W)            — raw logits (apply sigmoid for probability)

    Args:
        in_channels: number of input bands (3 for NIR/Red/Green FCC)
        out_channels: number of output classes (1 for binary road/not-road)
        base: width of the first encoder block (controls model size)
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = 32):
        super().__init__()

        # Encoder (downsampling path)
        self.enc1 = DoubleConv(in_channels, base)          # 512 -> 512
        self.enc2 = DoubleConv(base, base * 2)             # 256 -> 256
        self.enc3 = DoubleConv(base * 2, base * 4)         # 128 -> 128
        self.enc4 = DoubleConv(base * 4, base * 8)         # 64  -> 64
        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = DoubleConv(base * 8, base * 16)  # 32 -> 32

        # Decoder (upsampling path)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)

        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)

        # Final 1x1 conv to output channels
        self.out_conv = nn.Conv2d(base, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)            # (B, base,   H,    W)
        e2 = self.enc2(self.pool(e1))  # (B, base*2, H/2,  W/2)
        e3 = self.enc3(self.pool(e2))  # (B, base*4, H/4,  W/4)
        e4 = self.enc4(self.pool(e3))  # (B, base*8, H/8,  W/8)

        # Bottleneck
        b = self.bottleneck(self.pool(e4))  # (B, base*16, H/16, W/16)

        # Decoder with skip connections
        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.out_conv(d1)  # raw logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
