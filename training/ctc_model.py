"""ESP-DL v3 compatible streaming-ready Turkish CTC Acoustic Model."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualDsConv1dBlock(nn.Module):
    """Depthwise-separable 1D conv block expressed as Conv2d(K, 1) for ESP-DL v3 PIE SIMD."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=(kernel_size, 1),
            stride=1,
            padding=(pad, 0),
            groups=in_ch,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act1 = nn.ReLU(inplace=True)

        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.drop = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        if in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

        self.out_act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        y = self.act1(self.bn1(self.dw(x)))
        y = self.drop(self.bn2(self.pw(y)))
        return self.out_act(y + residual)


class TurkishCtcNet(nn.Module):
    """
    4x-subsampled acoustic CTC model for ESP32-S3:
      Input:  [B, 1, 240, 40]  (2.415s Log-Mel Fbank, 10 ms/frame)
      Output: [B, 31, 60, 1]   (60 CTC steps at 40 ms/step, 31 Turkish tokens)
    """

    def __init__(
        self,
        num_classes: int = 31,
        dropout: float = 0.2,
        block_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=(3, 10), stride=1, padding=(1, 0), groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )  # -> [B, 128, 60, 1]

        self.encoder = nn.Sequential(
            ResidualDsConv1dBlock(128, 128, kernel_size=7, dropout=block_dropout),
            ResidualDsConv1dBlock(128, 128, kernel_size=7, dropout=block_dropout),
            ResidualDsConv1dBlock(128, 160, kernel_size=9, dropout=block_dropout),
            ResidualDsConv1dBlock(160, 160, kernel_size=9, dropout=block_dropout),
            ResidualDsConv1dBlock(160, 192, kernel_size=11, dropout=block_dropout),
            ResidualDsConv1dBlock(192, 192, kernel_size=11, dropout=block_dropout),
            ResidualDsConv1dBlock(192, 224, kernel_size=11, dropout=block_dropout),
            ResidualDsConv1dBlock(224, 224, kernel_size=13, dropout=block_dropout),
        )  # -> [B, 224, 60, 1]

        self.head = nn.Sequential(
            nn.Conv2d(224, 224, kernel_size=1, bias=False),
            nn.BatchNorm2d(224),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Conv2d(224, num_classes, kernel_size=1, bias=True),
        )  # -> [B, 31, 60, 1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.encoder(x)
        return self.head(x)
