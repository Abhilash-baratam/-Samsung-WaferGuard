from typing import NamedTuple

import torch
from torch import Tensor, nn

from waferguard.models.blocks import ResidualBlock, SpatialAttention
from waferguard.models.dataset import CLASSES


class WaferOutput(NamedTuple):
    logits: Tensor
    recon: Tensor
    severity: Tensor
    z: Tensor


def conv_out(w: int, k: int, s: int, p: int) -> int:
    return (w + 2 * p - k) // s + 1


def transpose_out(w: int, k: int, s: int, p: int) -> int:
    return (w - 1) * s - 2 * p + k


class WaferNetHybrid(nn.Module):
    def __init__(self, attention: bool = True) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.block1 = ResidualBlock(32, 64)
        self.block2 = ResidualBlock(64, 128)
        self.attention = SpatialAttention() if attention else nn.Identity()
        self.block3 = ResidualBlock(128, 256)
        self.classifier = nn.Linear(256, len(CLASSES))
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 2, 4, 2, 1),
            nn.Sigmoid(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 48, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def encode(self, x: Tensor) -> Tensor:
        maps: Tensor = self.block3(
            self.attention(self.block2(self.block1(self.stem(x))))
        )
        return maps

    def classify(self, maps: Tensor) -> Tensor:
        logits: Tensor = self.classifier(maps.mean(dim=(2, 3)))
        return logits

    def forward(self, x: Tensor, sensors: Tensor) -> WaferOutput:
        maps = self.encode(x)
        z = maps.mean(dim=(2, 3))
        logits = self.classify(maps)
        recon: Tensor = self.decoder(maps)
        severity: Tensor = self.fusion(torch.cat((z, sensors), dim=1)).squeeze(1)
        return WaferOutput(logits, recon, severity, z)
