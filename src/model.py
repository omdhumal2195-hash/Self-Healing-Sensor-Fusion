import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class CalibrationNet(nn.Module):
    """Small image + projected-depth regressor; outputs 6 correction parameters."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(4, 24, 2),
            ConvBlock(24, 32, 2),
            ConvBlock(32, 64, 2),
            ConvBlock(64, 96, 2),
            ConvBlock(96, 128, 2),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
            nn.Linear(96, 6),
        )

    def forward(self, x):
        return self.head(self.features(x))
