"""U-Net for 128x128 bottle defect segmentation.

The forward method returns raw logits. Training should use BCEWithLogitsLoss.
Call predict_proba only when you need probabilities at inference time.

Run the shape check with the project virtual environment:

    .\\.venv\\Scripts\\python.exe ML\\unet.py
"""

from __future__ import annotations

import torch
from torch import nn


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by ReLU. Spatial size stays the same."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.block(images)


class UNet(nn.Module):
    """Encoder-decoder network with skip connections.

    Input is a batch of RGB images, [B, 3, H, W].
    Output is one logit channel, [B, 1, H, W].
    Height and width must be divisible by 16. The inspection images use 128x128.
    """

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        if isinstance(base_channels, bool) or not isinstance(base_channels, int) or base_channels < 1:
            raise ValueError("base_channels must be a positive integer.")

        self.base_channels = base_channels
        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        bottleneck_channels = base_channels * 16

        self.encoder1 = DoubleConv(3, channels[0])
        self.encoder2 = DoubleConv(channels[0], channels[1])
        self.encoder3 = DoubleConv(channels[1], channels[2])
        self.encoder4 = DoubleConv(channels[2], channels[3])
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = DoubleConv(channels[3], bottleneck_channels)

        self.up4 = nn.ConvTranspose2d(bottleneck_channels, channels[3], kernel_size=2, stride=2)
        self.decoder4 = DoubleConv(channels[3] * 2, channels[3])
        self.up3 = nn.ConvTranspose2d(channels[3], channels[2], kernel_size=2, stride=2)
        self.decoder3 = DoubleConv(channels[2] * 2, channels[2])
        self.up2 = nn.ConvTranspose2d(channels[2], channels[1], kernel_size=2, stride=2)
        self.decoder2 = DoubleConv(channels[1] * 2, channels[1])
        self.up1 = nn.ConvTranspose2d(channels[1], channels[0], kernel_size=2, stride=2)
        self.decoder1 = DoubleConv(channels[0] * 2, channels[0])

        self.output_conv = nn.Conv2d(channels[0], 1, kernel_size=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return segmentation logits. Do not apply sigmoid here."""
        self._validate_input(images)

        skip1 = self.encoder1(images)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        skip4 = self.encoder4(self.pool(skip3))
        encoded = self.bottleneck(self.pool(skip4))

        decoded = self.decoder4(torch.cat([self.up4(encoded), skip4], dim=1))
        decoded = self.decoder3(torch.cat([self.up3(decoded), skip3], dim=1))
        decoded = self.decoder2(torch.cat([self.up2(decoded), skip2], dim=1))
        decoded = self.decoder1(torch.cat([self.up1(decoded), skip1], dim=1))
        return self.output_conv(decoded)

    def predict_proba(self, images: torch.Tensor) -> torch.Tensor:
        """Turn logits into probabilities. Use this for inference, not for training."""
        return torch.sigmoid(self.forward(images))

    def _validate_input(self, images: torch.Tensor) -> None:
        if not isinstance(images, torch.Tensor):
            raise TypeError("UNet input must be a torch.Tensor.")
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                "Expected RGB images with shape [B, 3, H, W], "
                f"got {tuple(images.shape)}."
            )
        height, width = int(images.shape[2]), int(images.shape[3])
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                "Height and width must be divisible by 16 so the output "
                f"matches the input. Got {height}x{width}. Use 128x128."
            )


def run_shape_test() -> None:
    """Check that a batch of two 128x128 RGB images returns [2, 1, 128, 128] logits."""
    model = UNet(base_channels=32)
    model.eval()
    batch = torch.zeros(2, 3, 128, 128)
    with torch.inference_mode():
        logits = model(batch)
    if tuple(logits.shape) != (2, 1, 128, 128):
        raise RuntimeError(f"Expected logits shape (2, 1, 128, 128), got {tuple(logits.shape)}.")
    print("UNet shape test passed: output is [2, 1, 128, 128].")


if __name__ == "__main__":
    run_shape_test()
