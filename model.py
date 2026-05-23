import torch
from torch import nn
import torch.nn.functional as F


class ConvAutoencoder(nn.Module):
    """Convolutional autoencoder baseline for single-channel image denoising."""

    def __init__(self) -> None:
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.size(1) != 1:
            raise ValueError(f"Expected input shape [B, 1, H, W], got {tuple(x.shape)}.")

        input_size = x.shape[-2:]
        bottleneck = self.encoder(x)
        reconstruction = self.decoder(bottleneck)

        if reconstruction.shape[-2:] != input_size:
            reconstruction = F.interpolate(
                reconstruction,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )

        return reconstruction


class DenoisingUNet(nn.Module):
    """Symmetric 3-level U-Net for single-channel image denoising."""

    def __init__(self) -> None:
        super().__init__()

        self.enc1 = self._conv_block(1, 32)
        self.enc2 = self._conv_block(32, 64)
        self.enc3 = self._conv_block(64, 128)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = self._conv_block(128, 128)

        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec3 = self._conv_block(256, 64)
        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec2 = self._conv_block(128, 32)
        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.dec1 = self._conv_block(64, 32)

        self.output = nn.Sequential(
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    @staticmethod
    def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _match_size(x: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] == reference.shape[-2:]:
            return x

        return F.interpolate(
            x,
            size=reference.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.size(1) != 1:
            raise ValueError(f"Expected input shape [B, 1, H, W], got {tuple(x.shape)}.")

        skip1 = self.enc1(x)
        skip2 = self.enc2(self.pool(skip1))
        skip3 = self.enc3(self.pool(skip2))

        bottleneck = self.bottleneck(self.pool(skip3))

        dec3 = self._match_size(self.up3(bottleneck), skip3)
        dec3 = self.dec3(torch.cat([dec3, skip3], dim=1))

        dec2 = self._match_size(self.up2(dec3), skip2)
        dec2 = self.dec2(torch.cat([dec2, skip2], dim=1))

        dec1 = self._match_size(self.up1(dec2), skip1)
        dec1 = self.dec1(torch.cat([dec1, skip1], dim=1))

        return self.output(dec1)


if __name__ == "__main__":
    model = DenoisingUNet()
    sample = torch.randn(4, 1, 128, 128)
    output = model(sample)

    print(model)
    print(f"Input shape: {tuple(sample.shape)}")
    print(f"Output shape: {tuple(output.shape)}")
