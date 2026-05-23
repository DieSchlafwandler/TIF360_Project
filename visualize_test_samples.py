import argparse
import os
import tempfile
from pathlib import Path
from typing import Any

cache_root = Path(tempfile.gettempdir())
matplotlib_cache = cache_root / "matplotlib-cache"
xdg_cache = cache_root / "xdg-cache"
matplotlib_cache.mkdir(parents=True, exist_ok=True)
xdg_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache))

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from data_pipeline import create_dataloaders
from metrics import compute_image_metrics
from model import ConvAutoencoder, DenoisingUNet


def _load_checkpoint(model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    checkpoint: Any = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict", checkpoint)
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)


def _to_image(tensor: torch.Tensor) -> np.ndarray:
    return np.squeeze(tensor.detach().cpu().numpy())


def _sample_test_batch(test_loader, num_samples: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    test_dataset = test_loader.dataset
    if len(test_dataset) < num_samples:
        raise ValueError(
            f"Test set has only {len(test_dataset)} samples, cannot sample {num_samples}."
        )

    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(len(test_dataset), size=num_samples, replace=False)

    noisy_samples = []
    clean_samples = []
    for index in sample_indices:
        noisy, clean = test_dataset[int(index)]
        noisy_samples.append(noisy)
        clean_samples.append(clean)

    return torch.stack(noisy_samples), torch.stack(clean_samples)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Randomly sample three test images and visualize noisy input, CAE output, "
            "U-Net output, clean target, and residual maps with per-image PSNR/SSIM/FSIM."
        )
    )
    parser.add_argument("--data-dir", default=Path("Data"), type=Path)
    parser.add_argument("--cae-checkpoint", default=Path("checkpoints/cae.pth"), type=Path)
    parser.add_argument("--unet-checkpoint", default=Path("checkpoints/unet.pth"), type=Path)
    parser.add_argument("--output", default=Path("sample_denoising_comparison.png"), type=Path)
    parser.add_argument("--num-samples", default=3, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--train-ratio", default=0.8, type=float)
    parser.add_argument("--split-seed", default=42, type=int)
    parser.add_argument("--sample-seed", default=None, type=int)
    parser.add_argument("--device", default=None)
    parser.add_argument("--show", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_samples <= 0:
        raise ValueError(f"num-samples must be positive, got {args.num_samples}.")

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    sample_seed = args.sample_seed if args.sample_seed is not None else args.split_seed

    _, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        seed=args.split_seed,
    )
    noisy_images, clean_images = _sample_test_batch(
        test_loader,
        num_samples=args.num_samples,
        seed=sample_seed,
    )

    models = {
        "CAE": (ConvAutoencoder(), args.cae_checkpoint),
        "U-Net": (DenoisingUNet(), args.unet_checkpoint),
    }
    predictions: dict[str, torch.Tensor] = {}

    with torch.no_grad():
        for model_name, (model, checkpoint_path) in models.items():
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"{model_name} checkpoint not found: {checkpoint_path}")

            model = model.to(device)
            _load_checkpoint(model, checkpoint_path, device)
            model.eval()
            predictions[model_name] = model(noisy_images.to(device)).cpu().clamp(0.0, 1.0)

    fig, axes = plt.subplots(
        args.num_samples,
        6,
        figsize=(24, 4 * args.num_samples),
        squeeze=False,
        constrained_layout=True,
    )
    column_titles = [
        "Noisy Input",
        "CAE Denoised",
        "CAE Residual",
        "U-Net Denoised",
        "U-Net Residual",
        "Ground Truth",
    ]

    for row in range(args.num_samples):
        noisy_image = _to_image(noisy_images[row])
        clean_image = _to_image(clean_images[row])
        cae_image = _to_image(predictions["CAE"][row])
        unet_image = _to_image(predictions["U-Net"][row])

        cae_psnr, cae_ssim, cae_fsim = compute_image_metrics(cae_image, clean_image)
        unet_psnr, unet_ssim, unet_fsim = compute_image_metrics(unet_image, clean_image)
        cae_residual = np.abs(clean_image - cae_image)
        unet_residual = np.abs(clean_image - unet_image)
        residual_vmax = max(float(cae_residual.max()), float(unet_residual.max()), 1e-8)

        images = [noisy_image, cae_image, cae_residual, unet_image, unet_residual, clean_image]
        titles = [
            column_titles[0],
            f"{column_titles[1]}\nPSNR: {cae_psnr:.2f} dB | SSIM: {cae_ssim:.4f} | FSIM: {cae_fsim:.4f}",
            f"{column_titles[2]}\n|Ground Truth - CAE|",
            f"{column_titles[3]}\nPSNR: {unet_psnr:.2f} dB | SSIM: {unet_ssim:.4f} | FSIM: {unet_fsim:.4f}",
            f"{column_titles[4]}\n|Ground Truth - U-Net|",
            column_titles[5],
        ]
        cmaps = ["gray", "gray", "magma", "gray", "magma", "gray"]
        vmins = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        vmaxs = [1.0, 1.0, residual_vmax, 1.0, residual_vmax, 1.0]

        for col, (image, title, cmap, vmin, vmax) in enumerate(
            zip(images, titles, cmaps, vmins, vmaxs)
        ):
            ax = axes[row, col]
            image_plot = ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_title(title)
            ax.axis("off")
            if "Residual" in title:
                fig.colorbar(image_plot, ax=ax, fraction=0.046, pad=0.04)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"Saved visualization to {args.output}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()
