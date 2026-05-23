import argparse
import csv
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


PANEL_ORDER = (
    "noisy_input",
    "cae_denoised",
    "cae_residual",
    "unet_denoised",
    "unet_residual",
    "ground_truth",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export every image panel used in denoising_samples_and_residuals.png "
            "as standalone PNG files. This script only loads existing checkpoints; "
            "it does not train any model."
        )
    )
    parser.add_argument("--data-dir", default=Path("Data"), type=Path)
    parser.add_argument("--output-dir", default=Path("output/denoising_panels"), type=Path)
    parser.add_argument("--cae-checkpoint", default=Path("output/checkpoints/cae.pth"), type=Path)
    parser.add_argument("--unet-checkpoint", default=Path("output/checkpoints/unet.pth"), type=Path)
    parser.add_argument("--num-samples", default=3, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--train-ratio", default=0.8, type=float)
    parser.add_argument("--split-seed", default=42, type=int)
    parser.add_argument("--sample-seed", default=None, type=int)
    parser.add_argument("--device", default=None)

    return parser.parse_args()


def load_checkpoint(model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint: Any = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict", checkpoint)
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    return np.squeeze(tensor.detach().cpu().numpy())


def sample_test_batch(test_loader, num_samples: int, seed: int) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    test_dataset = test_loader.dataset
    if num_samples <= 0:
        raise ValueError(f"num-samples must be positive, got {num_samples}.")
    if len(test_dataset) < num_samples:
        raise ValueError(
            f"Test set has only {len(test_dataset)} samples, cannot sample {num_samples}."
        )

    rng = np.random.default_rng(seed)
    subset_indices = rng.choice(len(test_dataset), size=num_samples, replace=False)

    noisy_samples = []
    clean_samples = []
    original_indices = []
    for subset_index in subset_indices:
        subset_index = int(subset_index)
        noisy, clean = test_dataset[subset_index]
        noisy_samples.append(noisy)
        clean_samples.append(clean)
        original_indices.append(int(test_dataset.indices[subset_index]))

    return torch.stack(noisy_samples), torch.stack(clean_samples), original_indices


def save_panel(image: np.ndarray, output_path: Path, cmap: str, vmin: float, vmax: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.imsave(output_path, image, cmap=cmap, vmin=vmin, vmax=vmax)


def main() -> None:
    args = parse_args()
    sample_seed = args.sample_seed if args.sample_seed is not None else args.split_seed
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    _, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        seed=args.split_seed,
    )
    noisy_images, clean_images, original_indices = sample_test_batch(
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
            model = model.to(device)
            load_checkpoint(model, checkpoint_path, device)
            model.eval()
            predictions[model_name] = model(noisy_images.to(device)).cpu().clamp(0.0, 1.0)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.csv"
    rows = []

    for sample_number in range(1, args.num_samples + 1):
        row = sample_number - 1
        noisy_image = tensor_to_image(noisy_images[row])
        clean_image = tensor_to_image(clean_images[row])
        cae_image = tensor_to_image(predictions["CAE"][row])
        unet_image = tensor_to_image(predictions["U-Net"][row])
        cae_residual = np.abs(clean_image - cae_image)
        unet_residual = np.abs(clean_image - unet_image)
        residual_vmax = max(float(cae_residual.max()), float(unet_residual.max()), 1e-8)

        cae_psnr, cae_ssim, cae_fsim = compute_image_metrics(cae_image, clean_image)
        unet_psnr, unet_ssim, unet_fsim = compute_image_metrics(unet_image, clean_image)

        panels = {
            "noisy_input": (noisy_image, "gray", 0.0, 1.0),
            "cae_denoised": (cae_image, "gray", 0.0, 1.0),
            "cae_residual": (cae_residual, "magma", 0.0, residual_vmax),
            "unet_denoised": (unet_image, "gray", 0.0, 1.0),
            "unet_residual": (unet_residual, "magma", 0.0, residual_vmax),
            "ground_truth": (clean_image, "gray", 0.0, 1.0),
        }

        for panel_position, panel_name in enumerate(PANEL_ORDER, start=1):
            image, cmap, vmin, vmax = panels[panel_name]
            filename = f"sample_{sample_number:02d}_{panel_position:02d}_{panel_name}.png"
            output_path = args.output_dir / filename
            save_panel(image, output_path, cmap=cmap, vmin=vmin, vmax=vmax)
            rows.append(
                {
                    "sample_number": sample_number,
                    "dataset_index": original_indices[row],
                    "panel_position": panel_position,
                    "panel_name": panel_name,
                    "file": filename,
                    "cae_psnr": f"{cae_psnr:.6f}",
                    "cae_ssim": f"{cae_ssim:.6f}",
                    "cae_fsim": f"{cae_fsim:.6f}",
                    "unet_psnr": f"{unet_psnr:.6f}",
                    "unet_ssim": f"{unet_ssim:.6f}",
                    "unet_fsim": f"{unet_fsim:.6f}",
                    "residual_vmax": f"{residual_vmax:.8f}",
                }
            )

    with manifest_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} panel images to {args.output_dir}")
    print(f"Saved manifest to {manifest_path}")


if __name__ == "__main__":
    main()
