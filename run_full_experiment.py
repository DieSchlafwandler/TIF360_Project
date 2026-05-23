import argparse
import os
import random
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
import pandas as pd
import torch
from torch import nn

from data_pipeline import create_dataloaders
from metrics import compute_image_metrics
from model import ConvAutoencoder, DenoisingUNet
from train_eval import evaluate_model, plot_training_histories, train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train CAE and U-Net denoising models, print/save a summary table, "
            "and save training-history and denoising comparison figures."
        )
    )
    parser.add_argument("--data-dir", default=Path("Data"), type=Path)
    parser.add_argument("--output-dir", default=Path("output"), type=Path)
    parser.add_argument("--epochs", default=20, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--learning-rate", default=0.001, type=float)
    parser.add_argument("--train-ratio", default=0.8, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--num-samples", default=3, type=int)
    parser.add_argument("--sample-seed", default=None, type=int)
    parser.add_argument("--device", default=None)

    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    return total, trainable


def checkpoint_payload(
    model: nn.Module,
    history: dict[str, list[float]],
    args: argparse.Namespace,
    model_name: str,
) -> dict[str, Any]:
    return {
        "model_name": model_name,
        "model_state_dict": model.state_dict(),
        "history": history,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
    }


def build_summary_table(
    histories: dict[str, dict[str, list[float]]],
    eval_results: dict[str, dict[str, float]],
    parameter_counts: dict[str, tuple[int, int]],
) -> pd.DataFrame:
    rows = []
    for model_name in ("CAE", "U-Net"):
        history = histories[model_name]
        total_params, trainable_params = parameter_counts[model_name]
        rows.append(
            {
                "model": model_name,
                "total parameters": total_params,
                "trainable parameters": trainable_params,
                "final train loss": history["train_loss"][-1],
                "test average loss": eval_results[model_name]["loss"],
                "test PSNR": eval_results[model_name]["psnr"],
                "test SSIM": eval_results[model_name]["ssim"],
                "test FSIM": eval_results[model_name]["fsim"],
            }
        )

    return pd.DataFrame(rows).set_index("model")


def format_summary_table(summary_table: pd.DataFrame) -> str:
    return summary_table.to_string(
        formatters={
            "total parameters": "{:,}".format,
            "trainable parameters": "{:,}".format,
            "final train loss": "{:.6f}".format,
            "test average loss": "{:.6f}".format,
            "test PSNR": "{:.4f}".format,
            "test SSIM": "{:.4f}".format,
            "test FSIM": "{:.4f}".format,
        }
    )


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    return np.squeeze(tensor.detach().cpu().numpy())


def sample_test_images(test_loader, num_samples: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    test_dataset = test_loader.dataset
    if num_samples <= 0:
        raise ValueError(f"num-samples must be positive, got {num_samples}.")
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


def plot_denoising_samples(
    models: dict[str, nn.Module],
    test_loader,
    num_samples: int,
    sample_seed: int,
    device: torch.device,
):
    noisy_images, clean_images = sample_test_images(test_loader, num_samples, sample_seed)

    predictions = {}
    with torch.no_grad():
        for model_name, model in models.items():
            model.eval()
            predictions[model_name] = model(noisy_images.to(device)).cpu().clamp(0.0, 1.0)

    fig, axes = plt.subplots(
        num_samples,
        6,
        figsize=(24, 4 * num_samples),
        squeeze=False,
        constrained_layout=True,
    )

    for row in range(num_samples):
        noisy_image = tensor_to_image(noisy_images[row])
        clean_image = tensor_to_image(clean_images[row])
        cae_image = tensor_to_image(predictions["CAE"][row])
        unet_image = tensor_to_image(predictions["U-Net"][row])

        cae_psnr, cae_ssim, cae_fsim = compute_image_metrics(cae_image, clean_image)
        unet_psnr, unet_ssim, unet_fsim = compute_image_metrics(unet_image, clean_image)
        cae_residual = np.abs(clean_image - cae_image)
        unet_residual = np.abs(clean_image - unet_image)
        residual_vmax = max(float(cae_residual.max()), float(unet_residual.max()), 1e-8)

        images = [noisy_image, cae_image, cae_residual, unet_image, unet_residual, clean_image]
        titles = [
            "Noisy Input",
            f"CAE Denoised\nPSNR: {cae_psnr:.2f} dB | SSIM: {cae_ssim:.4f} | FSIM: {cae_fsim:.4f}",
            "CAE Residual\n|Ground Truth - CAE|",
            f"U-Net Denoised\nPSNR: {unet_psnr:.2f} dB | SSIM: {unet_ssim:.4f} | FSIM: {unet_fsim:.4f}",
            "U-Net Residual\n|Ground Truth - U-Net|",
            "Ground Truth",
        ]
        cmaps = ["gray", "gray", "magma", "gray", "magma", "gray"]
        vmaxs = [1.0, 1.0, residual_vmax, 1.0, residual_vmax, 1.0]

        for col, (image, title, cmap, vmax) in enumerate(zip(images, titles, cmaps, vmaxs)):
            ax = axes[row, col]
            image_plot = ax.imshow(image, cmap=cmap, vmin=0.0, vmax=vmax)
            ax.set_title(title)
            ax.axis("off")
            if "Residual" in title:
                fig.colorbar(image_plot, ax=ax, fraction=0.046, pad=0.04)

    return fig


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    checkpoint_dir = output_dir / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    sample_seed = args.sample_seed if args.sample_seed is not None else args.seed

    print(f"Using device: {device}")
    print(f"Saving all results to: {output_dir.resolve()}")

    train_loader, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    models = {
        "CAE": ConvAutoencoder().to(device),
        "U-Net": DenoisingUNet().to(device),
    }
    histories: dict[str, dict[str, list[float]]] = {}
    parameter_counts = {
        model_name: count_parameters(model)
        for model_name, model in models.items()
    }

    checkpoint_names = {
        "CAE": "cae.pth",
        "U-Net": "unet.pth",
    }

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=test_loader,
            epochs=args.epochs,
            device=device,
            learning_rate=args.learning_rate,
        )
        histories[model_name] = history

        checkpoint_path = checkpoint_dir / checkpoint_names[model_name]
        torch.save(
            checkpoint_payload(model, history, args, model_name),
            checkpoint_path,
        )
        print(f"Saved checkpoint: {checkpoint_path}")

    criterion = nn.L1Loss()
    eval_results = {
        model_name: evaluate_model(model, test_loader, criterion, device)
        for model_name, model in models.items()
    }

    summary_table = build_summary_table(histories, eval_results, parameter_counts)
    summary_csv_path = output_dir / "model_summary.csv"
    summary_txt_path = output_dir / "model_summary.txt"
    summary_table.to_csv(summary_csv_path)
    summary_text = "\nCAE and U-Net summary table:\n" + format_summary_table(summary_table)
    summary_txt_path.write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)
    print(f"\nSaved summary table: {summary_csv_path}")
    print(f"Saved summary text: {summary_txt_path}")

    history_fig, _ = plot_training_histories(histories["CAE"], histories["U-Net"])
    history_path = output_dir / "training_history_comparison.png"
    history_fig.savefig(history_path, dpi=200, bbox_inches="tight")
    plt.close(history_fig)
    print(f"Saved training history plot: {history_path}")

    samples_fig = plot_denoising_samples(
        models=models,
        test_loader=test_loader,
        num_samples=args.num_samples,
        sample_seed=sample_seed,
        device=device,
    )
    samples_path = output_dir / "denoising_samples_and_residuals.png"
    samples_fig.savefig(samples_path, dpi=200, bbox_inches="tight")
    plt.close(samples_fig)
    print(f"Saved denoising sample and residual plot: {samples_path}")


if __name__ == "__main__":
    main()
