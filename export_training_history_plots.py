import argparse
import os
import tempfile
from pathlib import Path
from typing import Mapping

cache_root = Path(tempfile.gettempdir())
matplotlib_cache = cache_root / "matplotlib-cache"
xdg_cache = cache_root / "xdg-cache"
matplotlib_cache.mkdir(parents=True, exist_ok=True)
xdg_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache))

import matplotlib.pyplot as plt
import torch


History = Mapping[str, list[float]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export each subplot from training_history_comparison.png as a separate "
            "image using saved checkpoint histories. This script does not train models."
        )
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=Path("output/checkpoints"),
        type=Path,
        help="Directory containing cae.pth and unet.pth.",
    )
    parser.add_argument(
        "--output-dir",
        default=Path("output/training_history_plots"),
        type=Path,
        help="Directory where separate history plots will be saved.",
    )
    parser.add_argument("--dpi", default=200, type=int, help="Saved image DPI.")

    return parser.parse_args()


def load_history(checkpoint_path: Path) -> dict[str, list[float]]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if "history" not in checkpoint:
        raise KeyError(f"Checkpoint has no 'history' field: {checkpoint_path}")

    history = checkpoint["history"]
    validate_history(history, checkpoint_path.stem.upper())

    return history


def validate_history(history: History, model_name: str) -> None:
    required_keys = ("train_loss", "val_loss", "val_psnr", "val_ssim", "val_fsim")
    missing_keys = [key for key in required_keys if key not in history]
    if missing_keys:
        raise KeyError(f"{model_name} history is missing keys: {missing_keys}")

    metric_lengths = {key: len(history[key]) for key in required_keys}
    if len(set(metric_lengths.values())) != 1:
        raise ValueError(
            f"{model_name} history metrics have different lengths: {metric_lengths}"
        )


def plot_loss(histories: Mapping[str, History], output_path: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    epochs = get_epochs(histories)
    colors = {"CAE": "tab:blue", "U-Net": "tab:orange"}

    for model_name, history in histories.items():
        color = colors[model_name]
        ax.plot(
            epochs,
            history["train_loss"],
            color=color,
            linestyle="-",
            label=f"{model_name} Train Loss",
        )
        ax.plot(
            epochs,
            history["val_loss"],
            color=color,
            linestyle="--",
            label=f"{model_name} Val Loss",
        )

    finish_axis(ax, "Training and Validation Loss", "Loss")
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_metric(
    histories: Mapping[str, History],
    metric_key: str,
    title: str,
    ylabel: str,
    output_path: Path,
    dpi: int,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    epochs = get_epochs(histories)
    colors = {"CAE": "tab:blue", "U-Net": "tab:orange"}

    for model_name, history in histories.items():
        ax.plot(
            epochs,
            history[metric_key],
            color=colors[model_name],
            label=f"{model_name} Val {ylabel}",
        )

    finish_axis(ax, title, ylabel)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def get_epochs(histories: Mapping[str, History]) -> range:
    history_lengths = {
        model_name: len(history["train_loss"])
        for model_name, history in histories.items()
    }
    if len(set(history_lengths.values())) != 1:
        raise ValueError(f"Histories must have the same number of epochs: {history_lengths}")

    return range(1, next(iter(history_lengths.values())) + 1)


def finish_axis(ax, title: str, ylabel: str) -> None:
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    histories = {
        "CAE": load_history(args.checkpoint_dir / "cae.pth"),
        "U-Net": load_history(args.checkpoint_dir / "unet.pth"),
    }

    output_paths = {
        "loss": args.output_dir / "01_training_and_validation_loss.png",
        "psnr": args.output_dir / "02_validation_psnr.png",
        "ssim": args.output_dir / "03_validation_ssim.png",
        "fsim": args.output_dir / "04_validation_fsim.png",
    }

    plot_loss(histories, output_paths["loss"], args.dpi)
    plot_metric(
        histories,
        "val_psnr",
        "Validation PSNR",
        "PSNR",
        output_paths["psnr"],
        args.dpi,
    )
    plot_metric(
        histories,
        "val_ssim",
        "Validation SSIM",
        "SSIM",
        output_paths["ssim"],
        args.dpi,
    )
    plot_metric(
        histories,
        "val_fsim",
        "Validation FSIM",
        "FSIM",
        output_paths["fsim"],
        args.dpi,
    )

    print("Saved separate training history plots:")
    for output_path in output_paths.values():
        print(f"- {output_path}")


if __name__ == "__main__":
    main()
