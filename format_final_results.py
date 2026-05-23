import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn

from data_pipeline import create_dataloaders
from model import ConvAutoencoder, DenoisingUNet
from train_eval import evaluate_model


def _load_checkpoint(model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    checkpoint: Any = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict", checkpoint)
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)


def _format_results_table(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    table = pd.DataFrame.from_dict(
        results,
        orient="index",
    ).rename(
        columns={
            "loss": "average loss",
            "psnr": "final PSNR",
            "ssim": "final SSIM",
            "fsim": "final FSIM",
        }
    )
    table.index.name = "model"

    return table[["average loss", "final PSNR", "final SSIM", "final FSIM"]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate CAE and U-Net on the test set and print a pandas summary table."
    )
    parser.add_argument("--cae-checkpoint", required=True, type=Path)
    parser.add_argument("--unet-checkpoint", required=True, type=Path)
    parser.add_argument("--data-dir", default=Path("Data"), type=Path)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--train-ratio", default=0.8, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default=None)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    _, test_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    criterion = nn.L1Loss()
    models = {
        "CAE": (ConvAutoencoder(), args.cae_checkpoint),
        "U-Net": (DenoisingUNet(), args.unet_checkpoint),
    }

    results: dict[str, dict[str, float]] = {}
    for model_name, (model, checkpoint_path) in models.items():
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"{model_name} checkpoint not found: {checkpoint_path}")

        model = model.to(device)
        _load_checkpoint(model, checkpoint_path, device)
        results[model_name] = evaluate_model(model, test_loader, criterion, device)

    results_table = _format_results_table(results)

    print("\ntest data set eval results：")
    print(
        results_table.to_string(
            formatters={
                "average loss": "{:.6f}".format,
                "final PSNR": "{:.4f}".format,
                "final SSIM": "{:.4f}".format,
                "final FSIM": "{:.4f}".format,
            }
        )
    )


if __name__ == "__main__":
    main()
