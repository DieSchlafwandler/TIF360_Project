from typing import Dict, Mapping, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from metrics import compute_image_metrics


def _image_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    data_range: float = 1.0,
) -> Tuple[float, float, float]:
    """Compute batch-averaged PSNR, SSIM, and FSIM for single-channel images."""
    predictions_np = predictions.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()

    psnr_scores = []
    ssim_scores = []
    fsim_scores = []

    for prediction, target in zip(predictions_np, targets_np):
        psnr, ssim, fsim = compute_image_metrics(
            np.squeeze(prediction),
            np.squeeze(target),
            data_range=data_range,
        )
        psnr_scores.append(psnr)
        ssim_scores.append(ssim)
        fsim_scores.append(fsim)

    return (
        float(np.mean(psnr_scores)),
        float(np.mean(ssim_scores)),
        float(np.mean(fsim_scores)),
    )


def evaluate_model(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    data_range: float = 1.0,
) -> Dict[str, float]:
    """Evaluate average L1 loss, PSNR, SSIM, and FSIM on a validation loader."""
    model.eval()

    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_fsim = 0.0
    total_images = 0

    with torch.no_grad():
        for noisy_images, clean_images in val_loader:
            noisy_images = noisy_images.to(device)
            clean_images = clean_images.to(device)

            predictions = model(noisy_images)
            loss = criterion(predictions, clean_images)
            batch_size = noisy_images.size(0)

            batch_psnr, batch_ssim, batch_fsim = _image_metrics(
                predictions,
                clean_images,
                data_range=data_range,
            )

            total_loss += loss.item() * batch_size
            total_psnr += batch_psnr * batch_size
            total_ssim += batch_ssim * batch_size
            total_fsim += batch_fsim * batch_size
            total_images += batch_size

    if total_images == 0:
        raise ValueError("Validation loader is empty.")

    return {
        "loss": total_loss / total_images,
        "psnr": total_psnr / total_images,
        "ssim": total_ssim / total_images,
        "fsim": total_fsim / total_images,
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    device: torch.device | str | None = None,
    learning_rate: float = 0.001,
    data_range: float = 1.0,
) -> Dict[str, list[float]]:
    """Train a denoising model and print validation metrics after each epoch."""
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    model = model.to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_psnr": [],
        "val_ssim": [],
        "val_fsim": [],
    }

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_images = 0

        for noisy_images, clean_images in train_loader:
            noisy_images = noisy_images.to(device)
            clean_images = clean_images.to(device)

            optimizer.zero_grad()
            predictions = model(noisy_images)
            loss = criterion(predictions, clean_images)
            loss.backward()
            optimizer.step()

            batch_size = noisy_images.size(0)
            running_loss += loss.item() * batch_size
            total_images += batch_size

        if total_images == 0:
            raise ValueError("Training loader is empty.")

        train_loss = running_loss / total_images
        val_metrics = evaluate_model(
            model,
            val_loader,
            criterion,
            device,
            data_range=data_range,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_psnr"].append(val_metrics["psnr"])
        history["val_ssim"].append(val_metrics["ssim"])
        history["val_fsim"].append(val_metrics["fsim"])

        print(
            f"Epoch [{epoch}/{epochs}] "
            f"Train Loss: {train_loss:.6f} "
            f"Val Loss: {val_metrics['loss']:.6f} "
            f"Val PSNR: {val_metrics['psnr']:.4f} "
            f"Val SSIM: {val_metrics['ssim']:.4f} "
            f"Val FSIM: {val_metrics['fsim']:.4f}"
        )

    return history


def plot_training_histories(
    cae_history: Mapping[str, list[float]],
    unet_history: Mapping[str, list[float]],
):
    """Plot CAE and U-Net training histories in one figure with four subplots."""
    import matplotlib.pyplot as plt

    required_keys = ("train_loss", "val_loss", "val_psnr", "val_ssim", "val_fsim")
    histories = {
        "CAE": cae_history,
        "U-Net": unet_history,
    }

    for model_name, history in histories.items():
        missing_keys = [key for key in required_keys if key not in history]
        if missing_keys:
            raise KeyError(f"{model_name} history is missing keys: {missing_keys}")

        metric_lengths = {key: len(history[key]) for key in required_keys}
        if len(set(metric_lengths.values())) != 1:
            raise ValueError(
                f"{model_name} history metrics have different lengths: {metric_lengths}"
            )

    cae_epochs = len(cae_history["train_loss"])
    unet_epochs = len(unet_history["train_loss"])
    if cae_epochs != unet_epochs:
        raise ValueError(
            f"CAE and U-Net histories must have the same number of epochs, "
            f"got {cae_epochs} and {unet_epochs}."
        )

    epochs = range(1, cae_epochs + 1)
    colors = {
        "CAE": "tab:blue",
        "U-Net": "tab:orange",
    }

    fig, axes = plt.subplots(1, 4, figsize=(24, 5), constrained_layout=True)

    loss_ax, psnr_ax, ssim_ax, fsim_ax = axes
    for model_name, history in histories.items():
        color = colors[model_name]
        loss_ax.plot(
            epochs,
            history["train_loss"],
            color=color,
            linestyle="-",
            label=f"{model_name} Train Loss",
        )
        loss_ax.plot(
            epochs,
            history["val_loss"],
            color=color,
            linestyle="--",
            label=f"{model_name} Val Loss",
        )
        psnr_ax.plot(
            epochs,
            history["val_psnr"],
            color=color,
            label=f"{model_name} Val PSNR",
        )
        ssim_ax.plot(
            epochs,
            history["val_ssim"],
            color=color,
            label=f"{model_name} Val SSIM",
        )
        fsim_ax.plot(
            epochs,
            history["val_fsim"],
            color=color,
            label=f"{model_name} Val FSIM",
        )

    loss_ax.set_title("Training and Validation Loss")
    loss_ax.set_xlabel("Epoch")
    loss_ax.set_ylabel("Loss")

    psnr_ax.set_title("Validation PSNR")
    psnr_ax.set_xlabel("Epoch")
    psnr_ax.set_ylabel("PSNR")

    ssim_ax.set_title("Validation SSIM")
    ssim_ax.set_xlabel("Epoch")
    ssim_ax.set_ylabel("SSIM")

    fsim_ax.set_title("Validation FSIM")
    fsim_ax.set_xlabel("Epoch")
    fsim_ax.set_ylabel("FSIM")

    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    return fig, axes
