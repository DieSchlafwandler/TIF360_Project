from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split


class CustomDataset(Dataset):
    """Paired noisy/clean microscopy dataset loaded from .npy arrays."""

    def __init__(
        self,
        noisy_path: Union[str, Path],
        clean_path: Union[str, Path],
        normalize: bool = True,
        eps: float = 1e-8,
    ) -> None:
        self.noisy_images = np.load(noisy_path)
        self.clean_images = np.load(clean_path)
        self.normalize = normalize
        self.eps = eps

        if self.noisy_images.shape != self.clean_images.shape:
            raise ValueError(
                "Noisy and clean image arrays must have the same shape, got "
                f"{self.noisy_images.shape} and {self.clean_images.shape}."
            )
        if self.noisy_images.ndim not in (3, 4):
            raise ValueError(
                "Expected image arrays with shape (N, H, W) or (N, H, W, 1), "
                f"got {self.noisy_images.shape}."
            )
        if self.noisy_images.ndim == 4 and self.noisy_images.shape[-1] != 1:
            raise ValueError(
                "Expected single-channel images with last dimension 1, got "
                f"{self.noisy_images.shape}."
            )

    def __len__(self) -> int:
        return len(self.noisy_images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        noisy = self._to_tensor(self.noisy_images[idx])
        clean = self._to_tensor(self.clean_images[idx])

        if self.normalize:
            noisy, clean = self._minmax_normalize_pair(noisy, clean)

        return noisy, clean

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        tensor = torch.as_tensor(image, dtype=torch.float32)

        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        else:
            tensor = tensor.permute(2, 0, 1)

        return tensor

    def _minmax_normalize_pair(
        self,
        noisy: torch.Tensor,
        clean: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pair_min = torch.minimum(noisy.min(), clean.min())
        pair_max = torch.maximum(noisy.max(), clean.max())
        scale = (pair_max - pair_min).clamp_min(self.eps)

        return (noisy - pair_min) / scale, (clean - pair_min) / scale


def create_dataloaders(
    data_dir: Union[str, Path] = "Data",
    batch_size: int = 16,
    train_ratio: float = 0.8,
    seed: int = 42,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Create train/test DataLoaders with an 80/20 split by default."""

    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}.")

    data_dir = Path(data_dir)
    dataset = CustomDataset(
        noisy_path=data_dir / "NoisyImages.npy",
        clean_path=data_dir / "CleanImages.npy",
    )

    train_size = int(train_ratio * len(dataset))
    test_size = len(dataset) - train_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, test_dataset = random_split(
        dataset,
        [train_size, test_size],
        generator=generator,
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, test_loader


if __name__ == "__main__":
    train_loader, test_loader = create_dataloaders()
    noisy_batch, clean_batch = next(iter(train_loader))

    print(f"Train batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    print(f"Noisy batch shape: {tuple(noisy_batch.shape)}")
    print(f"Clean batch shape: {tuple(clean_batch.shape)}")
    print(
        "Noisy value range: "
        f"{noisy_batch.min().item():.4f} to {noisy_batch.max().item():.4f}"
    )
    print(
        "Clean value range: "
        f"{clean_batch.min().item():.4f} to {clean_batch.max().item():.4f}"
    )
