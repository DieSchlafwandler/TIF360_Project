from __future__ import annotations

from typing import Tuple

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_fsim(
    prediction: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0,
) -> float:
    """Compute FSIM for a pair of single-channel images.

    The implementation follows the FSIM structure: phase-feature similarity and
    gradient magnitude similarity weighted by the stronger phase-feature map.
    Images are expected to be normalized into the same range.
    """
    prediction_image = _normalize_image(prediction, data_range)
    target_image = _normalize_image(target, data_range)

    prediction_pc = _phase_congruency(prediction_image)
    target_pc = _phase_congruency(target_image)
    prediction_gradient = _gradient_magnitude(prediction_image)
    target_gradient = _gradient_magnitude(target_image)

    t1 = 0.85
    t2 = (160.0 / 255.0) ** 2
    pc_similarity = (
        (2.0 * prediction_pc * target_pc + t1)
        / (prediction_pc**2 + target_pc**2 + t1)
    )
    gradient_similarity = (
        (2.0 * prediction_gradient * target_gradient + t2)
        / (prediction_gradient**2 + target_gradient**2 + t2)
    )
    pc_weight = np.maximum(prediction_pc, target_pc)
    weight_sum = float(np.sum(pc_weight))

    if weight_sum <= np.finfo(np.float64).eps:
        return 1.0 if np.allclose(prediction_image, target_image) else 0.0

    fsim = np.sum(pc_similarity * gradient_similarity * pc_weight) / weight_sum

    return float(np.clip(fsim, 0.0, 1.0))


def compute_image_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    data_range: float = 1.0,
) -> Tuple[float, float, float]:
    """Compute PSNR, SSIM, and FSIM for a pair of single-channel images."""
    prediction_image = np.squeeze(prediction)
    target_image = np.squeeze(target)
    psnr = peak_signal_noise_ratio(
        target_image,
        prediction_image,
        data_range=data_range,
    )
    ssim = structural_similarity(
        target_image,
        prediction_image,
        data_range=data_range,
    )
    fsim = compute_fsim(
        prediction_image,
        target_image,
        data_range=data_range,
    )

    return float(psnr), float(ssim), float(fsim)


def _normalize_image(image: np.ndarray, data_range: float) -> np.ndarray:
    if data_range <= 0:
        raise ValueError(f"data_range must be positive, got {data_range}.")

    image = np.squeeze(np.asarray(image, dtype=np.float64))

    return np.clip(image / data_range, 0.0, 1.0)


def _phase_congruency(image: np.ndarray) -> np.ndarray:
    gradient = _gradient_magnitude(image)
    grad_y, grad_x = np.gradient(image)
    grad_yy, _ = np.gradient(grad_y)
    _, grad_xx = np.gradient(grad_x)
    curvature = np.abs(grad_xx + grad_yy)
    feature_energy = gradient + 0.5 * curvature
    max_energy = float(np.max(feature_energy))

    if max_energy <= np.finfo(np.float64).eps:
        return np.zeros_like(image, dtype=np.float64)

    return feature_energy / max_energy


def _gradient_magnitude(image: np.ndarray) -> np.ndarray:
    grad_y, grad_x = np.gradient(image)

    return np.hypot(grad_x, grad_y)
