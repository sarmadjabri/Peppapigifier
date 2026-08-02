"""Small dependency-free color and image-feature utilities."""

from __future__ import annotations

import numpy as np


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert an uint8 RGB array to CIE Lab (D65), returning float32."""
    values = np.asarray(rgb, dtype=np.float32) / 255.0
    linear = np.where(
        values > 0.04045,
        ((values + 0.055) / 1.055) ** 2.4,
        values / 12.92,
    )
    matrix = np.array(
        [[0.4124564, 0.3575761, 0.1804375],
         [0.2126729, 0.7151522, 0.0721750],
         [0.0193339, 0.1191920, 0.9503041]],
        dtype=np.float32,
    )
    xyz = linear @ matrix.T
    xyz /= np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f_xyz = np.where(xyz > epsilon, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)
    return np.stack(
        (
            116.0 * f_xyz[..., 1] - 16.0,
            500.0 * (f_xyz[..., 0] - f_xyz[..., 1]),
            200.0 * (f_xyz[..., 1] - f_xyz[..., 2]),
        ),
        axis=-1,
    ).astype(np.float32)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Return gamma-space relative luminance in the 0..1 range."""
    values = np.asarray(rgb, dtype=np.float32) / 255.0
    return values[..., 0] * 0.2126 + values[..., 1] * 0.7152 + values[..., 2] * 0.0722


def saturation(rgb: np.ndarray) -> np.ndarray:
    """Return HSV saturation without a dependency on a vision package."""
    values = np.asarray(rgb, dtype=np.float32) / 255.0
    maximum = values.max(axis=-1)
    minimum = values.min(axis=-1)
    return np.divide(maximum - minimum, maximum, out=np.zeros_like(maximum), where=maximum > 0)


def gradient_magnitude(values: np.ndarray) -> np.ndarray:
    """Compute a simple deterministic central-difference gradient magnitude."""
    image = np.asarray(values, dtype=np.float32)
    vertical = np.zeros_like(image)
    horizontal = np.zeros_like(image)
    vertical[1:-1] = (image[2:] - image[:-2]) * 0.5
    horizontal[:, 1:-1] = (image[:, 2:] - image[:, :-2]) * 0.5
    return np.hypot(vertical, horizontal)


def robust_unit(values: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    """Map values to 0..1 using deterministic robust percentiles."""
    lower, upper = np.percentile(values, [low, high])
    if upper <= lower:
        return np.full_like(values, 0.5, dtype=np.float32)
    return np.clip((values - lower) / (upper - lower), 0.0, 1.0).astype(np.float32)
