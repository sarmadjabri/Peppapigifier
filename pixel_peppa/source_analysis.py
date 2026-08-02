"""Source-palette measurements and soft semantic-role suitability scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color import gradient_magnitude, luminance, rgb_to_lab, robust_unit, saturation
from .masks import ROLE_NAMES


@dataclass(frozen=True)
class SourceAnalysis:
    """Features calculated only from the processed source pixels."""

    rgb: np.ndarray
    lab: np.ndarray
    luma: np.ndarray
    saturation: np.ndarray
    gradient: np.ndarray
    warmth: np.ndarray
    scores: dict[str, np.ndarray]
    quantiles: dict[str, list[float]]

    @property
    def flat_lab(self) -> np.ndarray:
        return self.lab.reshape(-1, 3)

    @property
    def pixel_count(self) -> int:
        return int(self.luma.size)


def analyze_source(source_rgb: np.ndarray) -> SourceAnalysis:
    """Compute robust role scores without discarding any source pixel.

    Scores are only preferences for exact-capacity allocation; a low-scoring
    pixel remains available and is always assigned somewhere eventually.
    """
    rgb = np.asarray(source_rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] != rgb.shape[1]:
        raise ValueError("Source analysis requires a square H×W×3 RGB image.")
    lab = rgb_to_lab(rgb)
    luma_image = luminance(rgb)
    saturation_image = saturation(rgb)
    gradient = gradient_magnitude(luma_image)
    luma_unit = robust_unit(luma_image)
    sat_unit = robust_unit(saturation_image)
    gradient_unit = robust_unit(gradient)
    # Positive Lab a and b tend to correspond to red/yellow warm skin tones.
    warmth_raw = lab[..., 1] * 0.68 + lab[..., 2] * 0.32
    warmth = robust_unit(warmth_raw)
    midtone = 1.0 - np.abs(luma_unit - 0.58) / 0.58
    dark = 1.0 - luma_unit
    neutral = 1.0 - sat_unit

    role_scores: dict[str, np.ndarray] = {
        "glasses": 0.70 * dark + 0.20 * neutral + 0.10 * gradient_unit,
        "hair": 0.78 * dark + 0.12 * warmth + 0.10 * gradient_unit,
        "outline": 0.74 * dark + 0.16 * gradient_unit + 0.10 * sat_unit,
        "pupils": 0.90 * dark + 0.10 * neutral,
        "nostrils": 0.80 * dark + 0.20 * warmth,
        "mouth": 0.62 * dark + 0.28 * warmth + 0.10 * sat_unit,
        "shoes": 0.82 * dark + 0.18 * neutral,
        "eyes": 0.78 * luma_unit + 0.22 * neutral,
        "head": 0.55 * warmth + 0.30 * midtone + 0.15 * sat_unit,
        "snout": 0.60 * warmth + 0.25 * midtone + 0.15 * sat_unit,
        "ears": 0.55 * warmth + 0.30 * midtone + 0.15 * sat_unit,
        "cheek": 0.50 * warmth + 0.35 * sat_unit + 0.15 * midtone,
        "dress": 0.45 * sat_unit + 0.35 * warmth + 0.20 * midtone,
        "arms": 0.52 * warmth + 0.33 * midtone + 0.15 * sat_unit,
        "legs": 0.50 * warmth + 0.35 * midtone + 0.15 * sat_unit,
        "ground": 0.38 * sat_unit + 0.32 * (1.0 - luma_unit) + 0.30 * warmth,
        "sky": 0.48 * luma_unit + 0.28 * neutral + 0.24 * (1.0 - warmth),
    }
    # Keep this check close to the score declaration so future semantic roles
    # cannot accidentally bypass source-derived allocation.
    if set(role_scores) != set(ROLE_NAMES):
        raise AssertionError("Every semantic target role must have a source score.")
    quantiles = {
        "luminance": [float(value) for value in np.quantile(luma_image, [0.02, 0.1, 0.5, 0.9, 0.98])],
        "saturation": [float(value) for value in np.quantile(saturation_image, [0.02, 0.1, 0.5, 0.9, 0.98])],
        "Lab_L": [float(value) for value in np.quantile(lab[..., 0], [0.02, 0.5, 0.98])],
        "warmth": [float(value) for value in np.quantile(warmth, [0.02, 0.5, 0.98])],
    }
    return SourceAnalysis(
        rgb=rgb,
        lab=lab,
        luma=luma_image,
        saturation=saturation_image,
        gradient=gradient,
        warmth=warmth,
        scores={name: score.reshape(-1).astype(np.float32) for name, score in role_scores.items()},
        quantiles=quantiles,
    )
