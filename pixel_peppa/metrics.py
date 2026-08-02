"""Truthful diagnostics for target structure and strict outputs."""

from __future__ import annotations

from typing import Any

import numpy as np

from .color import gradient_magnitude, luminance, rgb_to_lab
from .masks import ROLE_ID, TargetMasks
from .target import semantic_edge_map
from .verify import PermutationVerification


def _iou(first: np.ndarray, second: np.ndarray) -> float:
    union = np.count_nonzero(first | second)
    return float(np.count_nonzero(first & second) / union) if union else 1.0


def output_edge_map(rgb: np.ndarray) -> np.ndarray:
    """Threshold luminance edges at the image's own 78th percentile."""
    gradient = gradient_magnitude(luminance(rgb))
    threshold = float(np.quantile(gradient, 0.78))
    return gradient > threshold if threshold > 0 else gradient > 0


def adaptive_silhouette_iou(output_rgb: np.ndarray, guide_rgb: np.ndarray, masks: TargetMasks) -> float:
    """Color-threshold foreground IoU against target foreground labels.

    This is not a vision-model score. It reports exactly the implemented
    diagnostic: pixels distant from the guide's two background palette anchors
    are thresholded and compared with non-background semantic target pixels.
    """
    labels = masks.labels
    true_foreground = (labels != ROLE_ID["sky"]) & (labels != ROLE_ID["ground"])
    guide_lab = rgb_to_lab(guide_rgb)
    output_lab = rgb_to_lab(output_rgb)
    background = ~true_foreground
    background_anchor = guide_lab[background].mean(axis=0)
    guide_distance = np.linalg.norm(guide_lab - background_anchor, axis=-1)
    output_distance = np.linalg.norm(output_lab - background_anchor, axis=-1)
    foreground_median = float(np.median(guide_distance[true_foreground]))
    background_median = float(np.median(guide_distance[background]))
    threshold = (foreground_median + background_median) * 0.5
    return _iou(output_distance >= threshold, true_foreground)


def make_edge_comparison(output_rgb: np.ndarray, masks: TargetMasks) -> np.ndarray:
    """Create a debug image: red target boundaries, cyan output luminance edges."""
    result = np.asarray(output_rgb, dtype=np.uint8).copy()
    target_edges = semantic_edge_map(masks.labels)
    image_edges = output_edge_map(output_rgb)
    result[target_edges] = (255, 70, 70)
    result[image_edges] = (55, 230, 230)
    result[target_edges & image_edges] = (255, 238, 70)
    return result


def collect_metrics(
    source_rgb: np.ndarray,
    output_rgb: np.ndarray,
    guide_rgb: np.ndarray,
    masks: TargetMasks,
    verification: PermutationVerification,
    allocation_suitability: dict[str, float],
    elapsed_seconds: float,
    seed: int,
    mode: str,
    optimizer: dict[str, int | float],
) -> dict[str, Any]:
    """Return serializable metrics with names that describe their calculation."""
    guide_lab = rgb_to_lab(guide_rgb)
    output_lab = rgb_to_lab(output_rgb)
    target_edges = semantic_edge_map(masks.labels)
    image_edges = output_edge_map(output_rgb)
    counts = masks.counts()
    return {
        "mode": mode,
        "seed": seed,
        "width": int(output_rgb.shape[1]),
        "height": int(output_rgb.shape[0]),
        "pixel_count": int(output_rgb.shape[0] * output_rgb.shape[1]),
        "strict_permutation": verification.to_dict(),
        "target_mask_counts": counts,
        "target_mask_count_sum": int(sum(counts.values())),
        "target_output_lab_rmse": float(np.sqrt(np.mean((output_lab - guide_lab) ** 2))),
        "semantic_edge_iou": _iou(target_edges, image_edges),
        "adaptive_color_silhouette_iou": adaptive_silhouette_iou(output_rgb, guide_rgb, masks),
        "mean_region_suitability": allocation_suitability,
        "runtime_seconds": float(elapsed_seconds),
        "optimizer": optimizer,
        "source_unique_rgb": verification.source_unique_rgb,
        "output_unique_rgb": verification.output_unique_rgb,
    }
