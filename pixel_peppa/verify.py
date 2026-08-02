"""Exact RGB-multiset validation for strict outputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class PermutationVerification:
    """A concise, serializable result of exact RGB multiset comparison."""

    valid: bool
    source_pixels: int
    output_pixels: int
    source_unique_rgb: int
    output_unique_rgb: int
    missing_pixel_occurrences: int
    unexpected_pixel_occurrences: int

    def to_dict(self) -> dict[str, int | bool]:
        return asdict(self)


def packed_rgb_pixels(rgb: np.ndarray) -> np.ndarray:
    """Pack RGB triplets losslessly into uint32 values."""
    array = np.asarray(rgb)
    if array.ndim < 2 or array.shape[-1] != 3:
        raise ValueError("Expected an array ending in exactly three RGB channels.")
    values = array.astype(np.uint32, copy=False)
    return ((values[..., 0] << 16) | (values[..., 1] << 8) | values[..., 2]).reshape(-1)


def verify_permutation_details(source: np.ndarray, output: np.ndarray) -> PermutationVerification:
    """Exactly compare source and output RGB frequency multisets."""
    source_values = np.sort(packed_rgb_pixels(source))
    output_values = np.sort(packed_rgb_pixels(output))
    same = source_values.size == output_values.size and np.array_equal(source_values, output_values)
    source_unique = int(np.unique(source_values).size)
    output_unique = int(np.unique(output_values).size)
    if same:
        missing = unexpected = 0
    else:
        values, source_counts = np.unique(source_values, return_counts=True)
        output_keys, output_counts = np.unique(output_values, return_counts=True)
        all_values = np.union1d(values, output_keys)
        source_full = np.zeros(all_values.size, dtype=np.int64)
        output_full = np.zeros(all_values.size, dtype=np.int64)
        source_full[np.searchsorted(all_values, values)] = source_counts
        output_full[np.searchsorted(all_values, output_keys)] = output_counts
        missing = int(np.maximum(source_full - output_full, 0).sum())
        unexpected = int(np.maximum(output_full - source_full, 0).sum())
    return PermutationVerification(
        valid=bool(same),
        source_pixels=int(source_values.size),
        output_pixels=int(output_values.size),
        source_unique_rgb=source_unique,
        output_unique_rgb=output_unique,
        missing_pixel_occurrences=missing,
        unexpected_pixel_occurrences=unexpected,
    )


def verify_permutation(source: np.ndarray, output: np.ndarray) -> bool:
    """Return whether *output* is exactly an RGB-pixel permutation of *source*."""
    return verify_permutation_details(source, output).valid
