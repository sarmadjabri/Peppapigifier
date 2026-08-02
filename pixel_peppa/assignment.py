"""Exact-capacity semantic allocation and spatially coherent index layout."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color import luminance
from .masks import ROLE_ID, ROLE_NAMES, TargetMasks
from .source_analysis import SourceAnalysis


# Feature roles are allocated first, while their preferred dark/bright pixels
# are still available. This is a deterministic quota allocator, not a claim of
# globally optimal min-cost flow.
ALLOCATION_PRIORITY: tuple[str, ...] = (
    "glasses", "pupils", "nostrils", "mouth", "outline", "hair", "shoes",
    "eyes", "cheek", "snout", "head", "ears", "dress", "arms", "legs",
    "ground", "sky",
)


@dataclass(frozen=True)
class RegionAllocation:
    """Disjoint source-index pools with capacities exactly matching target roles."""

    pools: dict[str, np.ndarray]
    anchors_rgb: dict[str, np.ndarray]
    mean_suitability: dict[str, float]

    def counts(self) -> dict[str, int]:
        return {role: int(indices.size) for role, indices in self.pools.items()}


def _best_exact_indices(candidates: np.ndarray, scores: np.ndarray, count: int) -> np.ndarray:
    """Take exactly ``count`` candidates, breaking score ties by source index."""
    if count < 0 or count > candidates.size:
        raise ValueError("Invalid exact allocation capacity.")
    if count == candidates.size:
        return candidates
    # lexsort's final key is primary: descending score, then stable source index.
    order = np.lexsort((candidates, -scores[candidates]))
    return candidates[order[:count]]


def allocate_regions(analysis: SourceAnalysis, masks: TargetMasks) -> RegionAllocation:
    """Allocate every source pixel to one semantic role with an exact quota.

    Allocation is deliberately greedy in feature-priority order. It makes the
    scarce dark/bright pixels visible in high-value features first, then assigns
    all remaining source pixels to the large background roles. It never removes
    pixels from the eventual output: the pools form a partition of source index
    space.
    """
    labels = masks.labels.reshape(-1)
    total = labels.size
    if total != analysis.pixel_count:
        raise ValueError("Target and processed source must have equal pixel counts.")
    available = np.ones(total, dtype=bool)
    pools: dict[str, np.ndarray] = {}
    mean_suitability: dict[str, float] = {}
    for role in ALLOCATION_PRIORITY:
        capacity = int(np.count_nonzero(labels == ROLE_ID[role]))
        candidates = np.flatnonzero(available)
        chosen = _best_exact_indices(candidates, analysis.scores[role], capacity)
        available[chosen] = False
        pools[role] = chosen.astype(np.int32, copy=False)
        mean_suitability[role] = float(analysis.scores[role][chosen].mean()) if chosen.size else 0.0
    if available.any() or sum(indices.size for indices in pools.values()) != total:
        raise AssertionError("Region allocation did not consume every source pixel exactly once.")
    rgb_flat = analysis.rgb.reshape(-1, 3)
    anchors = {
        role: np.median(rgb_flat[indices], axis=0).astype(np.uint8)
        for role, indices in pools.items()
    }
    return RegionAllocation(pools=pools, anchors_rgb=anchors, mean_suitability=mean_suitability)


def _morton_codes(height: int, width: int) -> np.ndarray:
    """Return 20-bit Morton/Z-order codes for a complete image grid."""
    y, x = np.indices((height, width), dtype=np.uint32)
    x = x * 1023 // max(width - 1, 1)
    y = y * 1023 // max(height - 1, 1)

    def spread(values: np.ndarray) -> np.ndarray:
        values = values & np.uint32(0x0000FFFF)
        values = (values | (values << 8)) & np.uint32(0x00FF00FF)
        values = (values | (values << 4)) & np.uint32(0x0F0F0F0F)
        values = (values | (values << 2)) & np.uint32(0x33333333)
        values = (values | (values << 1)) & np.uint32(0x55555555)
        return values

    return (spread(x) | (spread(y) << 1)).reshape(-1)


def adaptive_guide(labels: np.ndarray, anchors_rgb: dict[str, np.ndarray]) -> np.ndarray:
    """Render a source-palette-derived guide used only to steer assignments.

    The guide provides a subtle desired brightness field. It is a diagnostic and
    optimizer reference, never a strict output image.
    """
    height, width = labels.shape
    palette = np.zeros((len(ROLE_NAMES), 3), dtype=np.float32)
    for role, role_id in ROLE_ID.items():
        palette[role_id] = anchors_rgb[role]
    guide = palette[labels]
    y, x = np.indices((height, width), dtype=np.float32)
    x /= max(width - 1, 1)
    y /= max(height - 1, 1)
    shade = np.ones((height, width), dtype=np.float32)
    skin_ids = [ROLE_ID[name] for name in ("head", "snout", "ears", "arms", "legs", "cheek")]
    skin = np.isin(labels, skin_ids)
    shade[skin] = 0.93 + 0.12 * (1.0 - y[skin]) + 0.025 * x[skin]
    shade[labels == ROLE_ID["dress"]] = 0.88 + 0.10 * (1.0 - y[labels == ROLE_ID["dress"]])
    shade[labels == ROLE_ID["sky"]] = 0.93 + 0.12 * (1.0 - y[labels == ROLE_ID["sky"]])
    shade[labels == ROLE_ID["ground"]] = 0.88 + 0.08 * y[labels == ROLE_ID["ground"]]
    return np.clip(guide * shade[..., None], 0, 255).astype(np.uint8)


def build_initial_assignment(
    analysis: SourceAnalysis,
    masks: TargetMasks,
    allocation: RegionAllocation,
    guide_rgb: np.ndarray,
    coherence_chunk: int = 256,
) -> np.ndarray:
    """Build a valid target-position → source-index permutation.

    Within each semantic role, source pixels are ordered by their original
    Morton coordinate, target pixels by target Morton coordinate, then paired
    in small equal-capacity chunks. Each chunk is lightness-sorted against the
    source-derived guide. Thus nearby source coordinates stay nearby in the
    target at coarse scale while the role's small tonal variation remains
    ordered instead of speckled.
    """
    if coherence_chunk < 8:
        raise ValueError("coherence_chunk must be at least 8 pixels.")
    height, width = masks.labels.shape
    labels = masks.labels.reshape(-1)
    guide_luma = luminance(guide_rgb).reshape(-1)
    source_luma = analysis.luma.reshape(-1)
    morton = _morton_codes(height, width)
    target_to_source = np.full(labels.size, -1, dtype=np.int32)

    for role in ROLE_NAMES:
        source_pool = allocation.pools[role]
        target_positions = np.flatnonzero(labels == ROLE_ID[role]).astype(np.int32)
        if source_pool.size != target_positions.size:
            raise AssertionError(f"Capacity mismatch for role {role}.")
        source_order = source_pool[np.argsort(morton[source_pool], kind="stable")]
        target_order = target_positions[np.argsort(morton[target_positions], kind="stable")]
        for start in range(0, target_order.size, coherence_chunk):
            target_chunk = target_order[start:start + coherence_chunk]
            source_chunk = source_order[start:start + coherence_chunk]
            source_sorted = source_chunk[np.argsort(source_luma[source_chunk], kind="stable")]
            target_sorted = target_chunk[np.argsort(guide_luma[target_chunk], kind="stable")]
            target_to_source[target_sorted] = source_sorted
    assert_index_permutation(target_to_source, labels.size)
    return target_to_source


def assert_index_permutation(target_to_source: np.ndarray, pixel_count: int) -> None:
    """Confirm the internal index assignment is a complete permutation."""
    assignment = np.asarray(target_to_source)
    if assignment.ndim != 1 or assignment.size != pixel_count:
        raise ValueError("Assignment has an invalid length.")
    if assignment.min() < 0 or assignment.max() >= pixel_count:
        raise ValueError("Assignment contains an out-of-range source index.")
    if not np.array_equal(np.sort(assignment), np.arange(pixel_count, dtype=assignment.dtype)):
        raise ValueError("Assignment is not one-to-one.")


def render_assignment(source_rgb: np.ndarray, target_to_source: np.ndarray) -> np.ndarray:
    """Materialize an assignment without changing any source RGB values."""
    height, width, channels = source_rgb.shape
    if channels != 3:
        raise ValueError("Expected RGB source image.")
    return source_rgb.reshape(-1, 3)[target_to_source].reshape(height, width, 3)
