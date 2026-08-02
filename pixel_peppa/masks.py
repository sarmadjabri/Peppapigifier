"""Semantic mask definitions and visualizations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


ROLE_NAMES: tuple[str, ...] = (
    "sky",
    "ground",
    "head",
    "snout",
    "ears",
    "dress",
    "arms",
    "legs",
    "shoes",
    "eyes",
    "pupils",
    "nostrils",
    "mouth",
    "cheek",
    "outline",
    "glasses",
    "hair",
)
ROLE_ID = {name: index for index, name in enumerate(ROLE_NAMES)}

# These are only a semantic debug palette. Strict output never contains these
# generated colors unless an identical source pixel happens to be selected.
DEBUG_PALETTE = np.array(
    [
        (177, 220, 237),  # sky
        (126, 183, 102),  # ground
        (244, 156, 182),  # head
        (252, 174, 194),  # snout
        (246, 164, 185),  # ears
        (218, 69, 92),    # dress
        (244, 156, 182),  # arms
        (244, 156, 182),  # legs
        (50, 42, 48),     # shoes
        (248, 248, 242),  # eyes
        (25, 25, 30),     # pupils
        (80, 45, 52),     # nostrils
        (118, 49, 65),    # mouth
        (237, 108, 145),  # cheek
        (103, 52, 66),    # outline
        (22, 22, 26),     # glasses
        (54, 37, 39),     # hair
    ],
    dtype=np.uint8,
)


@dataclass(frozen=True)
class TargetMasks:
    """Complete non-overlapping semantic labels for a square target."""

    labels: np.ndarray

    @property
    def size(self) -> int:
        return int(self.labels.shape[0])

    @property
    def pixel_count(self) -> int:
        return int(self.labels.size)

    def counts(self) -> dict[str, int]:
        counts = np.bincount(self.labels.reshape(-1), minlength=len(ROLE_NAMES))
        return {name: int(counts[index]) for index, name in enumerate(ROLE_NAMES)}

    def mask(self, role: str) -> np.ndarray:
        return self.labels == ROLE_ID[role]

    def visualization(self) -> np.ndarray:
        return DEBUG_PALETTE[self.labels]


def assert_complete_masks(masks: TargetMasks) -> None:
    """Validate the label range and the exact H×W semantic partition."""
    labels = masks.labels
    if labels.ndim != 2 or labels.shape[0] != labels.shape[1]:
        raise ValueError("Target masks must be a square 2-D label image.")
    if labels.size == 0 or int(labels.min()) < 0 or int(labels.max()) >= len(ROLE_NAMES):
        raise ValueError("Target masks contain an unknown semantic role.")
    if sum(masks.counts().values()) != labels.size:
        raise AssertionError("Semantic target-mask counts do not sum to H×W.")
