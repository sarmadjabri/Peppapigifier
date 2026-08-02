"""Procedural side-profile Peppa-style semantic target construction."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

from .masks import ROLE_ID, ROLE_NAMES, TargetMasks, assert_complete_masks


def _points(points: Iterable[tuple[float, float]], size: int) -> list[tuple[int, int]]:
    return [(round(x * (size - 1)), round(y * (size - 1))) for x, y in points]


def _box(values: tuple[float, float, float, float], size: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = values
    return tuple(round(value * (size - 1)) for value in (x1, y1, x2, y2))  # type: ignore[return-value]


def _line(draw: ImageDraw.ImageDraw, points: Iterable[tuple[float, float]], size: int, role: str, width: int) -> None:
    draw.line(_points(points, size), fill=ROLE_ID[role], width=max(1, width), joint="curve")


def build_side_profile_masks(size: int) -> TargetMasks:
    """Create a left-body/right-snout Peppa-style profile with all named roles.

    The construction is intentionally semantic rather than a fixed cartoon RGB
    image. Every canvas coordinate receives exactly one role label, while dark
    details are drawn over the larger forms as separate masks.
    """
    if size < 64:
        raise ValueError("Target size must be at least 64 pixels.")
    labels_image = Image.new("L", (size, size), ROLE_ID["sky"])
    draw = ImageDraw.Draw(labels_image)
    outline = max(2, round(size * 0.014))
    detail = max(2, round(size * 0.018))

    # Secondary background and lower body first establish a readable full-body pose.
    draw.rectangle(_box((0.0, 0.82, 1.0, 1.0), size), fill=ROLE_ID["ground"])

    # Legs and shoes are visible below the dress rather than implied by an oval.
    for x in (0.39, 0.61):
        _line(draw, ((x, 0.77), (x - 0.01, 0.91)), size, "outline", detail + outline)
        _line(draw, ((x, 0.77), (x - 0.01, 0.91)), size, "legs", detail)
    for box in ((0.29, 0.88, 0.43, 0.95), (0.53, 0.88, 0.68, 0.95)):
        draw.ellipse(_box(box, size), fill=ROLE_ID["shoes"], outline=ROLE_ID["outline"], width=outline)

    dress = ((0.23, 0.61), (0.68, 0.61), (0.79, 0.84), (0.16, 0.84))
    draw.polygon(_points(dress, size), fill=ROLE_ID["dress"])
    _line(draw, (*dress, dress[0]), size, "outline", outline)

    # Ears sit behind the large side head. Two unequal ears make the profile less symmetric.
    for box in ((0.26, 0.075, 0.43, 0.26), (0.48, 0.055, 0.66, 0.245)):
        draw.ellipse(_box(box, size), fill=ROLE_ID["ears"], outline=ROLE_ID["outline"], width=outline)

    # Large head plus an intentionally protruding right-facing snout.
    draw.ellipse(_box((0.145, 0.16, 0.76, 0.695), size), fill=ROLE_ID["head"], outline=ROLE_ID["outline"], width=outline)
    draw.ellipse(_box((0.61, 0.315, 0.945, 0.57), size), fill=ROLE_ID["snout"], outline=ROLE_ID["outline"], width=outline)

    # Arm extends from the dress so the silhouette has a clear body/limb separation.
    _line(draw, ((0.69, 0.66), (0.84, 0.73), (0.89, 0.69)), size, "outline", detail + outline)
    _line(draw, ((0.69, 0.66), (0.84, 0.73), (0.89, 0.69)), size, "arms", detail)

    # Face: cheek, eyes, pupils, nostrils, and smile all remain distinct semantics.
    draw.ellipse(_box((0.50, 0.47, 0.61, 0.58), size), fill=ROLE_ID["cheek"])
    for box, pupil in (
        ((0.48, 0.205, 0.60, 0.365), (0.535, 0.258, 0.575, 0.315)),
        ((0.635, 0.205, 0.75, 0.36), (0.678, 0.253, 0.718, 0.31)),
    ):
        draw.ellipse(_box(box, size), fill=ROLE_ID["eyes"], outline=ROLE_ID["outline"], width=max(1, outline // 2))
        draw.ellipse(_box(pupil, size), fill=ROLE_ID["pupils"])
    for box in ((0.773, 0.39, 0.812, 0.435), (0.855, 0.405, 0.894, 0.45)):
        draw.ellipse(_box(box, size), fill=ROLE_ID["nostrils"])
    draw.arc(_box((0.63, 0.45, 0.87, 0.62), size), 18, 157, fill=ROLE_ID["mouth"], width=detail)

    # Hair cap and fringe are deliberately on the forehead, not just a generic dark halo.
    hair = (
        (0.18, 0.31), (0.17, 0.17), (0.28, 0.105), (0.47, 0.10), (0.62, 0.17),
        (0.67, 0.245), (0.60, 0.25), (0.55, 0.33), (0.49, 0.245), (0.42, 0.34),
        (0.35, 0.245), (0.29, 0.335),
    )
    draw.polygon(_points(hair, size), fill=ROLE_ID["hair"])

    # Thick square frames, bridge, and temple make the supplied glasses trait unambiguous.
    glasses_width = max(2, round(size * 0.026))
    for box in ((0.445, 0.19, 0.61, 0.385), (0.605, 0.19, 0.77, 0.385)):
        draw.rectangle(_box(box, size), outline=ROLE_ID["glasses"], width=glasses_width)
    _line(draw, ((0.605, 0.285), (0.61, 0.285)), size, "glasses", glasses_width)
    _line(draw, ((0.77, 0.25), (0.84, 0.27)), size, "glasses", glasses_width)
    _line(draw, ((0.445, 0.255), (0.39, 0.24)), size, "glasses", glasses_width)

    masks = TargetMasks(np.asarray(labels_image, dtype=np.int16).copy())
    assert_complete_masks(masks)
    # Ensure all requested roles remain represented at small but supported output sizes.
    missing = [name for name, count in masks.counts().items() if count == 0]
    if missing:
        raise AssertionError(f"Target construction lost semantic roles: {', '.join(missing)}")
    return masks


def semantic_edge_map(labels: np.ndarray) -> np.ndarray:
    """Return boundaries between adjacent semantic regions."""
    edges = np.zeros(labels.shape, dtype=bool)
    edges[1:] |= labels[1:] != labels[:-1]
    edges[:-1] |= labels[:-1] != labels[1:]
    edges[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    edges[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    return edges


def target_description() -> dict[str, object]:
    """Expose the target's actual geometry choices for manifests and docs."""
    return {
        "style": "procedural side profile facing right",
        "semantic_roles": list(ROLE_NAMES),
        "geometry": "elliptical head and protruding snout, two ears, triangular dress, limbs, dark fringe, rectangular glasses",
    }
