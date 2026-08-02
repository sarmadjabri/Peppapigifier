"""Image loading, deterministic preprocessing, and safe artifact writing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def parse_crop(crop: str) -> tuple[str, tuple[float, float, float, float] | None]:
    """Parse ``auto``, ``center``, or normalized ``x1,y1,x2,y2`` crop syntax."""
    if crop in {"auto", "center"}:
        return crop, None
    try:
        bounds = tuple(float(value.strip()) for value in crop.split(","))
    except ValueError as error:
        raise ValueError("--crop must be auto, center, or x1,y1,x2,y2.") from error
    if len(bounds) != 4 or not (0.0 <= bounds[0] < bounds[2] <= 1.0 and 0.0 <= bounds[1] < bounds[3] <= 1.0):
        raise ValueError("Manual crop coordinates must be normalized and satisfy 0 <= x1 < x2 <= 1.")
    return "manual", bounds  # type: ignore[return-value]


def _center_square(image: Image.Image) -> Image.Image:
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def load_processed_source(path: Path, size: int, crop: str = "auto") -> np.ndarray:
    """Orient, crop, and resize an input image; this defines the strict source."""
    if not path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {path}")
    if size < 64:
        raise ValueError("--size must be at least 64.")
    crop_kind, bounds = parse_crop(crop)
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        if crop_kind == "manual" and bounds is not None:
            width, height = image.size
            x1, y1, x2, y2 = bounds
            image = image.crop((round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)))
            image = _center_square(image)
        else:
            # "auto" deliberately has the same deterministic fallback as center.
            # No face-detector dependency is required for a valid strict run.
            image = _center_square(image)
        processed = image.resize((size, size), Image.Resampling.LANCZOS)
        return np.asarray(processed, dtype=np.uint8).copy()


def save_rgb(path: Path, rgb: np.ndarray) -> None:
    """Save an RGB uint8 array as PNG, creating its parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB").save(path)


def save_json(path: Path, payload: dict[str, object]) -> None:
    """Write reproducible human-readable JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
