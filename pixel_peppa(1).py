#!/usr/bin/env python3
"""
Rearrange the pixels of a photograph into a procedural Peppa-style pig portrait.

Strict mode changes only pixel positions. It does not recolor pixels after the
input has been cropped and resized, so the output contains exactly the same
multiset of RGB pixels as the processed source image.

Dependencies:
    python -m pip install pillow numpy

Usage:
    python pixel_peppa.py face.webp -o peppa_pixels.png
    python pixel_peppa.py face.webp -o peppa_pixels.png --size 512
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def center_square(image: Image.Image) -> Image.Image:
    """Crop the largest centered square from an image."""
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def make_peppa_template(size: int) -> Image.Image:
    """
    Construct the target arrangement mathematically.

    The dark hair and rectangular glasses make the target resemble the supplied
    face while the head, ears, snout, nostrils, and smile form the pig design.
    """
    image = Image.new("RGB", (size, size), (245, 245, 245))
    draw = ImageDraw.Draw(image)

    scale = size / 384.0

    def box(values: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return tuple(round(value * scale) for value in values)

    def point(values: tuple[int, int]) -> tuple[int, int]:
        return tuple(round(value * scale) for value in values)

    outline_width = max(3, round(4 * scale))
    glasses_width = max(4, round(6 * scale))

    pink = (242, 150, 175)
    light_pink = (249, 170, 190)
    outline = (130, 55, 80)
    dark = (30, 25, 25)
    hair = (45, 30, 28)

    # Ears.
    draw.ellipse(box((72, 38, 150, 140)), fill=pink, outline=outline, width=outline_width)
    draw.ellipse(box((234, 38, 312, 140)), fill=pink, outline=outline, width=outline_width)

    # Head and snout.
    draw.ellipse(box((60, 72, 324, 344)), fill=pink, outline=outline, width=outline_width)
    draw.ellipse(box((105, 205, 279, 305)), fill=light_pink, outline=outline, width=outline_width)

    # Nostrils.
    nostril_radius = max(3, round(6 * scale))
    for x in (160, 224):
        cx, cy = point((x, 246))
        draw.ellipse(
            (cx - nostril_radius, cy - nostril_radius,
             cx + nostril_radius, cy + nostril_radius),
            fill=(105, 45, 65),
        )

    # Eyes.
    for center_x in (150, 238):
        draw.ellipse(
            box((center_x - 35, 132, center_x + 35, 204)),
            fill=(255, 255, 255),
            outline=(80, 50, 55),
            width=max(2, round(3 * scale)),
        )
        draw.ellipse(
            box((center_x - 10, 156, center_x + 10, 180)),
            fill=dark,
        )

    # Glasses.
    radius = max(8, round(20 * scale))
    draw.rounded_rectangle(
        box((103, 123, 197, 211)),
        radius=radius,
        outline=(20, 20, 20),
        width=glasses_width,
    )
    draw.rounded_rectangle(
        box((191, 123, 285, 211)),
        radius=radius,
        outline=(20, 20, 20),
        width=glasses_width,
    )
    draw.line((point((197, 162)), point((191, 162))), fill=(20, 20, 20), width=glasses_width)
    draw.line((point((103, 154)), point((72, 148))), fill=(20, 20, 20), width=glasses_width)
    draw.line((point((285, 154)), point((316, 148))), fill=(20, 20, 20), width=glasses_width)

    # Smile.
    draw.arc(
        box((135, 270, 250, 338)),
        start=15,
        end=165,
        fill=(95, 35, 55),
        width=max(4, round(5 * scale)),
    )

    # Hair cap and bangs.
    draw.pieslice(box((65, -30, 319, 170)), 180, 360, fill=hair)
    bang_points = [
        point(p)
        for p in (
            (78, 68), (112, 118), (135, 73), (160, 123), (188, 70),
            (214, 120), (242, 75), (272, 116), (307, 69),
            (319, 22), (65, 22),
        )
    ]
    draw.polygon(bang_points, fill=hair)

    return image


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 array to CIE Lab using a D65 white point."""
    values = rgb.astype(np.float32) / 255.0
    values = np.where(
        values > 0.04045,
        ((values + 0.055) / 1.055) ** 2.4,
        values / 12.92,
    )

    rgb_to_xyz = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )

    xyz = values @ rgb_to_xyz.T
    xyz /= np.array([0.95047, 1.0, 1.08883], dtype=np.float32)

    epsilon = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    transformed = np.where(
        xyz > epsilon,
        np.cbrt(xyz),
        (kappa * xyz + 16.0) / 116.0,
    )

    lightness = 116.0 * transformed[..., 1] - 16.0
    a_channel = 500.0 * (transformed[..., 0] - transformed[..., 1])
    b_channel = 200.0 * (transformed[..., 1] - transformed[..., 2])

    return np.stack((lightness, a_channel, b_channel), axis=-1).astype(np.float32)


def rearrange_pixels(
    source_rgb: np.ndarray,
    target_rgb: np.ndarray,
    leaf_size: int = 32,
) -> np.ndarray:
    """
    Approximate a one-to-one optimal-transport assignment.

    Each recursive node chooses the Lab axis with the greatest combined
    variance. Source pixels and target positions are sorted along that axis,
    split at the median, and matched recursively. The result is a permutation:
    every source pixel is used exactly once.
    """
    if source_rgb.shape != target_rgb.shape:
        raise ValueError("Source and target arrays must have identical shapes.")

    height, width, channels = source_rgb.shape
    if channels != 3:
        raise ValueError("Expected RGB images with exactly three channels.")

    pixel_count = height * width
    source_features = rgb_to_lab(source_rgb).reshape(pixel_count, 3)
    target_features = rgb_to_lab(target_rgb).reshape(pixel_count, 3)

    source_indices = np.arange(pixel_count, dtype=np.int32)
    target_indices = np.arange(pixel_count, dtype=np.int32)
    target_to_source = np.empty(pixel_count, dtype=np.int32)

    stack: list[tuple[np.ndarray, np.ndarray]] = [
        (source_indices, target_indices)
    ]

    while stack:
        current_source, current_target = stack.pop()
        count = current_source.size

        source_subset = source_features[current_source]
        target_subset = target_features[current_target]

        combined_variance = (
            np.var(target_subset, axis=0)
            + 0.35 * np.var(source_subset, axis=0)
        )
        axis = int(np.argmax(combined_variance))

        sorted_source = current_source[
            np.argsort(source_subset[:, axis], kind="stable")
        ]
        sorted_target = current_target[
            np.argsort(target_subset[:, axis], kind="stable")
        ]

        if count <= leaf_size:
            target_to_source[sorted_target] = sorted_source
            continue

        midpoint = count // 2
        stack.append((sorted_source[:midpoint], sorted_target[:midpoint]))
        stack.append((sorted_source[midpoint:], sorted_target[midpoint:]))

    source_flat = source_rgb.reshape(pixel_count, 3)
    return source_flat[target_to_source].reshape(height, width, 3)


def packed_rgb_pixels(rgb: np.ndarray) -> np.ndarray:
    """Pack RGB triplets into uint32 values for exact multiset verification."""
    values = rgb.astype(np.uint32)
    return (
        (values[..., 0] << 16)
        | (values[..., 1] << 8)
        | values[..., 2]
    ).reshape(-1)


def verify_permutation(source: np.ndarray, output: np.ndarray) -> bool:
    """Confirm that output contains exactly the same RGB pixels as source."""
    return np.array_equal(
        np.sort(packed_rgb_pixels(source)),
        np.sort(packed_rgb_pixels(output)),
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rearrange a face photograph's pixels into a pig portrait."
    )
    parser.add_argument("input", type=Path, help="Input photograph")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("peppa_pixels.png"),
        help="Output PNG path",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=384,
        help="Square output size in pixels; 256-768 is practical",
    )
    parser.add_argument(
        "--leaf-size",
        type=int,
        default=32,
        help="Recursive matching leaf size; lower is slower but more exact",
    )
    parser.add_argument(
        "--save-template",
        type=Path,
        default=None,
        help="Optionally save the procedural target template",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    if args.size < 64:
        raise ValueError("--size must be at least 64.")
    if args.leaf_size < 1:
        raise ValueError("--leaf-size must be at least 1.")

    with Image.open(args.input) as opened:
        source_image = center_square(opened.convert("RGB")).resize(
            (args.size, args.size),
            Image.Resampling.LANCZOS,
        )

    target_image = make_peppa_template(args.size)

    source_array = np.asarray(source_image, dtype=np.uint8)
    target_array = np.asarray(target_image, dtype=np.uint8)
    output_array = rearrange_pixels(
        source_array,
        target_array,
        leaf_size=args.leaf_size,
    )

    if not verify_permutation(source_array, output_array):
        raise RuntimeError("Internal error: output is not a true pixel permutation.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output_array, mode="RGB").save(args.output)

    if args.save_template is not None:
        args.save_template.parent.mkdir(parents=True, exist_ok=True)
        target_image.save(args.save_template)

    print(f"Saved: {args.output}")
    print("Verified: every processed source pixel appears exactly once.")


if __name__ == "__main__":
    main()
