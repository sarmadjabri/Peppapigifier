"""Command-line interface for :mod:`pixel_peppa`."""

from __future__ import annotations

import argparse
from pathlib import Path

from .main import BuildConfig, build_portrait


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rearrange a face photograph into a Peppa-style side-profile portrait."
    )
    parser.add_argument("--input", required=True, type=Path, help="Face photograph to process.")
    parser.add_argument("--output", required=True, type=Path, help="Final PNG path.")
    parser.add_argument("--size", type=int, default=512, help="Square processing size (minimum 64).")
    parser.add_argument("--mode", choices=("strict", "relaxed"), default="strict")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic pair-swap seed.")
    parser.add_argument("--crop", default="auto", help="auto, center, or normalized x1,y1,x2,y2.")
    parser.add_argument("--iterations", type=int, default=12_000, help="Local same-role pair-swap attempts.")
    parser.add_argument("--coherence-chunk", type=int, default=256, help="Pixels per Morton-order layout chunk.")
    parser.add_argument("--device", choices=("auto", "cpu"), default="auto", help="Accepted for reproducibility; implementation uses CPU NumPy.")
    parser.add_argument("--optimizer", choices=("hierarchical-swap",), default="hierarchical-swap")
    parser.add_argument("--save-debug", type=Path, default=None, help="Directory for guide, masks, checkpoints, and JSON metrics.")
    parser.add_argument("--checkpoint-every", type=int, default=0, help="Save an index-permutation checkpoint every N attempts.")
    parser.add_argument("--resume", type=Path, default=None, help="Resume pair-swap refinement from a compatible checkpoint.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = BuildConfig(
        size=args.size,
        mode=args.mode,
        seed=args.seed,
        crop=args.crop,
        iterations=args.iterations,
        coherence_chunk=args.coherence_chunk,
        checkpoint_every=args.checkpoint_every,
        device=args.device,
    )
    metrics = build_portrait(args.input, args.output, config, args.save_debug, args.resume)
    verification = metrics["strict_permutation"]
    print(f"Saved: {args.output}")
    print(f"Debug: {metrics['debug_directory']}")
    print(f"Strict RGB multiset valid: {verification['valid']}")
    print(f"Runtime: {metrics['runtime_seconds']:.2f}s")
