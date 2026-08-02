"""End-to-end build orchestration for strict and explicitly relaxed runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from .assignment import (
    adaptive_guide,
    assert_index_permutation,
    allocate_regions,
    build_initial_assignment,
    render_assignment,
)
from .color import rgb_to_lab
from .io import load_processed_source, save_json, save_rgb
from .metrics import collect_metrics, make_edge_comparison
from .optimization import local_swap_refine
from .source_analysis import analyze_source
from .target import build_side_profile_masks, target_description
from .verify import verify_permutation_details


@dataclass(frozen=True)
class BuildConfig:
    """Explicit configuration for a reproducible portrait build."""

    size: int = 512
    mode: str = "strict"
    seed: int = 42
    crop: str = "auto"
    iterations: int = 12_000
    coherence_chunk: int = 256
    checkpoint_every: int = 0
    device: str = "auto"


def _digest(array: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _save_checkpoint(path: Path, assignment: np.ndarray, source_digest: str, target_digest: str, attempt: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        assignment=np.asarray(assignment, dtype=np.int32),
        source_sha256=np.array(source_digest),
        target_sha256=np.array(target_digest),
        completed_attempt=np.array(attempt, dtype=np.int64),
    )


def _load_checkpoint(path: Path, pixel_count: int, source_digest: str, target_digest: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {path}")
    with np.load(path, allow_pickle=False) as data:
        saved_source = str(data["source_sha256"].item())
        saved_target = str(data["target_sha256"].item())
        assignment = np.asarray(data["assignment"], dtype=np.int32)
    if saved_source != source_digest:
        raise ValueError("Checkpoint was made from a different processed source image.")
    if saved_target != target_digest:
        raise ValueError("Checkpoint target masks differ from this run's target.")
    assert_index_permutation(assignment, pixel_count)
    return assignment


def build_portrait(
    input_path: Path,
    output_path: Path,
    config: BuildConfig = BuildConfig(),
    debug_dir: Path | None = None,
    resume: Path | None = None,
) -> dict[str, Any]:
    """Build a strict source-pixel permutation or clearly labeled relaxed guide.

    In strict mode the only final-image materialization is
    ``source_flat[target_to_source]``. All color-derived target assets are
    diagnostic guides; they cannot enter the strict output path.
    """
    if config.mode not in {"strict", "relaxed"}:
        raise ValueError("mode must be 'strict' or 'relaxed'.")
    if config.device not in {"auto", "cpu"}:
        raise ValueError("This NumPy implementation supports --device auto or cpu only.")
    start = perf_counter()
    source = load_processed_source(input_path, config.size, config.crop)
    masks = build_side_profile_masks(config.size)
    analysis = analyze_source(source)
    allocation = allocate_regions(analysis, masks)
    guide = adaptive_guide(masks.labels, allocation.anchors_rgb)
    source_digest = _digest(source)
    target_digest = _digest(masks.labels)

    if resume is None:
        initial_assignment = build_initial_assignment(
            analysis, masks, allocation, guide, coherence_chunk=config.coherence_chunk
        )
    else:
        initial_assignment = _load_checkpoint(resume, source.size // 3, source_digest, target_digest)
    initial_output = render_assignment(source, initial_assignment)

    debug_root = debug_dir or output_path.parent / f"{output_path.stem}_debug"
    debug_root.mkdir(parents=True, exist_ok=True)
    save_rgb(debug_root / "processed_source.png", source)
    save_rgb(debug_root / "target_semantic_guide.png", guide)
    save_rgb(debug_root / "target_masks.png", masks.visualization())
    save_rgb(debug_root / "initial_assignment.png", initial_output)

    def checkpoint_callback(attempt: int, assignment: np.ndarray) -> None:
        _save_checkpoint(
            debug_root / "checkpoints" / f"assignment_{attempt:08d}.npz",
            assignment,
            source_digest,
            target_digest,
            attempt,
        )

    final_assignment, optimization = local_swap_refine(
        initial_assignment,
        analysis.flat_lab,
        rgb_to_lab(guide).reshape(-1, 3),
        masks.labels,
        seed=config.seed,
        iterations=config.iterations,
        checkpoint_every=config.checkpoint_every,
        checkpoint_callback=checkpoint_callback if config.checkpoint_every else None,
    )
    strict_candidate = render_assignment(source, final_assignment)
    if config.mode == "strict":
        output = strict_candidate
    else:
        # This is intentionally not a permutation. It is useful only as an
        # explicit semantic-guide preview and is labelled in its manifest.
        output = guide
    verification = verify_permutation_details(source, output)
    if config.mode == "strict" and not verification.valid:
        raise RuntimeError("Strict output failed exact RGB multiset verification.")

    save_rgb(output_path, output)
    save_rgb(debug_root / "final_strict_candidate.png", strict_candidate)
    save_rgb(debug_root / "final_output.png", output)
    save_rgb(debug_root / "edge_comparison.png", make_edge_comparison(output, masks))
    elapsed = perf_counter() - start
    metrics = collect_metrics(
        source,
        output,
        guide,
        masks,
        verification,
        allocation.mean_suitability,
        elapsed,
        config.seed,
        config.mode,
        {
            "attempted_swaps": optimization.attempted_swaps,
            "accepted_swaps": optimization.accepted_swaps,
            "initial_energy": optimization.initial_energy,
            "final_energy": optimization.final_energy,
            "coherence_chunk_pixels": config.coherence_chunk,
        },
    )
    metrics["processed_source_sha256"] = source_digest
    metrics["target_mask_sha256"] = target_digest
    metrics["debug_directory"] = str(debug_root)
    metrics["device_used"] = "cpu"
    save_json(debug_root / "metrics.json", metrics)
    save_json(
        debug_root / "manifest.json",
        {
            "config": asdict(config),
            "target": target_description(),
            "strict_contract": (
                "In strict mode the final PNG is indexed only from the processed source array; "
                "the verification report compares exact packed-RGB frequency multisets."
            ),
            "algorithm": (
                "Priority exact-capacity role allocation, Morton-order coherence chunks with "
                "within-chunk lightness matching, then same-role deterministic local pair swaps."
            ),
            "relaxed_mode": (
                "Relaxed mode writes the source-derived semantic guide instead of the strict "
                "candidate, so it may contain generated colors and is never called strict."
            ) if config.mode == "relaxed" else None,
            "checkpoint_resume": "Checkpoints store only a valid source-index permutation plus source/target hashes.",
        },
    )
    return metrics
