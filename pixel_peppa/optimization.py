"""Deterministic local pair-swap refinement of a valid assignment."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .assignment import assert_index_permutation


@dataclass(frozen=True)
class OptimizationResult:
    """Summary of local refinement work."""

    attempted_swaps: int
    accepted_swaps: int
    initial_energy: float
    final_energy: float


def _neighbors(position: int, height: int, width: int) -> tuple[int, ...]:
    row, column = divmod(position, width)
    result: list[int] = []
    if row:
        result.append(position - width)
    if row + 1 < height:
        result.append(position + width)
    if column:
        result.append(position - 1)
    if column + 1 < width:
        result.append(position + 1)
    return tuple(result)


def _node_energy(
    position: int,
    assignment: np.ndarray,
    source_lab: np.ndarray,
    guide_lab: np.ndarray,
    labels: np.ndarray,
    height: int,
    width: int,
) -> float:
    """Local objective: guide fit, within-role continuity, target-edge contrast."""
    pixel_lab = source_lab[assignment[position]]
    value = 0.045 * float(np.sum((pixel_lab - guide_lab[position]) ** 2))
    role = labels[position]
    for neighbor in _neighbors(position, height, width):
        other_lab = source_lab[assignment[neighbor]]
        difference = float(np.sum((pixel_lab - other_lab) ** 2))
        if labels[neighbor] == role:
            # Coherent adjacent texture inside a semantic fill.
            value += 0.009 * difference
        else:
            # At a target semantic edge, prefer output contrast similar to the
            # source-derived guide rather than smoothing the silhouette away.
            desired = float(np.sum((guide_lab[position] - guide_lab[neighbor]) ** 2))
            value += 0.0015 * abs(difference - desired)
    return value


def assignment_energy(
    assignment: np.ndarray,
    source_lab: np.ndarray,
    guide_lab: np.ndarray,
    labels: np.ndarray,
    shape: tuple[int, int],
    sample_stride: int = 1,
) -> float:
    """Measure the implemented local objective; larger images may be sampled."""
    height, width = shape
    positions = range(0, assignment.size, max(1, sample_stride))
    total = sum(
        _node_energy(position, assignment, source_lab, guide_lab, labels, height, width)
        for position in positions
    )
    return float(total / max(1, len(range(0, assignment.size, max(1, sample_stride)))))


def local_swap_refine(
    target_to_source: np.ndarray,
    source_lab: np.ndarray,
    guide_lab: np.ndarray,
    labels_2d: np.ndarray,
    seed: int,
    iterations: int,
    checkpoint_every: int = 0,
    checkpoint_callback: Callable[[int, np.ndarray], None] | None = None,
) -> tuple[np.ndarray, OptimizationResult]:
    """Accept energy-reducing same-role swaps while retaining a permutation.

    Restricting swaps to one semantic role preserves all exact region capacities
    as a hard feature constraint. Swapping source indices, rather than RGB
    arrays, also preserves strictness at every intermediate checkpoint.
    """
    if iterations < 0:
        raise ValueError("iterations must be non-negative.")
    height, width = labels_2d.shape
    labels = labels_2d.reshape(-1)
    assignment = np.asarray(target_to_source, dtype=np.int32).copy()
    assert_index_permutation(assignment, assignment.size)
    if source_lab.shape != (assignment.size, 3) or guide_lab.shape != (assignment.size, 3):
        raise ValueError("Source and guide Lab arrays must align with the assignment.")
    groups = [np.flatnonzero(labels == role).astype(np.int32) for role in np.unique(labels)]
    groups = [group for group in groups if group.size >= 2]
    rng = np.random.default_rng(seed)
    stride = max(1, assignment.size // 40_000)
    initial = assignment_energy(assignment, source_lab, guide_lab, labels, (height, width), stride)
    accepted = 0
    for attempt in range(1, iterations + 1):
        group = groups[int(rng.integers(len(groups)))]
        chosen = rng.integers(group.size, size=2)
        if chosen[0] == chosen[1]:
            continue
        first, second = int(group[chosen[0]]), int(group[chosen[1]])
        affected = {first, second, *_neighbors(first, height, width), *_neighbors(second, height, width)}
        before = sum(
            _node_energy(position, assignment, source_lab, guide_lab, labels, height, width)
            for position in affected
        )
        assignment[first], assignment[second] = assignment[second], assignment[first]
        after = sum(
            _node_energy(position, assignment, source_lab, guide_lab, labels, height, width)
            for position in affected
        )
        if after <= before:
            accepted += 1
        else:
            assignment[first], assignment[second] = assignment[second], assignment[first]
        if checkpoint_every and checkpoint_callback is not None and attempt % checkpoint_every == 0:
            checkpoint_callback(attempt, assignment)
    final = assignment_energy(assignment, source_lab, guide_lab, labels, (height, width), stride)
    assert_index_permutation(assignment, assignment.size)
    return assignment, OptimizationResult(
        attempted_swaps=iterations,
        accepted_swaps=accepted,
        initial_energy=initial,
        final_energy=final,
    )
