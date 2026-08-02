import numpy as np
from PIL import Image

from pixel_peppa.assignment import adaptive_guide, allocate_regions, build_initial_assignment, render_assignment
from pixel_peppa.color import rgb_to_lab
from pixel_peppa.main import BuildConfig, build_portrait
from pixel_peppa.optimization import local_swap_refine
from pixel_peppa.source_analysis import analyze_source
from pixel_peppa.target import build_side_profile_masks
from pixel_peppa.verify import verify_permutation


def synthetic_face_like_source(size: int = 96) -> np.ndarray:
    """A deterministic palette fixture with dark, bright, warm, and saturated pixels."""
    y, x = np.indices((size, size))
    rgb = np.empty((size, size, 3), dtype=np.uint8)
    rgb[..., 0] = (45 + (x * 2 + y) % 170).astype(np.uint8)
    rgb[..., 1] = (35 + (x + y * 2) % 155).astype(np.uint8)
    rgb[..., 2] = (30 + (x * 3 + y * 2) % 145).astype(np.uint8)
    rgb[12:34, 20:76] = (20, 19, 22)       # fringe/glasses supply
    rgb[45:76, 26:74] = (207, 139, 117)    # warm face supply
    rgb[40:51, 33:46] = (238, 239, 232)    # bright eye supply
    return rgb


def test_hierarchical_assignment_remains_exact_after_swaps() -> None:
    source = synthetic_face_like_source()
    masks = build_side_profile_masks(source.shape[0])
    analysis = analyze_source(source)
    allocation = allocate_regions(analysis, masks)
    guide = adaptive_guide(masks.labels, allocation.anchors_rgb)
    initial = build_initial_assignment(analysis, masks, allocation, guide, coherence_chunk=64)
    refined, result = local_swap_refine(
        initial,
        analysis.flat_lab,
        rgb_to_lab(guide).reshape(-1, 3),
        masks.labels,
        seed=11,
        iterations=350,
    )
    assert result.attempted_swaps == 350
    assert verify_permutation(source, render_assignment(source, initial))
    assert verify_permutation(source, render_assignment(source, refined))


def test_same_seed_and_configuration_produce_identical_assignment() -> None:
    source = synthetic_face_like_source()
    masks = build_side_profile_masks(source.shape[0])
    analysis = analyze_source(source)
    allocation = allocate_regions(analysis, masks)
    guide = adaptive_guide(masks.labels, allocation.anchors_rgb)
    initial = build_initial_assignment(analysis, masks, allocation, guide, coherence_chunk=64)
    first, _ = local_swap_refine(initial, analysis.flat_lab, rgb_to_lab(guide).reshape(-1, 3), masks.labels, 4, 250)
    second, _ = local_swap_refine(initial, analysis.flat_lab, rgb_to_lab(guide).reshape(-1, 3), masks.labels, 4, 250)
    assert np.array_equal(first, second)


def test_end_to_end_strict_png_is_byte_identical_for_same_seed(tmp_path) -> None:
    source_path = tmp_path / "face.png"
    Image.fromarray(synthetic_face_like_source(), mode="RGB").save(source_path)
    config = BuildConfig(size=96, seed=42, iterations=300, coherence_chunk=64)
    first_path = tmp_path / "first.png"
    second_path = tmp_path / "second.png"
    first_metrics = build_portrait(source_path, first_path, config, tmp_path / "first_debug")
    second_metrics = build_portrait(source_path, second_path, config, tmp_path / "second_debug")
    assert first_metrics["strict_permutation"]["valid"] is True
    assert second_metrics["strict_permutation"]["valid"] is True
    assert first_path.read_bytes() == second_path.read_bytes()
