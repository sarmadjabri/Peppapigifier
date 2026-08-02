from pathlib import Path

import pytest

from pixel_peppa.main import BuildConfig, build_portrait


def test_supplied_source_face_strict_integration(tmp_path: Path) -> None:
    source = Path("assets/source_face.webp")
    if not source.is_file():
        pytest.skip("The handoff's supplied assets/source_face.webp is absent from this checkout.")
    output = tmp_path / "strict.png"
    metrics = build_portrait(
        source,
        output,
        BuildConfig(size=128, seed=42, iterations=500, coherence_chunk=96),
        tmp_path / "debug",
    )
    assert output.is_file()
    assert metrics["strict_permutation"]["valid"] is True
    assert metrics["target_mask_count_sum"] == 128 * 128
