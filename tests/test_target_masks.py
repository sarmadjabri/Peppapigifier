import numpy as np
import pytest

from pixel_peppa.masks import ROLE_NAMES, assert_complete_masks
from pixel_peppa.target import build_side_profile_masks, semantic_edge_map


@pytest.mark.parametrize("size", [64, 128, 257])
def test_target_masks_are_complete_and_all_semantic_roles_exist(size: int) -> None:
    masks = build_side_profile_masks(size)
    assert_complete_masks(masks)
    counts = masks.counts()
    assert sum(counts.values()) == size * size
    assert set(counts) == set(ROLE_NAMES)
    assert all(count > 0 for count in counts.values())
    assert semantic_edge_map(masks.labels).any()


def test_side_profile_has_protruding_snout_to_right_of_head() -> None:
    masks = build_side_profile_masks(128)
    snout_x = np.nonzero(masks.mask("snout"))[1].mean()
    head_x = np.nonzero(masks.mask("head"))[1].mean()
    assert snout_x > head_x
