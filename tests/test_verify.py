import numpy as np

from pixel_peppa.verify import packed_rgb_pixels, verify_permutation, verify_permutation_details


def test_packed_rgb_is_lossless_for_uint8_triplets() -> None:
    rgb = np.array([[[0, 0, 0], [255, 255, 255], [1, 2, 3]]], dtype=np.uint8)
    assert packed_rgb_pixels(rgb).tolist() == [0, 0xFFFFFF, 0x010203]


def test_exact_multiset_accepts_reordered_duplicate_pixels() -> None:
    source = np.array([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [8, 9, 10]]], dtype=np.uint8)
    output = np.array([[[8, 9, 10], [1, 2, 3]], [[4, 5, 6], [1, 2, 3]]], dtype=np.uint8)
    report = verify_permutation_details(source, output)
    assert report.valid
    assert report.missing_pixel_occurrences == 0
    assert report.unexpected_pixel_occurrences == 0
    assert verify_permutation(source, output)


def test_exact_multiset_rejects_one_recolored_pixel() -> None:
    source = np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)
    output = np.array([[[1, 2, 3], [4, 5, 7]]], dtype=np.uint8)
    report = verify_permutation_details(source, output)
    assert not report.valid
    assert report.missing_pixel_occurrences == 1
    assert report.unexpected_pixel_occurrences == 1
