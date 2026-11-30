"""2026-11-14: Fitted region overlays may cross their UV-domain window."""

import numpy as np
import pytest

from glyph_lab.detect import ContrastConfig, paint_holes
from glyph_lab.regions import Region


@pytest.mark.parametrize('position', [
    (2, 2), (-5, 2), (10, 2), (2, -5), (2, 8),
    (-5, -5), (10, -5), (-5, 8), (10, 8),
    (-15, 2), (20, 2), (2, -15), (2, 20),
])
def test_window_paint_matches_crop_of_complete_region(position):
    mask = np.ones((9, 11), dtype=bool)
    mask[2:6, 2:8] = False
    x, y = position
    region = Region((500 + x, 700 + y, 11, 9), mask, 3)
    before = mask.copy()
    config = ContrastConfig(outline_px=2, min_void_texels=1)

    full_outline, full_kept = paint_holes([region], (60, 63), (476, 676), config)
    outline, kept = paint_holes([region], (12, 15), (500, 700), config)

    np.testing.assert_array_equal(kept, full_kept[24:36, 24:39])
    np.testing.assert_array_equal(outline, full_outline[24:36, 24:39])
    np.testing.assert_array_equal(mask, before)
    assert region.bounds == (500 + x, 700 + y, 11, 9)


def test_police_normal_rectangle_overhang_keeps_visible_texels():
    # 2026-11-14: Grand Marshal's police normal atlas fitted an 86-wide
    # region with just 75 columns remaining in its 122-wide UV window.
    region = Region((497, 790, 86, 123), np.ones((123, 86), dtype=bool), 283)
    outline, kept = paint_holes([region], (197, 122), (450, 780), ContrastConfig())
    expected = np.zeros((197, 122), dtype=bool)
    expected[10:133, 47:] = True

    np.testing.assert_array_equal(kept, expected)
    assert not outline[50:100, -1].any()
    assert region.mask.shape == (123, 86)


def test_surrounding_region_does_not_create_outline_at_crop_boundary():
    region = Region((90, 190, 40, 40), np.ones((40, 40), dtype=bool), 1)
    outline, kept = paint_holes([region], (10, 10), (100, 200), ContrastConfig())

    assert kept.all()
    assert not outline.any()


def test_overlapping_clipped_regions_keep_both_owners_visible():
    regions = [
        Region((98, 201, 5, 4), np.ones((4, 5), dtype=bool), 1),
        Region((102, 203, 5, 4), np.ones((4, 5), dtype=bool), 1),
    ]
    _outline, kept = paint_holes(regions, (6, 6), (100, 200), ContrastConfig())
    expected = np.zeros((6, 6), dtype=bool)
    expected[1:5, :3] = True
    expected[3:, 2:] = True
    np.testing.assert_array_equal(kept, expected)
