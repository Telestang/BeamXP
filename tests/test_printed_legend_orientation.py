"""Regression coverage for surface-relative text orientation and control positions."""
import numpy as np
import pytest

from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform.printed_legends import (
    printed_legends,
    separate_printed_legends,
)


@pytest.mark.parametrize("rotated", [False, True])
def test_shallow_slope_and_its_level_continuation_keep_the_same_reading_frame(rotated):
    uv = np.array([[(0, 0), (1, 0), (0, 1)], [(0, 0), (0, 1), (-1, 0)]], dtype=float)
    xyz = np.dstack((uv, np.zeros(uv.shape[:2])))
    xyz[0, 1, 2] = .18
    uv = np.concatenate((uv, uv[1:]))
    xyz = np.concatenate((xyz, xyz[1:] + [0, 0, 1]))
    if rotated:
        uv = uv[:, :, ::-1]
    sloping, flat = (rhd.AXIS_HORIZONTAL, rhd.AXIS_VERTICAL) if rotated else (rhd.AXIS_VERTICAL, rhd.AXIS_HORIZONTAL)
    np.testing.assert_array_equal(rhd.surface_flip_axes(uv, xyz, 64, 128), [sloping, sloping, flat])


def test_conflicting_slopes_leave_level_surface_in_vehicle_frame():
    uv = np.array([[(0, 0), (1, 0), (0, 1)], [(0, 0), (0, 1), (-1, 0)],
                   [(-1, 0), (0, 0), (0, -1)]], dtype=float)
    xyz = np.dstack((uv, np.zeros(uv.shape[:2])))
    xyz[0, 1, 2] = .2
    xyz[2, 2, 2] = .2
    np.testing.assert_array_equal(rhd.surface_flip_axes(uv, xyz, 128, 128),
                                  [rhd.AXIS_VERTICAL, rhd.AXIS_HORIZONTAL, rhd.AXIS_HORIZONTAL])


def printed_bank():
    image = np.zeros((28, 110, 3), dtype=np.uint8)
    for start in (12, 72):
        for x in range(start, start + 18, 6):
            image[10:18, x:x + 3] = 200
            image[10:12, x:x + 5] = 200
    image[12:16, 32:36] = 200
    return image


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("light_ground", [False, True])
def test_independent_labels_and_selector_mark_keep_their_centres(vertical, light_ground):
    image = printed_bank()
    if light_ground:
        image = 255 - image
    if vertical:
        image = image.transpose(1, 0, 2)
    marks = printed_legends(image, None, vertical)
    assert any(not support.all() for _, support in marks)
    boxes = [box for box, _ in marks]
    if vertical:
        boxes = [(y, x, h, w) for x, y, w, h in boxes]
    assert sorted((x + w / 2, y + h / 2) for x, y, w, h in boxes) == [(20.5, 14), (34, 14), (80.5, 14)]


def test_small_open_letter_stays_with_its_word():
    image = printed_bank()
    image[10:18, 12:17] = 0
    image[11:16, 12:14] = 200
    image[11, 12:17] = image[15, 12:17] = 200
    marks = printed_legends(image, None, False)
    assert (20.5, 14) in [(x + w / 2, y + h / 2) for (x, y, w, h), _ in marks]


def test_keeps_one_word_and_a_vertical_gear_sequence_together():
    image = printed_bank()
    assert printed_legends(image[:, :31], None, False) == []
    image = np.tile(image[:, :31], (4, 2, 1))
    image[:, 31:] = 0
    assert printed_legends(image, None, False) == []


def test_bank_refinement_requires_a_single_chart_under_the_mark():
    image = printed_bank()
    h, w = image.shape[:2]
    coverage = np.ones((h, w), bool)
    axes = np.full((h, w), rhd.AXIS_HORIZONTAL, np.uint8)
    masks = rhd.DomainMasks(coverage, ~coverage, 0., 2, 0, 1, axis_map=axes)
    masks.island_labels = np.where(np.indices((h, w))[1] < 55, 1, 2)
    masks.island_stats = np.zeros((3, 5), dtype=int)
    box = [(0, 0, w, h)]
    regions, _, _ = separate_printed_legends(image, masks, box, [None], [coverage], 0)
    assert regions == box

def test_two_detected_banks_recover_a_label_in_the_gutter_of_the_same_chart():
    image = np.zeros((72, 110, 3), dtype=np.uint8)
    bank = printed_bank()
    image[:28] = bank
    image[44:] = bank
    image[31:41, 41:44] = 200
    image[31:34, 41:52] = 200
    coverage = np.ones(image.shape[:2], bool)
    masks = rhd.DomainMasks(coverage, ~coverage, 0., 2, 0, 1,
                            axis_map=np.full(coverage.shape, rhd.AXIS_HORIZONTAL, np.uint8))
    masks.island_labels = np.ones(coverage.shape, dtype=int)
    masks.island_stats = np.zeros((2, 5), dtype=int)
    regions = [(0, 0, 110, 28), (0, 44, 110, 28)]
    rects, _, stencils = separate_printed_legends(image, masks, regions, [None, None],
                                                  [coverage[:28], coverage[44:]], 0)
    assert any((x + w / 2, y + h / 2) == (46.5, 36) and support.any()
               for (x, y, w, h), support in zip(rects, stencils))


def test_single_bank_reuses_its_labels_when_the_stencil_already_covers_the_chart(monkeypatch):
    from unittest.mock import Mock

    from mesh_segmentation_transform import printed_legends as legends

    image = printed_bank()
    h, w = image.shape[:2]
    coverage = np.ones((h, w), bool)
    masks = rhd.DomainMasks(coverage, ~coverage, 0., 2, 0, 1,
                            axis_map=np.full(coverage.shape, rhd.AXIS_HORIZONTAL, np.uint8))
    masks.island_labels = np.ones((h, w), dtype=int)
    masks.island_stats = np.zeros((2, 5), dtype=int)
    analyse = Mock(wraps=legends.printed_legends)
    monkeypatch.setattr(legends, "printed_legends", analyse)
    boxes, _, support = separate_printed_legends(image, masks, [(0, 0, w, h)], [None], [coverage], 0)
    analyse.assert_called_once()
    expected = printed_legends(image, coverage, False)
    assert boxes == [box for box, _ in expected]
    for actual, (_, wanted) in zip(support, expected):
        np.testing.assert_array_equal(actual, wanted)
