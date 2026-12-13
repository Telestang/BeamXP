"""Regression coverage for surface-relative text orientation and control positions."""
import numpy as np
import pytest

from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform.printed_legends import (
    printed_legends,
    separate_printed_legends,
)
from mesh_segmentation_transform.surface_reading_frame import SurfaceReadingFrames


@pytest.mark.parametrize("tile", [(0, 0), (-2, 3)])
def test_printed_button_reflects_in_its_mesh_plane_on_a_skewed_atlas(tile):
    uv = np.array([[(0, 0), (1, 0), (1, 1)], [(0, 0), (1, 1), (0, 1)]], dtype=float)
    pixel = uv * [128, -64] + [-.5, 63.5]
    # 2026-12-12: Unequal texel density and skew reproduce the C-Series
    # button's UV layout. A flat atlas flip visibly tips each printed line.
    jacobian = np.array([[.3, -.8], [0, 0], [-.9, -.2]])
    surface = pixel @ jacobian.T
    frames = SurfaceReadingFrames(uv + tile, surface, 128, 64)
    corners, axis = frames.outline((40, 20, 31, 17), np.ones((17, 31), bool), 'vertical', rhd.DEFAULT_RHD_CONFIG)
    _, long, short = rhd.outline_frame(corners)
    reflection = rhd.outline_reflection_matrix(long, short, axis)
    np.testing.assert_allclose(jacobian @ reflection, np.diag([-1, 1, 1]) @ jacobian, atol=1e-9)
    np.testing.assert_allclose(np.mean(corners, axis=0), [55, 28])


def test_conflicting_overlaid_faces_and_level_panels_keep_the_existing_flip():
    uv = np.array([[(0, 0), (1, 0), (0, 1)]] * 2, dtype=float)
    xyz = np.dstack((uv, np.zeros((2, 3))))
    ink = np.ones((8, 8), bool)
    def outline():
        return SurfaceReadingFrames(uv, xyz, 64, 64).outline((8, 40, 8, 8), ink, 'horizontal', rhd.DEFAULT_RHD_CONFIG)
    assert outline() is None
    xyz[0, :, 2] = uv[0] @ [.3, 1.]
    xyz[1, :, 2] = uv[1] @ [1., -.3]
    assert outline() is None


def test_fitted_baseline_reflects_without_shearing_the_mark_on_the_mesh():
    uv = np.array([[(0, 0), (1, 0), (1, 1)], [(0, 0), (1, 1), (0, 1)]], dtype=float)
    pixel = uv * [128, -64] + [-.5, 63.5]
    jacobian = np.array([[.3, -.8], [0, 0], [-.9, -.2]])
    metric = jacobian.T @ jacobian
    baseline = np.array([1., 2.]) / np.sqrt(5)
    frames = SurfaceReadingFrames(uv, pixel @ jacobian.T, 128, 64)
    corners, axis = frames.outline((40, 20, 31, 17), np.ones((17, 31), bool), 'vertical',
                                  rhd.DEFAULT_RHD_CONFIG, fitted_direction=baseline)
    _, long, short = rhd.outline_frame(corners)
    reflection = rhd.outline_reflection_matrix(long, short, axis)
    np.testing.assert_allclose(reflection @ baseline, -baseline, atol=1e-9)
    np.testing.assert_allclose(reflection.T @ metric @ reflection, metric, atol=1e-9)


@pytest.mark.parametrize("stage", ["baseColorMap", "colorMap", "diffuseMap"])
def test_colour_evidence_reaches_the_normal_layers_of_the_material(stage):
    targets = rhd.shared_layer_target_stage_keys((stage,))
    assert {'normalMap', 'clearCoatBottomNormalMap'} <= set(targets)
    assert 'ambientOcclusionMap' not in targets


def test_an_oblique_panel_preserves_icons_aligned_with_their_buttons():
    corners = ((16, 4), (34, 22), (24, 32), (6, 14))
    yy, xx = np.indices((40, 40))
    hull = (abs(xx + yy - 38) <= 17) & (abs(xx - yy - 2) <= 9)
    assert rhd.surface_frame_fits_ink((corners, 'long'), (0, 0, 40, 40), hull, 'horizontal')
    box = (abs(xx - 19.5) < 14) & (abs(yy - 19.5) < 8)
    assert not rhd.surface_frame_fits_ink((corners, 'long'), (0, 0, 40, 40), box, 'horizontal')
    # 2026-12-13: Beating an ill-fitting rectangle is insufficient when the
    # ordinary flip already preserves the mark on its panel.
    box[12, 7] = False
    fitted = (((1, 1), (7, 1), (7, 5), (1, 5)), 'long')
    assert not rhd.surface_frame_fits_ink((corners, 'long'), (0, 0, 40, 40), box, 'horizontal', fitted)


def test_adjacent_mirrored_chart_cannot_receive_a_surface_fitted_glyph():
    corners = ((1, 1), (7, 1), (7, 5), (1, 5))
    surface = np.ones((9, 9), bool)
    ink = np.zeros_like(surface)
    ink[2:5, 2] = True
    labels = np.ones(surface.shape, int)
    assert rhd.rotated_exchangeable_share(surface, corners, 'long', ink, chart_labels=labels) == 1
    labels[:, 5:] = 2
    assert rhd.rotated_exchangeable_share(surface, corners, 'long', ink, chart_labels=labels) == 0


def test_printed_relief_ignores_a_smooth_pad_and_adjacent_embossing():
    normal = np.full((36, 36, 3), 128, dtype=np.uint8)
    normal[:, :, 0] += np.arange(36, dtype=np.uint8)
    normal[20:24, :, 1] = 185
    ink = np.zeros((20, 20), bool)
    ink[4:10, 3:17] = True
    assert not rhd._has_printed_relief(normal, (4, 4, 20, 20), ink, 1.5)
    normal[9:12, 10:14, 1] = 143
    assert rhd._has_printed_relief(normal, (4, 4, 20, 20), ink, 1.5)


def test_colour_donation_requires_relief_specific_to_the_print():
    normal = np.full((48, 64, 3), 128, dtype=np.uint8)
    normal[::4, :, 0] = 154
    box = (16, 16, 29, 15)
    assert not rhd._has_printed_relief(normal, box, None, 1.5)
    normal[21:25, 21:39, 1] = 210
    assert rhd._has_printed_relief(normal, box, None, 1.5)


@pytest.mark.parametrize("colour_scale", [1, 2])
def test_raised_sticker_border_cannot_stand_in_for_embossed_lettering(colour_scale):
    from PIL import Image

    print_pixels = np.zeros((64, 96, 3), dtype=np.uint8)
    print_pixels[10:54, 10:86] = 180
    for x in range(18, 79, 8):
        print_pixels[20:44, x:x+3] = 20
    colour = Image.fromarray(print_pixels).resize((96*colour_scale, 64*colour_scale),
                                                  Image.Resampling.NEAREST)
    normal = np.full_like(print_pixels, 128)
    normal[10:12, 10:86, 1] = normal[52:54, 10:86, 1] = 200
    normal[10:54, 10:12, 0] = normal[10:54, 84:86, 0] = 200
    box = (7, 7, 82, 50)
    assert not rhd._relief_follows_print(colour, normal, box, None, 1.5)
    normal[print_pixels[:, :, 0] == 20, 0] = 210
    assert rhd._relief_follows_print(colour, normal, box, None, 1.5)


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
