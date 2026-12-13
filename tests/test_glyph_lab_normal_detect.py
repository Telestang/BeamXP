"""The independent slope-free normal-map detector."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from glyph_lab.corpus import CorpusTexture
from glyph_lab.detect import Region
from glyph_lab.normal_detect import (
    NORMAL_ABSENT_SLOPES,
    NORMAL_CLEAR_OF_CROWD,
    NORMAL_CLEAR_OF_FRAME,
    NORMAL_CLEAR_OF_PANEL,
    NORMAL_CLEAR_OF_RIM,
    NORMAL_CLEAR_OF_STRIPE,
    NORMAL_CONVEX_HULLED,
    NORMAL_FITTED_RECTANGLE,
    NORMAL_GROUPED_FLAT_GROUND,
    NORMAL_PADDED,
    NORMAL_PAST_SIZE_FLOOR,
    NormalMapConfig,
    _detached_rim_marks,
    clear_of_normal_crowd,
    clear_of_normal_frame,
    clear_of_normal_panel_face,
    clear_of_normal_rim,
    clear_of_normal_stripe,
    clear_of_rectangle_group,
    detect_normal,
    filled_rectangularity,
    oriented_aspect,
    past_normal_size_floor,
)


def edge_texture() -> CorpusTexture:
    size = 48
    colour = np.zeros((size, size, 3), dtype=np.uint8)
    # A high-steepness rectangular stroke surrounded by slope-free ground.
    colour[16:32, 16:18] = 255
    colour[16:32, 30:32] = 255
    colour[16:18, 16:32] = 255
    colour[30:32, 16:32] = 255
    domains = np.zeros((size, size), dtype=np.uint16)
    domains[4:-4, 4:-4] = 1
    return CorpusTexture("edges", colour, domains, None, {})


class NormalSlopeDetectorTests(unittest.TestCase):
    def test_it_paints_regions_around_non_slope_ground_holes(self) -> None:
        found = detect_normal(
            edge_texture(),
            NormalMapConfig(
                min_width_px=4, min_height_px=4, min_area_px=36,
                panel_sparse_min_span_px=0, panel_solid_min_minor_span_px=0,
            ),
            capture=True,
        )
        self.assertGreater(len(found.regions), 0)
        self.assertTrue(found.fired.any())
        self.assertTrue(found.sparse.any())
        self.assertIn(NORMAL_ABSENT_SLOPES, found.stages)
        self.assertEqual(
            found.stage_counts[NORMAL_ABSENT_SLOPES], len(found.regions)
        )

    def test_flat_normal_input_leaves_no_painted_regions(self) -> None:
        texture = edge_texture()
        texture = CorpusTexture(
            texture.name, np.zeros_like(texture.colour), texture.domains,
            texture.normal, texture.source,
        )
        found = detect_normal(texture)
        self.assertEqual(found.regions, [])
        self.assertFalse(found.fired.any())

    def test_its_rim_filter_refuses_a_shallow_edge_band(self) -> None:
        sample = np.ones((32, 32), dtype=bool)
        band = Region((1, 10, 3, 12), np.ones((12, 3), dtype=bool), 1)
        kept = clear_of_normal_rim(
            [band], sample, (0, 0),
            NormalMapConfig(
                min_rim_margin_px=4, max_rim_margin_px=4,
                rim_margin_share=0.0, min_rim_contact=0.0,
            ),
        )
        self.assertEqual(kept, [])

    def test_the_rim_stage_is_captured_separately(self) -> None:
        found = detect_normal(edge_texture(), NormalMapConfig(), capture=True)
        self.assertIn(NORMAL_CLEAR_OF_RIM, found.stages)
        self.assertIn(NORMAL_CLEAR_OF_RIM, found.stage_outlines)

    def test_rim_recovery_needs_isolated_relief_with_small_counters(self):
        domain = np.ones((116, 88), dtype=np.uint16)
        slopes = np.zeros(domain.shape, dtype=np.uint8)
        slopes[1:109, 1:5] = 255
        slopes[27:67, 8:36] = 255

        def found(stage):
            texture = CorpusTexture("rim", np.repeat(slopes[:, :, None], 3, axis=2), domain, None, {})
            config = NormalMapConfig(stop_after_stage=stage)
            return [region.bounds for region in detect_normal(texture, config).regions]

        def counters(width, height):
            for y in (30, 41, 52):
                for x in (11, 23):
                    slopes[y:y + height, x:x + width] = 0

        counters(3, 3)
        self.assertEqual(len(found(1)), 1)
        self.assertEqual(found(4), [(8, 27, 28, 40)])
        slopes[46, 4:8] = 255
        self.assertEqual(found(4), [])
        slopes[46, 5:8] = 0
        counters(9, 9)
        self.assertEqual(found(4), [])

    def test_rim_recovery_requires_relief_to_stand_out_from_the_surround(self):
        sample = np.ones((60, 60), dtype=bool)
        parent = Region((0, 0, 60, 60), sample, 1)
        slopes = np.zeros_like(sample)
        slopes[:, 2] = True
        slopes[16:44, 16:44] = True
        slopes[19:42:5, 19:42:5] = False

        def recovered():
            return [r.bounds for r in _detached_rim_marks(
                [parent], slopes, sample, (0, 0), NormalMapConfig())]

        self.assertEqual(recovered(), [(16, 16, 28, 28)])
        # 2026-12-13: Keep the component and its one-texel moat identical.
        # Grain on the same chart continues immediately outside that moat.
        slopes[10:15, 10:50] = slopes[45:50, 10:50] = True
        slopes[10:50, 10:15] = slopes[10:50, 45:50] = True
        self.assertNotIn((16, 16, 28, 28), recovered())

    def test_its_crowd_filter_refuses_small_neighbours(self) -> None:
        regions = [
            Region((x, 10, 2, 2), np.ones((2, 2), dtype=bool), 1)
            for x in (10, 15, 20)
        ]
        kept = clear_of_normal_crowd(
            regions, regions,
            NormalMapConfig(
                crowd_radius_px=12, max_neighbours=1,
                crowd_large_region_area_px=0,
            ),
        )
        self.assertEqual(kept, [])

    def test_the_crowd_stage_is_captured_separately(self) -> None:
        found = detect_normal(edge_texture(), NormalMapConfig(), capture=True)
        self.assertIn(NORMAL_CLEAR_OF_CROWD, found.stages)
        self.assertIn(NORMAL_CLEAR_OF_CROWD, found.stage_outlines)

    def test_its_size_floor_refuses_a_small_region(self) -> None:
        small = Region((10, 10, 3, 3), np.ones((3, 3), dtype=bool), 1)
        kept = past_normal_size_floor(
            [small], NormalMapConfig(
                min_width_px=4, min_height_px=4, min_area_px=16,
            ),
        )
        self.assertEqual(kept, [])

    def test_the_size_floor_stage_is_captured_separately(self) -> None:
        found = detect_normal(edge_texture(), NormalMapConfig(), capture=True)
        self.assertIn(NORMAL_PAST_SIZE_FLOOR, found.stages)
        self.assertIn(NORMAL_PAST_SIZE_FLOOR, found.stage_outlines)

    def test_its_frame_filter_refuses_a_large_simple_bezel(self) -> None:
        mask = np.zeros((80, 80), dtype=bool)
        mask[:6] = True
        mask[-6:] = True
        mask[:, :6] = True
        mask[:, -6:] = True
        frame = Region((10, 10, 80, 80), mask, 1)
        kept = clear_of_normal_frame([frame], NormalMapConfig())
        self.assertEqual(kept, [])

    def test_the_frame_stage_is_captured_separately(self) -> None:
        found = detect_normal(edge_texture(), NormalMapConfig(), capture=True)
        self.assertIn(NORMAL_CLEAR_OF_FRAME, found.stages)
        self.assertIn(NORMAL_CLEAR_OF_FRAME, found.stage_outlines)

    def test_its_stripe_filter_refuses_a_large_parallel_line(self) -> None:
        stripe = Region((10, 10, 160, 20), np.ones((20, 160), dtype=bool), 1)
        compact = Region((10, 10, 80, 24), np.ones((24, 80), dtype=bool), 1)
        kept = clear_of_normal_stripe([stripe, compact], NormalMapConfig())
        self.assertEqual(kept, [compact])

    def test_its_stripe_filter_refuses_a_thin_oblique_line(self) -> None:
        diagonal = np.zeros((80, 80), dtype=bool)
        for index in range(5, 75):
            diagonal[index, max(index - 1, 0):index + 2] = True
        mark = Region((10, 10, 80, 80), diagonal, 1)
        broad = np.zeros((80, 80), dtype=bool)
        for index in range(8, 72):
            broad[index, max(index - 8, 0):index + 9] = True
        thick_mark = Region((10, 10, 80, 80), broad, 1)

        kept = clear_of_normal_stripe([mark, thick_mark], NormalMapConfig())

        self.assertEqual(kept, [thick_mark])

    def test_the_stripe_stage_is_captured_separately(self) -> None:
        found = detect_normal(edge_texture(), NormalMapConfig(), capture=True)
        self.assertIn(NORMAL_CLEAR_OF_STRIPE, found.stages)
        self.assertIn(NORMAL_CLEAR_OF_STRIPE, found.stage_outlines)

    def test_its_panel_filter_refuses_only_well_separated_panel_shapes(self) -> None:
        control = Region((10, 10, 50, 60), np.ones((60, 50), dtype=bool), 1)
        perimeter = np.zeros((160, 160), dtype=bool)
        perimeter[:8, :] = perimeter[-8:, :] = True
        perimeter[:, :8] = True
        panel_edge = Region((10, 10, 160, 160), perimeter, 1)
        word = Region((10, 10, 160, 29), np.ones((29, 160), dtype=bool), 1)

        kept = clear_of_normal_panel_face(
            [control, panel_edge, word], NormalMapConfig(),
        )

        self.assertEqual(kept, [word])

    def test_its_panel_filter_keeps_a_large_word_joined_into_a_solid_bar(self) -> None:
        # 2026-10-23: the Ardente's sill ARDENTE groups to 41x503 at fill 0.70.
        sill_word = Region((10, 10, 41, 503), np.ones((503, 41), dtype=bool), 1)
        pill_pair = Region((10, 10, 148, 44), np.ones((44, 148), dtype=bool), 1)

        kept = clear_of_normal_panel_face([sill_word, pill_pair], NormalMapConfig())

        self.assertEqual(kept, [sill_word])

    def test_oriented_aspect_follows_a_slanted_bar(self) -> None:
        rows, columns = np.mgrid[0:200, 0:200]
        u = (columns - 100) * np.cos(0.6) + (rows - 100) * np.sin(0.6)
        v = -(columns - 100) * np.sin(0.6) + (rows - 100) * np.cos(0.6)
        bar = Region((0, 0, 200, 200), (np.abs(u) <= 90) & (np.abs(v) <= 9), 1)
        self.assertGreater(oriented_aspect(bar), 8.0)

    def test_the_panel_stage_is_captured_separately(self) -> None:
        found = detect_normal(edge_texture(), NormalMapConfig(), capture=True)
        self.assertIn(NORMAL_CLEAR_OF_PANEL, found.stages)
        self.assertIn(NORMAL_CLEAR_OF_PANEL, found.stage_outlines)

    def test_the_shared_grouping_stage_is_captured_separately(self) -> None:
        found = detect_normal(edge_texture(), NormalMapConfig(), capture=True)
        self.assertIn(NORMAL_GROUPED_FLAT_GROUND, found.stages)
        self.assertIn(NORMAL_GROUPED_FLAT_GROUND, found.stage_outlines)
        self.assertIn(NORMAL_CONVEX_HULLED, found.stages)
        self.assertIn(NORMAL_CONVEX_HULLED, found.stage_outlines)
        self.assertIn(NORMAL_FITTED_RECTANGLE, found.stages)
        self.assertIn(NORMAL_FITTED_RECTANGLE, found.stage_outlines)
        self.assertIn(NORMAL_PADDED, found.stages)
        self.assertIn(NORMAL_PADDED, found.stage_outlines)

    def test_fitted_rectangle_is_visualisation_not_the_final_flip_mask(self) -> None:
        config = NormalMapConfig(
            min_width_px=4,
            min_height_px=4,
            min_area_px=36,
            panel_sparse_min_span_px=0,
            panel_solid_min_minor_span_px=0,
        )
        # 2026-09-03: a rectangle fit is still computed for the harness, but
        # the final region must retain its hull. Returning no fitted shapes
        # must not erase the mark production hands to correction.
        with patch(
            "glyph_lab.normal_detect.fit_region_rectangles", return_value=[]
        ):
            found = detect_normal(edge_texture(), config, capture=True)

        self.assertGreater(len(found.regions), 0)
        self.assertTrue(found.fired.any())


def _ring(mask: np.ndarray) -> np.ndarray:
    """The slope outline a filled shape leaves on a normal map."""
    inner = np.zeros_like(mask)
    inner[1:-1, 1:-1] = (
        mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1]
        & mask[1:-1, :-2] & mask[1:-1, 2:]
    )
    return mask & ~inner


def _rounded_recess(width: int = 33, height: int = 50, radius: int = 4) -> np.ndarray:
    rows, columns = np.mgrid[0:height, 0:width]
    dx = np.maximum(np.maximum(radius - columns, columns - (width - 1 - radius)), 0)
    dy = np.maximum(np.maximum(radius - rows, rows - (height - 1 - radius)), 0)
    return _ring(dx * dx + dy * dy <= radius * radius)


def _letter_o(width: int = 33, height: int = 50) -> np.ndarray:
    rows, columns = np.mgrid[0:height, 0:width]
    cx, cy = (width - 1) / 2, (height - 1) / 2
    outer = ((columns - cx) / (width / 2)) ** 2 + ((rows - cy) / (height / 2)) ** 2 <= 1
    return _ring(outer)


def _row(masks: list[np.ndarray], gap: int = 8) -> tuple[Region, list[Region]]:
    members, x = [], 0
    for mask in masks:
        members.append(Region((x, 0, mask.shape[1], mask.shape[0]), mask, 1))
        x += mask.shape[1] + gap
    height = max(mask.shape[0] for mask in masks)
    union = np.zeros((height, x - gap), dtype=bool)
    for member in members:
        union[: member.height, member.x : member.x + member.width] |= member.mask
    union[height // 2, :] = True  # the corridor grouping draws between members
    return Region((0, 0, union.shape[1], height), union, 1), members


class RectangleGroupTests(unittest.TestCase):
    """2026-10-22: a run of switch recesses is not a word."""

    def test_rectangularity_separates_a_recess_from_a_letter_o(self) -> None:
        recess = Region((0, 0, 33, 50), _rounded_recess(), 1)
        letter = Region((0, 0, 33, 50), _letter_o(), 1)
        self.assertGreater(filled_rectangularity(recess), 0.95)
        self.assertLess(filled_rectangularity(letter), 0.82)

    def test_rectangularity_follows_a_rotated_rectangle(self) -> None:
        rows, columns = np.mgrid[0:60, 0:60]
        u = (columns - 30) * np.cos(0.5) + (rows - 30) * np.sin(0.5)
        v = -(columns - 30) * np.sin(0.5) + (rows - 30) * np.cos(0.5)
        rotated = _ring((np.abs(u) <= 20) & (np.abs(v) <= 10))
        self.assertGreater(filled_rectangularity(Region((0, 0, 60, 60), rotated, 1)), 0.9)

    def test_a_run_of_recesses_is_refused(self) -> None:
        group, members = _row([_rounded_recess() for _ in range(7)])
        self.assertEqual(clear_of_rectangle_group([group], members, NormalMapConfig()), [])

    def test_an_o_at_the_end_keeps_the_word(self) -> None:
        group, members = _row([_rounded_recess() for _ in range(3)] + [_letter_o()])
        self.assertEqual(
            clear_of_rectangle_group([group], members, NormalMapConfig()), [group],
        )

    def test_a_lone_rectangle_is_not_a_group(self) -> None:
        recess = Region((0, 0, 33, 50), _rounded_recess(), 1)
        self.assertEqual(
            clear_of_rectangle_group([recess], [recess], NormalMapConfig()), [recess],
        )
