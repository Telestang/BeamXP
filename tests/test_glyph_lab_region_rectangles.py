"""The normal-map rectangle fit is tight, rotated, and enclosing."""

from __future__ import annotations

import unittest

import numpy as np

from glyph_lab.region_rectangles import (
    fit_region_rectangles,
    longest_straight_hull_chain_axis,
    region_rectangle_corners,
)
from glyph_lab.regions import Region


class RegionRectangleTests(unittest.TestCase):
    def test_a_run_of_hull_edges_beats_one_longer_individual_edge(self) -> None:
        points = np.asarray((
            (0, 0), (4, 0), (8, 0.5), (12, 1), (12, 6), (0, 6),
        ), dtype=float)

        axis = longest_straight_hull_chain_axis(points, 8.0, 1.25)

        self.assertIsNotNone(axis)
        np.testing.assert_allclose(axis, np.asarray((12, 1)) / np.hypot(12, 1))

    def test_fitted_rectangle_keeps_all_source_texels_and_fills_the_fit(self) -> None:
        mask = np.zeros((11, 11), dtype=bool)
        for index in range(2, 9):
            mask[index, index - 1:index + 2] = True
        source = Region((20, 40, 11, 11), mask, 3)

        found = fit_region_rectangles([source], 8.0, 1.25)

        self.assertEqual(found[0].domain, source.domain)
        left = source.x - found[0].x
        top = source.y - found[0].y
        source_mask = found[0].mask[top:top + source.height, left:left + source.width]
        self.assertTrue(source_mask[source.mask].all())
        self.assertGreaterEqual(found[0].texels, source.texels)

    def test_ambiguous_diamond_keeps_its_original_region(self) -> None:
        diamond = np.zeros((9, 9), dtype=bool)
        diamond[0, 4] = diamond[4, 0] = diamond[4, 8] = diamond[8, 4] = True
        source = Region((20, 40, 9, 9), diamond, 3)

        found = fit_region_rectangles([source], 8.0, 1.25)

        self.assertEqual(found, [source])

    def test_level_legend_with_a_stray_terminal_snaps_to_the_image_axis(self) -> None:
        # 2026-10-19: the Ardente ARDENTE relief. A level band whose hull chain
        # runs corner to corner over one low terminal pixel, so the chord leans.
        mask = np.zeros((18, 140), dtype=bool)
        mask[2:12, 2:136] = True
        mask[12:16, 135] = True
        source = Region((0, 0, 140, 18), mask, 3)

        corners = region_rectangle_corners(source, 8.0, 1.25)

        self.assertIsNotNone(corners)
        edges = np.roll(corners, -1, axis=0) - corners
        for edge in edges:
            self.assertTrue(abs(edge[0]) < 1e-9 or abs(edge[1]) < 1e-9, edge)

    def test_genuinely_slanted_legend_keeps_its_baseline(self) -> None:
        angle = np.deg2rad(6.0)
        rows, columns = np.mgrid[0:40, 0:160]
        u = columns * np.cos(angle) + rows * np.sin(angle)
        v = -columns * np.sin(angle) + rows * np.cos(angle)
        mask = (u >= 10) & (u <= 140) & (v >= 4) & (v <= 14)
        source = Region((0, 0, 160, 40), mask, 3)

        corners = region_rectangle_corners(source, 8.0, 1.25)

        self.assertIsNotNone(corners)
        edges = np.roll(corners, -1, axis=0) - corners
        long_edge = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
        lean = np.degrees(np.arctan2(abs(long_edge[1]), abs(long_edge[0])))
        self.assertAlmostEqual(lean, 6.0, delta=1.0)
