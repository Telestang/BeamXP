"""2026-10-22: Keep adjacent opacity marks separate through export."""

import unittest
from dataclasses import replace

import numpy as np

from mesh_segmentation_transform import annotate_texture_regions as detector
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform.region_masks import opacity_region_masks


class OpacityRegionTests(unittest.TestCase):
    def setUp(self):
        self.config = replace(
            rhd._production_layer_detection_config(rhd.DEFAULT_CONFIG, False, ("opacityMap",)),
            enable_circular_groups=False,
        )

    def test_empty_overlapping_corners_cannot_join_two_controls_at_either_stage(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[4:16, 4:6] = 255
        image[4:6, 4:16] = 255
        image[12:24, 22:24] = 255
        image[22:24, 12:24] = 255
        boxes = [(4, 4, 12, 12), (12, 12, 12, 12)]
        domain = np.ones((32, 32), dtype=bool)
        state = detector.DetectionState(np.asarray(boxes), boxes)
        for step in (detector._step_overlap_box_group, detector._step_overlap_group):
            with self.subTest(step=step.__name__):
                _result, report = step(image, domain, self.config, state)
                self.assertEqual(list(report.kept), boxes)

    def test_two_readings_of_the_same_ink_still_merge(self):
        image = np.zeros((24, 24, 3), dtype=np.uint8)
        image[8:12, 8:12] = 255
        candidates = detector.overlap_region_group_candidates(
            np.asarray([(4, 4, 12, 12), (5, 5, 12, 12)]), image, self.config,
        )
        self.assertEqual([c.bounds for c in candidates], [(4, 4, 13, 13)])

    def test_narrow_scale_does_not_absorb_adjacent_valid_lettering(self):
        # 2026-11-22: A long L-shaped scale has poor rectangular coverage,
        # while the nearby two letters occupy a full patch of the same chart.
        image = np.zeros((80, 80, 3), dtype=np.uint8)
        domain = np.zeros((80, 80), dtype=bool)
        domain[8:64, 8:14] = True
        domain[58:64, 8:60] = True
        domain[4:20, 14:40] = True
        image[10:62, 10:12] = 255
        image[60:62, 10:58] = 255
        image[8:16, 17:21] = 255
        image[8:16, 25:29] = 255
        boxes = detector.detect_opacity_mask_boxes(image, domain, self.config)
        self.assertEqual(boxes.tolist(), [[17, 8, 12, 8]])
        disabled = replace(self.config, enable_box_feature_filter=False)
        self.assertEqual(detector.detect_opacity_mask_boxes(image, domain, disabled).tolist(),
                         [[10, 8, 48, 54]])

    def test_domain_gate_measures_visible_ink_and_still_rejects_escaping_ink(self):
        image = np.zeros((24, 24, 3), dtype=np.uint8)
        image[8:16, 8:16] = 255
        domain = np.zeros((24, 24), dtype=bool)
        domain[8:16, 8:16] = True
        box = (4, 4, 16, 16)
        state = detector.DetectionState(np.asarray([box]), [box])
        _result, kept = detector._step_fitted_region_domain(image, domain, self.config, state)
        self.assertEqual(kept.kept, (box,))
        domain[8:12, 8:16] = False
        _result, rejected = detector._step_fitted_region_domain(image, domain, self.config, state)
        self.assertEqual(rejected.rejected, (box,))

    def test_support_keeps_faint_bleed_but_excludes_a_neighbour_in_padding(self):
        image = np.zeros((16, 24, 3), dtype=np.uint8)
        image[4:8, 4:8] = 255
        image[3, 4:8] = 3
        image[4:8, 11:13] = 255
        domain = np.zeros((16, 24), dtype=bool)
        domain[4:8, 4:8] = True
        mask, = opacity_region_masks(image, domain, [(4, 4, 4, 4)], [(2, 2, 12, 8)], 8)
        self.assertTrue(mask[1, 2:6].all())
        self.assertFalse(mask[:, 9:11].any())

    def test_padding_contact_stays_separate_through_merging_deduplication_and_ledger(self):
        boxes = [(0, 0, 12, 8), (10, 0, 12, 8)]
        masks = [np.zeros((8, 12), dtype=bool) for _ in boxes]
        masks[0][2:6, 2:8] = True
        masks[1][2:6, 4:10] = True
        merged, _added, rotations, supports = rhd.merge_region_sets_with_rotations(
            [], boxes, rhd.DEFAULT_RHD_CONFIG, extra_masks=masks, preserve_disjoint_marks=True,
        )
        self.assertEqual(merged, boxes)
        merged, rotations, removed, supports = rhd.deduplicate_region_detections(
            merged + merged, rotations + rotations, supports + supports, preserve_disjoint_marks=True,
        )
        self.assertEqual(merged, boxes)
        self.assertEqual(removed, 2)
        ledger = rhd.SharedLayerRegionLedger()
        ledger.record_evidence("opacity", rhd.SharedLayerRegionEvidence(
            (24, 16), tuple(boxes), (None, None), tuple(masks), opacity_fallback=True,
        ))
        result, *_rest = ledger.combined("colour", (24, 16), boxes, [None, None], masks)
        self.assertEqual(result, boxes)

    def test_region_stencil_moves_bleed_and_does_not_move_neighbouring_artwork(self):
        image = np.zeros((8, 16, 3), dtype=np.uint8)
        image[2:5, 2:4] = 255
        image[1, 2:4] = 3
        image[6, 5] = 127
        mark = np.zeros((8, 12), dtype=bool)
        mark[1:5, 2:4] = True
        rhd.apply_flip_plan(
            image, [rhd.FlipStep((0, 0, 12, 8), "horizontal", stencil=rhd.STENCIL_REGION, mask=mark)],
            np.zeros((8, 16), dtype=bool), None,
            boundary_blend_px=1.0,
        )
        self.assertTrue(np.all(image[2:5, 8:10] == 255))
        self.assertTrue(np.all(image[1, 8:10] == 3))
        self.assertFalse(image[1:5, 2:4].any())
        self.assertTrue(np.all(image[6, 5] == 127))


if __name__ == "__main__":
    unittest.main()
