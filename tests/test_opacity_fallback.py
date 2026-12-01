"""2026-10-22: Opacity runs only after the material's ordinary checks are empty."""

import pickle
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform import surgery_glyphs as surgery


class OpacityFallbackTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.part = rhd.DaePart("panel", "panel", "panel", "panel", np.eye(4), ())
        stages = {
            "opacityMap": "opacity.png", "baseColorMap": "colour.png",
            "emissiveMap": "emissive.png", "normalMap": "normal.png",
        }
        self.bindings = {}
        self.tasks = []
        for index, (stage, member) in enumerate(stages.items()):
            size = 64 if stage == "normalMap" else 128
            Image.new("RGB", (size, size), (index, index, index)).save(self.directory / member)
            self.bindings[member] = rhd.MaterialTextureLayerBinding(
                "panel", "panel", "materials.json", member, member,
                stage_key=stage, kind="normal" if stage == "normalMap" else "colour",
            )
            mirror = np.zeros((size, size), dtype=bool)
            mirror[:, :size * 3 // 4] = True
            masks = rhd.DomainMasks(mirror, ~mirror, 0, 1, 1, 1)
            self.tasks.append(rhd.TextureCorrectionTask(
                member, "panel", (self.part,), masks, 0, ("materials.json", "panel"),
                detection_size=(128, 128),
            ))
        record = rhd.ArchiveMaterialRecord(
            "panel", "panel", "panel", "materials.json", "colour.png",
            source_material={"Stages": [stages]},
        )
        self.config = replace(
            rhd.DEFAULT_RHD_CONFIG, enable_repeat_filter=False,
            enable_simple_uv_domain_fallback=False, enable_skewed_region_filter=False,
            write_preview_png=False, write_debug_overlays=False,
        )
        self.context = {
            "archive": SimpleNamespace(
                materials=(record,), members=tuple(stages.values()),
                member_by_lower={m: m for m in stages.values()},
                member_archive_indices={}, material_switch_targets={},
            ),
            "loaded": object(), "config": self.config, "mser_config": rhd.DEFAULT_CONFIG,
            "relief_mser_config": rhd.DEFAULT_RELIEF_DETECTION_CONFIG,
            "session": rhd.ProductionDetectionSession(),
        }
        self.events = []
        self.success = None
        self.failure = None
        self.stack.enter_context(patch.object(
            rhd, "scoped_parts_using_material",
            side_effect=lambda _a, _l, member, _p: [(self.part, self.bindings[member])],
        ))
        self.stack.enter_context(patch.object(rhd, "material_symbols_for_binding", return_value=("panel",)))
        self.stack.enter_context(patch.object(
            rhd, "extract_archive_member", side_effect=lambda _a, member: self.directory / member,
        ))
        self.stack.enter_context(patch.object(rhd, "material_mesh_seam_extents", return_value=None))
        self.stack.enter_context(patch.object(rhd, "normal_maps_for_layer_bindings", return_value=()))
        self.stack.enter_context(patch.object(rhd, "detect_layer_regions_with_glyph_lab", side_effect=self.ordinary))
        self.stack.enter_context(patch.object(rhd, "detect_flip_regions_by_uv_island", side_effect=self.opacity))

    def ordinary(self, image, *_args, **_kwargs):
        name = {1: "colour", 2: "emissive", 3: "normal"}[int(image[0, 0, 0])]
        self.events.append(name)
        if name == self.failure:
            raise ValueError("ordinary map failed")
        regions = [(8, 8, 8, 8)] if name == self.success else []
        # 2026-10-22: rejected candidates do not count as accepted glyphs.
        return rhd.RegionDetection(source=name, detected=3, regions=regions,
                                   rotations=[None] * len(regions))

    def opacity(self, *_args, **_kwargs):
        self.events.append("opacity")
        return rhd.RegionDetection(source="opacity", detected=1,
                                   regions=[(24, 24, 8, 8)], rotations=[None])

    def prepare(self):
        return dict(surgery._detect_group(self.tasks, self.directory, self.context))

    def test_each_ordinary_source_suppresses_opacity_even_when_opacity_is_first(self):
        for source in ("colour", "emissive", "normal"):
            with self.subTest(source=source):
                self.success = source
                self.events.clear()
                self.context["session"] = rhd.ProductionDetectionSession()
                evidence = self.prepare()
                self.assertCountEqual(self.events, ["colour", "emissive", "normal"])
                self.assertFalse(any(e.opacity_fallback for e in evidence.values()))
                self.assertEqual(sum(bool(e.regions) for e in evidence.values()), 1)

    def test_empty_ordinary_maps_enable_fallback_after_all_checks(self):
        evidence = self.prepare()
        self.assertEqual(self.events[:3], ["colour", "emissive", "normal"])
        self.assertTrue(all(event == "opacity" for event in self.events[3:]))
        self.assertTrue(all(e.opacity_fallback and e.regions for e in evidence.values()))

    def test_reused_atlas_distinguishes_glyph_resolution_and_seam_fallback(self):
        task = self.tasks[1]
        self.success = "colour"
        session = self.context["session"]
        seams = np.zeros((128, 128), np.uint16)

        with (
            patch.object(rhd, "material_mesh_seam_extents", side_effect=[ValueError("unavailable"), seams, seams + 1]),
            patch.object(rhd, "material_symbols_for_binding") as symbols,
        ):
            for size, symbol in [(128, "a"), (128, "a"), (256, "a"), (256, "a"), (256, "b")]:
                symbols.return_value = (symbol,)
                rhd.build_rhd_texture(
                    self.context["archive"], self.context["loaded"], task.member, self.directory,
                    self.config, part_scope=[self.part], masks=task.masks, detection_session=session,
                    detection_size=(size, size), detect_only=True, require_glyph_detection=True,
                    opacity_fallback=False, shared_layer_regions=rhd.SharedLayerRegionLedger(),
                    log=lambda _: None,
                )
        self.assertEqual(self.events, ["colour"] * 4)

    def test_failed_check_does_not_enable_fallback(self):
        self.failure = "normal"
        lines = []
        evidence = dict(surgery._detect_group(self.tasks, self.directory, self.context, log=lines.append))
        self.assertNotIn("opacity", self.events)
        self.assertFalse(any(e.opacity_fallback for e in evidence.values()))
        self.assertIn("ordinary map failed", lines[0])

    def test_worker_reuse_preserves_ordinary_choice_and_shares_it_with_opacity(self):
        self.success = "emissive"
        outcomes = self.correct_prepared()
        self.assertTrue(all(not o.result.report["opacity_fallback_used"] for o in outcomes))
        self.assertIn("emissive.png", outcomes[0].result.report["shared_layer_region_sources"])

    def test_worker_reuse_preserves_fallback_choice_without_detecting_again(self):
        outcomes = self.correct_prepared()
        self.assertTrue(all(o.result.report["opacity_fallback_used"] for o in outcomes))

    def correct_prepared(self):
        evidence = pickle.loads(pickle.dumps(self.prepare()))
        for task in self.tasks:
            task.prepared_evidence = surgery.evidence_for_scope(
                evidence, task.member, task.material, task.material_layer_scope, task.part_scope)
        self.events.clear()
        self.context["session"] = rhd.ProductionDetectionSession()
        outcomes = rhd._run_texture_correction_task_group(tuple(self.tasks), self.directory, self.context)
        self.assertFalse(self.events)
        self.assertTrue(all(o.error is None for o in outcomes), [o.error for o in outcomes])
        return outcomes

    def test_visibility_decal_adds_only_separate_marks_and_preserves_ordinary_stencil(self):
        self.config = replace(self.config, min_island_area_px=128 * 128)
        self.context['config'] = self.config
        material = self.context['archive'].materials[0].source_material
        material.update(alphaTest=True, version=1.5)
        self.success = 'colour'
        rgba = np.zeros((128, 128, 4), np.uint8)
        rgba[:, :, 1:] = 255
        rgba[8:16, 8:16, 0] = 255
        rgba[24:32, 24:27, 0] = 255
        Image.fromarray(rgba).save(self.directory / 'opacity.png')

        def opacity(image, *_args, **_kwargs):
            self.assertTrue(np.array_equal(image[:, :, 0], image[:, :, 1]))
            self.assertEqual(image[0, 0, 0], 0)
            return rhd.RegionDetection(source='opacity', detected=2,
                                       regions=[(9, 9, 8, 8), (24, 24, 8, 8)],
                                       rotations=[None, None], masks=[image[9:17, 9:17, 0] > 0,
                                                                      image[24:32, 24:32, 0] > 0])

        with patch.object(rhd, 'detect_flip_regions_by_uv_island', side_effect=opacity):
            outcomes = self.correct_prepared()
            standalone = rhd.build_rhd_texture(
                self.context['archive'], self.context['loaded'], 'opacity.png', self.directory,
                self.config, part_scope=[self.part], masks=self.tasks[0].masks)
        for report in (outcomes[0].result.report, outcomes[1].result.report, standalone.report):
            self.assertFalse(report['opacity_fallback_used'])
            self.assertEqual(report['independent_opacity_marks'], 1)
            self.assertEqual([(s['x'], s['stencil']) for s in report['in_place_flips']],
                             [(8, 'mirror'), (24, 'region')])
        self.assertEqual(outcomes[0].result.report['in_place_flips'], standalone.report['in_place_flips'])

    def test_standalone_opacity_checks_normal_sibling_and_preserves_ordinary_rules(self):
        self.success = "normal"
        task = self.tasks[0]
        result = rhd.build_rhd_texture(
            self.context["archive"], self.context["loaded"], task.member, self.directory,
            self.config, part_scope=[self.part], masks=task.masks,
        )
        self.assertCountEqual(self.events, ["colour", "emissive", "normal"])
        self.assertFalse(result.report["opacity_fallback_used"])
        self.assertIn("normal.png", result.report["shared_layer_region_sources"])

    def test_opacity_only_material_can_still_use_fallback(self):
        self.tasks = self.tasks[:1]
        self.assertTrue(all(e.opacity_fallback for e in self.prepare().values()))
        self.assertEqual(self.events, ["opacity"])

    def test_padding_outside_a_flipped_island_cannot_trigger_a_second_flip(self):
        task = self.tasks[0]
        ink = np.zeros((16, 80), dtype=bool)
        ink[4:12, 4:12] = True
        evidence = rhd.SharedLayerRegionEvidence(
            (128, 128), ((0, 0, 80, 16),), (None,), (ink,),
            opacity_sources=(task.member,), opacity_fallback=True,
        )
        flipped = np.zeros((128, 128), dtype=bool)
        flipped[:16, :16] = True
        island = rhd.IslandFlip(1, (0, 0, 16, 16), 256, "horizontal", 1, 1, 1)
        with patch.object(rhd, "plan_island_flips", return_value=([island], flipped)):
            result = rhd.build_rhd_texture(
                self.context["archive"], self.context["loaded"], task.member, self.directory,
                self.config, part_scope=[self.part], masks=task.masks,
                prepared_evidence=evidence, log=lambda _: None,
            )
        self.assertEqual(len(result.report["island_flips"]), 1)
        self.assertEqual(result.report["in_place_flips"], [])


if __name__ == "__main__":
    unittest.main()
