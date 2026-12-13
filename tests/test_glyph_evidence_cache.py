"""2026-10-26: Persistent evidence preserves glyph ink and invalidates inputs."""

from __future__ import annotations

import pickle
import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mesh_segmentation_transform import glyph_evidence_cache as caching
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform import surgery_glyphs as surgery


def sample_evidence():
    return rhd.SharedLayerRegionEvidence(
        (64, 32), ((4, 6, 3, 2), (16, 8, 2, 2)),
        (((4., 6.), (7., 6.), (7., 8.), (4., 8.)), None),
        (np.array([[True, False, True], [False, True, False]]), None),
        ("normalMap", "roughnessMap"), ("opacity.dds",), True,
    )


class EvidenceStorageTests(unittest.TestCase):
    def test_old_config_record_preserves_encoder_and_output_options(self):
        config = replace(rhd.DEFAULT_RHD_CONFIG, bc7_profile="fast", write_preview_png=False,
                         reuse_unchanged_dds_blocks=False)
        original_fields = list(config.__dataclass_fields__)
        old_state = [getattr(config, name) for name in original_fields[:original_fields.index("enable_glyph_evidence_cache")]]
        restored = rhd.RhdTextureConfig.__new__(rhd.RhdTextureConfig)
        restored.__setstate__(old_state)
        self.assertEqual(restored, config)
        disabled = replace(config, enable_glyph_evidence_cache=False)
        self.assertEqual(pickle.loads(pickle.dumps(disabled)), disabled)

    def test_roundtrip_preserves_sparse_masks_rotations_and_layer_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = caching.GlyphEvidenceCache(Path(directory))
            source = ("colour.dds", "panel", ("materials.json", "panel"))
            evidence = replace(sample_evidence(), from_colour=True)
            self.assertTrue(cache.save("a" * 64, [(source, evidence)]))
            key, restored = caching.GlyphEvidenceCache(Path(directory)).load("a" * 64)[0]
            self.assertEqual(key, source)
            self.assertEqual(replace(restored, masks=()), replace(evidence, masks=()))
            np.testing.assert_array_equal(restored.masks[0], evidence.masks[0])
            self.assertIsNone(restored.masks[1])

    def test_empty_detection_is_a_hit_and_corruption_or_version_change_is_a_miss(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = caching.GlyphEvidenceCache(Path(directory))
            values = [(('empty', 'panel', ('file', 'panel')), rhd.SharedLayerRegionEvidence((32, 32), (), ()))]
            self.assertTrue(cache.save("a" * 64, values))
            self.assertEqual(cache.load("a" * 64), values)
            with patch.object(caching, "CACHE_VERSION", caching.CACHE_VERSION + 1):
                self.assertIsNone(cache.load("a" * 64))
            cache.path("a" * 64).write_bytes(b"PK\x03\x04broken zip")
            self.assertIsNone(cache.load("a" * 64))

    def test_budget_evicts_old_entries_and_unwritable_cache_is_optional(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = caching.GlyphEvidenceCache(Path(directory))
            values = [(('colour', 'panel', ('file', 'panel')), sample_evidence())]
            cache.save("a" * 64, values)
            cache.max_bytes = cache.path("a" * 64).stat().st_size + 50
            self.assertTrue(cache.save("b" * 64, values))
            self.assertIsNone(cache.load("a" * 64))
            self.assertIsNotNone(cache.load("b" * 64))
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])
            blocked = Path(directory) / "file"
            blocked.write_text("not a directory")
            self.assertFalse(caching.GlyphEvidenceCache(blocked).save("a" * 64, values))

    def test_failed_atomic_replace_keeps_previous_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = caching.GlyphEvidenceCache(Path(directory))
            values = [(('colour', 'panel', ('file', 'panel')), sample_evidence())]
            cache.save("a" * 64, values)
            with patch.object(caching.os, "replace", side_effect=OSError("busy")):
                self.assertFalse(cache.save("a" * 64, []))
            self.assertEqual(len(cache.load("a" * 64)), 1)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_degraded_detection_is_not_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = caching.GlyphEvidenceCache(Path(directory))
            evidence = replace(sample_evidence(), cacheable=False)
            self.assertFalse(cache.save("a" * 64, [(('colour', 'panel', ('file', 'panel')), evidence)]))
            self.assertIsNone(cache.load("a" * 64))

    def test_opacity_fallback_preserves_retry_requirement(self):
        ledger = rhd.SharedLayerRegionLedger()
        ledger.record_evidence("colour", replace(sample_evidence(), cacheable=False, opacity_fallback=False))
        ledger.record_evidence("colour", sample_evidence())
        self.assertFalse(ledger.layers["colour"].cacheable)

    def test_per_mesh_decal_stencil_survives_persistent_cache(self):
        evidence = replace(sample_evidence(), opacity_fallback=False, independent_opacity=True)
        source = ('opacity.dds', 'decal', ('file', 'decal'), 'dashboard')
        with tempfile.TemporaryDirectory() as directory:
            cache = caching.GlyphEvidenceCache(Path(directory))
            self.assertTrue(cache.save('a' * 64, [(source, evidence)]))
            [(key, restored)] = cache.load('a' * 64)
        self.assertEqual(key, source)
        self.assertEqual(replace(restored, masks=()), replace(evidence, masks=()))
        np.testing.assert_array_equal(restored.masks[0], evidence.masks[0])

    def test_old_worker_record_gets_defaults_before_domain_restriction(self):
        evidence = sample_evidence()
        old_state = [evidence.size, evidence.regions, evidence.rotations, evidence.masks,
                     evidence.target_stage_keys, evidence.opacity_sources, evidence.opacity_fallback]
        restored = rhd.SharedLayerRegionEvidence.__new__(rhd.SharedLayerRegionEvidence)
        restored.__setstate__(old_state)
        scoped = surgery.evidence_for_domain(restored, np.ones((32, 64), dtype=bool), rhd.DEFAULT_RHD_CONFIG)
        self.assertTrue(scoped.cacheable)
        self.assertEqual(replace(scoped, masks=()), replace(evidence, masks=()))

    def test_failed_seam_entry_can_be_retried_without_discarding_other_geometry(self):
        session = rhd.ProductionDetectionSession()
        session.mesh_seam_extents("bad", lambda: None)
        good = np.ones((8, 4))
        session.mesh_seam_extents("good", lambda: good)
        session.discard_mesh_seam_extents("bad")
        result, reused = session.mesh_seam_extents("bad", lambda: good)
        self.assertIs(result, good)
        self.assertFalse(reused)
        self.assertTrue(session.mesh_seam_extents("good", lambda: None)[1])


class EvidenceIdentityTests(unittest.TestCase):
    def test_dependencies_and_geometry_invalidate_but_output_and_workers_do_not(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {name: root / name for name in ("colour", "normal", "opacity")}
            for name, path in paths.items():
                path.write_bytes(name.encode())
            part = rhd.DaePart("panel", "panel", "panel", "panel", np.eye(4), ())
            binding = rhd.ArchiveTextureBinding("panel", "panel", "materials", "colour", "colour")
            masks = rhd.DomainMasks(np.ones((8, 8), bool), np.zeros((8, 8), bool), 0., 1, 0, 1)
            task = rhd.TextureCorrectionTask("colour", "panel", (part,), masks, 0, ("materials", "panel"),
                                             detection_size=(8, 8), symbols=frozenset({"panel"}))
            context = {"archive": SimpleNamespace(materials=[]),
                       "loaded": SimpleNamespace(tree=ET.ElementTree(ET.fromstring('<COLLADA/>')), unit_scale=1.),
                       "config": rhd.DEFAULT_RHD_CONFIG, "mser_config": rhd.DEFAULT_CONFIG,
                       "relief_mser_config": rhd.DEFAULT_RELIEF_DETECTION_CONFIG}

            def key():
                return caching.EvidenceRecipe(context).key((task,))

            with (
                patch.object(rhd, "extract_archive_member", side_effect=lambda _, member: paths[member]),
                patch.object(rhd, "scoped_parts_using_material", return_value=[(part, binding)]),
                patch.object(rhd, "normal_maps_for_layer_bindings", return_value=(rhd.CompanionMap("normal", "normalMap", "normal"),)),
                patch.object(rhd, "authoritative_visibility_masks_for_layer_bindings", return_value=(rhd.CompanionMap("opacity", "opacityMap", "scalar"),)),
            ):
                original = key()
                source = caching.EvidenceRecipe(context)
                def source_key(size, parts):
                    return source.key((task,), source_domains=[(size, parts)])
                domain = source_key((8, 8), (part,))
                self.assertNotEqual(domain, original)
                self.assertNotEqual(domain, source_key((4, 8), (part,)))
                extra = replace(part, key="extra")
                self.assertNotEqual(source_key((8, 8), (part, extra)), source_key((8, 8), (extra, part)))
                context["config"] = replace(context["config"], texture_job_workers=4,
                                             write_preview_png=False, write_debug_overlays=False,
                                             bc7_profile="fast", reuse_unchanged_dds_blocks=False)
                self.assertEqual(key(), original)
                for name, path in paths.items():
                    with self.subTest(dependency=name):
                        before = path.read_bytes()
                        path.write_bytes(bytes([before[0] ^ 1]) + before[1:])
                        self.assertNotEqual(key(), original)
                        path.write_bytes(before)
                masks.mirror[0, 0] = False
                self.assertNotEqual(key(), original)
                masks.mirror[0, 0] = True
                task.detection_size = (16, 16)
                self.assertNotEqual(key(), original)
                task.detection_size = (8, 8)
                context["loaded"].tree.getroot().set("uv", "changed")
                self.assertNotEqual(key(), original)
                context["loaded"].tree.getroot().attrib.clear()
                context["config"] = replace(context["config"], min_region_mirror_overlap=.99)
                self.assertNotEqual(key(), original)
                context["config"] = rhd.DEFAULT_RHD_CONFIG
                with patch.object(rhd, "DEFAULT_GLYPH_LAB_CONFIG", replace(rhd.DEFAULT_GLYPH_LAB_CONFIG, fitted_rotations=False)):
                    self.assertNotEqual(key(), original)
                self.assertEqual(key(), original)


class PersistentPreparationTests(unittest.TestCase):
    def test_warm_prepare_skips_detection_and_pool_but_still_qualifies_surgery(self):
        self.check_preparation()

    def test_partial_detection_failure_is_not_saved_as_complete(self):
        self.check_preparation(partial=True)

    def test_partial_mask_retries_even_when_every_source_returned_evidence(self):
        self.check_preparation(missing_part=True)

    def check_preparation(self, *, partial=False, missing_part=False):
        from PIL import Image

        part = SimpleNamespace(key="panel")
        binding = SimpleNamespace(dae_material="panel", materials_member="materials", material_key="panel",
                                  stage_key="baseColorMap")
        bindings = {"colour": [(part, binding)]}
        job = SimpleNamespace(material="panel", materials_member="materials", material_key="panel",
                              part=part, symbols={"panel"})
        context = {"archive": object(), "loaded": object(), "config": rhd.DEFAULT_RHD_CONFIG}
        values = [] if partial else [(surgery.evidence_key("colour", "panel", ("materials", "panel")), sample_evidence())]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGBA", (16, 16)).save(root / "source.png")
            cache = caching.GlyphEvidenceCache(root / "cache")
            recipe = SimpleNamespace(key=lambda _, **kwargs: "a" * 64)
            with (
                patch.object(surgery, "cache_for_context", return_value=(cache, recipe)),
                patch.object(rhd, "extract_archive_member", return_value=root / "source.png"),
                patch.object(rhd, "correction_jobs_for_texture", return_value=[job]),
                patch.object(rhd, "build_domain_masks",
                             return_value=SimpleNamespace(parts_analysed=int(not missing_part))) as masks,
                # 2026-11-22: This cache fixture has no DAE; absence checks
                # still run and conservatively reject an unknown UV domain.
                patch.object(rhd, "uv_triangles_by_source", return_value={}),
                patch.object(surgery, "_detect_group", return_value=values) as detect,
                patch.object(surgery, "gate_surgery_candidates") as gate,
                patch.object(surgery, "ProcessPoolExecutor", side_effect=AssertionError("warm cache spawned pool")),
            ):
                surgery.prepare_surgery_glyphs(bindings, context, root, {}, lambda _: None)
                if not partial:
                    context["config"] = replace(context["config"], texture_job_workers=4)
                events = []
                result = surgery.prepare_surgery_glyphs(bindings, context, root, {}, lambda _: None, events.append)
                self.assertEqual(detect.call_count, 2 if partial or missing_part else 1)
                self.assertEqual(masks.call_count, 2 if partial or missing_part else 1)
                self.assertEqual(gate.call_count, 2)
                self.assertEqual(len(result), len(values))
                completed = [e for e in events if e["phase"] == "detect_surgery_glyphs" and e["event"] == "end"]
                self.assertEqual(completed[0]["current"], completed[0]["total"])


if __name__ == "__main__":
    unittest.main()
