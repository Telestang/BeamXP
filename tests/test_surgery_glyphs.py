"""2026-09-20: Glyph-qualified surgery and reuse across the correction barrier."""

from __future__ import annotations

import pickle
import tempfile
import unittest
from concurrent.futures import Future
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform import surgery_glyphs as surgery


@dataclass
class SweepFixture:
    part: object
    topology: object
    candidates: list
    remaining_faces: tuple = ()


class CandidateGlyphTests(unittest.TestCase):
    def gate(self, bounds, mask=None, *, adopted=False, symbol_matches=True):
        part = SimpleNamespace(key="panel", label="panel")
        topology = SimpleNamespace(
            triangles=np.zeros((3, 3), dtype=int),
            source_faces=[SimpleNamespace(instance_index=0, primitive_index=0, triangle_index=i)
                          for i in range(3)],
        )
        candidates = [
            SimpleNamespace(candidate_id=7, faces=(0, 2) if adopted else (0,), host_faces=(0,)),
            SimpleNamespace(candidate_id=9, faces=(1,), host_faces=(1,)),
        ]
        cache = {part.key: SweepFixture(part, topology, candidates, (2,))}
        task = SimpleNamespace(member="colour", material="panel", material_layer_scope=("file", "panel"),
                               part_scope=(part,), symbols=frozenset({"panel-symbol"}))
        marks = rhd.SharedLayerRegionEvidence((64, 64), (bounds,), (None,), (mask,))
        uv = {
            (0, 0, 0): np.array([[0, 1], [.45, 1], [0, .55]]),
            (0, 0, 1): np.array([[.55, 1], [1, 1], [1, .55]]),
            (0, 0, 2): np.array([[0, .45], [.45, .45], [0, 0]]),
        }
        with patch.object(rhd, "uv_triangles_by_source", return_value=uv if symbol_matches else {}):
            surgery.gate_surgery_candidates(
                object(), [task], {surgery.evidence_key("colour", "panel", ("file", "panel")): marks},
                cache, rhd.DEFAULT_RHD_CONFIG, lambda _: None,
            )
        return cache[part.key]

    def test_only_the_face_group_carrying_a_glyph_gets_surgery(self):
        result = self.gate((3, 3, 4, 4), np.ones((4, 4), dtype=bool))
        self.assertEqual([c.candidate_id for c in result.candidates], [7])
        self.assertEqual(result.remaining_faces, (1, 2))

    def test_glyph_elsewhere_on_mesh_does_not_qualify_any_group(self):
        result = self.gate((3, 40, 4, 4))
        self.assertEqual(result.candidates, [])
        self.assertEqual(result.remaining_faces, (0, 1, 2))

    def test_glyph_on_adopted_child_qualifies_its_host(self):
        # 2026-10-22: a label printed on an adopted decal qualifies the whole
        # candidate, as the Percheron's dial and radio decals require.
        result = self.gate((3, 40, 4, 4), adopted=True)
        self.assertEqual([c.candidate_id for c in result.candidates], [7])
        self.assertEqual(result.candidates[0].faces, (0, 2))
        self.assertEqual(result.remaining_faces, (1,))

    def test_qualified_host_keeps_its_adopted_child(self):
        result = self.gate((3, 3, 4, 4), adopted=True)
        self.assertEqual(result.candidates[0].faces, (0, 2))
        self.assertEqual(result.remaining_faces, (1,))

    def test_empty_box_space_and_wrong_material_do_not_qualify(self):
        ink = np.zeros((48, 8), dtype=bool)
        ink[40:44, :4] = True
        self.assertEqual(self.gate((3, 3, 8, 48), ink).candidates, [])
        self.assertEqual(self.gate((3, 3, 4, 4), symbol_matches=False).candidates, [])

    def test_evidence_is_rescaled_and_filtered_for_final_mirrored_faces(self):
        evidence = rhd.SharedLayerRegionEvidence(
            (64, 64), ((4, 4, 8, 8), (40, 4, 8, 8)), (None, None),
            (np.ones((8, 8), dtype=bool), np.ones((8, 8), dtype=bool)),
        )
        domain = np.zeros((32, 32), dtype=bool)
        domain[:, 16:] = True
        detection = surgery.evidence_detection(evidence, domain, rhd.DEFAULT_RHD_CONFIG)
        self.assertEqual(detection.regions, [(20, 2, 4, 4)])
        self.assertEqual(detection.masks[0].shape, (4, 4))


class DetectionReuseTests(unittest.TestCase):
    def test_prepared_and_donated_flips_leave_cached_source_pixels_immutable(self):
        from beamxp.core.texture_cache import DecodedTextureCache

        region = (3, 4, 5, 2)
        empty = rhd.SharedLayerRegionEvidence((32, 32), (), (), ())
        marked = replace(empty, regions=(region,), rotations=(None,), masks=(None,),
                         target_stage_keys=("baseColorMap",))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            member = "panel.png"
            texture = root / member
            original = np.arange(32 * 32 * 4, dtype=np.uint8).reshape(32, 32, 4)
            Image.fromarray(original).save(texture)
            part = rhd.DaePart("panel", "panel", "panel", "panel", np.eye(4), ())
            binding = SimpleNamespace(dae_material="panel", materials_member="m", material_key="panel",
                                      stage_key="baseColorMap", kind="colour")
            domain = np.zeros((32, 32), bool)
            domain[:, :16] = True
            masks = rhd.DomainMasks(domain, np.zeros_like(domain), 0, 1, 0, 1)
            cache = DecodedTextureCache(root / 'cache')
            config = replace(rhd.DEFAULT_RHD_CONFIG, write_debug_overlays=False, write_preview_png=False,
                             enable_skewed_region_filter=False, region_boundary_blend_px=0.)
            with (patch.object(rhd, 'scoped_parts_using_material', return_value=[(part, binding)]),
                  patch.object(rhd, 'material_symbols_for_binding', return_value=('panel',)),
                  patch.object(rhd, 'extract_archive_member', return_value=texture),
                  patch.object(rhd, 'authoritative_visibility_masks_for_layer_bindings', return_value=()),
                  patch.object(rhd, 'decoded_texture_cache', return_value=cache)):
                for evidence, donate in [(empty, False), (marked, False), (empty, True)]:
                    outputs = []
                    for enabled in (False, True):
                        ledger = rhd.SharedLayerRegionLedger()
                        if donate:
                            ledger.record_evidence('relief', marked)
                        pixels = []
                        result = rhd.build_rhd_texture(
                            SimpleNamespace(materials=[]), object(), member, root / str(enabled),
                            replace(config, enable_decoded_texture_cache=enabled), rhd.DEFAULT_CONFIG,
                            part_scope=[part], masks=masks, prepared_evidence=evidence, shared_layer_regions=ledger,
                            pixel_sink=lambda *args, pixels=pixels: pixels.append(args[-1].tobytes()), log=lambda _: None)
                        self.assertEqual(bool(pixels), bool(evidence.regions) or donate)
                        outputs.append((pixels, result.report['changed_texels'], result.in_place_flips))
                    self.assertEqual(outputs[0], outputs[1])
                    np.testing.assert_array_equal(cache.pixels(texture), original)

    def test_failed_source_supplies_no_evidence_and_other_layers_still_run(self):
        tasks = [rhd.TextureCorrectionTask(member, "panel", (), None, 0)
                 for member in ("bad", "good")]
        context = {"archive": None, "loaded": None, "config": None,
                   "mser_config": None, "relief_mser_config": None, "session": None}

        def detect(_archive, _loaded, member, *_args, **kwargs):
            if member == "bad":
                raise ValueError("unreadable texture")
            kwargs["shared_layer_regions"].record(member, (16, 16), [(1, 1, 4, 4)], [None])

        lines = []
        with patch.object(rhd, "build_rhd_texture", side_effect=detect):
            evidence = dict(surgery._detect_group(tasks, Path("unused"), context, log=lines.append))
        self.assertEqual(list(evidence), [surgery.evidence_key("good", "panel", ("", ""))])
        self.assertIn("unreadable texture", lines[0])

    def test_shared_layer_prepass_reuses_evidence_without_reading_texture(self):
        evidence = rhd.SharedLayerRegionEvidence(
            (64, 64), ((4, 4, 8, 8), (40, 4, 8, 8)), (None, None),
            (np.ones((8, 8), dtype=bool), np.ones((8, 8), dtype=bool)),
            target_stage_keys=("normalMap",),
        )
        mirror = np.zeros((32, 32), dtype=bool)
        mirror[:, 16:] = True
        task = rhd.TextureCorrectionTask(
            "colour", "panel", (), rhd.DomainMasks(mirror, ~mirror, 0, 1, 1, 1), 0,
            prepared_evidence=evidence,
        )
        ledger = rhd.SharedLayerRegionLedger()
        with patch.object(rhd, "build_rhd_texture", side_effect=AssertionError("duplicate texture read")):
            error = rhd._record_texture_task_layer_evidence(
                task, Path("unused"), {"config": rhd.DEFAULT_RHD_CONFIG}, ledger,
            )
        self.assertIsNone(error)
        self.assertEqual(ledger.layers["colour"].size, (64, 64))
        self.assertEqual(ledger.layers["colour"].regions, ((40, 4, 8, 8),))
        np.testing.assert_array_equal(ledger.layers["colour"].masks[0], evidence.masks[1])
        self.assertEqual(ledger.layers["colour"].target_stage_keys, ("normalMap",))

    def test_preparation_and_correction_detect_once_even_with_a_new_worker_session(self):
        self.check_reuse([(4, 4, 6, 6)])

    def test_full_texture_shortcut_cannot_invent_a_glyph_on_a_blank_texture(self):
        self.check_reuse([])

    def check_reuse(self, regions):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "source.png"
            Image.new("RGBA", (64, 64), (64, 64, 64, 255)).save(source)
            part = rhd.DaePart("panel", "panel", "panel", "panel", np.eye(4), ())
            binding = SimpleNamespace(
                dae_material="panel", materials_member="materials", material_key="panel",
                stage_key="baseColorMap", kind="colour",
            )
            masks = rhd.DomainMasks(np.ones((64, 64), dtype=bool), np.zeros((64, 64), dtype=bool), 0, 2, 0, 1)
            task = rhd.TextureCorrectionTask("source.png", "panel", (part,), masks, 0, ("materials", "panel"))
            config = rhd.RhdTextureConfig(
                enable_repeat_filter=False, write_debug_overlays=False, write_preview_png=False,
                enable_simple_uv_domain_fallback=False,
            )
            context = {"archive": SimpleNamespace(materials=[]), "loaded": object(), "config": config,
                       "mser_config": rhd.DEFAULT_CONFIG, "relief_mser_config": rhd.DEFAULT_RELIEF_DETECTION_CONFIG,
                       "session": rhd.ProductionDetectionSession()}
            detection = rhd.RegionDetection(
                source="colour", detected=len(regions), regions=regions,
                rotations=[None] * len(regions), masks=[np.ones((h, w), dtype=bool) for _, _, w, h in regions],
            )
            with (
                patch.object(rhd, "scoped_parts_using_material", return_value=[(part, binding)]),
                patch.object(rhd, "material_symbols_for_binding", return_value=("panel",)),
                patch.object(rhd, "extract_archive_member", return_value=source),
                patch.object(rhd, "authoritative_visibility_masks_for_layer_bindings", return_value=()),
                patch.object(rhd, "material_mesh_seam_extents", return_value=None),
                patch.object(rhd, "normal_maps_for_layer_bindings", return_value=()),
                patch.object(rhd, "detect_layer_regions_with_glyph_lab", return_value=detection) as detector,
            ):
                values = dict(surgery._detect_group((task,), directory, context))
                evidence = values[surgery.evidence_key(task.member, task.material, task.material_layer_scope)]
                self.assertEqual(list(evidence.regions), regions)
                task.prepared_evidence = pickle.loads(pickle.dumps(evidence))
                context["session"] = rhd.ProductionDetectionSession()
                outcomes = rhd._run_texture_correction_task_group((task,), directory, context)
                self.assertIsNone(outcomes[0].error)
                detector.assert_called_once()


class DetectionProgressTests(unittest.TestCase):
    def check_progress(self, *, workers=2, retry=False):
        events = []
        observed_before_first = []
        observed_at_retry = []
        part = SimpleNamespace(key="panel")

        def completed():
            return [event["current"] for event in events
                    if event["phase"] == "detect_surgery_glyphs" and event["event"] == "progress"]

        def values(tasks):
            task = tasks[0]
            return [(surgery.evidence_key(task.member, task.material, task.material_layer_scope), task.member)]

        class FirstFuture(Future):
            def result(self, timeout=None):
                if not self.done():
                    observed_before_first.extend(completed())
                    if retry:
                        self.set_exception(RuntimeError("worker unavailable"))
                    else:
                        self.set_result(self.outcome)
                return super().result(timeout)

        class Pool:
            def __init__(self, **kwargs):
                self.count = 0

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def submit(self, _function, tasks, _directory):
                self.count += 1
                outcome = (values(tasks), None)
                if self.count == 1:
                    future = FirstFuture()
                    future.outcome = outcome
                else:
                    future = Future()
                    future.set_result(outcome)
                return future

        def detect(tasks, *_args, **_kwargs):
            observed_at_retry.extend(completed())
            return values(tasks)

        bindings = {member: [(part, SimpleNamespace(
            dae_material=member, materials_member="materials", material_key=member,
            stage_key="baseColorMap",
        ))] for member in ("first", "second")}

        def jobs(_loaded, entries):
            binding = entries[0][1]
            return [SimpleNamespace(material=binding.dae_material, materials_member="materials",
                                    material_key=binding.material_key, part=part, symbols={"panel"})]

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "source.png"
            Image.new("RGBA", (16, 16)).save(source)
            context = {"archive": object(), "loaded": SimpleNamespace(path=directory / "source.dae"),
                       "config": rhd.RhdTextureConfig(texture_job_workers=workers),
                       "mser_config": None, "relief_mser_config": None}
            with (
                patch.object(rhd, "correction_jobs_for_texture", side_effect=jobs),
                patch.object(rhd, "extract_archive_member", return_value=source),
                patch.object(rhd, "build_domain_masks", return_value=object()),
                patch.object(surgery, "ProcessPoolExecutor", Pool),
                patch.object(surgery, "_detect_group", side_effect=detect),
                patch.object(surgery, "gate_surgery_candidates"),
            ):
                evidence = surgery.prepare_surgery_glyphs(
                    bindings, context, directory, {}, lambda _: None, progress=events.append,
                )
        self.assertEqual(list(evidence.values()), ["second", "first"] if retry else ["first", "second"])
        self.assertEqual(completed(), [1, 2])
        for phase in ("prepare_surgery_masks", "detect_surgery_glyphs", "qualify_surgery"):
            updates = [event for event in events if event["phase"] == phase]
            self.assertEqual(updates[0]["current"], 0)
            self.assertEqual(updates[-1]["current"], updates[-1]["total"])
        return observed_before_first, observed_at_retry

    def test_parallel_completions_are_reported_before_waiting_for_first_group(self):
        before, _ = self.check_progress()
        self.assertEqual(before, [1])

    def test_failed_worker_is_counted_once_after_retry(self):
        before, at_retry = self.check_progress(retry=True)
        self.assertEqual(before, [1])
        self.assertEqual(at_retry, [1])

    def test_serial_detection_has_the_same_counters(self):
        self.check_progress(workers=1)


if __name__ == "__main__":
    unittest.main()
