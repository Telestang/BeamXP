"""2026-11-08: Clearance inputs invalidate geometry, not identical pixel work."""

import copy
import xml.etree.ElementTree as ET
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from beamxp.core.work_cache import WorkCache
from mesh_segmentation_transform import correction_work_cache as work
from mesh_segmentation_transform import glyph_evidence_cache as glyphs
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform import steering_columns


def column(mesh="panel", *, delta=0.):
    active = (("bumper", "mirror", tuple(np.eye(4).flat), 1., delta),)
    return mesh, (0., 0., 0.), (0., 1., 0.), .1, active


@pytest.fixture
def pixel_case(tmp_path, monkeypatch):
    original = np.full((32, 32, 4), 255, np.uint8)
    original[5:11, 5:7, :3] = 0
    original[9:11, 5:11, :3] = 0
    source = tmp_path / "source.png"
    Image.fromarray(original).save(source)
    part = rhd.DaePart("panel", "Panel", "panel-id", "panel-name", np.eye(4), ())
    binding = rhd.ArchiveTextureBinding("panel", "panel", "materials", "source.png", "source.png")
    mirror = np.zeros((32, 32), bool)
    mirror[:, :16] = True
    masks = rhd.DomainMasks(mirror, ~mirror, 0., 2, 2, 1)
    task = rhd.TextureCorrectionTask("source.png", "panel", (part,), masks, 0, ("materials", "panel"),
        prepared_evidence=rhd.SharedLayerRegionEvidence((32, 32), ((5, 5, 6, 6),), (None,),
                                                        (np.ones((6, 6), bool),)))
    config = replace(rhd.DEFAULT_RHD_CONFIG, enable_repeat_filter=False, write_debug_overlays=False,
                     write_preview_png=False, enable_simple_uv_domain_fallback=False)
    context = {"archive": SimpleNamespace(materials=[]),
               "loaded": SimpleNamespace(tree=ET.ElementTree(ET.fromstring("<COLLADA/>")), unit_scale=1.),
               "config": config, "mser_config": rhd.DEFAULT_CONFIG,
               "relief_mser_config": rhd.DEFAULT_RELIEF_DETECTION_CONFIG,
               "session": rhd.ProductionDetectionSession()}
    monkeypatch.setattr(rhd, "extract_archive_member", lambda *_: source)
    monkeypatch.setattr(rhd, "scoped_parts_using_material", lambda *_: [(part, binding)])
    monkeypatch.setattr(rhd, "material_symbols_for_binding", lambda *_: ("panel",))
    monkeypatch.setattr(rhd, "normal_maps_for_layer_bindings", lambda *_: ())
    monkeypatch.setattr(rhd, "authoritative_visibility_masks_for_layer_bindings", lambda *_: ())
    monkeypatch.setattr(work, "work_cache", lambda name: WorkCache(tmp_path / name))
    return SimpleNamespace(task=task, context=context, original=original)


def identities(case, *, columns=(), task=None):
    context = {**case.context, "config": replace(case.context["config"], steering_columns=columns)}
    tasks = (task or case.task,)
    return glyphs.EvidenceRecipe(context).key(tasks), work.group_key(tasks, context)


def test_column_only_changes_reuse_original_face_evidence_and_pixel_identity(pixel_case, tmp_path):
    initial = identities(pixel_case)
    assert identities(pixel_case, columns=(column(),)) == initial
    assert identities(pixel_case, columns=(column(delta=.75), column("another-panel"))) == initial
    cache = glyphs.GlyphEvidenceCache(tmp_path / "evidence")
    evidence = pixel_case.task.prepared_evidence
    source = ("source.png", "panel", ("materials", "panel"))
    assert cache.save(initial[0], [(source, evidence)])
    restored = cache.load(identities(pixel_case, columns=(column(delta=.75),))[0])
    assert restored[0][0] == source
    np.testing.assert_array_equal(restored[0][1].masks[0], evidence.masks[0])


@pytest.mark.parametrize("field,value", [
    ("mirror", np.ones((32, 32), bool)),
    ("rigid", np.zeros((32, 32), bool)),
    ("conflict_coverage", .25),
    ("axis_map", np.ones((32, 32), np.uint8)),
    ("mirrored_uv", (np.array([[0., 0.], [1., 0.], [1., 1.]]),)),
    ("mirrored_xyz", (np.array([[0., 0., 0.], [1., 0., 0.], [1., 0., 1.]]),)),
    ("island_triangle_groups", ((np.array([[0., 0.], [1., 0.], [1., 1.]]),),)),
])
def test_final_domain_changes_still_invalidate_both_caches(pixel_case, field, value):
    original = identities(pixel_case, columns=(column(),))
    changed = replace(pixel_case.task, masks=replace(pixel_case.task.masks, **{field: value}))
    actual = identities(pixel_case, columns=(column(delta=.5),), task=changed)
    assert all(before != after for before, after in zip(original, actual))


def test_changed_prepared_evidence_still_invalidates_pixel_work(pixel_case):
    original = identities(pixel_case)
    evidence = replace(pixel_case.task.prepared_evidence, masks=(np.eye(6, dtype=bool),))
    actual = identities(pixel_case, task=replace(pixel_case.task, prepared_evidence=evidence))
    assert actual[0] == original[0]
    assert actual[1] != original[1]


def test_changed_columns_cached_and_uncached_correction_produce_identical_pixels(pixel_case, tmp_path, monkeypatch):
    case = pixel_case
    pixels = []

    def run(name, columns, *, cached=True):
        context = {**case.context,
                   "config": replace(case.context["config"], steering_columns=columns,
                                     enable_correction_work_cache=cached),
                   "session": rhd.ProductionDetectionSession(),
                   "pixel_sink": lambda _member, _parts, _layers, rgba: pixels.append(rgba.copy())}
        # 2026-11-08: Production revisions create fresh masks; derived plan
        # caches must not hide a different result in the uncached comparison.
        outcomes = rhd._run_texture_correction_task_group((copy.deepcopy(case.task),), tmp_path / name, context)
        assert outcomes[0].error is None
        assert outcomes[0].result is not None
        return outcomes[0].result.report["in_place_flips"]

    initial_plans = run("initial", (column(),))
    assert np.any(pixels[0] != case.original)
    with monkeypatch.context() as check_hit:
        forbidden = Mock(side_effect=AssertionError("identical pixel work recomputed"))
        check_hit.setattr(rhd, "_compute_texture_correction_task_group", forbidden)
        cached_plans = run("cached", (column(delta=.75),))
        forbidden.assert_not_called()
    uncached_plans = run("uncached", (column(delta=.75),), cached=False)
    assert initial_plans == cached_plans == uncached_plans
    assert len(pixels) == 3
    np.testing.assert_array_equal(pixels[0], pixels[1])
    np.testing.assert_array_equal(pixels[1], pixels[2])


def test_unrelated_columns_reuse_normal_sweep_but_matching_clearance_still_invalidates(tmp_path, monkeypatch):
    monkeypatch.setattr(work, "work_cache", lambda name: WorkCache(tmp_path / name))
    loaded = SimpleNamespace(tree=ET.ElementTree(ET.fromstring("<COLLADA/>")), unit_scale=1.)
    part = rhd.DaePart("panel", "Panel", "panel-id", "panel-name", np.eye(4), ())
    compute = Mock(return_value={"ordinary": True})
    augment = Mock(side_effect=lambda _loaded, base, refs, _config: {**base, "references": refs})
    monkeypatch.setattr(rhd, "analyse_symmetry_sweep", compute)
    monkeypatch.setattr(steering_columns, "augment_sweep", augment)
    config = rhd.DEFAULT_RHD_CONFIG
    assert rhd.sweep_part(loaded, part, config) == {"ordinary": True}
    for other in (column("unrelated"), column("unrelated", delta=.75)):
        assert rhd.sweep_part(loaded, part, replace(config, steering_columns=(other,))) == {"ordinary": True}
    assert compute.call_count == 1
    augment.assert_not_called()
    for alias in (part.key, part.node_id, part.node_name):
        before = augment.call_count
        reference = column(alias)
        first = rhd.sweep_part(loaded, part, replace(config, steering_columns=(reference, column("other"))))
        second = rhd.sweep_part(loaded, part, replace(config, steering_columns=(reference, column("other", delta=9.))))
        assert first == second
        assert augment.call_count == before + 1
        changed = rhd.sweep_part(loaded, part, replace(config, steering_columns=(column(alias, delta=.75),)))
        assert changed != first
        assert augment.call_count == before + 2
    assert compute.call_count == 1
