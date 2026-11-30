"""2026-11-18: Atlas neighbours cannot disable a mesh's opacity-only labels."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from mesh_segmentation_transform import glyph_evidence_cache as caching
from mesh_segmentation_transform import mask_workers
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform import surgery_glyphs as surgery


@pytest.fixture
def mixed_atlas(monkeypatch, tmp_path):
    parts = [SimpleNamespace(key=key, label=key) for key in ("radio", "button")]
    material_scope = ("materials", "panel")

    def masks(_loaded, scope, _symbols, size, *_args):
        mirror = np.zeros(size[::-1], dtype=bool)
        for part in scope:
            x = 0 if part.key == "radio" else size[0] // 2
            mirror[:, x:x + size[0] // 2] = True
        return rhd.DomainMasks(mirror, np.zeros_like(mirror), 0, 1, 0, len(scope))

    tasks = [rhd.TextureCorrectionTask(member, "panel", tuple(parts),
                                      masks(None, parts, None, (32, 32)), 0, material_scope,
                                      symbols=frozenset({"panel"}))
             for member in ("colour", "opacity")]
    events = []

    def detect(_archive, _loaded, member, _output, _config, *_args, **kwargs):
        fallback = kwargs["opacity_fallback"]
        scope = tuple(p.key for p in kwargs["part_scope"])
        events.append((member, fallback, scope))
        regions = ((20, 4, 6, 6),) if fallback else ((4, 4, 6, 6),) if member == "colour" else ()
        kwargs["shared_layer_regions"].record_evidence(member, rhd.SharedLayerRegionEvidence(
            (32, 32), regions, (None,) * len(regions), (None,) * len(regions), opacity_sources=("opacity",),
            opacity_fallback=fallback,
        ))

    monkeypatch.setattr(rhd, "build_domain_masks", masks)
    monkeypatch.setattr(rhd, "build_rhd_texture", detect)
    context = {"archive": None, "loaded": None, "config": rhd.DEFAULT_RHD_CONFIG,
               "mser_config": None, "relief_mser_config": None, "session": None}
    return tasks, context, events, tmp_path


def test_empty_mesh_gets_fallback_without_replacing_ordinary_neighbour(mixed_atlas):
    tasks, context, events, output = mixed_atlas
    values = dict(surgery._detect_group(tasks, output, context))
    assert events == [("colour", False, ("radio", "button")),
                      ("opacity", False, ("radio", "button")),
                      ("colour", True, ("button",)), ("opacity", True, ("button",))]
    for task in tasks:
        radio = surgery.evidence_for_scope(values, task.member, task.material, task.material_layer_scope,
                                           task.part_scope[:1])
        button = surgery.evidence_for_scope(values, task.member, task.material, task.material_layer_scope,
                                            task.part_scope[1:])
        assert not radio.opacity_fallback
        assert button.opacity_fallback
        assert button.regions == ((20, 4, 6, 6),)
    cache = caching.GlyphEvidenceCache(output / "cache")
    assert cache.save("a" * 64, list(values.items()))
    restored = dict(cache.load("a" * 64))
    assert restored == values


def test_failed_ordinary_layer_does_not_allow_mesh_fallback(mixed_atlas, monkeypatch):
    tasks, context, events, output = mixed_atlas
    original = rhd.build_rhd_texture

    def fail(*args, **kwargs):
        if args[2] == "opacity":
            raise ValueError("unreadable ordinary input")
        return original(*args, **kwargs)

    monkeypatch.setattr(rhd, "build_rhd_texture", fail)
    lines = []
    values = surgery._detect_group(tasks, output, context, log=lines.append)
    assert all(not fallback for _, fallback, _ in events)
    assert all(len(key) == 3 for key, _ in values)
    assert "unreadable ordinary input" in lines[0]


def test_ordinary_sibling_on_same_mesh_still_suppresses_fallback(mixed_atlas, monkeypatch):
    tasks, context, events, output = mixed_atlas
    original = rhd.build_rhd_texture

    def normal(*args, **kwargs):
        original(*args, **kwargs)
        if args[2] == "normal":
            kwargs["shared_layer_regions"].record_evidence("normal", rhd.SharedLayerRegionEvidence(
                (32, 32), ((20, 4, 6, 6),), (None,), opacity_sources=("opacity",),
            ))

    monkeypatch.setattr(rhd, "build_rhd_texture", normal)
    tasks.append(replace(tasks[0], member="normal"))
    values = surgery._detect_group(tasks, output, context)
    assert all(not fallback for _, fallback, _ in events)
    assert all(len(key) == 3 for key, _ in values)


def test_failed_opacity_layer_retains_existing_partial_failure_handling(mixed_atlas, monkeypatch):
    tasks, context, _events, output = mixed_atlas
    # 2026-11-22: Single-mesh fallback retains its existing partial retry path.
    tasks = [replace(task, part_scope=task.part_scope[:1]) for task in tasks]
    original = rhd.build_rhd_texture

    def fail(*args, **kwargs):
        if kwargs["opacity_fallback"] and args[2] == "opacity":
            raise ValueError("unreadable opacity input")
        original(*args, **kwargs)
        if not kwargs["opacity_fallback"]:
            ledger = kwargs["shared_layer_regions"]
            ledger.layers[args[2]] = replace(ledger.layers[args[2]], regions=(), rotations=(), masks=())

    monkeypatch.setattr(rhd, "build_rhd_texture", fail)
    lines = []
    values = surgery._detect_group(tasks, output, context, log=lines.append)
    assert len(values) == 1
    assert values[0][0][0] == "colour"
    assert "unreadable opacity input" in lines[0]


def test_empty_meshes_detect_separately_and_shared_scope_keeps_both(mixed_atlas, monkeypatch):
    tasks, context, events, output = mixed_atlas
    original = rhd.build_rhd_texture

    def detect(*args, **kwargs):
        original(*args, **kwargs)
        ledger = kwargs['shared_layer_regions']
        bounds = () if not kwargs['opacity_fallback'] else (
            (4, 4, 6, 6) if kwargs['part_scope'][0].key == 'radio' else (20, 4, 6, 6),)
        ledger.layers[args[2]] = replace(ledger.layers[args[2]], regions=bounds,
                                       rotations=(None,) * len(bounds), masks=(None,) * len(bounds))

    monkeypatch.setattr(rhd, 'build_rhd_texture', detect)
    values = dict(surgery._detect_group(tasks, output, context))
    assert all(len(parts) == 1 for _member, fallback, parts in events if fallback)
    for task in tasks:
        merged = surgery.evidence_for_scope(values, task.member, task.material,
                                            task.material_layer_scope, task.part_scope)
        assert set(merged.regions) == {(4, 4, 6, 6), (20, 4, 6, 6)}
        assert merged.opacity_fallback


def test_failed_per_mesh_fallback_is_not_published_as_empty(mixed_atlas, monkeypatch):
    tasks, context, _events, output = mixed_atlas
    original = rhd.build_rhd_texture

    def fail(*args, **kwargs):
        if kwargs['opacity_fallback']:
            raise ValueError('unreadable opacity input')
        return original(*args, **kwargs)

    monkeypatch.setattr(rhd, 'build_rhd_texture', fail)
    with pytest.raises(ValueError, match='unreadable opacity input'):
        surgery._detect_group(tasks, output, context)


def test_mixed_policies_keep_separate_corrected_atlases(mixed_atlas):
    tasks, context, _events, _output = mixed_atlas
    jobs = [rhd.TextureCorrectionJob(p, "panel", frozenset({"panel"}), "materials", "panel")
            for p in tasks[0].part_scope]
    merged, _ = mask_workers.measure_domains(
        jobs, "colour", (32, 32), None, context["config"], {}, mask_workers.MaskMemo(), {},
        None, lambda _: None, {("panel", ("materials", "panel"), "button")},
    )
    assert [[p.key for p in scope] for _, _, scope, _ in merged] == [["radio"], ["button"]]
    assert not np.any(merged[0][3].mirror & merged[1][3].mirror)
