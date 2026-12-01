"""2026-11-09: A prepared build scope is exact, portable and isolated."""

from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_jbeam_structures import context_for

from beamxp import build_preparation
from beamxp import hand_drive_core as core
from beamxp.preparation_process import ProcessPreparation
from beamxp.prepared_build import load_inputs, prepare_inputs, revision_key


def test_revision_reuses_portable_key_but_observes_nested_edits(tmp_path, monkeypatch):
    from beamxp import prepared_build

    context, conversion = example(tmp_path)
    context.preview_by_id = {"panel": {"positions": [1.0, 2.0, 3.0]}}
    encoder = Mock(wraps=prepared_build._identity_bytes)
    monkeypatch.setattr(prepared_build, "_identity_bytes", encoder)
    first = revision_key(context, conversion)
    assert revision_key(context, conversion) == first
    assert encoder.call_count == 1
    context.preview_by_id["panel"]["positions"][0] = -1.0
    second = revision_key(context, conversion)
    assert second != first and encoder.call_count == 2
    conversion["parts"]["mesh"]["mode"] = "skip"
    third = revision_key(context, conversion)
    assert third != second and encoder.call_count == 2
    context.source_zip.write_bytes(b"new source")
    assert revision_key(context, conversion) != third
    assert encoder.call_count == 3


def test_portable_revision_matches_existing_prepared_files(tmp_path):
    from beamxp.conversion_preparation import snapshot_key
    from beamxp.jbeam_preparation import _stamp
    from beamxp.prepared_build import VERSION, identity

    context, conversion = example(tmp_path)
    source = {key: value for key, value in vars(context).items()
              if not key.startswith("_") and not key.endswith("_cache")}
    expected = identity((VERSION, source, [_stamp(context.source_zip)], snapshot_key(context, conversion)[1]))
    assert revision_key(context, conversion) == expected


def test_texture_fix_edits_reuse_final_swaps_across_reload(tmp_path, monkeypatch):
    from beamxp.build_preparation import set_texture_scope

    context, conversion = example(tmp_path)
    def make_inputs(*args, **kwargs):
        inputs = SimpleNamespace(object_modes={"mesh": "mirrorStructural"}, structural_sources={"mesh": "twin"},
                                 prop_meshes={"mesh"}, flexbody_meshes=set(), node_mirror_map={})
        set_texture_scope(core, conversion, inputs)
        return inputs
    compute = Mock(side_effect=make_inputs)
    monkeypatch.setattr(build_preparation, "prepare_build_inputs", compute)
    empty, old = prepare_inputs(core, context, conversion)
    assert not empty.texture_correction_source_ids
    context = SimpleNamespace(**{k: v for k, v in vars(context).items() if not k.startswith("_")})
    conversion["parts"]["mesh"]["textureCorrection"] = True
    inputs, token = prepare_inputs(core, context, conversion)
    assert old != token
    assert inputs.texture_correction_targets == {"twin": {"mesh"}}
    assert inputs.force_mirrored_dependency_ids == {"twin"}
    assert load_inputs(context, conversion, old) is None
    assert load_inputs(context, conversion, token).texture_correction_targets == inputs.texture_correction_targets
    assert compute.call_count == 1


def test_edit_after_visual_publication_reuses_scope_and_still_validates_physics(tmp_path, monkeypatch):
    from concurrent.futures import CancelledError

    context, conversion = example(tmp_path)
    visual = SimpleNamespace(object_modes={"mesh": "mirror"}, structural_sources={},
                             flexbody_meshes={"mesh"}, prop_meshes=set(), node_mirror_map={})
    def prepare(*args, before_fallback, **kw):
        before_fallback(visual)
        raise CancelledError()
    compute = Mock(side_effect=prepare)
    monkeypatch.setattr(build_preparation, "prepare_build_inputs", compute)
    with pytest.raises(CancelledError):
        prepare_inputs(core, context, conversion, before_fallback=lambda _: None)
    conversion["parts"]["mesh"]["textureCorrection"] = True
    def validate(core, context, conversion, inputs, publish, check):
        assert inputs.texture_correction_source_ids == {"mesh"}
        publish(inputs)
        return inputs
    fallback = Mock(side_effect=validate)
    monkeypatch.setattr(build_preparation, "resolve_build_fallback", fallback)
    published = Mock()
    _, token = prepare_inputs(core, context, conversion, before_fallback=published)
    assert compute.call_count == fallback.call_count == published.call_count == 1
    assert load_inputs(context, conversion, token).texture_correction_source_ids == {"mesh"}


def test_shared_component_tables_have_value_identity_and_are_not_retained_across_calls():
    import copy

    from beamxp.jbeam_preparation import _canonical
    from beamxp.prepared_build import identity

    table = {"mount": {"x": 1.5, "enabled": True}, "unused": {}}
    scope = {"$components": table, "$components.mount": table["mount"]}
    selected = {"part": scope, "instance": scope}
    duplicated = {"part": copy.deepcopy(scope), "instance": copy.deepcopy(scope)}
    assert identity(selected) == identity(duplicated)
    assert _canonical(selected) == _canonical(duplicated)
    key, canonical = identity(selected), _canonical(selected)
    table["mount"]["x"] = 2.5
    assert identity(selected) != key
    assert _canonical(selected) != canonical
    assert identity(dict(reversed(selected.items()))) != identity(selected)


def remote_key(context, conversion, _cancelled, _progress):
    return revision_key(context, conversion)


def example(tmp_path):
    context, _ = context_for({"body": {"slotType": "main"}})
    context.project_dir = tmp_path
    context.source_zip = tmp_path / "source.zip"
    context.source_zip.write_bytes(b"source")
    context.jbeam_positioned_flexbodies = {"dashboard", "seats", "panel", "wheel"}
    return context, {"parts": {"mesh": {"mode": "mirror", "viewerVisible": True}}}


def test_handoff_reuses_completed_scope_without_sharing_mutable_results(tmp_path, monkeypatch):
    context, conversion = example(tmp_path)
    compute = Mock(return_value=SimpleNamespace(object_modes={"mesh": "mirror"}, node_mirror_map={"a": "b"}))
    monkeypatch.setattr(build_preparation, "prepare_build_inputs", compute)
    inputs, token = prepare_inputs(core, context, conversion)
    inputs.object_modes.clear()
    context._ui_only_cache = Lock()
    context.selected_parts_cache["derived"] = {"new": True}
    conversion["parts"]["mesh"]["viewerVisible"] = False
    restored = load_inputs(context, conversion, token)
    assert restored.object_modes == {"mesh": "mirror"}
    assert prepare_inputs(core, context, conversion)[1] == token
    assert compute.call_count == 1


@pytest.mark.parametrize("change", ["mode", "source", "archive", "order", "missing", "corrupt"])
def test_handoff_rejects_changed_inputs_and_missing_or_corrupt_artifacts(tmp_path, monkeypatch, change):
    context, conversion = example(tmp_path)
    context.node_positions = {"a": (1, 0, 0), "b": (-1, 0, 0)}
    monkeypatch.setattr(build_preparation, "prepare_build_inputs", Mock(return_value=SimpleNamespace(
        object_modes={}, node_mirror_map={})))
    _, token = prepare_inputs(core, context, conversion)
    path = tmp_path / "prepared" / "build_inputs" / (token["key"] + ".pickle")
    if change == "mode":
        conversion["parts"]["mesh"]["mode"] = "skip"
    elif change == "source":
        context.part_body_index["body"] = ('{"body":{"slotType":"changed"}}', "body.jbeam")
    elif change == "archive":
        context.source_zip.write_bytes(b"changed source")
    elif change == "order":
        context.node_positions = dict(reversed(list(context.node_positions.items())))
    elif change == "missing":
        path.unlink()
    else:
        path.write_bytes(b"partial")
    assert load_inputs(context, conversion, token) is None


def test_source_change_during_preparation_cannot_publish_handoff(tmp_path, monkeypatch):
    context, conversion = example(tmp_path)

    def compute(*_args, **_kwargs):
        context.source_zip.write_bytes(b"replaced")
        return SimpleNamespace(object_modes={}, node_mirror_map={})

    monkeypatch.setattr(build_preparation, "prepare_build_inputs", compute)
    with pytest.raises(RuntimeError, match="source changed"):
        prepare_inputs(core, context, conversion)
    assert not list(tmp_path.rglob("*.pickle"))


def test_handoff_identity_survives_process_boundary_and_set_order(tmp_path):
    context, conversion = example(tmp_path)
    expected = revision_key(context, conversion)
    process = ProcessPreparation(remote_key)
    try:
        assert process(context, conversion, Event(), lambda _: None) == expected
    finally:
        process.close()
