"""2026-11-07: Completed physical edits are scoped, isolated and reused by export."""

import copy
import json
import os
import pickle
import zipfile
from concurrent.futures import CancelledError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_jbeam_structures import context_for, fixed_receiver_net, window_net

from beamxp import hand_drive_core as core
from beamxp import jbeam_structures
from beamxp.core import sjson
from beamxp.jbeam_preparation import (
    _prune_completed,
    prepare_config_structure,
    prepare_jbeam_revision,
    prepare_structure_plan,
)


def fixture(tmp_path):
    context, selected = context_for(window_net())
    context.project_dir = tmp_path
    return context, selected


def prepare(context, selected, **changes):
    args = {"config": "config", "selected": selected, "modes": {"net_mesh": core.MODE_MIRROR},
            "magnitudes": {}, "hand": core.HAND_RHD}
    args.update(changes)
    return prepare_structure_plan(core, context, **args)


def test_prepared_latch_keeps_separate_controller_sections_and_force_modifiers(tmp_path):
    docs = fixed_receiver_net()
    docs["mechanism"] = {"slotType": "mechanism", "lidLatch": docs["net"].pop("lidLatch")}
    pairs = docs["mechanism"]["lidLatch"]["couplerNodes"]
    pairs.insert(1, {"forceCid1": "b"})
    pairs[2].append({"forceCid2": "c"})
    docs["trim"] = {"slotType": "trim", "lidLatch": {"$+openForceMagnitude": 2}}
    context, selected = context_for(docs)
    context.project_dir = tmp_path
    prepared = prepare(context, selected)
    assert prepared.plan.required_parts == {"net", "mechanism"}
    source = context.part_body_index["mechanism"][0]
    for result in (prepared, prepare(context, selected)):
        definition = sjson.decode(result.rewrite("mechanism", source))["mechanism"]["lidLatch"]
        assert definition["couplerNodes"][1:] == [
            {"forceCid1": "b_target"}, ["a_target", "n1", 0.03, "a", {"forceCid2": "c_target"}],
        ]
        assert definition["soundNode:"] == ["a_target"]
        original_trim = context.part_body_index["trim"][0]
        assert result.rewrite("trim", original_trim) == original_trim


def test_completed_plan_and_bodies_are_reused_with_independent_snapshots(tmp_path, monkeypatch):
    context, selected = fixture(tmp_path)
    expected = jbeam_structures.plan_jbeam_structures(
        core, context, "config", selected, {"net_mesh": core.MODE_MIRROR}, {}, core.HAND_RHD)
    planner = Mock(wraps=jbeam_structures.plan_jbeam_structures)
    monkeypatch.setattr(jbeam_structures, "plan_jbeam_structures", planner)
    prepared = prepare(context, selected)
    assert prepared.plan == expected
    source = context.part_body_index["net"][0]
    assert prepared.rewrite("net", source) == expected.rewrite("net", source)
    assert sjson.decode((prepared.directory / "structure.jbeam").read_text())["net"] == sjson.decode(
        expected.rewrite("net", source))["net"]
    prepared.plan.positions.clear()
    prepared.bodies.clear()
    prepared.sources.clear()
    replayed = prepare(context, selected)
    assert replayed.plan == expected
    assert replayed.rewrite("net", source) == expected.rewrite("net", source)
    planner.assert_called_once()
    # 2026-11-07: A fresh build process can consume the completed preparation.
    del context._prepared_jbeam_structures
    assert prepare(context, selected).plan == expected
    planner.assert_called_once()
    with pytest.raises(ValueError, match="source changed"):
        replayed.rewrite("net", source + " ")


def test_captured_fallback_evidence_is_reused_by_export_and_diagnostics(tmp_path, monkeypatch):
    context, selected = fixture(tmp_path)
    ordinary = prepare(context, selected, excluded_parts={'frame'})
    assert not hasattr(ordinary.plan, 'fallback_attempts')
    planner = Mock(wraps=jbeam_structures.plan_jbeam_structures)
    monkeypatch.setattr(jbeam_structures, 'plan_jbeam_structures', planner)
    diagnostic = prepare(context, selected, excluded_parts={'frame'}, capture_attempts=True)
    assert diagnostic.plan.fallback_attempts
    assert diagnostic.plan.positions == ordinary.plan.positions
    expected = copy.deepcopy(diagnostic.plan.fallback_attempts)
    diagnostic.plan.fallback_attempts.clear()
    del context._prepared_jbeam_structures
    replayed = prepare(context, selected, excluded_parts={'frame'}, capture_attempts=True)
    assert replayed.plan.fallback_attempts == expected
    exported = prepare(context, selected, excluded_parts={'frame'})
    assert exported.bodies == replayed.bodies
    planner.assert_called_once()


def test_old_cached_rejection_text_is_replaced_after_diagnostic_revision(tmp_path, monkeypatch):
    from beamxp import jbeam_preparation

    documents = window_net()
    documents['frame']['nodes'] = [row for row in documents['frame']['nodes']
                                    if not isinstance(row, list) or row[0] != 'a_target']
    context, selected = context_for(documents)
    context.project_dir = tmp_path
    planner = jbeam_structures.plan_jbeam_structures

    def legacy(*args, **kwargs):
        plan = planner(*args, **kwargs)
        for decision in plan.decisions:
            decision['reason'] = 'Attachment has no unique equivalent node at its destination.'
        return plan

    with monkeypatch.context() as old:
        old.setattr(jbeam_preparation, 'VERSION', jbeam_preparation.VERSION - 1)
        old.setattr(jbeam_structures, 'plan_jbeam_structures', legacy)
        cached = prepare(context, selected)
    refreshed = prepare(context, selected)
    assert refreshed.directory != cached.directory
    assert any('no compatible node within' in item['reason'] for item in refreshed.plan.decisions)
    assert refreshed.plan.positions == cached.plan.positions
    assert refreshed.plan.edits == cached.plan.edits


def test_visual_evidence_refresh_preserves_cached_physical_identity_and_bodies(tmp_path, monkeypatch):
    from beamxp import jbeam_visual_support

    context, selected = fixture(tmp_path)
    cached = prepare(context, selected)
    bodies = (cached.directory / 'structure.jbeam').read_bytes()
    del cached.plan.visual_support
    del cached.plan.visual_support_revision
    (cached.directory / 'structure.pickle').write_bytes(pickle.dumps(
        (cached.key, cached.plan, cached.bodies, cached.sources), protocol=5))
    del context._prepared_jbeam_structures
    monkeypatch.setattr(jbeam_structures, 'plan_jbeam_structures', Mock(side_effect=AssertionError('replanned')))
    assessment = Mock(return_value={'net_mesh': {'basis': 'accepted', 'instances': [], 'dependencies': []}})
    monkeypatch.setattr(jbeam_visual_support, 'assess', assessment)
    refreshed = prepare(context, selected)
    assert refreshed.key == cached.key and refreshed.directory == cached.directory
    assert refreshed.bodies == cached.bodies and refreshed.sources == cached.sources
    assert refreshed.plan.positions == cached.plan.positions and refreshed.plan.edits == cached.plan.edits
    assert refreshed.plan.decisions == cached.plan.decisions
    assert (cached.directory / 'structure.jbeam').read_bytes() == bodies
    assert refreshed.plan.visual_support == assessment.return_value
    del context._prepared_jbeam_structures
    assert prepare(context, selected).plan.visual_support == assessment.return_value
    assessment.assert_called_once()


@pytest.mark.parametrize("missing", [("structure.jbeam",), ("structure.pickle",),
                                    ("structure.jbeam", "structure.pickle")])
def test_worker_memory_restores_evicted_artifacts_without_replanning(tmp_path, monkeypatch, missing):
    context, selected = fixture(tmp_path)
    completed = prepare(context, selected)
    expected = {name: (completed.directory / name).read_bytes()
                for name in ("structure.jbeam", "structure.pickle")}
    for name in missing:
        (completed.directory / name).unlink()
    monkeypatch.setattr(jbeam_structures, "plan_jbeam_structures", Mock(side_effect=AssertionError("replanned")))
    restored = prepare(context, selected)
    assert restored.plan == completed.plan
    assert {name: (restored.directory / name).read_bytes() for name in expected} == expected


@pytest.mark.parametrize("change", ["mode", "magnitude", "hand", "exclude", "tolerance", "swap",
                                   "source", "variables", "position", "options", "pivot", "archive"])
def test_every_physical_input_invalidates_prepared_edits(tmp_path, monkeypatch, change):
    context, selected = fixture(tmp_path)
    context.source_zip = tmp_path / "source.zip"
    context.source_zip.write_bytes(b"first")
    first = prepare(context, selected)
    changes = {}
    if change == "mode":
        changes["modes"] = {"net_mesh": core.MODE_SKIP}
    elif change == "magnitude":
        changes["magnitudes"] = {"net_mesh": .1}
    elif change == "hand":
        changes["hand"] = core.HAND_LHD
    elif change == "exclude":
        changes["excluded_parts"] = {"net"}
    elif change == "tolerance":
        changes["symmetry_tolerance"] = .05
    elif change == "swap":
        changes["swap_sources"] = {"net_mesh": "frame_mesh"}
    elif change == "source":
        body, path = context.part_body_index["net"]
        context.part_body_index["net"] = body + " ", path
    elif change == "variables":
        selected["variables"] = {"$height": 2}
    elif change == "position":
        positions = copy.deepcopy(core.selected_node_positions_for_config(context, "config"))
        positions["n1"] = (2, .1, .1)
        monkeypatch.setattr(core, "selected_node_positions_for_config", lambda *_: positions)
    elif change == "options":
        selected["part_instances"][0]["options"] = {"nodeMove": {"x": 1}}
    elif change == "pivot":
        context.mesh_pivots["net_mesh"] = (1, 0, 0)
    else:
        context.source_zip.write_bytes(b"changed archive")
    planner = Mock(wraps=jbeam_structures.plan_jbeam_structures)
    monkeypatch.setattr(jbeam_structures, "plan_jbeam_structures", planner)
    second = prepare(context, selected, **changes)
    assert first.key != second.key
    planner.assert_called_once()


def test_other_config_and_unfitted_mesh_choices_are_scoped(tmp_path, monkeypatch):
    context, selected = fixture(tmp_path)
    first = prepare(context, selected)
    planner = Mock(wraps=jbeam_structures.plan_jbeam_structures)
    monkeypatch.setattr(jbeam_structures, "plan_jbeam_structures", planner)
    unchanged = prepare(context, selected, modes={"net_mesh": core.MODE_MIRROR, "unfitted": core.MODE_TRANSLATE},
                        magnitudes={"unfitted": 123})
    assert unchanged.key == first.key
    planner.assert_not_called()
    context.selected_parts_cache["second"] = copy.deepcopy(selected)
    assert prepare(context, selected, config="second").key != first.key
    planner.assert_called_once()


def test_cancelled_computation_publishes_no_completed_files(tmp_path):
    context, selected = fixture(tmp_path)
    count = 0

    def check():
        nonlocal count
        count += 1
        if count == 2:
            raise CancelledError()

    with pytest.raises(CancelledError):
        prepare(context, selected, cancel_check=check)
    assert not (tmp_path / "prepared").exists()


def test_corrupt_preparation_is_recomputed(tmp_path, monkeypatch):
    context, selected = fixture(tmp_path)
    first = prepare(context, selected)
    (first.directory / "structure.pickle").write_bytes(b"interrupted")
    del context._prepared_jbeam_structures
    planner = Mock(wraps=jbeam_structures.plan_jbeam_structures)
    monkeypatch.setattr(jbeam_structures, "plan_jbeam_structures", planner)
    assert prepare(context, selected).plan == first.plan
    planner.assert_called_once()


def test_archive_member_changes_invalidate_even_with_preserved_size_and_time(tmp_path, monkeypatch):
    context, selected = fixture(tmp_path)
    context.source_zip = tmp_path / "source.zip"
    with zipfile.ZipFile(context.source_zip, "w") as archive:
        archive.writestr("vehicles/synthetic/mesh.dae", "first")
    first = prepare(context, selected)
    stamp = context.source_zip.stat()
    with zipfile.ZipFile(context.source_zip, "w") as archive:
        archive.writestr("vehicles/synthetic/mesh.dae", "other")
    os.utime(context.source_zip, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert context.source_zip.stat().st_size == stamp.st_size
    planner = Mock(wraps=jbeam_structures.plan_jbeam_structures)
    monkeypatch.setattr(jbeam_structures, "plan_jbeam_structures", planner)
    assert prepare(context, selected).key != first.key
    planner.assert_called_once()


def test_source_change_during_work_does_not_publish_stale_correction(tmp_path, monkeypatch):
    context, selected = fixture(tmp_path)
    planner = jbeam_structures.plan_jbeam_structures

    def changed(*args, **kwargs):
        result = planner(*args, **kwargs)
        body, path = context.part_body_index["net"]
        context.part_body_index["net"] = body + " ", path
        return result

    monkeypatch.setattr(jbeam_structures, "plan_jbeam_structures", changed)
    with pytest.raises(RuntimeError, match="source changed"):
        prepare(context, selected)
    assert not (tmp_path / "prepared").exists()


def test_resolved_mesh_variable_participates_in_transform_identity(tmp_path, monkeypatch):
    documents = window_net()
    documents["net"]["flexbodies"][1][0] = "$netMesh"
    context, selected = context_for(documents)
    context.project_dir = tmp_path
    selected["part_variables"] = {"net": {"$netMesh": "net_mesh"}}
    first = prepare(context, selected)
    assert first.plan.positions
    planner = Mock(wraps=jbeam_structures.plan_jbeam_structures)
    monkeypatch.setattr(jbeam_structures, "plan_jbeam_structures", planner)
    second = prepare(context, selected, modes={"net_mesh": core.MODE_SKIP})
    assert second.key != first.key
    assert not second.plan.positions
    planner.assert_called_once()


def test_revision_and_export_config_entry_share_complete_results(tmp_path, monkeypatch):
    context, selected = fixture(tmp_path)
    selected["parts"] = ["frame", "net"]
    inputs = SimpleNamespace(variant_targets={"config": core.HAND_RHD}, authored_groups={}, slot_pair_plans={},
                             object_modes={"net_mesh": core.MODE_MIRROR}, structural_sources={},
                             node_mirror_map={}, translate_magnitudes={})
    conversion = {"fixJbeamStructures": True, "structureSymmetryTolerancePercent": 0}
    messages = []
    result = prepare_jbeam_revision(core, context, conversion, inputs=inputs, progress=messages.append)
    assert [event["current"] for event in messages] == [0, 1]
    assert all(event["total"] == 1 and event["phase"] == "prepare_jbeam" for event in messages)
    assert "config" in messages[-1]["message"]
    monkeypatch.setattr(jbeam_structures, "plan_jbeam_structures", Mock(side_effect=AssertionError("replanned")))
    exported = prepare_config_structure(core, context, conversion, "config", inputs=inputs, selected=selected,
                                        authored_parts=set(), exhaust_plan=None, seat_bodies={})
    assert exported.plan == result["config"].plan
    assert exported.bodies == result["config"].bodies
    assert json.loads(json.dumps(conversion)) == conversion
    assert prepare_jbeam_revision(core, context, {"fixJbeamStructures": False}, inputs=inputs) == {}


def test_retention_keeps_current_revision_and_unrelated_or_incomplete_files(tmp_path):
    context, _ = fixture(tmp_path)
    root = tmp_path / "prepared" / "jbeam"
    completed = [f"{index:064x}" for index in range(5)]
    for index, name in enumerate(completed):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "structure.jbeam").write_text("{}")
        cache = folder / "structure.pickle"
        cache.write_bytes(b"prepared")
        os.utime(cache, ns=(1_000_000_000 + index, 1_000_000_000 + index))
    unrelated = root / "user-notes"
    unrelated.mkdir()
    incomplete = root / ("f" * 64)
    incomplete.mkdir()
    (incomplete / "structure.jbeam").write_text("{}")
    _prune_completed(context, {completed[0]}, limit=3)
    assert {path.name for path in root.iterdir()} == {
        completed[0], completed[3], completed[4], unrelated.name, incomplete.name}
