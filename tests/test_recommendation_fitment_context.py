"""2026-11-05: Optional source geometry follows equipped instances exactly."""
from __future__ import annotations

import copy
import json
import zipfile
from contextlib import nullcontext
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import Mock, patch
from xml.etree.ElementTree import tostring

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp import mesh_preview
from beamxp.hand_drive_ui import recommendation_archives as archive_module
from beamxp.hand_drive_ui import recommendation_fitment_context as fitment_module
from beamxp.hand_drive_ui.recommendation_fitment_context import (
    _resolved_array,
    fitment_context,
)
from beamxp.hand_drive_ui.recommendation_geometry import geometry_for_ids
from beamxp.hand_drive_ui.recommendation_placement import source_context
from beamxp.optional_fitments import FitmentWitness

DAE = '''<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><unit meter="0.01"/></asset><library_geometries><geometry id="g"><mesh>
<source id="p"><float_array id="pa" count="9">0 0 0 20 0 0 0 10 5</float_array>
<technique_common><accessor source="#pa" count="3" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
<source id="u"><float_array id="ua" count="6">0 0 1 0 0 1</float_array>
<technique_common><accessor source="#ua" count="3" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common></source>
<vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
<triangles count="1" material="cloth"><input semantic="VERTEX" source="#v" offset="0"/><input semantic="TEXCOORD" source="#u" offset="1" set="0"/><p>0 0 1 1 2 2</p></triangles>
</mesh></geometry></library_geometries><library_visual_scenes><visual_scene id="scene">
<node id="parent"><translate>100 0 0</translate><node id="control"><translate>10 20 30</translate><rotate>0 0 1 90</rotate><scale>2 1 1</scale>
<node id="leaf"><translate>5 0 0</translate><instance_geometry url="#g"/></node>
</node></node></visual_scene></library_visual_scenes></COLLADA>'''


def fixture(tmp_path, kind="prop", *, repeated=False, enabled=True):
    source = tmp_path / "vehicle.zip"
    with zipfile.ZipFile(source, "w"):
        pass
    common = tmp_path / "common.zip"
    with zipfile.ZipFile(common, "w") as archive:
        archive.writestr("common.dae", DAE)
    dae = tmp_path / "source.dae"
    dae.write_text(DAE)
    main = {"slotType": "main", "components": {"enabled": enabled},
            "slots": [["type", "default", "description"], ["mount", "mount", "control", {"nodeMove": {"x": .4, "y": .5, "z": .6}}]]}
    body = {"slotType": "mount", "nodes": [["id", "posX", "posY", "posZ"],
            {"group": "mount"}, ["r", 0, 0, 0], ["x", 1, 0, 0], ["y", 0, 1, 0]],
            "triggers2": [["id", "idRef:", "idX:", "idY:", "type", "size", "baseTranslation"],
            ["switch", "r", "x", "y", "sphere", .03, {}, {"mesh": "control", "baseTranslationGlobal": {"x": 2, "y": 3, "z": 4}, "disable": "$=$components.enabled ~= true"}]]}
    if kind == "prop":
        body["props"] = [["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation", "min", "max", "offset", "multiplier"],
                         ["dummy", "control", "r", "x", "y", {}, {}, {}, 0, 1, 0, 1,
                          {"baseTranslationGlobal": {"x": 2, "y": 3, "z": 4}, "baseRotationGlobal": {"x": 0, "y": 0, "z": 37}, "disable": "$=$components.enabled ~= true"}]]
        if repeated:
            second = copy.deepcopy(body["props"][1])
            second[-1]["baseTranslationGlobal"]["x"] = 3
            body["props"].append(second)
    else:
        body["flexbodies"] = [["mesh", "[group]:"], ["control", ["mount"],
                              {"pos": {"x": 2, "y": 3, "z": 4}, "rot": {"x": 0, "y": 0, "z": 37},
                               "scale": {"x": 1, "y": 2, "z": 1}, "disable": "$=$components.enabled ~= true"}]]
    obj = core.DaeObject("control", "control", "common.dae", 1.1, .2, .3, ("g",), common)
    index = {"vehicle": (json.dumps(main), "test.jbeam"), "mount": (json.dumps(body), "test.jbeam")}
    ctx = core.VehicleContext(source, "vehicle", "vehicles/vehicle", [],
                              {"base": core.VariantInfo("base", "base.pc", None, "base")}, {"control": obj},
                              {"control": {"center": [99, 99, 99], "bounds": [[98, 98, 98], [100, 100, 100]]}}, {}, {}, tmp_path,
                              part_body_index=index, mesh_pivots={"control": (1.1, .2, .3)},
                              jbeam_positioned_flexbodies={"control"} if kind == "flex" else set())
    pc = {"mainPartName": "vehicle", "parts": {"mount": "mount"}}
    selected = core.resolve_selected_parts(pc, {}, vehicle_id="vehicle", part_body_index=index)
    witness = FitmentWitness("witness", "base", pc, selected, frozenset({"control"}), {})
    return ctx, witness, dae


@pytest.mark.parametrize("kind", ["prop", "flex"])
@pytest.mark.parametrize("reuse_archives", [False, True])
def test_equipped_geometry_matches_actual_cpu_preview_with_units_hierarchy_and_rotation(tmp_path, kind, reuse_archives):
    ctx, witness, dae = fixture(tmp_path, kind)
    before = {field.name: copy.deepcopy(getattr(ctx, field.name)) for field in fields(ctx)}
    with archive_module.source_archive_session(ctx) if reuse_archives else nullcontext():
        result = fitment_context(core, ctx, witness)
    assert result.meshes == {"control"}
    assert not result.unresolved
    assert source_context(result.context) is result.context
    item = result.context._recommendation_geometry["control"]
    assert "triangles" not in item and "appearance" not in item
    assert result.boxes[0]["at"] == pytest.approx((2.4, 3.5, 4.6))
    record = result.instances[0]
    scene = mesh_preview.build_scene({"dae_files": [{"path": str(dae)}], "instances": [{
        "dae": 0, "node": "control", "node_names": ["control"], "mesh": "control", "kind": kind,
        "matrix": record["matrix"], "mode": "skip", "keep_node_translation": True,
    }]})
    item = geometry_for_ids(result.context, ["control"])["control"]
    expected = scene.verts_stock[scene.triangles]
    assert item["triangles"] == pytest.approx(expected, abs=3e-7)
    assert "appearance" not in item
    assert geometry_for_ids(result.context, ["control"], appearance=True)["control"]["appearance"]
    assert np.asarray(result.context.preview_by_id["control"]["bounds"]) == pytest.approx(
        np.asarray([scene.verts_stock.min(axis=0), scene.verts_stock.max(axis=0)]), abs=3e-7)
    for field in fields(ctx):
        assert getattr(ctx, field.name) == before[field.name]
    assert fitment_context(core, ctx, witness) is result


def test_archive_session_reads_multiple_daes_once_and_reopens_changed_source(tmp_path, monkeypatch):
    source = tmp_path / "shared.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("first.dae", DAE)
        archive.writestr("second.dae", DAE.replace('id="control"', 'id="other"'))
    opened = []

    def open_archive(path):
        archive = zipfile.ZipFile(path)
        opened.append(archive)
        return archive

    monkeypatch.setattr(archive_module, "ZipFile", open_archive)
    context = SimpleNamespace()
    with archive_module.source_archive_session(context) as read:
        stamp = fitment_module.archive_stamp(source)
        for path in ("first.dae", "second.dae"):
            assert tostring(read(source, path, stamp).getroot()) == tostring(core.parse_dae(source, path).getroot())
        assert len(opened) == 1 and opened[0].fp is not None
        read(source, "first.dae", (str(source), stamp[1] + 1, stamp[2]))
        assert len(opened) == 2 and opened[0].fp is None
        assert opened[1].fp is not None
    assert all(archive.fp is None for archive in opened)
    assert not hasattr(context, "_recommendation_dae_reader")


def test_archive_session_limits_handles_and_cleans_up_after_bad_xml(tmp_path, monkeypatch):
    monkeypatch.setattr(archive_module.shape_source, 'CACHE_DIR', tmp_path / 'recovered')
    monkeypatch.setattr(archive_module.shape_source, '_game_executable', Mock(side_effect=ValueError("No game")))
    sources = [tmp_path / f"source-{i}.zip" for i in range(5)]
    for source in sources:
        with zipfile.ZipFile(source, "w") as archive:
            archive.writestr("valid.dae", DAE)
            archive.writestr("broken.dae", "<COLLADA>")
    opened = []

    def open_archive(path):
        archive = zipfile.ZipFile(path)
        opened.append(archive)
        return archive

    monkeypatch.setattr(archive_module, "ZipFile", open_archive)
    context = SimpleNamespace()
    with pytest.raises(ValueError, match="Shape recovery failed"), archive_module.source_archive_session(context) as read:
        for source in sources:
            read(source, "valid.dae", fitment_module.archive_stamp(source))
        assert opened[0].fp is None
        assert sum(archive.fp is not None for archive in opened) == 4
        read(sources[-1], "broken.dae", fitment_module.archive_stamp(sources[-1]))
    with archive_module.source_archive_session(context) as new_reader:
        assert new_reader is not read
    assert all(archive.fp is None for archive in opened)


def test_private_fitments_reuse_source_component_index_and_recheck_replaced_source(tmp_path, monkeypatch):
    from beamxp import component_meshes

    context, witness, _ = fixture(tmp_path)
    read = component_meshes.component_mesh_index
    reads = []

    def counted(bodies):
        reads.append(tuple(bodies))
        return read(bodies)

    monkeypatch.setattr(component_meshes, "component_mesh_index", counted)
    first, _ = fitment_module._private_context(core, context, witness)
    second, _ = fitment_module._private_context(core, context, witness)
    assert first.part_body_index is not context.part_body_index
    assert second.part_body_index is not first.part_body_index
    assert core.part_mesh_names_for_context(first, "mount") == {"control"}
    assert core.part_mesh_names_for_context(second, "mount") == {"control"}
    assert len(reads) == 1
    body = json.dumps({"slotType": "accessory", "components": {"mesh": "other"},
                       "flexbodies": [["mesh", "[group]:"], ["$=$components.mesh", ["mount"]]]})
    context.part_body_index = {**context.part_body_index, "accessory": (body, "extra.jbeam")}
    third, _ = fitment_module._private_context(core, context, witness)
    assert "other" in core.part_mesh_names_for_context(third, "accessory")
    assert len(reads) == 2
    assert "accessory" not in first.part_body_index
    assert core.part_mesh_names_for_context(first, "mount") == {"control"}


def test_distinct_instanced_placements_are_not_averaged(tmp_path):
    ctx, witness, _dae = fixture(tmp_path, repeated=True)
    result = fitment_context(core, ctx, witness)
    assert not result.meshes
    assert len(result.instances) == 2
    assert "multiple distinct" in result.unresolved["control"]
    assert "control" not in result.context.preview_by_id
    assert geometry_for_ids(result.context, ["control"]) == {}


def test_disabled_mesh_and_trigger_are_not_forced_into_private_context(tmp_path):
    ctx, witness, _dae = fixture(tmp_path, enabled=False)
    result = fitment_context(core, ctx, witness)
    assert not result.meshes
    assert not result.boxes
    assert "no enabled" in result.unresolved["control"]
    assert geometry_for_ids(result.context, ["control"], appearance=True) == {}
    assert result.context.objects["control"] is ctx.objects["control"]


def replaced_source(ctx, witness, body, name="changed"):
    ctx.part_body_index = {**ctx.part_body_index, "mount": (json.dumps(body), "test.jbeam")}
    selected = core.resolve_selected_parts(witness.pc, {}, vehicle_id="vehicle", part_body_index=ctx.part_body_index)
    return FitmentWitness(name, witness.base_config, witness.pc, selected, witness.targets, {})


@pytest.mark.parametrize("kind,section,field", [("prop", "props", "baseRotationGlobal"), ("flex", "flexbodies", "rot")])
def test_section_modifier_pose_matches_effective_inline_pose(tmp_path, kind, section, field):
    ctx, witness, _dae = fixture(tmp_path, kind)
    expected = fitment_context(core, ctx, witness)
    body = json.loads(ctx.part_body_index["mount"][0])
    modifier = body[section][1][-1].pop(field)
    body[section].insert(1, {field: modifier})
    changed = replaced_source(ctx, witness, body)
    actual = fitment_context(core, ctx, changed)
    assert actual.meshes == {"control"}
    assert np.asarray(actual.instances[0]["matrix"]) == pytest.approx(np.asarray(expected.instances[0]["matrix"]))
    assert geometry_for_ids(actual.context, ["control"])["control"]["triangles"] == pytest.approx(
        geometry_for_ids(expected.context, ["control"])["control"]["triangles"])


def test_modifier_node_move_and_inline_reset_are_resolved_before_prop_frame(tmp_path):
    ctx, witness, _dae = fixture(tmp_path)
    body = json.loads(ctx.part_body_index["mount"][0])
    body["nodes"][1]["nodeMove"] = {"x": 1, "y": 2, "z": 3}
    body["nodes"][3].append({"nodeMove": {"x": .5, "y": 2, "z": 3}})
    result = fitment_context(core, ctx, replaced_source(ctx, witness, body))
    assert result.context.node_positions["r"] == pytest.approx((1, 2, 3))
    assert result.context.node_positions["x"] == pytest.approx((1.5, 2, 3))
    assert result.context.node_positions["y"] == pytest.approx((1, 3, 3))


def test_slot_variable_names_are_not_unresolved_placement_values(tmp_path):
    ctx, witness, _dae = fixture(tmp_path)
    main = json.loads(ctx.part_body_index["vehicle"][0])
    main["slots"][1][-1]["variables"] = {"$control_kind": "dummy"}
    ctx.part_body_index["vehicle"] = (json.dumps(main), "test.jbeam")
    body = json.loads(ctx.part_body_index["mount"][0])
    body["props"][1][0] = "$control_kind"
    result = fitment_context(core, ctx, replaced_source(ctx, witness, body))
    assert result.meshes == {"control"}
    assert not result.unresolved


@pytest.mark.parametrize("problem", ["missing_group", "missing_geometry", "unresolved_expression"])
def test_unresolved_optional_surface_never_falls_back_to_indexed_raw_preview(tmp_path, problem):
    ctx, witness, _dae = fixture(tmp_path, "flex")
    body = json.loads(ctx.part_body_index["mount"][0])
    if problem == "missing_group":
        body["flexbodies"][1][1] = ["missing"]
    elif problem == "missing_geometry":
        with zipfile.ZipFile(ctx.objects["control"].dae_source_zip, "w") as archive:
            archive.writestr("common.dae", DAE.replace('<instance_geometry url="#g"/>', ''))
    else:
        body["flexbodies"][1][-1]["pos"]["y"] = "$unknown_position"
    result = fitment_context(core, ctx, replaced_source(ctx, witness, body))
    assert "control" in result.unresolved
    assert not result.meshes
    assert not result.context.preview_by_id
    assert result.context.objects["control"] is ctx.objects["control"]
    assert geometry_for_ids(result.context, ["control"], appearance=True) == {}


def test_disabled_or_unresolved_node_groups_do_not_create_a_flexbody_binding(tmp_path):
    ctx, witness, _dae = fixture(tmp_path, "flex")
    body = json.loads(ctx.part_body_index["mount"][0])
    body["nodes"][1].update({"disable": True})
    result = fitment_context(core, ctx, replaced_source(ctx, witness, body))
    assert not result.meshes
    assert not result.context.node_positions
    assert geometry_for_ids(result.context, ["control"]) == {}


def test_shared_source_geometry_reuses_unchanged_placement_across_witnesses(tmp_path):
    ctx, witness, _dae = fixture(tmp_path)
    first = fitment_context(core, ctx, witness)
    second_witness = FitmentWitness("second", witness.base_config, witness.pc, witness.selected, witness.targets, {})
    second = fitment_context(core, ctx, second_witness)
    assert first.context is not second.context
    assert first.context._recommendation_geometry["control"] is second.context._recommendation_geometry["control"]


def test_cached_part_contributions_equal_uncached_geometry(tmp_path):
    ctx, witness, _dae = fixture(tmp_path)
    first = fitment_context(core, ctx, witness)
    second_witness = FitmentWitness("second", witness.base_config, witness.pc, witness.selected, witness.targets, {})
    with patch.object(core, "iter_node_rows", wraps=core.iter_node_rows) as node_rows, \
            patch.object(core, "prop_row_world_matrix", wraps=core.prop_row_world_matrix) as matrices, \
            patch.object(fitment_module, "_placed_geometry", wraps=fitment_module._placed_geometry) as placements, \
            patch.object(fitment_module, "archive_stamp", wraps=fitment_module.archive_stamp) as stamps:
        second = fitment_context(core, ctx, second_witness)
    assert node_rows.call_count == 0
    assert matrices.call_count == placements.call_count == 0
    assert stamps.call_count == 1
    assert core.authored_mirror_rows(first.context) is core.authored_mirror_rows(second.context)
    assert first.context._recommendation_assembly_inputs is second.context._recommendation_assembly_inputs
    fresh = copy.copy(ctx)
    for name in tuple(vars(fresh)):
        if name.startswith("_recommendation_fitment_"):
            delattr(fresh, name)
    uncached = fitment_context(core, fresh, second_witness)
    assert first.context.node_positions == second.context.node_positions == uncached.context.node_positions
    assert second.instances == uncached.instances
    assert geometry_for_ids(second.context, ["control"])["control"]["triangles"] == pytest.approx(
        geometry_for_ids(uncached.context, ["control"])["control"]["triangles"])


@pytest.mark.parametrize("changed_node", ["unused", "x"])
def test_part_geometry_cache_keys_only_referenced_frame_positions(tmp_path, changed_node):
    ctx, witness, _dae = fixture(tmp_path)
    body = json.loads(ctx.part_body_index["mount"][0])
    body["props"][1][-1].pop("baseTranslationGlobal")
    body["props"][1][-1].pop("baseRotationGlobal")
    body["nodes"].append(["unused", 4, 5, 6])
    first = fitment_context(core, ctx, replaced_source(ctx, witness, body, "first"))
    node = next(row for row in body["nodes"] if isinstance(row, list) and row[0] == changed_node)
    node[3] += .3
    with patch.object(core, "prop_row_world_matrix", wraps=core.prop_row_world_matrix) as matrices:
        second = fitment_context(core, ctx, replaced_source(ctx, witness, body, "second"))
    assert matrices.call_count == (changed_node == "x")
    first_points = geometry_for_ids(first.context, ["control"])["control"]["points"]
    second_points = geometry_for_ids(second.context, ["control"])["control"]["points"]
    if changed_node == "x":
        assert not np.allclose(first_points, second_points)
    else:
        assert first_points is second_points


def test_changed_populated_group_cannot_reuse_an_unbound_contribution(tmp_path):
    ctx, witness, _dae = fixture(tmp_path, "flex")
    body = json.loads(ctx.part_body_index["mount"][0])
    body["nodes"][1]["group"] = "other"
    first = fitment_context(core, ctx, replaced_source(ctx, witness, body, "unbound"))
    assert not first.meshes
    body["nodes"][1]["group"] = "mount"
    second = fitment_context(core, ctx, replaced_source(ctx, witness, body, "bound"))
    assert second.meshes == {"control"}
    assert geometry_for_ids(second.context, ["control"])["control"]["triangles"].size


def test_known_instance_cannot_hide_another_unknown_placement_of_same_mesh(tmp_path):
    ctx, witness, _dae = fixture(tmp_path, repeated=True)
    body = json.loads(ctx.part_body_index["mount"][0])
    body["props"][2][-1]["baseTranslationGlobal"]["y"] = "$unknown_mount"
    result = fitment_context(core, ctx, replaced_source(ctx, witness, body))
    assert len(result.instances) == 1
    assert "unresolved expression" in result.unresolved["control"]
    assert not result.meshes
    assert geometry_for_ids(result.context, ["control"]) == {}


@pytest.mark.parametrize("reuse_archives", [False, True])
def test_source_archive_change_invalidates_same_witness_and_part_geometry(tmp_path, reuse_archives):
    ctx, witness, _dae = fixture(tmp_path)
    with archive_module.source_archive_session(ctx) if reuse_archives else nullcontext():
        first = fitment_context(core, ctx, witness)
        before = geometry_for_ids(first.context, ["control"])["control"]["triangles"].copy()
        with zipfile.ZipFile(ctx.objects["control"].dae_source_zip, "w") as archive:
            archive.writestr("common.dae", DAE.replace('0 0 0 20 0 0 0 10 5', '0 0 0 40 0 0 0 10 5'))
        second = fitment_context(core, ctx, witness)
    after = geometry_for_ids(second.context, ["control"])["control"]["triangles"]
    assert first is not second
    assert not np.allclose(before, after)
    assert before == pytest.approx(geometry_for_ids(first.context, ["control"])["control"]["triangles"])


def test_unavailable_source_is_retried_through_optional_fitment_and_part_caches(tmp_path, monkeypatch):
    from beamxp.hand_drive_ui.recommendation_optional import evaluate_fitment

    ctx, witness, _dae = fixture(tmp_path)
    def evaluate():
        return evaluate_fitment(core, ctx, witness, {"control"}, set(), [], set(), lambda *_args, **_kwargs: [])

    with monkeypatch.context() as unavailable, archive_module.track_shape_reads() as errors:
        unavailable.setattr(archive_module.shape_source, "parse_member", Mock(side_effect=OSError("busy")))
        _missing, fitment, usable, *_ = evaluate()
        assert not usable
        assert set(fitment["_unreadable_shapes"]) == errors == {(str(ctx.objects["control"].dae_source_zip), "common.dae")}
    assert not ctx._recommendation_fitment_contexts
    _missing, fitment, usable, *_ = evaluate()
    assert usable == {"control"}
    assert "_unreadable_shapes" not in fitment


@pytest.mark.parametrize("change", ["component", "slot_option"])
def test_changed_component_or_inherited_transform_cannot_reuse_cached_nodes(tmp_path, change):
    ctx, witness, _dae = fixture(tmp_path, "flex")
    body = json.loads(ctx.part_body_index["mount"][0])
    main = json.loads(ctx.part_body_index["vehicle"][0])
    main["components"]["pose"] = {"y": 1}
    if change == "component":
        body["nodes"][1]["nodeMove"] = {"y": "$components.pose.y"}
        body["flexbodies"][1][-1]["nodeMove"] = {"y": "$components.pose.y"}
    ctx.part_body_index["vehicle"] = (json.dumps(main), "test.jbeam")
    first = fitment_context(core, ctx, replaced_source(ctx, witness, body, "first"))
    if change == "component":
        main["components"]["pose"]["y"] = 3
    else:
        main["slots"][1][-1]["nodeMove"]["y"] += 2
    ctx.part_body_index["vehicle"] = (json.dumps(main), "test.jbeam")
    second = fitment_context(core, ctx, replaced_source(ctx, witness, body, "second"))
    assert second.context.node_positions["r"][1] - first.context.node_positions["r"][1] == pytest.approx(2)
    assert second.instances[0]["matrix"][1][3] - first.instances[0]["matrix"][1][3] == pytest.approx(2)


def test_dynamic_concatenation_scope_cache_uses_complete_variables():
    array = json.dumps([["id", "posX", "posY", "posZ"], ["$.node", 0, 0, 0]])
    cache = {}
    first = _resolved_array(core, array, {"$suffix": "one"}, cache)
    second = _resolved_array(core, array, {"$suffix": "two"}, cache)
    assert '"nodeone"' in first and '"nodetwo"' in second
    assert len(cache["arrays"]) == 2
    assert first == _resolved_array(core, array, {"$suffix": "one"}, {})
    assert second == _resolved_array(core, array, {"$suffix": "two"}, {})


def test_same_pose_material_overrides_have_separate_actual_surface_bindings(tmp_path):
    ctx, witness, _dae = fixture(tmp_path, "flex")
    body = json.loads(ctx.part_body_index["mount"][0])
    body["flexbodies"].insert(1, {"materialOverride": [["cloth", "switch_illumination"]]})
    first = fitment_context(core, ctx, replaced_source(ctx, witness, body, "lit"))
    body["flexbodies"][1]["materialOverride"] = [["cloth", "plain_trim"]]
    second = fitment_context(core, ctx, replaced_source(ctx, witness, body, "plain"))
    first_item = geometry_for_ids(first.context, ["control"], appearance=True)["control"]
    second_item = geometry_for_ids(second.context, ["control"], appearance=True)["control"]
    assert first_item is not second_item
    assert first_item["triangles"] == pytest.approx(second_item["triangles"])
    assert first.context.preview_by_id["control"]["materials"] == ("switch_illumination",)
    assert second.context.preview_by_id["control"]["materials"] == ("plain_trim",)
    assert {face[2] for face in first_item["appearance"]} == {"switch_illumination"}
    assert {face[2] for face in second_item["appearance"]} == {"plain_trim"}


@pytest.mark.parametrize("invalid", ["matrix", "points"])
def test_nonfinite_placement_or_source_points_cannot_become_partial_geometry(tmp_path, invalid):
    ctx, witness, _dae = fixture(tmp_path, "flex")
    if invalid == "points":
        with zipfile.ZipFile(ctx.objects["control"].dae_source_zip, "w") as archive:
            archive.writestr("common.dae", DAE.replace('0 0 0 20 0 0 0 10 5', '0 0 0 NaN 0 0 0 10 5'))
        result = fitment_context(core, ctx, witness)
    else:
        bad = np.eye(4)
        bad[1, 3] = np.nan
        with patch.object(core, "flexbody_row_source_matrix", return_value=bad):
            result = fitment_context(core, ctx, witness)
    assert "control" in result.unresolved
    assert not result.meshes
    assert geometry_for_ids(result.context, ["control"], appearance=True) == {}


def test_automatic_source_origin_correction_is_applied_once_in_prop_coordinates(tmp_path):
    ctx, witness, _dae = fixture(tmp_path)
    first = fitment_context(core, ctx, witness)
    corrected = FitmentWitness("corrected", witness.base_config, witness.pc, witness.selected, witness.targets, {})
    shift = np.array([.12, -.08, .03])
    with patch("beamxp.hand_drive_ui.recommendation_fitment_context.prop_origin_repair.automatic_repairs", return_value={"control": (0, 0, 0)}), \
            patch("beamxp.hand_drive_ui.recommendation_fitment_context.prop_origin_repair.preview_shifts", return_value={"control": shift}):
        second = fitment_context(core, ctx, corrected)
    before = geometry_for_ids(first.context, ["control"])["control"]["triangles"]
    after = geometry_for_ids(second.context, ["control"])["control"]["triangles"]
    expected = np.asarray(first.instances[0]["matrix"])[:3, :3] @ shift
    assert after - before == pytest.approx(np.broadcast_to(expected, before.shape))
    assert source_context(second.context) is second.context
