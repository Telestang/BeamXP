"""2026-11-12: Steering-driven shafts must not suppress the selected wheel frame."""

from types import SimpleNamespace

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.steering_columns import references_for_config, references_for_configs


@pytest.fixture
def vehicle(monkeypatch):
    centre = (.4, 0., 1.)
    rows = [SimpleNamespace(section="props", header=["func", "mesh"],
                            effective={"mesh": name, "func": "steering", "rotation": {"y": 1}})
            for name in ("rim", "shaft", "buttons")]
    rows.append(SimpleNamespace(section="flexbodies", header=["mesh"], effective={"mesh": "dash"}))
    context = SimpleNamespace(objects=dict.fromkeys(("rim", "shaft", "buttons", "dash", "twin")),
                              mesh_pivots={"rim": centre, "shaft": (.4, -.7, .6), "buttons": centre})
    conversion = {"parts": {name: {"mode": core.MODE_TRANSLATE, "steeringRef": name == "rim"}
                            for name in ("rim", "shaft", "buttons")}}
    conversion["parts"]["dash"] = {"mode": core.MODE_MIRROR, "textureCorrection": True}
    monkeypatch.setattr("beamxp.source_structure_cache.source_visual_rows_for_config",
                        lambda *_: ({}, (rows, [])))
    monkeypatch.setattr(core, "part_translate_magnitude",
                        lambda _c, _v, mesh, mode=None: 0. if mesh == "dash" else .8)
    monkeypatch.setattr(core, "prop_rest_rotation_override", lambda *_: (np.eye(3), "nodes"))
    monkeypatch.setattr(core, "prop_row_pivot_position", lambda _r, _p, pivot: pivot)
    monkeypatch.setattr(core, "full_vertex_clouds_for_ids",
                        lambda _c, names: {name: np.array([[-.2, 0, 0], [.2, 0, 0], [0, .2, 0]]) for name in names})
    monkeypatch.setattr(core, "flexbody_row_source_matrix", lambda *_: np.eye(4))
    monkeypatch.setattr(core, "flexbody_row_needs_node_translation", lambda *_: False)
    monkeypatch.setattr(core, "prop_row_world_matrix", lambda *_, **__: np.eye(4))
    monkeypatch.setattr(core, "variant_target_hand", lambda *_: core.HAND_RHD)
    monkeypatch.setattr(core, "structural_mirror_sources", lambda *_: {"buttons": "twin"})
    monkeypatch.setattr(core, "selected_mesh_roles", lambda *_: ({"dash"}, set(), set()))
    return context, conversion, rows


def test_selected_engine_wheel_disambiguates_other_steering_props(vehicle):
    context, conversion, _ = vehicle
    refs = references_for_config(core, context, conversion, "road")
    assert len(refs) == 1
    assert refs[0][:4] == ("dash", (.4, 0., 1.), (0., 1., 0.), .2)
    assert {entry[0] for entry in refs[0][4]} == {"dash", "rim", "shaft", "buttons"}
    assert references_for_configs(core, context, conversion, ["road", "sport"]) == refs


def test_column_plan_reuses_all_hosts_after_edits_and_restart(vehicle, tmp_path, monkeypatch):
    from unittest.mock import Mock

    from beamxp import source_structure_cache, steering_columns

    context, conversion, rows = vehicle
    context.source_zip = tmp_path / "source.zip"
    context.source_zip.write_bytes(b"source")
    context.project_dir = tmp_path
    context.objects["fascia"] = None
    conversion["parts"]["fascia"] = {"mode": core.MODE_MIRROR, "textureCorrection": False}
    rows.append(SimpleNamespace(section="flexbodies", header=["mesh"], effective={"mesh": "fascia"}))
    monkeypatch.setattr(core, "part_translate_magnitude",
                        lambda _c, _v, mesh, mode=None: 0. if mesh in {"dash", "fascia"} else .8)
    monkeypatch.setattr(core, "selected_mesh_roles", lambda *_: ({"dash", "fascia"}, set(), set()))
    read = Mock(wraps=source_structure_cache.source_visual_rows_for_config)
    monkeypatch.setattr(source_structure_cache, "source_visual_rows_for_config", read)
    configs = ["road", "sport"]
    first, steering = steering_columns.column_plan(core, context, conversion, configs)
    assert [r[0] for r in first] == ["dash"] and steering == {"rim", "shaft", "buttons"}
    assert read.call_count == 2
    conversion["parts"]["dash"]["textureCorrection"] = False
    conversion["parts"]["fascia"]["textureCorrection"] = True
    del context._column_plan
    second, _ = steering_columns.column_plan(core, context, conversion, configs)
    assert [r[0] for r in second] == ["fascia"] and first[0][1:] == second[0][1:]
    assert read.call_count == 2
    conversion["parts"]["fascia"]["translateOffsetY"] = .2
    assert steering_columns.column_plan(core, context, conversion, configs)[0] == ()
    assert read.call_count == 4
    context.source_zip.write_bytes(b"modified source")
    steering_columns.column_plan(core, context, conversion, configs)
    assert read.call_count == 6


@pytest.mark.parametrize("problem", ["unselected", "two_refs", "not_steering", "not_moving", "duplicate"])
def test_ambiguous_or_non_engine_selection_is_not_guessed(vehicle, problem):
    context, conversion, rows = vehicle
    if problem == "unselected":
        conversion["parts"]["rim"]["steeringRef"] = False
    elif problem == "two_refs":
        conversion["parts"]["buttons"]["steeringRef"] = True
    elif problem == "not_steering":
        rows[0].effective["func"] = "rpm"
    elif problem == "not_moving":
        conversion["parts"]["rim"]["mode"] = core.MODE_SKIP
    else:
        rows.append(rows[0])
    assert references_for_config(core, context, conversion, "road") == ()


def test_single_engine_wheel_still_works_without_selected_ref(vehicle):
    context, conversion, rows = vehicle
    rows[:] = [rows[0], rows[-1]]
    conversion["parts"]["rim"]["steeringRef"] = False
    assert references_for_config(core, context, conversion, "road")


@pytest.fixture
def replacement_wheel(vehicle, monkeypatch):
    context, conversion, rows = vehicle
    rows.pop(0)
    context.mesh_pivots["buttons"] = (0., 0., 0.)
    context.mesh_pivots["hub"] = (0., 0., 0.)
    context.objects["hub"] = None
    conversion["parts"]["hub"] = {"mode": core.MODE_TRANSLATE}
    rows.append(SimpleNamespace(section="props", header=["func", "mesh"],
                                effective={"mesh": "hub", "func": "steering", "rotation": {"y": 1}}))
    monkeypatch.setattr(core, "prop_row_pivot_position",
                        lambda _r, _p, pivot: (.4, 0., 1.) if pivot == (0., 0., 0.) else pivot)
    monkeypatch.setattr(core, "full_vertex_clouds_for_ids",
                        lambda _c, names: {name: np.array([[-1., 0, 0], [1., 0, 0], [0, 1., 0]])
                                          * (.08 if name == "hub" else .2) for name in names})
    return context, conversion, rows


def test_origin_centred_replacement_and_hub_use_resolved_engine_mount(replacement_wheel):
    context, conversion, _ = replacement_wheel
    refs = references_for_config(core, context, conversion, "tuned")
    assert refs[0][:4] == ("dash", (.4, 0., 1.), (0., 1., 0.), .2)


@pytest.mark.parametrize("problem", ["different_mount", "different_axis", "far_mount", "wrong_delta"])
def test_replacement_wheel_mount_must_be_unambiguous(replacement_wheel, monkeypatch, problem):
    context, conversion, rows = replacement_wheel
    if problem == "different_mount":
        monkeypatch.setattr(core, "prop_row_pivot_position",
                            lambda text, _p, pivot: (.4, .001 if "hub" in text else 0., 1.))
    elif problem == "different_axis":
        rows[-1].effective["rotation"] = {"x": 1}
    elif problem == "far_mount":
        monkeypatch.setattr(core, "prop_row_pivot_position", lambda *_: (.4, .1, 1.))
    else:
        monkeypatch.setattr(core, "part_translate_magnitude", lambda *_: .6)
    assert references_for_config(core, context, conversion, "tuned") == ()


@pytest.mark.parametrize("mesh", ["rim", "dash"])
def test_column_rejects_non_lateral_host_or_wheel_offsets(vehicle, mesh):
    context, conversion, _ = vehicle
    conversion["parts"][mesh]["translateOffsetY"] = .1
    assert references_for_config(core, context, conversion, "road") == ()


@pytest.mark.parametrize("section", ["props", "flexbodies"])
def test_swapped_neighbour_uses_actual_twin_and_frame(vehicle, monkeypatch, section):
    context, conversion, rows = vehicle
    conversion["parts"]["buttons"]["mode"] = core.MODE_MIRROR_STRUCTURAL
    rows[2].section = section
    world = np.eye(4)
    world[:3, 3] = (.1, .2, .3)
    monkeypatch.setattr(core, "prop_row_world_matrix", lambda *_, **__: world)
    monkeypatch.setattr(core, "flexbody_row_source_matrix",
                        lambda text, *_: world if "buttons" in text else np.eye(4))
    ref = references_for_config(core, context, conversion, "road")[0]
    entry = next(e for e in ref[4] if e[0] == "buttons")
    assert entry[3:5] == ("twin", "prop" if section == "props" else "flex_local")
    np.testing.assert_array_equal(np.array(entry[2]).reshape(4, 4), world)
    mirror = np.diag([-1., 1., 1., 1.])
    expected = world @ mirror if section == "props" else mirror @ world
    np.testing.assert_array_equal(np.array(entry[5]).reshape(4, 4), expected)


def test_unknown_replacement_retains_clearance_guard(vehicle):
    context, conversion, _ = vehicle
    conversion["parts"]["buttons"]["mode"] = core.MODE_MIRROR_STRUCTURAL
    del context.objects["twin"]
    ref = references_for_config(core, context, conversion, "road")[0]
    entry = next(e for e in ref[4] if e[0] == "buttons")
    assert entry[1] == "unsupported_prop"


def test_neighbour_manual_offsets_reach_clearance_pose(vehicle):
    context, conversion, _ = vehicle
    conversion["parts"]["buttons"].update(translateOffsetY=.12, translateOffsetZ=-.03)
    ref = references_for_config(core, context, conversion, "road")[0]
    entry = next(e for e in ref[4] if e[0] == "buttons")
    np.testing.assert_allclose(np.array(entry[5]).reshape(4, 4)[:3, 3], [-.8, .12, -.03])
