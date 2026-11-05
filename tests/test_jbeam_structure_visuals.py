from __future__ import annotations

import json

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.jbeam_structure_visuals import (
    preserve_structure_visuals,
    supported_structure_prop,
    supported_structure_visual_frame,
)

POSITIONS = {"a": (1.0, 0.0, 0.0), "b": (1.1, 0.5, 0.0), "c": (1.2, 0.0, 0.5)}
PROP_HEADER = ["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation", "min", "max", "offset", "multiplier"]


@pytest.mark.parametrize("scale,delta", [(-1, 0.0), (1, -2.0)])
def test_static_prop_keeps_world_rest_pose_after_reference_nodes_move(scale, delta):
    row = ["constant", "converted_mesh", "a", "b", "c", {"x": 15, "y": 20, "z": -30},
           {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1,
           {"baseTranslation": {"x": 0.12, "y": -0.03, "z": 0.04}}]
    body = json.dumps({"part": {"props": [PROP_HEADER, row]}})
    after = {name: (scale * point[0] + delta, point[1], point[2]) for name, point in POSITIONS.items()}
    rewritten = preserve_structure_visuals(core, body, POSITIONS, after)
    output = sjson.decode(rewritten)["part"]["props"][1]
    old_text, new_text = json.dumps(row), json.dumps(output)
    before_rotation, _ = core.prop_rest_rotation_override(old_text, POSITIONS)
    after_rotation, _ = core.prop_rest_rotation_override(new_text, after)
    assert np.allclose(before_rotation, after_rotation, atol=1e-10)
    assert core.prop_row_pivot_position(new_text, after, None) == pytest.approx(core.prop_row_pivot_position(old_text, POSITIONS, None))
    assert output[:12] == row[:12]
    assert output[12]["baseTranslation"] == row[12]["baseTranslation"]


def test_prop_position_compensation_respects_inherited_node_transforms():
    row = ["constant", "mesh", "a", "b", "c", {"x": 0, "y": 0, "z": 0},
           {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1,
           {"baseTranslationGlobal": {"x": -1, "y": 0, "z": 0}, "baseRotationGlobal": {"x": 12, "y": 4, "z": 6}}]
    options = (json.dumps({"nodeMove": {"x": 0.2, "y": 0.1, "z": 0.3}, "nodeRotate": {"x": 15, "y": 0, "z": 20}}),)
    body = json.dumps({"part": {"props": [PROP_HEADER, row]}})
    after = {name: (-point[0], point[1], point[2]) for name, point in POSITIONS.items()}
    output = sjson.decode(preserve_structure_visuals(core, body, POSITIONS, after, options))["part"]["props"][1]
    old_text, new_text = json.dumps(row), json.dumps(output)
    assert core.prop_row_pivot_position(new_text, after, None, options) == pytest.approx(core.prop_row_pivot_position(old_text, POSITIONS, None, options))
    assert np.allclose(core.prop_rest_rotation_override(new_text, after)[0], core.prop_rest_rotation_override(old_text, POSITIONS)[0])


@pytest.mark.parametrize("suffix", [":", ":nodes"])
def test_mirror_plane_keeps_world_origin_and_normal(suffix):
    row = ["glass", "a", "b", "c", {"refBaseTranslation": {"x": 0.1, "y": 0.02, "z": 0.03}, "baseRotationGlobal": {"x": -5, "y": 0, "z": 12}}]
    body = json.dumps({"part": {"mirrors": [["mesh", f"idRef{suffix}", f"id1{suffix}", f"id2{suffix}"], row]}})
    after = {name: (-point[0], point[1], point[2]) for name, point in POSITIONS.items()}
    output = sjson.decode(preserve_structure_visuals(core, body, POSITIONS, after))["part"]["mirrors"][1]
    for index, axis in enumerate(("x", "y", "z")):
        assert after["a"][index] + output[4]["refBaseTranslation"][axis] == pytest.approx(POSITIONS["a"][index] + row[4]["refBaseTranslation"][axis])
    assert output[4]["baseRotationGlobal"] == row[4]["baseRotationGlobal"]
    assert output[:4] == row[:4]


def test_numeric_animation_is_supported_but_special_props_are_declined():
    static = {"rotation": {"x": 0, "y": 0, "z": 0}, "translation": {"x": 0, "y": 0, "z": 0}}
    assert supported_structure_prop(static)
    assert supported_structure_prop({**static, "rotation": {"z": 1}})
    assert not supported_structure_prop({**static, "translation": {"x": "$offset"}})
    assert not supported_structure_prop({**static, "baseTranslationGlobalElastic": {"x": 0}})


def test_unaffected_body_is_byte_identical():
    body = '// unchanged\n"part": {"flexbodies": [["mesh", "[group]:"], ["mesh", ["group"]]]}'
    assert preserve_structure_visuals(core, body, POSITIONS, POSITIONS) == body


def test_disabled_animated_prop_is_left_untouched():
    row = ["steering", "inactive", "a", "b", "c", {"x": 0, "y": 0, "z": 0},
           {"x": 0, "y": 0, "z": 1}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1,
           {"disable": True}]
    body = json.dumps({"part": {"props": [PROP_HEADER, row]}})
    after = {name: (-point[0], point[1], point[2]) for name, point in POSITIONS.items()}
    assert preserve_structure_visuals(core, body, POSITIONS, after) == body


def test_scoped_static_prop_vectors_are_preserved():
    row = ["constant", "mesh", "a", "b", "c", {"x": 0, "y": 0, "z": 0},
           {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": 0}, 0, 1, 0, 1]
    modifier = {"baseTranslationGlobal": {"x": -1.2, "y": 0.1, "z": 0.2},
                "baseRotationGlobal": {"x": 11, "y": -20, "z": 5}}
    body = json.dumps({"part": {"props": [PROP_HEADER, modifier, row]}})
    after = {name: (-point[0], point[1], point[2]) for name, point in POSITIONS.items()}
    output = sjson.decode(preserve_structure_visuals(core, body, POSITIONS, after))["part"]["props"]
    assert output[1] == modifier
    assert output[2][-1]["baseTranslationGlobal"] == modifier["baseTranslationGlobal"]
    assert list(output[2][-1]["baseRotationGlobal"].values()) == pytest.approx(list(modifier["baseRotationGlobal"].values()))


def test_unresolved_static_frame_is_declined_before_export():
    row = {"func": "constant", "mesh": "mesh", "idRef:": "a", "idX:": "b", "idY:": "c",
           "baseRotation": {"x": 0, "y": 0, "z": 0}, "rotation": {"x": 0, "y": 0, "z": 0},
           "translation": {"x": 0, "y": 0, "z": 0},
           "baseTranslation": {"x": "$=unknownFunction()", "y": 0, "z": 0}}
    assert not supported_structure_visual_frame(core, "props", PROP_HEADER, row, POSITIONS)
    row["baseTranslation"] = {"x": 0, "y": 0, "z": 0}
    assert supported_structure_visual_frame(core, "props", PROP_HEADER, row, POSITIONS)
    assert not supported_structure_visual_frame(core, "props", PROP_HEADER, row, {**POSITIONS, "b": POSITIONS["a"]})


def _effective(header, row):
    options = {}
    for value in row[len(header):]:
        options.update(value)
    return {**options, **dict(zip(header, row))}


def _basis(points, refs, meters):
    origin, px, py = (np.asarray(points[name]) for name in refs)
    x, y = px - origin, py - origin
    z = np.cross(y, x)
    z = z / np.linalg.norm(z)
    if meters:
        x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
    return np.column_stack((x, y, z))


def _prop_sample(row, rest, live, electrical_input):
    fields = _effective(PROP_HEADER, row)
    refs = row[2:5]
    rest_basis, live_basis = _basis(rest, refs, True), _basis(live, refs, True)
    frame_motion = live_basis @ np.linalg.inv(rest_basis)
    anchor = np.asarray(core.prop_row_pivot_position(json.dumps(row), rest, None))
    moved_anchor = live[refs[0]] + frame_motion @ (anchor - rest[refs[0]])
    rest_rotation = np.asarray(core.prop_rest_rotation_override(json.dumps(row), rest)[0])
    value = min(max(electrical_input * fields["multiplier"], fields["min"]), fields["max"]) + fields["offset"]
    x, y, z = (fields["rotation"].get(axis, 0) * value for axis in ("x", "y", "z"))
    dynamic = np.asarray(core.rotation_x_matrix(-x))[:3, :3] @ np.asarray(core.rotation_z_matrix(-z))[:3, :3] @ np.asarray(core.rotation_y_matrix(-y))[:3, :3]
    translation = _basis(live, refs, fields.get("translationUseMeters") is True) @ np.array([fields["translation"].get(axis, 0) for axis in ("x", "y", "z")]) * value
    return moved_anchor + translation + frame_motion @ rest_rotation @ dynamic @ np.array([0.12, -0.07, 0.23])


@pytest.mark.parametrize("meters", [False, True])
@pytest.mark.parametrize("scale,delta", [(-1, 0.0), (1, -2.0)])
@pytest.mark.parametrize("mixed_frame", [False, True])
def test_animated_prop_keeps_sweep_and_follows_live_physical_frame(meters, scale, delta, mixed_frame):
    row = ["steering", "converted_column", "a", "b", "c", {"x": 15, "y": 20, "z": -30},
           {"x": 7, "y": 60, "z": -11}, {"x": 0.13, "y": -0.04, "z": 0.07}, -1, 1, 0.2, -1.4,
           {"baseTranslationGlobal": {"x": -1.15, "y": 0.23, "z": 0.18},
            "baseRotationGlobal": {"x": -24, "y": 38, "z": 11}, "translationUseMeters": meters}]
    body = json.dumps({"part": {"props": [PROP_HEADER, row]}})
    after = {name: (scale * point[0] + delta, point[1], point[2]) for name, point in POSITIONS.items()}
    if mixed_frame:
        after["b"] = POSITIONS["b"]
    output = sjson.decode(preserve_structure_visuals(core, body, POSITIONS, after))["part"]["props"][1]
    motion = np.asarray(core.euler_matrix3((27, -13, 42)))
    shift = np.array([0.04, -0.03, 0.11])
    live = {name: motion @ point + shift for name, point in after.items()}
    for value in (-2, -0.2, 0, 0.7, 2):
        baseline = _prop_sample(row, POSITIONS, POSITIONS, value)
        np.testing.assert_allclose(_prop_sample(output, after, after, value), baseline, atol=1e-10)
        np.testing.assert_allclose(_prop_sample(output, after, live, value), motion @ baseline + shift, atol=1e-10)
    assert output[6] == row[6]
    assert output[8:12] == row[8:12]


def test_animated_prop_with_implicit_dae_pivot_preserves_that_pivot():
    row = ["steering", "wheel", "a", "b", "c", {"x": 15, "y": 20, "z": -30},
           {"x": 0, "y": 1, "z": 0}, {"x": 0, "y": 0, "z": 0}, -1000, 1000, 0, 1]
    after = {name: (point[0] - 2, point[1], point[2]) for name, point in POSITIONS.items()}
    assert supported_structure_visual_frame(core, "props", PROP_HEADER, _effective(PROP_HEADER, row), POSITIONS, after)
    body = json.dumps({"part": {"props": [PROP_HEADER, row]}})
    output = sjson.decode(preserve_structure_visuals(core, body, POSITIONS, after))["part"]["props"][1]
    assert "baseTranslationGlobal" not in output[-1]
    assert core.prop_row_pivot_position(json.dumps(output), after, (-0.8, 0.3, 0.2)) == (-0.8, 0.3, 0.2)
    assert output[:12] == row


def test_degenerate_prop_frame_is_declined():
    row = {"func": "steering", "mesh": "wheel", "idRef:": "a", "idX:": "b", "idY:": "c",
           "baseRotation": {}, "rotation": {"y": 1}, "translation": {}}
    degenerate = {**POSITIONS, "a": POSITIONS["b"]}
    assert not supported_structure_visual_frame(core, "props", PROP_HEADER, row, POSITIONS, degenerate)


TRIGGER_HEADER = ["id", "idRef:", "idX:", "idY:", "type", "size", "baseTranslation", "baseRotation", "translation", "rotation"]


def _trigger_pose(row, rest, live):
    fields = _effective(TRIGGER_HEADER, row)
    refs = row[1:4]
    base, action = (np.array([fields[key].get(axis, 0) for axis in ("x", "y", "z")]) for key in ("baseRotation", "rotation"))
    base_matrix = np.asarray(core.euler_matrix3((-base[0], -base[2], base[1])))
    action_matrix = np.asarray(core.euler_matrix3((-action[0], -action[2], -action[1])))
    orientation = np.array(core.trigger_frame(*(live[name] for name in refs))[1:]).T @ base_matrix @ action_matrix
    if "baseTranslationGlobal" in fields:
        point = np.array([fields["baseTranslationGlobal"].get(axis, 0) for axis in ("x", "y", "z")])
        local_anchor = np.linalg.solve(_basis(rest, refs, True), point - rest[refs[0]])
    else:
        local_anchor = np.array([fields["baseTranslation"].get(axis, 0) for axis in ("x", "y", "z")])
    translation = np.array([fields["translation"].get(axis, 0) for axis in ("x", "y", "z")])
    anchor = live[refs[0]] + _basis(live, refs, True) @ (local_anchor + translation)
    return anchor, orientation


@pytest.mark.parametrize("section", ["triggers", "triggers2"])
@pytest.mark.parametrize("scale,delta", [(-1, 0.0), (1, -2.0)])
@pytest.mark.parametrize("global_anchor", [False, True])
def test_trigger_box_keeps_corner_orientation_and_follows_moving_frame(section, scale, delta, global_anchor):
    row = ["switch", "a", "b", "c", "box", {"x": 0.2, "y": -0.3, "z": 0.1},
           {"x": 0.12, "y": -0.03, "z": 0.04}, {"x": 15, "y": 32, "z": -27},
           {"x": 0.03, "y": 0.02, "z": -0.01}, {"x": 11, "y": 17, "z": -7}]
    if global_anchor:
        row.append({"baseTranslationGlobal": {"x": -1.13, "y": 0.19, "z": 0.31}})
    after = {name: (scale * point[0] + delta, point[1], point[2]) for name, point in POSITIONS.items()}
    assert supported_structure_visual_frame(core, section, TRIGGER_HEADER, _effective(TRIGGER_HEADER, row), POSITIONS, after)
    body = json.dumps({"part": {section: [TRIGGER_HEADER, row]}})
    output = sjson.decode(preserve_structure_visuals(core, body, POSITIONS, after))["part"][section][1]
    before_anchor, before_rotation = _trigger_pose(row, POSITIONS, POSITIONS)
    anchor, rotation = _trigger_pose(output, after, after)
    np.testing.assert_allclose(anchor, before_anchor, atol=1e-10)
    np.testing.assert_allclose(rotation, before_rotation, atol=1e-10)
    motion = np.asarray(core.euler_matrix3((27, -13, 42)))
    shift = np.array([0.1, 0.2, -0.1])
    live = {name: motion @ point + shift for name, point in after.items()}
    moving_anchor, moving_rotation = _trigger_pose(output, after, live)
    np.testing.assert_allclose(moving_anchor, motion @ before_anchor + shift, atol=1e-10)
    np.testing.assert_allclose(moving_rotation, motion @ before_rotation, atol=1e-10)
    assert output[5] == row[5]
    assert output[9] == row[9]


def test_trigger_rebinds_original_moving_nodes_from_visual_only_far_side_frame():
    source_row = ["stalk", "a", "b", "c", "box", {"x": 0.03, "y": 0.04, "z": 0.05},
                  {"x": 0.1, "y": -0.2, "z": 0.03}, {"x": 14, "y": 22, "z": 5}, {}, {}]
    converted_row = [*source_row]
    converted_row[1:4] = ["far_a", "far_b", "far_c"]
    converted_row[6] = {"x": 0.3, "y": 0.1, "z": -0.04}
    converted_row[7] = {"x": -28, "y": 8, "z": 13}
    before = {**POSITIONS, **{f"far_{name}": (-point[0], point[1] + 0.2, point[2]) for name, point in POSITIONS.items()}}
    after = {**before, **{name: (-point[0], point[1], point[2]) for name, point in POSITIONS.items()}}
    source = json.dumps({"part": {"triggers2": [TRIGGER_HEADER, source_row]}})
    converted = json.dumps({"part": {"triggers2": [TRIGGER_HEADER, converted_row]}})
    output = sjson.decode(preserve_structure_visuals(core, converted, before, after, source_body=source))["part"]["triggers2"][1]
    assert output[1:4] == source_row[1:4]
    before_anchor, before_rotation = _trigger_pose(converted_row, before, before)
    anchor, rotation = _trigger_pose(output, after, after)
    np.testing.assert_allclose(anchor, before_anchor, atol=1e-10)
    np.testing.assert_allclose(rotation, before_rotation, atol=1e-10)
    live = {**after, **{name: np.asarray(after[name]) + (0, 0, 0.2) for name in POSITIONS}}
    moving_anchor, _ = _trigger_pose(output, after, live)
    np.testing.assert_allclose(moving_anchor, before_anchor + (0, 0, 0.2), atol=1e-10)


def test_trigger_partial_frame_and_special_offsets_are_declined():
    row = {"id": "switch", "idRef:": "a", "idX:": "b", "idY:": "c", "baseTranslation": {}, "baseRotation": {}}
    assert not supported_structure_visual_frame(core, "triggers2", TRIGGER_HEADER, row, POSITIONS, {**POSITIONS, "a": (-1, 0, 0)})
    assert not supported_structure_visual_frame(core, "triggers2", TRIGGER_HEADER, {**row, "baseTranslationGlobalElastic": {}}, POSITIONS)


def test_trigger_uses_verified_stationary_counterpart_with_moved_nodes():
    # 2026-11-02: The source c node remains stationary; only the live trigger
    # reference changes to its verified counterpart, completing a rigid Move.
    row = ["control", "a", "b", "c", "box", {"x": .03, "y": .04, "z": .05},
           {"x": .1, "y": .02, "z": .03}, {"x": 14, "y": 22, "z": 5}, {}, {}]
    before = {**POSITIONS, "far_c": tuple(np.asarray(POSITIONS["c"]) + (-2, 0, 0))}
    after = {**before, **{n: tuple(np.asarray(before[n]) + (-2, 0, 0)) for n in ("a", "b")}}
    body = json.dumps({"part": {"triggers2": [TRIGGER_HEADER, row]}})
    output = sjson.decode(preserve_structure_visuals(
        core, body, before, after, source_body=body,
        frame_mappings=[{"section": "triggers2", "sourceNodes": ["a", "b", "c"],
                         "targetNodes": ["a", "b", "far_c"]}],
    ))["part"]["triggers2"][1]
    assert output[1:4] == ["a", "b", "far_c"]
    original_anchor, original_rotation = _trigger_pose(row, before, before)
    anchor, rotation = _trigger_pose(output, after, after)
    np.testing.assert_allclose(anchor, original_anchor, atol=1e-10)
    np.testing.assert_allclose(rotation, original_rotation, atol=1e-10)
