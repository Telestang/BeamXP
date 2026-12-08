import json
from types import SimpleNamespace

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.core.geometry import mirrored_base_rotation_global
from beamxp.dipped_beams import direct_dipped_beam_plan
from beamxp.jbeam_structures import _table_rows
from beamxp.lamp_placement import lamp_pose_text

NODES = {"a": (0., 0., 0.), "b": (1., 0., 0.), "c": (0., 1., 0.)}
HEADER = ["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation"]
COOKIE = "art/special/BNG_light_cookie_headlight.dds"


def lamps(x, aim):
    def row(channel, kind="SPOTLIGHT", **options):
        return [channel, kind, "a", "b", "c", {}, {}, {}, options]

    return [
        HEADER, {"baseTranslationGlobal": {"x": x, "y": -1, "z": .6}, "lightBrightness": .5,
                 "baseRotationGlobal": dict(zip("xyz", aim)), "cookieName": COOKIE},
        row("lowbeam"), row("highbeam"), row("fog"), row("lowbeam", "POINTLIGHT"),
        row("lowhighbeam", baseRotationGlobal={"z": x * 25 + 7}, baseTranslationGlobal={"x": x, "y": 2}),
        row("lowbeam", cookieName="$= $lightPattern == 'RHD' and 'rhd.dds' or 'lhd.dds'"),
    ]


def plan(tables, excluded=()):
    parts = {part: (json.dumps({part: {"props": table}}), "lights.jbeam") for part, table in tables.items()}
    context = SimpleNamespace(jbeam_texts={}, part_body_index=parts)
    return direct_dipped_beam_plan(core, context, {"parts": set(parts)}, NODES, excluded, {})


def convert(part, table, aim, hand="RHD"):
    body = json.dumps({part: {"props": table}})
    result = core.clone_part_for_target(body, part, hand, "target", {}, {}, {}, {}, NODES, {}, dipped_beam_aim=aim)
    return sjson.decode(result)["target"]["props"]


def pose(table):
    _, header, _, row = next(_table_rows(table))
    source = lamp_pose_text(header, row)
    return core.prop_rest_rotation_override(source, NODES)[0], core.prop_row_pivot_position(source, NODES, None)


@pytest.mark.parametrize(("channel", "cookie"), [("lowbeam", COOKIE), ("lowhighbeam", "")])
def test_stock_pattern_reflects_in_both_directions_without_crossing_mounts(channel, cookie):
    source = {"unit_a": lamps(.6, (3, -10, 175)), "unit_b": lamps(-.6, (5, 15, 163))}
    for table in source.values():
        table[2][0] = channel
        table[1]["cookieName"] = cookie
    current = source
    reflect = np.diag([-1, 1, 1])
    for hand in ("RHD", "LHD"):
        edits = plan(current)
        assert {part: set(rows) for part, rows in edits.items()} == {"unit_a": {2}, "unit_b": {2}}
        converted = {part: convert(part, table, edits[part], hand) for part, table in current.items()}
        for part, other in (("unit_a", "unit_b"), ("unit_b", "unit_a")):
            before, after = current[part], converted[part]
            assert before[:2] == after[:2] and before[3:] == after[3:]
            assert before[2][:-1] == after[2][:-1] and after[2][-1].keys() == {"baseRotationGlobal"}
            rotation, position = pose(after)
            np.testing.assert_allclose(rotation, reflect @ pose(current[other])[0] @ reflect, atol=1e-8)
            assert position == pose(source[part])[1]
        current = converted
    for part in source:
        np.testing.assert_allclose(pose(current[part])[0], pose(source[part])[0], atol=1e-8)


def test_dipped_beam_follows_its_own_aim_when_housing_crosses():
    tables = {"a": lamps(.6, (3, -10, 175)), "b": lamps(-.6, (5, 15, 163))}
    aim = plan(tables)["a"]
    moved = lamps(-.65, (3, -10, 175))
    rotation, position = pose(convert("a", moved, aim))
    np.testing.assert_allclose(rotation, core.mirror_rotation_matrix_x(pose(tables["a"])[0]), atol=1e-8)
    assert position == (-.65, -1., .6)


def test_both_lamps_in_one_props_table_keep_separate_rotations():
    left = lamps(.6, (3, -10, 175))
    right = lamps(-.6, (5, 15, 163))
    table = left + right[1:]
    edits = plan({"assembly": table})["assembly"]
    result = convert("assembly", table, edits)
    assert set(edits) == {2, len(left) + 1}
    for section, other in ((result[:len(left)], right), ([HEADER, *result[len(left):]], left)):
        np.testing.assert_allclose(pose(section)[0], core.mirror_rotation_matrix_x(pose(other)[0]), atol=1e-8)


@pytest.mark.parametrize("case", ["symmetric", "missing", "ambiguous", "native", "custom_cookie", "animated"])
def test_unsupported_or_already_symmetric_pairs_keep_the_authored_rows(case):
    tables = {"a": lamps(.6, (3, -10, 175)), "b": lamps(-.6, (5, 15, 163))}
    if case == "symmetric":
        tables["b"] = lamps(-.6, mirrored_base_rotation_global((3, -10, 175)))
    elif case == "missing":
        del tables["b"]
    elif case == "ambiguous":
        tables["c"] = tables["b"]
    elif case == "custom_cookie":
        for table in tables.values():
            table[1]["cookieName"] = "vehicles/special/asymmetric.dds"
    elif case == "animated":
        tables["a"][2][6] = {"x": 15}
    assert not plan(tables, {"b"} if case == "native" else set())
