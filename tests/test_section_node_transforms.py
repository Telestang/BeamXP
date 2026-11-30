"""2026-11-16: Section transforms place the Percheron's rear-mounted spare."""

import json

import pytest

from beamxp import hand_drive_core as core
from beamxp.preview_bindings import resolved_material_rows

FLEXBODIES = '''[
    ["mesh", "[group]:", "nonFlexMaterials"],
    {"nodeOffset":{"x":0, "y":"$=$stmOffsetY or 0", "z":0}},
    ["tire", ["$.spare"], [], {"pos":{"x":0.623,"y":0.430,"z":0.53},
                              "rot":{"x":0,"y":-90,"z":0}}],
    ["bracket", ["$.mount"]],
    {"nodeOffset":""},
    ["unshifted", ["body"]]
]'''


def placements(array, variables=None, inherited=()):
    return {
        core.flexbody_row_mesh(row): core.flexbody_row_source_matrix(row, inherited, variables)
        for row in core.iter_resolved_rows(array, variables)[1:]
    }


def test_spare_and_bracket_use_the_mount_instance_offset():
    for offset in (5.1, 0.0, 3.75):
        scope = {"$prefix": 3, "$stmOffsetY": offset}
        matrices = placements(FLEXBODIES, scope)
        assert matrices["tire"][1][3] == pytest.approx(.430 + offset)
        assert matrices["bracket"][1][3] == pytest.approx(offset)
        assert matrices["unshifted"][1][3] == 0
        assert matrices["tire"][0][3] == .623
        assert matrices["tire"][2][3] == .53
        rows = core.iter_resolved_rows(FLEXBODIES, scope)
        assert json.loads(rows[1])[1] == ["3spare"]
        assert len(json.loads(rows[2])) == 4


def test_spare_nodes_receive_the_same_section_offset_as_the_mesh():
    nodes = '''[["id", "posX", "posY", "posZ"],
        {"nodeOffset":{"x":0, "y":"$=$stmOffsetY or 0", "z":0}},
        ["$.spt1", 1.063, 0.153, 0.682],
        ["$.spt6", 0.623, -0.080, 0.682],
        {"nodeOffset":""},
        ["body", 0.4, 0.2, 0.3]]'''
    scope = {"$prefix": 3, "$stmOffsetY": 5.1}
    resolved = {
        name: core.pos_after_node_transforms(row, point, variables=scope)
        for name, point, row in core.iter_node_rows(nodes, scope)
    }
    assert resolved["3spt1"] == pytest.approx((1.063, 5.253, .682))
    assert resolved["3spt6"] == pytest.approx((.623, 5.020, .682))
    assert resolved["body"] == (.4, .2, .3)


def test_comma_optional_rows_keep_inline_overrides_and_one_options_cell():
    array = '''[["mesh" "[group]:" "nonFlexMaterials"]
        {"nodeMove":{"x":0 "y":5.1 "z":0}}
        ["mesh1" ["g"] [] {"nodeMove":{"x":0 "y":2 "z":0}}]
        ["mesh2" ["g"]]]'''
    rows = core.iter_resolved_rows(array)[1:]
    assert [len(json.loads(row)) for row in rows] == [4, 4]
    assert [core.flexbody_row_source_matrix(row)[1][3] for row in rows] == [2, 5.1]


def test_inline_override_is_shallow_and_does_not_leak_to_following_rows():
    array = '''[["mesh", "[group]:"],
        {"nodeMove":{"x":1,"y":5,"z":3}},
        ["override", ["g"], {"nodeMove":{"y":2}}],
        ["reset", ["g"], {"nodeMove":""}],
        ["inherited", ["g"]],
        {"nodeMove":{"z":4}},
        ["replaced", ["g"]]]'''
    matrices = placements(array)
    assert [matrices["override"][i][3] for i in range(3)] == [0, 2, 0]
    assert [matrices["reset"][i][3] for i in range(3)] == [0, 0, 0]
    assert [matrices["inherited"][i][3] for i in range(3)] == [1, 5, 3]
    assert [matrices["replaced"][i][3] for i in range(3)] == [0, 0, 4]


def test_section_reset_cancels_slot_transform_and_keeps_other_indices():
    array = '''[["mesh", "[group]:"],
        {"nodeOffset":"", "nodeMove2":{"x":1,"y":2,"z":3}},
        ["mesh1", ["g"]]]'''
    inherited = ('{"nodeOffset":{"x":0,"y":99,"z":0}}',)
    matrix = placements(array, inherited=inherited)["mesh1"]
    assert [matrix[i][3] for i in range(3)] == [1, 2, 3]


def test_numbered_rotation_uses_the_existing_engine_transform_order():
    array = '''[["mesh", "[group]:"],
        {"nodeRotate1":{"x":0,"y":0,"z":90}},
        {"nodeMove2":{"x":1,"y":0,"z":0}},
        ["mesh1", ["g"], {"pos":{"x":1,"y":0,"z":0}}]]'''
    matrix = placements(array)["mesh1"]
    assert [matrix[i][3] for i in range(3)] == pytest.approx((0, 2, 0))


def test_comments_and_disabled_rows_do_not_discard_or_leak_transforms():
    array = '''[["mesh", "[group]:"],
        {"nodeOffset":{"x":0,"y":5.1,"z":0}, "disable":true},
        ["hidden", ["g"]],
        // {"nodeOffset":{"y":99}}
        /* {"nodeOffset":""} */
        ["visible", ["g"], {"disable":false}],
        {"disable":false},
        ["next", ["g"]]]'''
    matrices = placements(array)
    assert set(matrices) == {"visible", "next"}
    assert all(matrix[1][3] == 5.1 for matrix in matrices.values())


def test_material_overrides_still_match_each_transformed_row():
    array = '''[["mesh", "[group]:"],
        {"nodeMove":{"y":5.1}, "materialOverride":[["base","first"]]},
        ["mesh1", ["g"]],
        {"nodeMove":{"y":2}, "materialOverride":[["base","second"]]},
        ["mesh1", ["g"]]]'''
    rows = resolved_material_rows(array, {})[1:]
    assert [overrides for _, overrides in rows] == [{"base": "first"}, {"base": "second"}]
    assert [core.flexbody_row_source_matrix(row)[1][3] for row, _ in rows] == [5.1, 2]
