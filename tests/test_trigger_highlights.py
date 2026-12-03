import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from beamxp import hand_drive_core as core
from beamxp.core.sjson import decode
from beamxp.generated_part_sharing import share_equivalent_parts
from beamxp.jbeam_structures import _table_rows
from beamxp.trigger_highlights import retarget_swapped_highlights


def part(name, **sections):
    return json.dumps({name: sections})[1:-1]


def follow():
    return {"mode": core.MODE_MIRROR_STRUCTURAL, "host": "master", "kind": "flex",
            "swap_receiver": "single", "swap_receiver_part": "opposite", "swap_receiver_index": 2}


@pytest.mark.parametrize("source_name", ["master", core.generated_mesh_name("master", core.HAND_RHD), "master_baked"])
def test_cross_part_highlight_uses_selected_receiving_row_and_preserves_other_controls(source_name):
    moved = follow()
    original = [source_name, "bezel"]
    bodies = [
        part("switches_out", triggers2=[["id"], {"mesh": original}, ["window", {"beamxpFollow": moved}],
                                        ["handle"], ["other", {"mesh": "trim", "beamxpFollow": moved}]]),
        part("other_trim", flexbodies=[["mesh"], ["single_unused"], ["single_other_trim"]]),
        part("opposite_out", flexbodies=[["mesh"], {"disable": True}, ["single_unused"],
                                         {"disable": False}, ["single_drawn"]]),
    ]
    identities = {"switches_out": ("switches", core.HAND_RHD), "opposite_out": ("opposite", core.HAND_RHD),
                  "other_trim": ("opposite", core.HAND_RHD)}
    uses = {"switches_out": {"rs"}, "opposite_out": {"rs"}, "other_trim": {"base"}}
    baked = [SimpleNamespace(configured_mesh=mesh, output_mesh=out, target_hand=core.HAND_RHD)
             for mesh, out in [("single", "single_unused"), ("single", "single_drawn"),
                               ("single", "single_other_trim"), ("master", "master_baked")]]
    retarget_swapped_highlights(core, bodies, identities, uses, baked)
    rows = [row for *_, row in _table_rows(decode(bodies[0])["switches_out"]["triggers2"])]
    assert rows[0]["mesh"] == ["single_drawn", "bezel"]
    assert rows[0]["beamxpFollow"] == moved
    assert rows[1]["mesh"] == original
    assert rows[2]["mesh"] == "trim"


def test_same_part_highlight_column_and_missing_receiver():
    moved = dict(follow(), swap_receiver_part="panel", kind="prop", swap_receiver_index=1)
    output = core.generated_mesh_name("single", core.HAND_LHD)
    bodies = [part("panel_out", props=[["func", "mesh"], ["foo", output]],
                   triggers=[["id", "mesh"], ["window", "master", {"beamxpFollow": moved}],
                             ["switch", "master", {"beamxpFollow": dict(moved, swap_receiver_index=99)}]])]
    retarget_swapped_highlights(core, bodies, {"panel_out": ("panel", core.HAND_LHD)}, {}, [])
    rows = [row for *_, row in _table_rows(decode(bodies[0])["panel_out"]["triggers"])]
    assert rows[0]["mesh"] == output
    assert rows[1]["mesh"] == "master"


def test_merged_receiver_keeps_cross_trim_highlight_on_its_actual_bake():
    first = core.BakedMeshSpec("single", "master", "baked_a", core.HAND_RHD, core.MODE_MIRROR_STRUCTURAL,
                               [[1.]], False)
    baked = [first, replace(first, output_mesh="baked_b")]
    moved = dict(follow(), swap_receiver_index=1)
    bodies = [part("opposite_a", flexbodies=[["mesh"], ["baked_a"]]),
              part("opposite_b", flexbodies=[["mesh"], ["baked_b"]]),
              part("switch_b", triggers2=[["id"], ["window", {"mesh": "master", "beamxpFollow": moved}]])]
    identities = {"opposite_a": ("opposite", core.HAND_RHD), "opposite_b": ("opposite", core.HAND_RHD),
                  "switch_b": ("switch", core.HAND_RHD)}
    uses = {"opposite_a": {"a"}, "opposite_b": {"b"}, "switch_b": {"b"}}
    linked = retarget_swapped_highlights(core, bodies, identities, uses, baked)
    parts, _ = share_equivalent_parts(bodies, identities, baked, selected_ids=set(identities), selected_uses=uses,
                                     linked_bakes=linked)
    docs = decode("{" + ",".join(parts) + "}")
    mesh = docs["opposite_a"]["flexbodies"][1][0]
    assert docs["switch_b"]["triggers2"][1][1]["mesh"] == mesh == "baked_a"
