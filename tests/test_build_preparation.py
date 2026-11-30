"""2026-11-07: Authored fitment searches are independent of mesh edits."""

from unittest.mock import Mock

import pytest

from beamxp import hand_drive_core as core


def test_node_map_shared_by_planning_and_relocation_tracks_order_and_coordinates(monkeypatch):
    from test_jbeam_structures import context_for

    from beamxp.build_preparation import prepared_node_mirror_map

    context, _ = context_for({})
    context.node_positions = {"a": (1, 0, 0), "b": (-1, 0, 0), "c": (-1, 0, 0)}
    compute = Mock(wraps=core.build_node_mirror_map)
    monkeypatch.setattr(core, "build_node_mirror_map", compute)
    first = prepared_node_mirror_map(core, context)
    first.clear()
    expected = {"a": "b", "b": "a", "c": "a"}
    assert prepared_node_mirror_map(core, context) == expected
    rewrite = core.write_generated_jbeam_and_configs.__globals__["_relocation_rewrite_context"]
    assert rewrite(context)["node_mirror_map"] == expected
    assert compute.call_count == 1
    context.node_positions = dict(reversed(list(context.node_positions.items())))
    assert prepared_node_mirror_map(core, context)["a"] == "c"
    context.node_positions["a"] = (2, 0, 0)
    assert "a" not in prepared_node_mirror_map(core, context)
    assert compute.call_count == 3


def authored_context():
    from test_hand_drive_output import HandAuthoredGroupTests, context_with_parts
    example = HandAuthoredGroupTests()
    example.setUp()
    return context_with_parts(example.part_index, example.selected), example.selected


def test_transform_edits_reuse_exact_authored_groups_and_return_isolated_results(monkeypatch):
    context, _ = authored_context()
    expected = core.find_hand_authored_opposite_group(context, "trim", core.HAND_LHD, core.HAND_RHD)
    find = Mock(wraps=core.find_hand_authored_opposite_group)
    monkeypatch.setattr(core, "find_hand_authored_opposite_group", find)
    args = context, {}, {"trim": core.HAND_RHD}, {"trim": core.HAND_LHD}
    generated, groups = core.split_authored_hand_drive_targets(*args)
    assert generated == {"trim": core.HAND_RHD}
    assert groups == {"trim": expected}
    groups["trim"]["selections"].clear()
    changed = {"parts": {"mesh": {"mode": core.MODE_MIRROR, "translateOffsetY": .2}}}
    assert core.split_authored_hand_drive_targets(context, changed, *args[2:])[1] == {"trim": expected}
    find.assert_called_once()


@pytest.mark.parametrize("change", ["source", "candidate", "tree", "options", "source_hand", "target_hand"])
def test_authored_group_cache_tracks_all_search_inputs(monkeypatch, change):
    context, selected = authored_context()
    targets, hands = {"trim": core.HAND_RHD}, {"trim": core.HAND_LHD}
    core.split_authored_hand_drive_targets(context, {}, targets, hands)
    find = Mock(wraps=core.find_hand_authored_opposite_group)
    monkeypatch.setattr(core, "find_hand_authored_opposite_group", find)
    if change == "source":
        body, name = context.part_body_index["dash_lhd"]
        context.part_body_index["dash_lhd"] = body + " ", name
    elif change == "candidate":
        body, name = context.part_body_index["dash_rhd"]
        context.part_body_index["dash_rhd"] = body + " ", name
    elif change == "tree":
        selected["selected_by_slot"]["shifter_lhd"] = "shifter_A_lhd"
    elif change == "options":
        selected["part_instances"][1]["inherited_options"] = ('{"nodeMove":{"x":0.1}}',)
    elif change == "source_hand":
        hands["trim"] = core.HAND_UNKNOWN
    else:
        targets["trim"] = core.HAND_LHD
    expected = core.find_hand_authored_opposite_group(context, "trim", hands["trim"], targets["trim"])
    find.reset_mock()
    result = core.split_authored_hand_drive_targets(context, {}, targets, hands)[1]
    assert result == ({"trim": expected} if expected is not None else {})
    find.assert_called_once()
    assert core.split_authored_hand_drive_targets(context, {}, targets, hands)[1] == result
    find.assert_called_once()
