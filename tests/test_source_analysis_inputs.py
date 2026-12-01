"""2026-11-11: In-load source sharing preserves scope and caller isolation."""

import copy
import json
import pickle
from unittest.mock import Mock

import pytest

from beamxp import hand_drive_core as core
from beamxp import jbeam_structures
from beamxp.source_analysis_inputs import SourceAnalysisInputs
from tests.test_jbeam_structures import context_for


def test_substitution_only_changes_values_beginning_with_decoded_dollar():
    source = r'{"$slot":"$v","escaped":"\u0024v","caption":"cost $v","literal":"\\u0024v"}'
    assert json.loads(core.resolve_jbeam_row_strings(source, {"$v": 7, "$slot": "wrong key"})) == {
        "$slot": 7, "escaped": 7, "caption": "cost $v", "literal": r"\u0024v"}


def test_graph_shares_rows_but_rechecks_positions_and_returns_private_data(monkeypatch):
    context, selected = context_for({"frame": {"slotType": "main", "nodes": [
        ["id", "posX", "posY", "posZ"], ["a", 1, 0, 0]],
        "beams": [["id1:", "id2:"], ["a", "missing"]]}})
    reader = Mock(wraps=jbeam_structures._read_part_rows)
    monkeypatch.setattr(jbeam_structures, "_read_part_rows", reader)
    expected = jbeam_structures._read_graph(core, context, selected, {"a": (1, 0, 0)})
    reader.reset_mock()
    context._source_analysis_inputs = SourceAnalysisInputs()
    first = jbeam_structures._read_graph(core, context, selected, {"a": (1, 0, 0)})
    assert first == expected
    first[0]["a"].editable = False
    first[1][0].effective["posX"] = 999
    first[2]["frame"]["nodes"].clear()
    assert jbeam_structures._read_graph(core, context, selected, {"a": (1, 0, 0)}) == expected
    moved = jbeam_structures._read_graph(core, context, selected, {"a": (2, 0, 0), "missing": (0, 0, 0)})
    assert moved[0]["a"].position == (2, 0, 0)
    assert not moved[0]["a"].editable
    assert any(row.section == "beams" for row in moved[1])
    assert reader.call_count == 1


@pytest.mark.parametrize("expression,scope,changed", [
    ("$=$5wheelPos + $components.offset", {"$5wheelPos": 1, "$components.offset": 2}, {"$5wheelPos": 4}),
    ("$.node", {"$prefix": "left", "$suffix": "_a"}, {"$suffix": "_b"}),
    ("$custom key", {"$custom key": [1]}, {"$custom key": [2]}),
    ("$missing", {}, {"$missing": 3}),
    ("$='passenger_'..$seatID..'_torso'", {"$seatID": "FL"}, {"$seatID": "FR"}),
])
def test_scoped_values_invalidate_including_escaped_keys_and_nested_values(expression, scope, changed):
    inputs = SourceAnalysisInputs()
    source = json.dumps({"value": expression}).replace("$", r"\u0024")
    build = Mock(side_effect=lambda: json.loads(core.resolve_jbeam_row_strings(source, scope)))
    first = inputs.get(core, "row", (source,), scope, build)
    scope["$unrelated"] = 100
    assert inputs.get(core, "row", (source,), scope, build) == first
    assert build.call_count == 1
    scope.update(changed)
    actual = inputs.get(core, "row", (source,), scope, build)
    assert actual == json.loads(core.resolve_jbeam_row_strings(source, scope))
    assert build.call_count == 2


def test_source_and_options_changes_are_observed_and_cache_is_bounded():
    inputs = SourceAnalysisInputs(max_entries=2)
    for value in range(5):
        source = json.dumps({"value": value})
        assert inputs.get(core, "row", (source,), {}, lambda value=value: value) == value
    assert len(inputs.records) == len(inputs.dependencies) == 2
    assert inputs.get(core, "row", ('{"value": 4}', '{"nodeMove":{"x":1}}'), {}, lambda: "changed") == "changed"
    tiny = SourceAnalysisInputs(max_bytes=1)
    assert tiny.get(core, "row", ("[]",), {}, lambda: [1]) == [1]
    assert not tiny.records


def test_indirect_variable_reads_and_worker_serialization():
    inputs = SourceAnalysisInputs()
    source = '["$first"]'
    scope = {"$first": "$second", "$second": 1}
    build = lambda: core.resolve_jbeam_value(core.resolve_jbeam_value("$first", scope), scope)
    assert inputs.get(core, "indirect", (source,), scope, build) == 1
    inputs = pickle.loads(pickle.dumps(inputs))
    scope["$second"] = 2
    assert inputs.get(core, "indirect", (source,), scope, build) == 2


def test_child_source_inputs_merge_with_parent_limits_and_caller_isolation():
    parent = SourceAnalysisInputs(max_entries=2, max_bytes=100)
    child = SourceAnalysisInputs()
    parent.get(core, "parent", ("[]",), {}, lambda: [0])
    child.get(core, "child", ('["$x"]',), {"$x": 1}, lambda: [1])
    child.get(core, "child", ('["$x"]',), {"$x": 2}, lambda: [2])
    child.get(core, "large", ("[]",), {}, lambda: list(range(1000)))
    parent.merge(child)
    assert len(parent.records) == 2
    assert parent.size == sum(map(len, parent.records.values())) <= parent.max_bytes
    assert len(parent.dependencies) <= parent.max_entries
    fail = lambda: pytest.fail("child contribution was discarded")
    result = parent.get(core, "child", ('["$x"]',), {"$x": 1}, fail)
    result.append(99)
    parent.merge(child)
    assert parent.get(core, "child", ('["$x"]',), {"$x": 1}, fail) == [1]


def test_shared_node_and_group_contributions_match_selection_reader():
    documents = {"frame": {"slotType": "main", "nodes": [
        ["id", "posX", "posY", "posZ", "group"], ["$.a", "$height", 0, 0, "$group"]],
        "pressureWheels": [["name", "group", "hubGroup"], ["wheel", "tyre", "hub"]]}}
    context, selected = context_for(documents)
    inputs = SourceAnalysisInputs()
    for prefix, height in (("left", 1), ("right", 2), ("left", 1)):
        current = copy.deepcopy(selected)
        current["part_variables"] = {"frame": {"$prefix": prefix, "$height": height, "$group": prefix}}
        expected_groups = core.node_groups_for_selection(current, lambda part, section: core.part_named_array_for_context(context, part, section))
        expected_nodes = core.selected_node_positions_for_parts(current, context.jbeam_texts, context.part_body_index)
        assert inputs.groups(core, context, current) == expected_groups
        assert inputs.nodes(core, context, current) == expected_nodes


def test_repeated_passenger_instances_keep_concatenated_node_groups_separate():
    context, selected = context_for({"occupant": {"nodes": [
        ["id", "posX", "posY", "posZ", "group"],
        ["$='node_'..$seatID", 0, 0, 0, "$='passenger_'..$seatID..'_torso'"]]}})
    template = selected["part_instances"][0]
    selected["part_instances"] = [{**template, "instance_id": side} for side in ("FL", "FR")]
    selected["part_instance_variables"] = {side: {"$seatID": side} for side in ("FL", "FR")}
    inputs = SourceAnalysisInputs()
    assert inputs.groups(core, context, selected) == {"passenger_FL_torso", "passenger_FR_torso"}
    assert inputs.nodes(core, context, selected) == {"node_FL": (0, 0, 0), "node_FR": (0, 0, 0)}


def test_graph_option_and_source_changes_do_not_reuse_previous_rows():
    context, selected = context_for({"frame": {"slotType": "main", "nodes": [
        ["id", "posX", "posY", "posZ"], ["a", 1, 0, 0]]}})
    context._source_analysis_inputs = SourceAnalysisInputs()
    jbeam_structures._read_graph(core, context, selected, {"a": (1, 0, 0)})
    selected["part_instances"][0]["options"] = {"nodeMove": {"x": 2}}
    body, path = context.part_body_index["frame"]
    document = json.loads(body)
    document["frame"]["nodes"][1][1] = 3
    context.part_body_index["frame"] = json.dumps(document), path
    actual = jbeam_structures._read_graph(core, context, selected, {"a": (5, 0, 0)})
    del context._source_analysis_inputs
    assert actual == jbeam_structures._read_graph(core, context, selected, {"a": (5, 0, 0)})


def test_config_nodes_reuse_exact_arrays_but_keep_changes_and_final_owner(monkeypatch):
    context, selected = context_for({"first": {"nodes": [
        ["id", "posX", "posY", "posZ"], ["same", "$height", 0, 0], ["own", 1, 0, 0]]},
        "last": {"nodes": [["id", "posX", "posY", "posZ"], ["same", 3, 0, 0]]}})
    selected["part_instance_variables"] = {instance["instance_id"]: {"$height": 2}
                                          for instance in selected["part_instances"]}
    context.selected_parts_cache = {"first": selected, "repeat": copy.deepcopy(selected)}
    expected = core.selected_node_positions_for_config(context, "first")
    assert expected == {"same": (3, 0, 0), "own": (1, 0, 0)}
    context.selected_node_positions_cache.clear()
    context._source_analysis_inputs = SourceAnalysisInputs()
    reader = Mock(wraps=core.iter_node_rows)
    monkeypatch.setattr(core, "iter_node_rows", reader)
    assert core.selected_node_positions_for_config(context, "first") == expected
    calls = reader.call_count
    assert core.selected_node_positions_for_config(context, "repeat") == expected
    assert reader.call_count == calls
    context.selected_node_positions_cache.clear()
    context.part_array_cache["last", "nodes"] = '[["id","posX","posY","posZ"],["same",9,0,0]]'
    assert core.selected_node_positions_for_config(context, "repeat")["same"] == (9, 0, 0)
    assert reader.call_count == calls + 1
