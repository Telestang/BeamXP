"""2026-11-07: Source graph reuse preserves reader results and caller isolation."""

import json
from unittest.mock import Mock

import pytest
from test_jbeam_structures import context_for

from beamxp import hand_drive_core as core
from beamxp import jbeam_structures
from beamxp.source_structure_cache import (
    source_graph_for_config,
    source_visual_rows_for_config,
)


@pytest.mark.parametrize("change", ["source", "variables", "positions", "options"])
def test_graph_reuses_exact_source_inputs_and_invalidates_changes(monkeypatch, change):
    context, selected = context_for({"frame": {"slotType": "main", "nodes": [
        ["id", "posX", "posY", "posZ"], ["a", 1, 0, 0]]}})
    positions = {"a": (1, 0, 0)}
    monkeypatch.setattr(core, "selected_parts_for_config", lambda *_: selected)
    monkeypatch.setattr(core, "selected_node_positions_for_config", lambda *_: positions)
    reader = Mock(wraps=jbeam_structures._read_graph)
    monkeypatch.setattr(jbeam_structures, "_read_graph", reader)
    _, first = source_graph_for_config(core, context, "config")
    expected = jbeam_structures._read_graph(core, context, selected, positions)
    assert first == expected
    reader.reset_mock()
    first[0]["a"].editable = False
    first[1][0].effective["posX"] = 999
    assert source_graph_for_config(core, context, "config")[1] == expected
    reader.assert_not_called()
    if change == "source":
        body, path = context.part_body_index["frame"]
        parsed = json.loads(body)
        parsed["frame"]["nodes"][1].append({"nodeWeight": 123})
        context.part_body_index["frame"] = json.dumps(parsed), path
    elif change == "positions":
        positions["a"] = (2, 0, 0)
    elif change == "variables":
        selected.setdefault("part_variables", {}).setdefault("frame", {})["$height"] = 2
    else:
        selected["part_instances"][0]["options"] = {"nodeMove": {"x": 1}}
    actual = source_graph_for_config(core, context, "config")[1]
    reader.assert_called_once()
    assert actual == reader(core, context, selected, positions)


def test_trigger_membership_cache_tracks_arrays_and_returns_independent_sets():
    context, _ = context_for({"frame": {"slotType": "main", "nodes": [
        ["id", "posX", "posY", "posZ"], ["a", 1, 0, 0, {"group": "dash"}]]}})
    membership = core.trigger_owners_for_part.__globals__["_node_group_membership"]
    first = membership(context)
    first["a"].add("not_source")
    assert membership(context) == {"a": {"dash"}}
    context.part_array_cache[("frame", "nodes")] = json.dumps([
        ["id", "posX", "posY", "posZ"], ["a", 1, 0, 0, {"group": "body"}]])
    assert membership(context) == {"a": {"body"}}


def test_appearance_part_data_cache_is_exact_and_isolated():
    from beamxp.preview_plates import part_data
    body = '{"part": {"electrics": {"customValues": [["rpm", 500]]}}}'
    first = part_data("part", body)
    first["electrics"]["customValues"].clear()
    assert part_data("part", body)["electrics"]["customValues"] == [["rpm", 500]]
    assert part_data("part", body.replace("500", "600"))["electrics"]["customValues"] == [["rpm", 600]]


def test_visual_projection_isolated_and_does_not_decode_the_full_graph(monkeypatch):
    import pickle

    from beamxp import source_structure_cache

    context, selected = context_for({"frame": {"slotType": "main", "nodes": [
        ["id", "posX", "posY", "posZ"], ["a", 1, 0, 0]],
        "flexbodies": [["mesh", "[group]:"], ["dash", ["panel"]]],
        "props": [["func", "mesh", "idRef:", "idX:", "idY:"],
                  ["steering", "wheel", "a", "a", "a"]]}})
    monkeypatch.setattr(core, "selected_parts_for_config", lambda *_: selected)
    monkeypatch.setattr(core, "selected_node_positions_for_config", lambda *_: {"a": (1, 0, 0)})
    _, full = source_graph_for_config(core, context, "config")
    expected = ([row for row in full[1] if row.section in {"props", "flexbodies"}], full[4])
    full_bytes = context._source_structure_graph[1]
    decode = pickle.loads

    def only_projection(data):
        assert data is not full_bytes, "visual consumers must not clone all physics rows/documents"
        return decode(data)

    monkeypatch.setattr(source_structure_cache.pickle, "loads", only_projection)
    _, actual = source_visual_rows_for_config(core, context, "config")
    assert actual == expected
    actual[0][0].effective["mesh"] = "modified"
    actual[0].clear()
    actual[1].append("modified")
    assert source_visual_rows_for_config(core, context, "config")[1] == expected


def test_cold_visual_projection_preserves_graph_errors_and_reuses_shared_parts(monkeypatch):
    from beamxp import source_structure_cache

    context, selected = context_for({
        "frame": {"slotType": "main", "nodes": [["id", "posX", "posY", "posZ"],
                                               ["missing", 1, 0, 0], ["okay", 1, 0, 0]],
                  "rails2": {"bad": 1, "good": {"links:": ["okay"]}},
                  "beams": [["id1:", "id2:"], ["okay", "missing"]],
                  "props": [["func", "mesh"], ["steering", "wheel"]]},
        "dash": {"slotType": "dash", "rails": [1], "flexbodies": [["mesh"], ["panel"]]},
    })
    positions = {"okay": (1., 0., 0.)}
    monkeypatch.setattr(core, "selected_parts_for_config", lambda *_: selected)
    monkeypatch.setattr(core, "selected_node_positions_for_config", lambda *_: positions)
    _, rows, _, _, errors = jbeam_structures._read_graph(core, context, selected, positions)
    expected = [r for r in rows if r.section in jbeam_structures.VISUAL_SECTIONS]
    assert errors == ["frame", "frame", "dash"]
    monkeypatch.setattr(jbeam_structures, "_read_graph", Mock(side_effect=AssertionError("physics graph")))
    read_part = Mock(wraps=source_structure_cache._visual_part)
    monkeypatch.setattr(source_structure_cache, "_visual_part", read_part)
    assert source_visual_rows_for_config(core, context, "first")[1] == (expected, errors)
    positions["missing"] = (2., 0., 0.)
    assert source_visual_rows_for_config(core, context, "second")[1] == (expected, ["frame", "dash"])
    assert read_part.call_count == 2


def test_recent_config_graphs_survive_switching_and_remain_bounded(monkeypatch):
    from beamxp.source_structure_cache import source_graph_for_selection

    context, selected = context_for({"frame": {"slotType": "main", "nodes": [
        ["id", "posX", "posY", "posZ"], ["a", 1, 0, 0]]}})
    reader = Mock(wraps=jbeam_structures._read_graph)
    monkeypatch.setattr(jbeam_structures, "_read_graph", reader)
    for x in (1, 2, 1, 2):
        source_graph_for_selection(core, context, selected, {"a": (x, 0, 0)})
    assert reader.call_count == 2
    for x in range(10):
        source_graph_for_selection(core, context, selected, {"a": (x, 0, 0)})
    assert len(context._source_structure_graphs) == 4


def test_prepared_graph_is_shared_with_fresh_context_and_recovers_from_corruption(tmp_path, monkeypatch):
    documents = {"frame": {"slotType": "main", "nodes": [
        ["id", "posX", "posY", "posZ"], ["a", 1, 0, 0]],
        "flexbodies": [["mesh", "[group]:"], ["panel", ["frame"]]]}}

    def fresh():
        context, _ = context_for(documents)
        context.project_dir = tmp_path
        context._share_source_graphs = True
        return context

    reader = Mock(wraps=jbeam_structures._read_graph)
    monkeypatch.setattr(jbeam_structures, "_read_graph", reader)
    expected = source_graph_for_config(core, fresh(), "config")[1]
    assert reader.call_count == 1
    shared = fresh()
    assert source_graph_for_config(core, shared, "config")[1] == expected
    assert reader.call_count == 1
    visual, _errors = source_visual_rows_for_config(core, shared, "config")[1]
    visual[0].effective["mesh"] = "not source"
    assert source_graph_for_config(core, shared, "config")[1] == expected
    next((tmp_path / "prepared" / "source_graphs").glob("*.pickle")).write_bytes(b"partial")
    assert source_graph_for_config(core, fresh(), "config")[1] == expected
    assert reader.call_count == 2
