"""2026-11-08: Exact source assembly reuse preserves preview placement inputs."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_preview_payload import context as preview_context
from test_preview_payload import conversion_with

from beamxp import hand_drive_core as core
from beamxp.preview_source_cache import PreviewSourceAssembly


def test_preview_row_reuse_keeps_material_scope_and_source_changes(monkeypatch, tmp_path):
    from beamxp import preview_bindings

    context = preview_context(tmp_path)
    context.part_body_index = dict(context.part_body_index)
    body = {"slotType": "panel_L", "flexbodies": [["mesh", "[group]:"],
        ["mesh_L", [], {"pos": {"x": 0.7}, "materialOverride": [["paint", "$paint"]]}]]}
    context.part_body_index["panel_L"] = json.dumps({"panel_L": body}), "doors.jbeam"
    context.pc_cache["trim.pc"]["vars"] = {"$paint": "red"}
    conversion = conversion_with({"mesh_L": {"mode": core.MODE_MIRROR}})
    reader = Mock(wraps=preview_bindings.resolved_material_rows)
    monkeypatch.setattr(preview_bindings, "resolved_material_rows", reader)

    def panel():
        payload = core.full_vehicle_preview_payload(context, conversion, "trim", tmp_path / "preview")
        return next(row for row in payload["instances"] if row["mesh"] == "mesh_L")

    first = panel()
    assert first["material_overrides"] == {"paint": "red"}
    calls = reader.call_count
    first["material_overrides"]["paint"] = "caller edit"
    assert panel()["material_overrides"] == {"paint": "red"}
    assert reader.call_count == calls
    context.pc_cache["trim.pc"]["vars"]["$paint"] = "blue"
    assert panel()["material_overrides"] == {"paint": "blue"}
    assert reader.call_count > calls
    body["flexbodies"][1][2]["materialOverride"] = [["trim", "$paint"]]
    context.part_body_index["panel_L"] = json.dumps({"panel_L": body}), "doors.jbeam"
    # 2026-11-19: Model the source loader replacing its parsed section cache.
    context.part_array_cache.clear()
    assert panel()["material_overrides"] == {"trim": "blue"}


def source_case():
    documents = {
        "car": {"slotType": "main", "slots": [["type", "default", "description"],
                    ["panel", "standard", "Panel", {"nodeOffset": {"y": 2}}]]},
        "standard": {"slotType": "panel", "nodes": [["id", "posX", "posY", "posZ"],
                       ["n", "$x", 0, 0]],
                     "variables": [["name", "type", "unit", "category", "default", "min", "max", "title"],
                                   ["$x", "range", "m", "Body", 1, 0, 10, "Position"]]},
        "optional": {"slotType": "panel", "nodes": [["id", "posX", "posY", "posZ"], ["n", 4, 0, 0]]},
    }
    index = {name: (json.dumps({name: body}), f"vehicles/car/{name}.jbeam") for name, body in documents.items()}
    context = SimpleNamespace(source_vehicle_id="car", jbeam_texts={}, part_body_index=index)
    return context, {"parts": {"panel": "standard"}, "vars": {"$x": 3}}


def uncached(context, pc, index):
    selected = core.resolve_selected_parts(pc, context.jbeam_texts,
                                          vehicle_id=context.source_vehicle_id, part_body_index=index)
    return selected, core.selected_node_positions_for_parts(selected, context.jbeam_texts, index)


def test_duplicate_pcs_share_resolution_but_return_independent_exact_results(monkeypatch):
    context, pc = source_case()
    expected = uncached(context, pc, context.part_body_index)
    selected, nodes = expected
    assert nodes["n"] == (3., 2., 0.)
    resolve = Mock(wraps=core.resolve_selected_parts)
    positions = Mock(wraps=core.selected_node_positions_for_parts)
    monkeypatch.setattr(core, "resolve_selected_parts", resolve)
    monkeypatch.setattr(core, "selected_node_positions_for_parts", positions)
    assembly = PreviewSourceAssembly(core, context, context.part_body_index)
    first = assembly.resolve(pc)
    second = assembly.resolve(copy.deepcopy(pc))
    assert first == second == expected
    first[0]["part_instances"][1]["slot_path"] = "edited"
    first[1]["n"] = (99, 99, 99)
    third = PreviewSourceAssembly(core, context, dict(context.part_body_index)).resolve(pc)
    assert second == third == (selected, nodes)
    assert resolve.call_count == positions.call_count == 1


@pytest.mark.parametrize("change", ["choice", "variables", "indexed_body", "fallback_text", "new_part",
                                    "slot_options", "generated_plate", "namespace"])
def test_changes_to_actual_source_and_pc_inputs_invalidate(monkeypatch, change):
    context, pc = source_case()
    if change == "fallback_text":
        context.jbeam_texts["standard.jbeam"] = context.part_body_index.pop("standard")[0]
    if change == "new_part":
        pc["parts"]["panel"] = "missing"
    index = dict(context.part_body_index)
    PreviewSourceAssembly(core, context, index).resolve(pc)
    resolve = Mock(wraps=core.resolve_selected_parts)
    monkeypatch.setattr(core, "resolve_selected_parts", resolve)
    if change == "choice":
        pc["parts"]["panel"] = "optional"
    elif change == "variables":
        pc["vars"]["$x"] = 5
    elif change == "indexed_body":
        body, path = index["standard"]
        index["standard"] = body.replace('"$x", 0, 0', '"$x", 1, 0'), path
    elif change == "fallback_text":
        context.jbeam_texts["standard.jbeam"] = context.jbeam_texts["standard.jbeam"].replace('"$x", 0, 0', '"$x", 1, 0')
    elif change == "new_part":
        index["missing"] = json.dumps({"missing": {"slotType": "panel"}}), "missing.jbeam"
    elif change == "slot_options":
        body, path = index["car"]
        index["car"] = body.replace('"y": 2', '"y": 4'), path
    elif change == "generated_plate":
        index["standard"] = json.dumps({"standard": {"slotType": "panel"}}), "bhdc_preview_licenseplates.jbeam"
    else:
        context.source_vehicle_id = "another"
    result = PreviewSourceAssembly(core, context, index).resolve(pc)
    resolve.assert_called_once()
    assert result == uncached(context, pc, index)


def test_source_snapshot_stays_consistent_while_later_calls_pick_up_changes():
    context, pc = source_case()
    expected = uncached(context, pc, context.part_body_index)
    assembly = PreviewSourceAssembly(core, context, context.part_body_index)
    context.part_body_index["standard"] = ('{"standard":{"slotType":"panel"}}', "changed.jbeam")
    assert assembly.resolve(pc) == expected
    assert PreviewSourceAssembly(core, context, context.part_body_index).resolve(pc) == uncached(context, pc, context.part_body_index)


def test_failed_resolution_does_not_publish_partial_result(monkeypatch):
    context, pc = source_case()
    assembly = PreviewSourceAssembly(core, context, context.part_body_index)
    positions = core.selected_node_positions_for_parts
    monkeypatch.setattr(core, "selected_node_positions_for_parts", Mock(side_effect=ValueError("incomplete")))
    with pytest.raises(ValueError, match="incomplete"):
        assembly.resolve(pc)
    assert not assembly.records
    monkeypatch.setattr(core, "selected_node_positions_for_parts", positions)
    assert assembly.resolve(pc) == uncached(context, pc, context.part_body_index)


def test_preview_transform_edits_reuse_source_assembly_without_changing_payload(tmp_path, monkeypatch):
    context = preview_context(tmp_path)
    conversion = conversion_with({"mesh_L": {"mode": core.MODE_MIRROR}})
    resolve = Mock(wraps=core.resolve_selected_parts)
    positions = Mock(wraps=core.selected_node_positions_for_parts)
    monkeypatch.setattr(core, "resolve_selected_parts", resolve)
    monkeypatch.setattr(core, "selected_node_positions_for_parts", positions)
    core.full_vehicle_preview_payload(context, conversion, "trim", tmp_path / "preview")
    assert resolve.call_count == positions.call_count == 1
    for mode in (core.MODE_SKIP, core.MODE_TRANSLATE, core.MODE_MIRROR):
        conversion["parts"]["mesh_L"].update(mode=mode, translateOffsetY=.023)
        resolve.reset_mock()
        positions.reset_mock()
        actual = core.full_vehicle_preview_payload(context, conversion, "trim", tmp_path / "preview")
        resolve.assert_not_called()
        positions.assert_not_called()
        fresh = copy.deepcopy(context)
        del fresh._preview_source_assemblies
        expected = core.full_vehicle_preview_payload(fresh, conversion, "trim", tmp_path / "preview")
        assert actual == expected


def test_completed_pc_results_are_bounded():
    context, pc = source_case()
    assembly = PreviewSourceAssembly(core, context, context.part_body_index)
    for value in range(25):
        assembly.resolve({**pc, "vars": {"$x": value}})
    assert len(assembly.records) == 16
