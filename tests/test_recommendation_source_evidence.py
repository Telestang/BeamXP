"""2026-11-11: Shared declaration reads preserve selected-part evidence."""

import json
from dataclasses import replace

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui import recommendation_evidence as evidence
from beamxp.hand_drive_ui.recommendation_fitment_context import _private_context
from beamxp.optional_fitments import FitmentWitness
from tests.test_optional_fitments import fixture


def contexts():
    parts = {"main": {"slotType": "main", "slots": [["type", "default", "description"], ["control", "left", ""]]},
             "left": {"slotType": "control", "props": [["func", "mesh", "idRef:", "idX:", "idY:"],
                        ["steering", "wheel", "r", "x", "y"]],
                      "glowMap": {"Lamp": {"simpleFunction": "left", "advancedFunction": {"triggers": ["hazard", 1]}},
                                  "lamp": {"simpleFunction": {"running": 1}}}},
             "right": {"slotType": "control", "props": [["func", "mesh", "idRef:", "idX:", "idY:"],
                        ["brake", "wheel", "r", "x", "y"]], "glowMap": {"lamp": {"simpleFunction": "right"}}}}
    context = fixture(parts, ["wheel"])
    pc = context.pc_cache["base.pc"]
    selected = core.selected_parts_for_config(context, "base")
    witness = FitmentWitness("left", "base", pc, selected, frozenset({"wheel"}), {})
    return context, witness


def test_declarations_are_read_once_but_result_maps_remain_private(monkeypatch):
    evidence._source_material_functions.cache_clear()
    evidence._source_slot_types.cache_clear()
    evidence._source_prop_evidence.cache_clear()
    context, witness = contexts()
    first, config = _private_context(core, context, witness)
    actual = evidence.vehicle_evidence(first, (config,))
    assert actual.prop_funcs == {"wheel": frozenset({"steering"})}
    assert actual.prop_frames == {"wheel": frozenset({("r", "x", "y")})}
    assert actual.slot_types == {"wheel": frozenset({"control"})}
    assert actual.material_funcs == {"lamp": frozenset({"left", "hazard", "running"})}
    actual.prop_funcs.clear()
    actual.material_funcs.clear()
    monkeypatch.setattr(core, "iter_jbeam_table_rows", lambda *_: pytest.fail("reparsed unchanged prop table"))
    second, config = _private_context(core, context, witness)
    fresh = evidence.vehicle_evidence(second, (config,))
    assert fresh.prop_funcs == {"wheel": frozenset({"steering"})}
    assert fresh.material_funcs == {"lamp": frozenset({"left", "hazard", "running"})}


def test_unselected_parts_and_revised_source_cannot_donate_stale_evidence():
    context, witness = contexts()
    first, config = _private_context(core, context, witness)
    old = evidence.vehicle_evidence(first, (config,))
    pc = {"mainPartName": "main", "parts": {"control": "right"}}
    selected = core.resolve_selected_parts(pc, context.jbeam_texts, vehicle_id=context.source_vehicle_id,
                                           part_body_index=context.part_body_index)
    second, config = _private_context(core, context, replace(witness, id="right", pc=pc, selected=selected))
    changed_selection = evidence.vehicle_evidence(second, (config,))
    assert changed_selection.prop_funcs == {"wheel": frozenset({"brake"})}
    assert changed_selection.material_funcs == {"lamp": frozenset({"right"})}
    body, path = context.part_body_index["left"]
    context.part_body_index = {**context.part_body_index, "left": (body.replace('"steering"', '"throttle"'), path)}
    context.part_array_cache = {}
    third, config = _private_context(core, context, witness)
    assert evidence.vehicle_evidence(third, (config,)).prop_funcs == {"wheel": frozenset({"throttle"})}
    assert old.prop_funcs == {"wheel": frozenset({"steering"})}


def test_prop_modifiers_and_invalid_frames_keep_existing_reader_behavior():
    array = json.dumps([["func", "mesh"], {"idRef:": "r", "idX:": "x", "idY:": "y"},
                        ["steering", "wheel"], ["brake", "pedal", {"idX:": 0}], [1, "ignored"]])
    assert evidence._source_prop_evidence(array) == (("wheel", "steering", ("r", "x", "y")),
                                                    ("pedal", "brake", ()))
