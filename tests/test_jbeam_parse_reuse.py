"""2026-11-11: Reused syntax must not retain values or editable source state."""

import json

import pytest

from beamxp import hand_drive_core as core


def test_variable_definitions_parse_once_and_return_independent_maps(monkeypatch):
    core.jbeam_syntax._parsed_variable_defs.cache_clear()
    body = json.dumps({"variables": [["name", "type", "default", "min", "max"],
                                    ["$height", "range", 2, 0, 4]]})
    read = core.split_top_level_values
    calls = []

    def counted(row):
        calls.append(row)
        return read(row)

    monkeypatch.setattr(core, "split_top_level_values", counted)
    first = core.parse_part_variable_defs(body)
    count = len(calls)
    assert count > 0
    first["$height"] = (99, 99, 99)
    assert core.parse_part_variable_defs(body) == {"$height": (2, 0, 4)}
    assert len(calls) == count
    assert core.parse_part_variable_defs(body.replace('2, 0, 4', '3, 0, 5')) == {"$height": (3, 0, 5)}


def test_slot_overrides_parse_once_and_isolate_nested_values(monkeypatch):
    core.jbeam_syntax._parsed_slot_variable_overrides.cache_clear()
    source = '{"variables":{"$side":"left","$nested":{"value":[1]}}}'
    first = core.parse_slot_variable_overrides(source)
    first["$nested"]["value"].append(2)
    monkeypatch.setattr(core, "parse_beamng_json", lambda *a, **kw: pytest.fail("reparsed unchanged options"))
    assert core.parse_slot_variable_overrides(source) == {"$side": "left", "$nested": {"value": [1]}}


@pytest.mark.parametrize(("expression", "scopes", "expected"), [
    ("$=$height*2 + $height", [{"$height": 1}, {"$height": 4}, {}], [3, 12, None]),
    ("$=$seatID..'_torso'", [{"$seatID": "FL"}, {"$seatID": "FR"}, {}], ["FL_torso", "FR_torso", None]),
    ("$=$components.enabled ~= true", [{"$components.enabled": True}, {"$components.enabled": False}, {}],
     [False, True, True]),
    ("$=$missing == nil and 1 or $missing", [{}, {"$missing": 0}, {"$missing": 7}], [1, 0, 7]),
    ("$=case($switch, $a^2, $b)", [{"$switch": True, "$a": 2, "$b": 5},
                                  {"$switch": False, "$a": 3, "$b": 6}], [4, 6]),
])
def test_expression_syntax_is_shared_but_values_follow_current_scope(expression, scopes, expected, monkeypatch):
    core.jbeam_syntax._parsed_lua_expression.cache_clear()
    assert core.evaluate_jbeam_expression(expression, scopes[0]) == expected[0]
    monkeypatch.setattr(core.jbeam_syntax.ast, "parse", lambda *a, **kw: pytest.fail("reparsed expression"))
    assert [core.evaluate_jbeam_expression(expression, scope) for scope in scopes] == expected


def test_changed_overrides_and_user_values_remain_instance_specific():
    body = json.dumps({"variables": [["name", "type", "default", "min", "max"],
                                    ["$height", "range", 2, 0, 4]]})
    index = {"seat": (body, "seat.jbeam")}
    instances = [{"part_id": "seat", "instance_id": side,
                  "inherited_options": (json.dumps({"variables": {"$side": side, "$height": height}}),)}
                 for side, height in (("left", 1), ("right", 9))]
    scopes = core.build_part_instance_variable_scopes(instances, {}, index, {})
    # 2026-11-24: variables.lua/processComponents seeds an empty table even for parts without components.
    assert scopes["left"] == {"$components": {}, "$height": 1, "$side": "left"}
    assert scopes["right"] == {"$components": {}, "$height": 4, "$side": "right"}
    user = core.build_part_instance_variable_scopes(instances, {}, index, {"$height": 3, "$side": "user"})
    assert user == {side: {"$components": {}, "$height": 3, "$side": "user"} for side in ("left", "right")}
    assert core.build_part_instance_variable_scopes(instances, {}, index, {}) == scopes
