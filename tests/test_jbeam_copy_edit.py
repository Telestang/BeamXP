"""2026-11-21: Authoring survives targeted tree edits, including inactive rows."""

import copy

import pytest

from beamxp.conversion_family import _edit_slots, _slots
from beamxp.core import sjson
from beamxp.jbeam_copy_edit import edit_part, edit_value


def test_slot_cells_keep_comments_custom_columns_modifiers_and_inactive_rows():
    body = '''"cab" /* part note */ : {
      "information": {"name": "Cab", /* price note */ "value": 00075, "unused":null},
      "slotType": "cab",
      "slots2": [
        ["name", "allowTypes", "denyTypes", "default", "description", "custom"],
        {"nodeMove": {"y": 1.94000}}, // applies to following rows
        ["interior", ["interior"], [], "interior", /* caption */ "Interior", "keep", {"coreSlot":true}],
        ["radio", ["radio"], [], "", "Radio", "untouched"], // optional
        {"disable": true},
        ["unused", ["unused"], [], "unused", "Off", "retain"],
        {"disable": false}
      ],
      "nodes": [["id", "posX"], ["node", 1.234500]]
    }'''
    original = sjson.decode('{' + body + '}')['cab']
    edited = copy.deepcopy(original)
    edited['information']['name'] = 'Cab RHD'
    _edit_slots(edited, {0: {'name': 'interior_rhd', 'allowTypes': ['private'], 'default': 'interior_rhd'}})
    result = edit_part(body, 'cab_rhd', original, edited)
    assert '"cab_rhd" /* part note */ :' in result
    assert '/* price note */ "value": 00075' in result
    assert '"unused":null' in result
    assert '{"nodeMove": {"y": 1.94000}}, // applies to following rows' in result
    assert '/* caption */ "Interior", "keep", {"coreSlot":true}' in result
    for line in body.splitlines():
        if any(token in line for token in ('["radio"', '["unused"', '"disable"', '"nodes"')):
            assert line in result
    assert sjson.decode('{' + result + '}')['cab_rhd'] == edited
    rows = _slots(edited)
    assert len(rows) == 2 and rows[0]['nodeMove'] == {'y': 1.94}


def test_inherited_compatibility_override_does_not_leak_into_next_row():
    original = {'slots2': [['name', 'default', 'description'], {'allowTypes': ['shared'], 'denyTypes': ['denied']},
                           ['first', 'one', 'First'], ['second', 'two', 'Second']]}
    edited = copy.deepcopy(original)
    _edit_slots(edited, {0: {'allowTypes': ['private'], 'denyTypes': [], 'default': 'one_rhd'}})
    assert edited['slots2'][1] == original['slots2'][1]
    assert edited['slots2'][3] == original['slots2'][3]
    first, second = _slots(edited)
    assert first['allowTypes'] == ['private'] and first['denyTypes'] == []
    assert second['allowTypes'] == ['shared'] and second['denyTypes'] == ['denied']
    before = sjson.encode_beamng_json(original)
    assert sjson.decode(edit_value(before, original, edited)) == edited


def test_legacy_upgrade_preserves_modifier_blocks_comments_and_custom_columns():
    body = '''"frame": {"slotType":"frame", "slots" /* legacy note */ : [
      ["type", /* default note */ "default", "description", "custom"],
      {"nodeMove": {"y":1.94000}}, // mount
      ["cab", "cab", "Cab", "keep", {"coreSlot":true}], // attachment
      {"disable":true},
      ["hidden", "hidden", "Hidden", "retain"],
      {"disable":false}
    ], "slots2": [["ignored"], ["unused"]] }'''
    original = sjson.decode('{' + body + '}')['frame']
    edited = copy.deepcopy(original)
    _edit_slots(edited, {0: {'name': 'cab_rhd', 'allowTypes': ['private'], 'default': 'cab_rhd'}})
    result = edit_part(body, 'frame_rhd', original, edited)
    assert '"slots2" /* legacy note */ :' in result
    assert '/* default note */ "default", "description", "custom"' in result
    assert '{"nodeMove": {"y":1.94000}}, // mount' in result
    assert '{"coreSlot":true}], // attachment' in result
    assert '{"disable":true}' in result and '"Hidden", "retain"' in result
    assert '"ignored"' not in result
    assert sjson.decode('{' + result + '}')['frame_rhd'] == edited


def test_invalid_multiple_options_are_not_silently_flattened_into_valid_rows():
    original = {'slots2': [['name', 'default', 'description'],
        ['child', 'child', 'Child', {'allowTypes': ['first'], 'nodeMove': {'x': 1}},
         {'allowTypes': ['last'], 'coreSlot': True}]]}
    edited = copy.deepcopy(original)
    with pytest.raises(ValueError, match='multiple trailing option cells'):
        _edit_slots(edited, {0: {'allowTypes': ['private'], 'default': 'child_rhd'}})
    assert edited == original


def test_unchanged_value_is_copied_byte_for_byte():
    original = '{ /* authored */ "x" = +001.2300, "flags" : [true, false], }'
    value = sjson.decode(original)
    assert edit_value(original, value, copy.deepcopy(value)) == original
