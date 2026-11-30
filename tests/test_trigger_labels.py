"""2026-11-15: Reflected trigger labels change without changing action wiring."""

import json
from pathlib import Path

import pytest
from test_explicit_trigger_pairs import POSITIONS, pair

from beamxp import hand_drive_core as core
from beamxp import trigger_labels
from beamxp.core import sjson
from beamxp.jbeam_structures import _table_rows


@pytest.mark.parametrize('extensions', [None, {'existing': {'value': 1}}, ['existing']])
def test_cloning_marks_only_successful_mirrors_and_retains_links(extensions):
    table = pair()
    links = [['triggerId:triggers2', 'triggerInput', 'inputAction'],
             ['control_L', 'action0', 'door_L'], ['control_R', 'action0', 'door_L']]
    part = {'triggers2': table, 'triggerEventLinks2': links, 'slotType': 'panel'}
    if extensions is not None:
        part['gameEngineExtensions'] = extensions
    body = json.dumps({'panel': part})[1:-1]
    for right in (None, ('translate', -1., None)):
        cloned = core.clone_part_for_target(
            body, 'panel', core.HAND_RHD, 'panel_rhd', {}, {}, {}, {}, POSITIONS, {},
            trigger_follows={'control_L': ('mirror', 0., None), 'control_R': right})
        result = sjson.decode('{' + cloned + '}')['panel_rhd']
        rows = {row['id']: row for _, _, _, row in _table_rows(result['triggers2'])}
        assert rows['control_L'][trigger_labels.MARKER] is True
        assert trigger_labels.MARKER not in rows['control_R']
        assert result['triggerEventLinks2'] == links
        assert trigger_labels.EXTENSION in result['gameEngineExtensions']
        if isinstance(extensions, dict):
            assert result['gameEngineExtensions']['existing'] == {'value': 1}
        if isinstance(extensions, list):
            assert result['gameEngineExtensions']['existing'] is True
        assert all(len(row) <= len(table[0]) + 1 for row in result['triggers2'][1:])
        assert trigger_labels.mark_reflected_triggers(cloned, {'control_L'}) == cloned


def test_unconfigured_or_failed_pair_is_not_marked():
    source = json.dumps(pair())
    for positions, follows in [(POSITIONS, {}), ({}, {'control_L': ('mirror', 0., None)})]:
        reflected = set()
        core.rewrite_triggers(source, positions, {}, follows=follows, reflected_labels=reflected)
        assert not reflected


def test_runtime_is_copied_for_marked_cached_output_only(tmp_path):
    vehicle = tmp_path/'vehicles/example'
    assert trigger_labels.write_runtime(tmp_path, vehicle) is None
    jbeam = vehicle/'jbeam/handdrive_visual_conversion.jbeam'
    jbeam.parent.mkdir(parents=True)
    jbeam.write_text('{}')
    assert trigger_labels.write_runtime(tmp_path, vehicle) is None
    jbeam.write_text(json.dumps({'panel': {'triggers2': pair()}}))
    body = jbeam.read_text()[1:-1]
    jbeam.write_text('{' + trigger_labels.mark_reflected_triggers(body, {'control_L'}) + '}')
    target = trigger_labels.write_runtime(tmp_path, vehicle)
    assert target == tmp_path/'lua/ge/extensions/beamxpTriggerLabels.lua'
    assert target.read_bytes() == (Path(trigger_labels.__file__).with_name('runtime')/target.name).read_bytes()


@pytest.fixture
def lua():
    runtime = pytest.importorskip('lupa').LuaRuntime(unpack_returned_tuples=True)
    runtime.execute('translations = {}; function _tr(key) return translations[key] or key end')
    runtime.globals().extension = runtime.execute(
        (Path(trigger_labels.__file__).with_name('runtime')/'beamxpTriggerLabels.lua').read_text())
    return runtime


@pytest.mark.parametrize('before,after', [
    ('Toggle Left Door', 'Toggle Right Door'), ('Toggle Right Door', 'Toggle Left Door'),
    ('Left / Right', 'Right / Left'), ('LEFT and right', 'RIGHT and left'),
    ('Left-hand door', 'Right-hand door'), ('Bright light left over', 'Bright light right over'),
    ('Leftovers and upright', 'Leftovers and upright'), ('Toggle Bonnet', 'Toggle Bonnet'),
])
def test_literal_lua_titles_swap_words_once(lua, before, after):
    data = lua.table_from({'trigger': {'id': 'unchanged_L', trigger_labels.MARKER: True},
                           'actionName': 'door_L', 'action': {'title': before, 'onDown': 'unchanged()'},
                           'title': before}, recursive=True)
    lua.globals().extension.onVehicleTriggerActionLabel(data)
    assert data.title == after
    assert data.action.title == before and data.action.onDown == 'unchanged()'
    assert data.actionName == 'door_L' and data.trigger.id == 'unchanged_L'
    lua.globals().extension.onVehicleTriggerActionLabel(data)
    assert data.title == after


@pytest.mark.parametrize('side,opposite', [('L', 'R'), ('R', 'L'), ('FL', 'FR'), ('RL', 'RR'), ('barn_L', 'barn_R')])
def test_localisation_keys_preserve_selected_language(lua, side, opposite):
    source, target = [f'vehicle.interaction.doors.{s}.toggle.title' for s in (side, opposite)]
    lua.globals().translations[source] = 'Porte de départ'
    lua.globals().translations[target] = 'Porte opposée'
    data = lua.table_from({'trigger': {trigger_labels.MARKER: True}, 'action': {'title': source},
                           'title': 'Porte de départ'}, recursive=True)
    lua.globals().extension.onVehicleTriggerActionLabel(data)
    assert data.title == 'Porte opposée'


@pytest.mark.parametrize('case', ['unmarked', 'dynamic', 'occupant', 'missing'])
def test_other_presentations_are_untouched(lua, case):
    data = {'trigger': {trigger_labels.MARKER: case != 'unmarked'},
            'actionName': 'enterSeat' if case == 'occupant' else 'door_L',
            'action': {'title': 'Toggle Left Door'},
            'title': 'Dynamic Left Door' if case == 'dynamic' else 'Toggle Left Door'}
    if case == 'missing':
        data.pop('action')
    result = lua.table_from(data, recursive=True)
    lua.globals().extension.onVehicleTriggerActionLabel(result)
    assert result.title == data['title']
