"""2026-11-22: Manual gates retain their layout independently of handed art."""

import copy
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_jbeam_structure_motion import engine_actuator
from test_jbeam_structures import context_for, planned, rewritten, window_net

from beamxp import h_pattern
from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.jbeam_structure_motion import motion_option_updates
from beamxp.jbeam_structures import _table_rows

HEADER = ['func', 'mesh', 'idRef:', 'idX:', 'idY:', 'baseRotation', 'rotation', 'translation',
          'min', 'max', 'offset', 'multiplier']
NODES = {'p': (.4, .2, .3), 'x': (.9, .4, .3), 'y': (.5, .9, .5)}
S = np.diag([-1., 1., 1.])


def controller(name='gate', **options):
    return {'controller': [['fileName'], ['propAnimation/hPattern', {'name': name, **options}]]}


def test_controller_contract_and_named_override_determine_channels():
    documents = {'transmission': controller(electricsNameXAxis='inline'),
                 'settings': {'gate': {'electricsNameXAxis': 'gateLeftRight', 'electricsNameYAxis': 'gateForeAft'}}}
    assert h_pattern.controller_axes(documents) == {'gateLeftRight': 'x', 'gateForeAft': 'y'}
    assert h_pattern.controller_axes({'a': controller()}) == {'hPatternAxisX': 'x', 'hPatternAxisY': 'y'}
    assert h_pattern.controller_axes({'a': {'controller': [['fileName'], ['propAnimation/singleAxisLever']]}}) == {}
    assert h_pattern.controller_axes({'a': {'controller': [['fileName'], ['custom_hPattern']]}}) == {}


def test_conflicting_channels_and_disabled_controllers_are_not_guessed():
    assert h_pattern.controller_axes({'a': controller(electricsNameXAxis='same', electricsNameYAxis='same')}) == {}
    doc = controller()
    doc['controller'][1][-1]['disable'] = True
    assert h_pattern.controller_axes({'a': doc}) == {}
    docs = {'a': controller(), 'b': {'gate': {'electricsNameXAxis': 'one'}},
            'c': {'gate': {'electricsNameXAxis': 'two'}}}
    assert h_pattern.controller_axes(docs) == {'hPatternAxisY': 'y'}


def test_selection_resolves_custom_names_without_parsing_unrelated_parts(monkeypatch):
    ctx, selected = context_for({'transmission': controller(), 'settings': {'gate': {'electricsNameXAxis': '$channel'}},
                                 'shifter': {'information': {'name': 'A manual-looking name'}},
                                 'not_selected': controller(electricsNameXAxis='wrong')})
    selected['part_instances'] = [i for i in selected['part_instances'] if i['part_id'] != 'not_selected']
    monkeypatch.setattr(core, 'part_instance_variable_scope', lambda *args: {'$channel': 'customGate'})
    parsed = []
    decode = h_pattern._document
    def capture(part, source):
        parsed.append(part)
        return decode(part, source)
    monkeypatch.setattr(h_pattern, '_document', capture)
    assert h_pattern.axes_for_selection(core, ctx, selected) == {'customGate': 'x', 'hPatternAxisY': 'y'}
    assert not {'shifter', 'not_selected'}.intersection(parsed)


def prop_table(channel='hPatternAxisX'):
    return [HEADER, [channel, 'lever', 'p', 'x', 'y', {'x': 18, 'y': 7, 'z': -9},
                    {'x': 13, 'y': -27, 'z': 8}, {'x': .02, 'y': -.03, 'z': .04},
                    -.6, .9, .12, 1.3]]


def rewrite(table, mode, axes=None):
    text = core.rewrite_prop_meshes_with_globals(json.dumps(table), {'lever': 'converted'}, {},
        {'lever': (mode, -.8)}, NODES, mesh_pivots={'lever': (0, 0, 0)},
        h_pattern_axes=axes or {'hPatternAxisX': 'x', 'hPatternAxisY': 'y'})
    return next(_table_rows(sjson.decode(text)))[3]


def motion(row, value):
    amount = min(max(value * row['multiplier'], row['min']), row['max']) + row['offset']
    angles = [-row['rotation'].get(k, 0) * amount for k in ('x', 'z', 'y')]
    rotation = Rotation.from_euler('XZY', angles, degrees=True).as_matrix()
    # 2026-11-22: Independent transcription of meshs.lua's raw skew frame.
    x = np.array(NODES['x']) - NODES['p']
    y = np.array(NODES['y']) - NODES['p']
    z = np.cross(y, x)
    z /= np.linalg.norm(z)
    if row.get('translationUseMeters'):
        x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
    translation = np.column_stack((x, y, z)) @ [row['translation'].get(k, 0) for k in ('x', 'y', 'z')]
    return rotation, translation * amount


@pytest.mark.parametrize('axis', ['x', 'y'])
@pytest.mark.parametrize('meters', [False, True])
def test_mirrored_prop_reflects_gate_motion_with_only_lateral_input_reversed(axis, meters):
    table = prop_table('hPatternAxis' + axis.upper())
    table.insert(1, {'translationUseMeters': meters})
    original = next(_table_rows(table))[3]
    output = rewrite(table, 'mirror')
    for value in (-2, -.5, 0, .3, 2):
        source_rotation, source_translation = motion(original, -value if axis == 'x' else value)
        target_rotation, target_translation = motion(output, value)
        assert np.allclose(target_rotation, S @ source_rotation @ S)
        assert np.allclose(target_translation, S @ source_translation)
    for key in ('min', 'max', 'offset'):
        assert output[key] == original[key]


@pytest.mark.parametrize('mode', ['translate', 'mirrorPosition', 'skip'])
def test_moving_props_keep_original_animation(mode):
    original = next(_table_rows(prop_table()))[3]
    output = rewrite(prop_table(), mode)
    for key in ('rotation', 'translation', 'min', 'max', 'offset', 'multiplier'):
        assert output[key] == original[key]


def test_other_mirrored_prop_animations_are_unchanged():
    table = prop_table('automaticSelector')
    original = next(_table_rows(table))[3]
    output = rewrite(table, 'mirror')
    for key in ('rotation', 'translation', 'min', 'max', 'offset', 'multiplier'):
        assert output[key] == original[key]


def test_mirrored_prop_keeps_tunable_rotation_and_multiplier():
    table = prop_table()
    table[1][6]['y'] = '$travel'
    table[1][7] = {}
    table[1][11] = '$=2*$gain'
    output = rewrite(table, 'mirror')
    assert output['rotation']['y'] == '$=-($travel)'
    assert output['multiplier'] == '$=-(2*$gain)'


def test_global_translation_takes_precedence_and_preserves_tunable_coefficients():
    table = prop_table()
    table[1].append({'translationGlobal': {'x': '$travel', 'y': .03, 'z': -.01}})
    output = rewrite(table, 'mirror')
    assert output['translationGlobal'] == {'x': '$=-($travel)', 'y': .03, 'z': -.01}
    assert output['translation'] == table[1][7]


def test_global_translation_honors_the_engines_raw_to_metre_frame_conversion():
    table = prop_table()
    table[1].append({'translationGlobal': {'x': .1, 'y': .04, 'z': -.02}, 'translationUseMeters': True})
    source = next(_table_rows(table))[3]
    output = rewrite(table, 'mirror')
    x,y = np.array(NODES['x'])-NODES['p'],np.array(NODES['y'])-NODES['p']
    z = np.cross(y,x); z /= np.linalg.norm(z)
    raw = np.column_stack((x,y,z))
    used = np.column_stack((x/np.linalg.norm(x),y/np.linalg.norm(y),z))
    def world(row):
        return used @ np.linalg.solve(raw,[row['translationGlobal'][k] for k in ('x','y','z')])
    assert np.allclose(world(output),S @ world(source))


def test_skew_frame_translation_retains_variable_dependence():
    table = prop_table()
    table[1][7]['x'] = '$travel'
    output = rewrite(table, 'mirror')
    for travel in (-.2, .04):
        source = next(_table_rows(table))[3]
        source['translation'] = {**source['translation'], 'x': travel}
        resolved = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(output), {'$travel': travel}))
        assert np.allclose(motion(resolved, .3)[1], S @ motion(source, -.3)[1])


@pytest.mark.parametrize('section', ['hydros', 'torsionHydros'])
def test_lateral_physical_animation_uses_reversed_input_only_when_reflected(section):
    source = {'inputSource': 'customGate', 'factor': .3, 'inRate': .4, 'outRate': .9}
    updates, reason = motion_option_updates(section, source, preserve_input_direction=True)
    assert updates is not None, reason
    output = {**source, **updates}
    for value in (-1, -.5, 0, .4, 1):
        target = engine_actuator(section, output, value)
        expected = engine_actuator(section, source, -value) * (-1 if section == 'torsionHydros' else 1)
        assert target == pytest.approx(expected)
    assert motion_option_updates(section, source, False, preserve_input_direction=True)[0] == {}


@pytest.mark.parametrize('registered', [False, True])
def test_physical_planner_uses_registered_h_pattern_axes(registered):
    documents = window_net()
    documents['frame'].update(controller(electricsNameXAxis='customGate'))
    if not registered:
        del documents['frame']['controller']
    documents['net']['torsionHydros'] = [
        ['id1:', 'id2:', 'id3:', 'id4:'],
        ['n1', 'n2', 'n3', 'n4', {'inputSource': 'customGate', 'factor': .3, 'spring': 100}],
        ['n4', 'n3', 'n2', 'n1', {'inputSource': 'hPatternAxisY', 'factor': -.2, 'spring': 100}]]
    before = copy.deepcopy(documents)
    plan, context = planned(documents)
    assert plan.positions
    result = rewritten(plan, context)['torsionHydros']
    assert result[1][-1]['factor'] == (.3 if registered else -.3)
    assert result[2][-1]['factor'] == .2
    assert documents == before
