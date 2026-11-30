"""2026-11-14: Mirror adjustment selectors follow reflected glass, not old names."""

import json

import pytest

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.mirror_controls import (
    follow_reflected_glass,
    label_for_side,
    reflected_part_side,
    set_part_side,
)


def reflected(source, positions, modes=None):
    mesh_map = {row[0]: row[0] + '_rhd' for row in source['mirrors'][1:] if isinstance(row, list)}
    source_text = json.dumps({'part': source})
    rows = {row['mesh']: json.dumps([row['mesh'], row['idRef:'], row['id1:'], row['id2:'],
                                   {k: v for k, v in row.items() if ':' not in k and k != 'mesh'}])
            for row in core.iter_jbeam_table_rows(json.dumps(source['mirrors']))}
    # 2026-11-14: Production uses one authored row per line; retain that syntax
    # while exercising header/inline/default side properties independently.
    converted = core.rewrite_mirror_rows('[\n' + ',\n'.join(json.dumps(r) for r in source['mirrors']) + '\n]',
                                         mesh_map, rows, positions)
    body = json.dumps({'part': {'mirrors': sjson.decode(converted)}})
    result = follow_reflected_glass(core, body, source_text, mesh_map,
                                   set(mesh_map) if modes is None else modes, positions)
    return {r['mesh']: r for r in core.iter_jbeam_table_rows(
        json.dumps(sjson.decode(result)['part']['mirrors']))}


@pytest.mark.parametrize('side,x,opposite', [('L', 2, 'right'), ('R', -2, 'left')])
def test_plain_mirror_controls_target_the_new_side(side, x, opposite):
    mesh = 'glass_' + side
    source = {'mirrors': [['mesh', 'idRef:', 'id1:', 'id2:'],
                         [mesh, 'p', 'a', 'b', {'refBaseTranslation': {'x': .1, 'y': 0, 'z': 0},
                                              'icon': 'mirrorLeftBig' if side == 'L' else 'mirrorRightBig'}]]}
    rows = reflected(source, {'p': (x, 0, 0)})
    result = rows[mesh + '_rhd']
    assert result['UiColumn'] == opposite
    assert result['icon'] == 'mirror' + opposite.capitalize() + 'Big'
    assert result['idRef:'] == 'p'
    assert x + result['refBaseTranslation']['x'] == pytest.approx(-(x + .1))


def test_explicit_column_label_icon_and_order_follow_reflected_row():
    source = {'mirrors': [['mesh', 'idRef:', 'id1:', 'id2:', 'UiColumn'],
                         {'label': 'position.topleft', 'icon': 'mirrorLeftBig', 'UiRow': 2},
                         ['custom_glass', 'p', 'a', 'b', 'left', {'refBaseTranslation': {'x': .1, 'y': 0, 'z': 0}}]]}
    result = reflected(source, {'p': (2, 0, 0)})['custom_glass_rhd']
    assert (result['UiColumn'], result['label'], result['icon'], result['UiRow']) == (
        'right', 'position.topright', 'mirrorRightBig', 2)


def test_middle_control_and_non_reflected_swap_keep_their_identity():
    source = {'mirrors': [['mesh', 'idRef:', 'id1:', 'id2:'],
                         ['interior_L', 'p', 'a', 'b', {'UiColumn': 'mid', 'icon': 'mirrorInteriorMiddle'}]]}
    assert reflected(source, {'p': (.1, 0, 0)})['interior_L_rhd']['UiColumn'] == 'mid'
    source['mirrors'][1][4] = {'UiColumn': 'left', 'icon': 'mirrorLeftBig'}
    result = reflected(source, {'p': (2, 0, 0)}, modes=set())['interior_L_rhd']
    assert result['UiColumn'] == 'left' and result['icon'] == 'mirrorLeftBig'


def test_missing_position_does_not_guess_a_side_change():
    source = {'mirrors': [['mesh', 'idRef:', 'id1:', 'id2:'],
                         ['glass_L', 'p', 'a', 'b', {'icon': 'mirrorLeftBig'}]]}
    result = reflected(source, {})['glass_L_rhd']
    assert 'UiColumn' not in result and result['icon'] == 'mirrorLeftBig'


def test_curb_label_follows_glass_without_a_mesh_side_suffix():
    source = {'mirrors': [['mesh', 'idRef:', 'id1:', 'id2:'],
                         ['curb_glass', 'p', 'a', 'b', {'label': 'position.right_curb',
                                                      'refBaseTranslation': {'x': -.04, 'y': 0, 'z': 0}}]]}
    result = reflected(source, {'p': (-1.2, 0, 0)})['curb_glass_rhd']
    assert result['label'] == 'position.left_curb'
    assert 'UiColumn' not in result


def test_complete_reflected_mirror_labels_include_static_glass_variants():
    rows = {'glass': '["glass", "p", "a", "b", {"refBaseTranslation":{"x":-.04}}]'}
    side = reflected_part_side(core, {'housing', 'glass'}, {'housing', 'glass'}, rows, {'p': (-1.179, 0, 0)})
    assert side == 'left'
    body = '"static":{"information":{"name":"Black Right Curb Mirror","value":50},"slotType":"curb"}'
    result = sjson.decode('{' + set_part_side(body, side) + '}')['static']
    assert result['information'] == {'name': 'Black Left Curb Mirror', 'value': 50, 'beamxpMirrorSide': 'left'}
    assert result['slotType'] == 'curb'
    assert reflected_part_side(core, {'housing', 'glass'}, {'glass'}, rows, {'p': (-1.179, 0, 0)}) is None
    assert reflected_part_side(core, {'glass'}, {'glass'}, rows, {}) is None
    assert reflected_part_side(core, {'glass'}, {'glass'}, rows, {'p': (-1.179, 0, 0)}, {'glass': -3}) is None


@pytest.mark.parametrize('label,side,expected', [
    ('Black Basic Left Mirror RHD', 'right', 'Black Basic Right Mirror RHD'),
    ('Right Curb Mirror', 'left', 'Left Curb Mirror'),
    ('LEFT Mirror', 'right', 'RIGHT Mirror'),
    ('Left and Right Mirrors', 'left', 'Left and Right Mirrors'),
    ('Leftovers', 'right', 'Leftovers'), ('Blind Spot Mirror', 'left', 'Blind Spot Mirror'),
])
def test_directional_labels_need_an_unambiguous_word(label, side, expected):
    assert label_for_side(label, side) == expected
