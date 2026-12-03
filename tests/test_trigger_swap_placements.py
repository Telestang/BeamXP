"""2026-12-02: Follow the donor's rendered placement on the fitted receiving row."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.trigger_follow import REFLECTION, FittedSwaps, bindings, points


def placement(xyz, rotation):
    matrix = np.eye(4)
    matrix[:3, :3] = core.euler_matrix3(rotation)
    matrix[:3, 3] = xyz
    return matrix


def flex_swaps(*, extra=None, skip_source=False):
    positions = {'node': (0., 0., 0.)}
    flex = [['mesh', '[group]:'], ['bank', ['doors']], ['single', ['doors'], {'pos': {'x': 0, 'y': .14, 'z': 0}}]]
    if extra:
        flex.append(extra)
    body = json.dumps({'flexbodies': flex, 'nodes': [['id', 'posX', 'posY', 'posZ', 'group'],
                                                     ['node', 0, 0, 0, ['doors']]]})
    bind = placement((.23, -.07, .11), (7., -8., 13.))
    objects = {name: SimpleNamespace(dae_path='body.dae', flexbody_bind_frames=(np.eye(4), bind if name == 'bank' else np.eye(4)))
               for name in ('bank', 'single', 'other')}
    context = SimpleNamespace(objects=objects, mesh_pivots={}, part_body_index={'doors': (body, 'door.jbeam')},
                              jbeam_texts={}, part_array_cache={})
    conversion = {'parts': {mesh: {'mode': core.MODE_MIRROR_STRUCTURAL, 'mirrorSource': donor}
                            for mesh, donor in [('single', 'bank'), ('bank', 'single'), ('other', 'bank')]}}
    if skip_source:
        del conversion['parts']['bank']
    swaps = FittedSwaps(core, context, conversion, {'parts': ['doors']}, positions)
    return swaps, bind


@pytest.mark.parametrize('extra', [None, ['other', ['doors'], {'disable': True}], ['other', ['absent_group']]])
def test_swap_follows_donor_bind_pose_on_unique_active_flex_row(extra):
    swaps, donor_bind = flex_swaps(extra=extra)
    pivot = np.array((.45, .02, -.15))
    stock = np.eye(4)
    stock[:3, 3] = -pivot
    receiver, actual = swaps.destination('bank', 'flex', stock, pivot, True, {})
    assert (receiver.mesh, receiver.part, receiver.index) == ('single', 'doors', 2)
    offset = np.array((.14, -.23, .42))
    expected = points(REFLECTION, points(donor_bind, offset - pivot) + (0., .14, 0.))
    assert np.allclose(points(actual, points(stock, offset)), expected)


def test_duplicated_or_still_fitted_donor_has_no_unique_move():
    for swaps, _ in (flex_swaps(extra=['other', ['doors']]), flex_swaps(skip_source=True)):
        assert swaps.destination('bank', 'flex', np.eye(4), np.zeros(3), False, {}) is None


def test_prop_swap_preserves_receiver_rotation_and_model_space_origin_repair():
    positions = {'ref': (0., 0., 0.), 'x': (1., 0., 0.), 'y': (0., 1., 0.)}
    props = [['func', 'mesh', 'idRef:', 'idX:', 'idY:']]
    for name, ref, xyz, angles in [('bank', 'ref', (.38, .12, .55), (-22., 10., 75.)),
                                   ('single', 'ref', (-.52, .16, .49), (30., -8., -64.)),
                                   ('unfitted', 'spare', (0., 0., .8), (0., 0., 0.))]:
        props.append(['control', name, ref, 'x', 'y',
                      {'baseTranslationGlobal': dict(zip('xyz', xyz)), 'baseRotationGlobal': dict(zip('xyz', angles))}])
    body = json.dumps({'props': props, 'nodes': [['id', 'posX', 'posY', 'posZ'],
                                                 *[[node, *xyz] for node, xyz in positions.items()]]})
    # 2026-12-02: Export also knows nodes from other trims of the vehicle.
    positions['spare'] = (.4, .3, .2)
    objects = {name: SimpleNamespace(dae_path='switches.dae') for name in ('bank', 'single', 'unfitted')}
    context = SimpleNamespace(objects=objects, mesh_pivots={}, part_body_index={'doors': (body, 'door.jbeam')},
                              jbeam_texts={}, part_array_cache={})
    conversion = {'parts': {mesh: {'mode': core.MODE_MIRROR_STRUCTURAL, 'mirrorSource': donor}
                            for mesh, donor in [('bank', 'single'), ('single', 'bank'), ('unfitted', 'bank')]}}
    swaps = FittedSwaps(core, context, conversion, {'parts': ['doors']}, positions)
    worlds = {mesh: matrix for mesh, _, matrix, _ in bindings(core, context, body, positions)}
    repair = (.03, .08, -.04)
    receiver, transform = swaps.destination('bank', 'prop', worlds['bank'], np.zeros(3), False, {'single': repair})
    assert receiver.mesh == 'single'
    on_switch = np.array((.01, .02, .04))
    assert np.allclose(points(transform, points(worlds['bank'], on_switch)),
                       points(worlds['single'], points(REFLECTION, on_switch) + repair))
