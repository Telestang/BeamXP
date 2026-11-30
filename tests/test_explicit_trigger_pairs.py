"""2026-11-15: Explicit paired-trigger moves survive export and physical frames."""

import json

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.jbeam_structure_occupants import _trigger_shape
from beamxp.jbeam_structure_visuals import preserve_structure_visuals
from beamxp.jbeam_structures import _table_rows

POSITIONS = {'ref': (1., 0., 1.), 'xl': (2., 0., 1.), 'xr': (0., 0., 1.), 'y': (1., 1., 1.)}


def pair():
    header = ['id', 'idRef:', 'idX:', 'idY:', 'type', 'size', 'baseRotation',
              'rotation', 'translation', 'baseTranslation']
    return [header, *[
        [name, 'ref', x, 'y', 'box', {'x': .4, 'y': .04, 'z': .04},
         {'x': 0, 'y': 0, 'z': 0}, {}, {}, {},
         {'baseTranslationGlobal': {'x': anchor, 'y': .2, 'z': 1.1}, 'mesh': name}]
        for name, x, anchor in [('control_L', 'xl', 1.3), ('control_R', 'xr', .8)]]]


def shapes(table, positions):
    return {row['id']: _trigger_shape(core, row, positions, {}) for _, _, _, row in _table_rows(table)}


@pytest.mark.parametrize('follows', [
    {'control_L': ('translate', -2.23, None), 'control_R': ('translate', -2.23, None)},
    {'control_L': ('mirror', 0., None), 'control_R': ('mirror', 0., None)},
    {'control_L': ('translate', (-2.23, .1, -.2), None), 'control_R': None},
    {'control_L': ('translate', -1., None)},
])
@pytest.mark.parametrize('physical', [False, True])
def test_explicit_answers_override_pair_protection_and_follow_live_structure(follows, physical):
    source = pair()
    before = shapes(source, POSITIONS)
    converted = core.rewrite_triggers(json.dumps(source), POSITIONS, {}, follows=follows)
    positions = POSITIONS
    if physical:
        positions = {n: (-p[0], p[1], p[2]) for n, p in POSITIONS.items()}
        body = preserve_structure_visuals(core, json.dumps({'panel': {'triggers2': sjson.decode(converted)}}),
                                         POSITIONS, positions, source_body=json.dumps({'panel': {'triggers2': source}}))
        after = shapes(sjson.decode(body)['panel']['triggers2'], positions)
    else:
        after = shapes(sjson.decode(converted), positions)
    assert set(after) == set(before)
    for name, points in before.items():
        action = follows.get(name)
        if action is not None:
            points = np.asarray(core.converted_trigger_corners(points, action[0], action[1]))
        # 2026-11-15: Reflection can reverse corner ordering while retaining
        # the same box, so compare both directions of the point-set distance.
        distances = np.linalg.norm(points[:, None] - after[name], axis=2)
        assert max(distances.min(axis=0).max(), distances.min(axis=1).max()) < 1e-6


def test_unconfigured_pair_retains_automatic_protection():
    source = json.dumps(pair())
    assert core.rewrite_triggers(source, POSITIONS, {}, follows={}) == source
