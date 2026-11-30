"""2026-11-15: Reference-corner roles follow mirrored mounts without moving the frame."""

import copy

import pytest
from test_jbeam_structure_assemblies import weighted_mount
from test_jbeam_structures import mock_surface_cloud, planned, rewritten

from beamxp import hand_drive_core as core
from beamxp.jbeam_structure_refnodes import reflected_corners
from beamxp.jbeam_structures import StructureRow

FIELDS = ('ref', 'back', 'left', 'up', 'leftCorner', 'rightCorner')


def reference_row(*, options=False, suffix=':'):
    keys = [field + suffix for field in FIELDS]
    refs = ['origin', 'back', 'lateral', 'up', 'corner_a', 'corner_b']
    raw = dict(zip(keys, refs))
    raw['tag'] = 'unchanged'
    header = keys[:4] if options else keys
    values = refs[:4] + [{**dict(zip(keys[4:], refs[4:])), 'tag': 'unchanged'}] if options else refs + [{'tag': 'unchanged'}]
    return StructureRow('frame', 'refNodes', 1, header, values, raw.copy(), tuple(refs), raw.copy())


POSITIONS = {'origin': (0, 0, 0), 'back': (0, 1, 0), 'lateral': (1, 0, 0), 'up': (0, 0, 1),
             'corner_a': (1.551, -4.377, .932), 'corner_b': (-1.259, -4.377, .932)}


@pytest.mark.parametrize('options', [False, True])
@pytest.mark.parametrize('suffix', [':', ':nodes'])
@pytest.mark.parametrize('delta', [0, .25])
def test_corners_exchange_roles_and_preserve_other_fields(options, suffix, delta):
    row = reference_row(options=options, suffix=suffix)
    original = copy.deepcopy(row)
    targets = {n: (-POSITIONS[n][0] + delta, *POSITIONS[n][1:]) for n in ('corner_a', 'corner_b')}
    edits, reason = reflected_corners(row, POSITIONS, targets, (-1, delta))
    assert edits and not reason
    values = copy.deepcopy(row.values)
    for index, value in edits.items():
        if index == len(values):
            values.append(value)
        else:
            values[index] = value
    effective = {**values[-1], **dict(zip(row.header, values))}
    assert effective['leftCorner' + suffix] == 'corner_b'
    assert effective['rightCorner' + suffix] == 'corner_a'
    assert all(effective[f + suffix] == row.effective[f + suffix] for f in FIELDS[:4])
    assert effective['tag'] == 'unchanged'
    assert row == original


@pytest.mark.parametrize('problem', ['orientation', 'one_corner', 'nonrigid', 'translation', 'missing',
                                   'tunable', 'unknown_link', 'duplicate_link', 'nonfinite', 'wrong_roles'])
def test_unproven_reference_changes_remain_blocked(problem):
    row = reference_row()
    positions = dict(POSITIONS)
    targets = {n: (-positions[n][0], *positions[n][1:]) for n in ('corner_a', 'corner_b')}
    transform = (-1, 0)
    if problem == 'orientation':
        targets['lateral'] = (-1, 0, 0)
    elif problem == 'one_corner':
        targets.pop('corner_b')
    elif problem == 'nonrigid':
        targets['corner_b'] = (1.2, -4.377, .932)
    elif problem == 'translation':
        transform = (1, 1)
    elif problem == 'missing':
        row.effective.pop('rightCorner:')
    elif problem == 'tunable':
        row.raw['leftCorner:'] = '$corner'
    elif problem == 'unknown_link':
        row.effective['other:'] = 'corner_a'
    elif problem == 'duplicate_link':
        row.effective['leftCorner:nodes'] = 'corner_a'
    elif problem == 'nonfinite':
        targets['corner_a'] = (float('nan'), 0, 0)
    else:
        positions['lateral'] = (-1, 0, 0)
    edits, reason = reflected_corners(row, positions, targets, transform)
    assert edits is None and reason


def corner_assembly(monkeypatch):
    documents = weighted_mount()
    documents['frame']['nodes'][3][1] = -1.02
    documents['frame']['nodes'].extend([
        {'group': ''}, ['origin', 0, 2, 0], ['back', 0, 3, 0],
        ['lateral', 1, 2, 0], ['up', 0, 2, 1],
    ])
    documents['frame']['refNodes'] = [[f + ':' for f in FIELDS],
                                    ['origin', 'back', 'lateral', 'up', 'a', 'a_target']]
    def cloud(context, mesh, *args, **kwargs):
        if mesh == 'frame_mesh':
            return [(1, 0, 0), (-1.02, 0, 0), (1, 0, .5), (-1, 0, .5)]
        return [(1, .1, .1), (1, .3, .1), (1, .3, .3), (1, .1, .3)]
    mock_surface_cloud(monkeypatch, cloud)
    return documents


@pytest.mark.parametrize('problem', [None, 'excluded', 'opaque', 'orientation'])
def test_connected_mounts_and_reference_corner_edits_are_atomic(monkeypatch, problem):
    documents = corner_assembly(monkeypatch)
    if problem == 'opaque':
        documents['frame']['unknownConsumer'] = {'node': 'a'}
    elif problem == 'orientation':
        documents['frame']['refNodes'][1][2] = 'a'
    original = copy.deepcopy(documents)
    plan, context = planned(documents, modes={'net_mesh': core.MODE_MIRROR, 'frame_mesh': core.MODE_MIRROR},
                            excluded_parts={'frame'} if problem == 'excluded' else ())
    frame = rewritten(plan, context, 'frame')
    if problem:
        assert 'a' not in plan.positions and 'a_target' not in plan.positions
        assert frame['refNodes'] == documents['frame']['refNodes']
    else:
        assert plan.positions['a'] == (-1, 0, 0)
        assert plan.positions['a_target'] == (1.02, 0, 0)
        assert frame['refNodes'][1] == ['origin', 'back', 'lateral', 'up', 'a_target', 'a']
        assert not {'origin', 'back', 'lateral', 'up'} & plan.positions.keys()
        assert any(d.get('attachments', {}).get('referenceCorners') for d in plan.decisions)
        assert frame['nodes'][3][-1]['nodeWeight'] == 12
    assert documents == original
