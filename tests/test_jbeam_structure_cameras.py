"""2026-11-14: Onboard camera attachments follow actual moved node IDs."""

import copy
from types import SimpleNamespace

import pytest
from test_jbeam_structures import mock_surface_cloud, planned, window_net

from beamxp.core import sjson
from beamxp.jbeam_structure_cameras import preserve_cameras, reflected_camera


def fixture():
    values = {'type': 'hood', 'x': 1., 'y': 0., 'z': 2., 'id1:': 'a', 'id2:': 'b'}
    row = SimpleNamespace(part='cab', section='camerasInternal', effective=values, raw=copy.deepcopy(values))
    nodes = {'a': SimpleNamespace(position=(1., 0., 1.)), 'b': SimpleNamespace(position=(1., 1., 1.))}
    targets = {n: (-p.position[0], *p.position[1:]) for n, p in nodes.items()}
    return nodes, row, targets


def test_complete_camera_follows_reflected_anchors_without_double_mapping():
    nodes, row, targets = fixture()
    camera = reflected_camera(nodes, [row], row, targets, {'a': 'a', 'b': 'b'}, (-1, 0))
    assert camera['updates'] == {**{k: v for k, v in row.effective.items() if k != 'type'}, 'x': -1.}
    body = '{"cab":{"camerasInternal":[["type","x","y","z","id1:","id2:"], ["hood",-1,0,2,"wrong_a","wrong_b",{"fov":60}]]}}'
    actual = sjson.decode(preserve_cameras(body, [camera]))['cab']['camerasInternal'][1]
    assert actual == ['hood', -1., 0., 2., 'a', 'b', {'fov': 60}]
    assert preserve_cameras(body, []) == body


@pytest.mark.parametrize('problem', ['partial', 'missing', 'expression', 'frame', 'inherited', 'duplicate', 'nonfinite'])
def test_camera_requires_complete_direct_reflected_geometry(problem):
    nodes, row, targets = fixture()
    rows = [row]
    if problem == 'partial':
        targets.pop('b')
    elif problem == 'missing':
        nodes.pop('b')
    elif problem == 'expression':
        row.raw['x'] = '$cameraX'
    elif problem == 'frame':
        row.effective['idLeft:'] = 'a'
    elif problem == 'inherited':
        row.effective['nodeOffset'] = {'x': 1}
    elif problem == 'duplicate':
        rows.append(copy.deepcopy(row))
    else:
        targets['a'] = (float('nan'), 0., 1.)
    assert reflected_camera(nodes, rows, row, targets, {}, (-1, 0)) is None


def test_assembly_camera_uses_verified_moving_and_stationary_reference_mapping(monkeypatch):
    documents = window_net()
    documents['net']['camerasInternal'] = [['type', 'x', 'y', 'z', 'id1:', 'id2:', 'id3:'],
                                         ['hood', 1, 0, 2, 'n1', 'n2', 'a']]
    mock_surface_cloud(monkeypatch, lambda *a, **k: [(1, .1, .1), (1, .3, .1), (1, .3, .3)])
    plan, _ = planned(documents)
    assert plan.positions
    camera = next(c for d in plan.decisions for c in d.get('attachments', {}).get('onboardCameras', []))
    assert camera == {'part': 'net', 'type': 'hood', 'updates': {
        'x': -1, 'y': 0, 'z': 2, 'id1:': 'n1', 'id2:': 'n2', 'id3:': 'a_target'}}
