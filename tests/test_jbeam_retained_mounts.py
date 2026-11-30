"""2026-11-14: Keep original passive mounts without weakening other constraints."""

from types import SimpleNamespace

import pytest
from test_jbeam_structures import (
    BEAM_HEADER,
    mock_surface_cloud,
    planned,
    rewritten,
    window_net,
)

from beamxp.jbeam_structure_attachments import attachment_mapping


def fixture():
    def node(point, part):
        return SimpleNamespace(position=point, part=part, groups=(part,), effective={})
    nodes = {'moving': node((1., 0., 0.), 'cab'), 'anchor': node((-.2, 1., 0.), 'engine')}
    row = SimpleNamespace(part='cab', section='beams', refs=('moving', 'anchor'),
                          key=('cab', 'beams', 1), index=1, effective={})
    return nodes, [row]


def match(nodes, rows, **kwargs):
    return attachment_mapping(nodes, rows, {'moving'}, (-1., 0.), **kwargs)


def test_missing_opposite_mount_can_keep_original_anchor_with_explicit_beam_evidence():
    nodes, rows = fixture()
    assert match(nodes, rows)[0] is None
    mapping, _, evidence = match(nodes, rows, retain_fixed_mounts=True)
    assert mapping == {'moving': 'moving', 'anchor': 'anchor'}
    assert evidence['retainedAnchors'] == ['anchor']
    assert evidence['anchors'][0]['error'] == pytest.approx(.4)
    assert evidence['changedMountingRows'] == [['cab', 'beams', 1]]
    beam = evidence['mountingBeams'][0]
    assert beam['ratio'] == pytest.approx((1.64 / 2.44)**.5)


@pytest.mark.parametrize('section', ['hydros', 'torsionHydros', 'torsionbars', 'props', 'mirrors', 'triggers', 'triangles'])
def test_retained_mount_is_refused_for_specialised_dependencies(section):
    nodes, rows = fixture()
    rows.append(SimpleNamespace(part='cab', section=section, refs=('moving', 'anchor'),
                                key=('cab', section, 2), index=2, effective={}))
    assert match(nodes, rows, retain_fixed_mounts=True)[0] is None


@pytest.mark.parametrize('options', [
    {'beamType': '|BOUNDED'}, {'beamType': '|SUPPORT'}, {'beamType': '|HYDRO'},
    {'precompressionRange': .01}, {'beamPrecompressionRange': .01}, {'beamPrecompression': '$unknown'},
])
def test_retained_mount_preserves_beam_type_and_preload_restrictions(options):
    nodes, rows = fixture()
    rows[0].effective.update(options)
    assert match(nodes, rows, retain_fixed_mounts=True)[0] is None


@pytest.mark.parametrize('point', [(1., .01, 0.), (-1., 0., 0.), (float('nan'), 0., 0.)])
def test_retained_mount_rejects_excessive_or_invalid_final_geometry(point):
    nodes, rows = fixture()
    nodes['anchor'].position = point
    assert match(nodes, rows, retain_fixed_mounts=True)[0] is None


def test_retained_mount_cannot_bypass_rail_or_excluded_owner():
    nodes, rows = fixture()
    assert match(nodes, rows, retain_fixed_mounts=True, extra_refs={'anchor'})[0] is None
    assert match(nodes, rows, retain_fixed_mounts=True, excluded_parts={'engine'})[0] is None


def test_retained_mount_cannot_choose_between_ambiguous_nearby_counterparts():
    nodes, rows = fixture()
    for name in ('one', 'two'):
        nodes[name] = SimpleNamespace(**{**vars(nodes['anchor']), 'position': (.2, 1., 0.)})
    assert match(nodes, rows, retain_fixed_mounts=True)[0] is None


@pytest.mark.parametrize('field', ['breakGroup', 'deformGroup'])
@pytest.mark.parametrize('layout', ['bilateral', 'asymmetric', 'independent'])
def test_shared_group_keeps_original_members_and_asymmetric_force_laws(monkeypatch, field, layout):
    documents = window_net()
    documents['net']['beams'][2].append({field: 'shared_event'})
    documents['frame']['beams'] = [BEAM_HEADER,
        ['a', 'b', {field: 'shared_event', 'beamSpring': 100}],
        ['a_target', 'b_target', {field: 'shared_event', 'beamSpring': 200}]]
    if layout == 'asymmetric':
        documents['frame']['beams'][2][1] = 'c_target'
    elif layout == 'independent':
        documents['frame']['nodes'].extend([
            ['u1', .2, 2, 0], ['u2', .2, 2, .2], ['v1', -.2, 2, 0], ['v2', -.2, 2, .2]])
        documents['frame']['beams'][1][:2] = ['u1', 'u2']
        documents['frame']['beams'][2][:2] = ['v1', 'v2']
    mock_surface_cloud(monkeypatch, lambda *a, **k: [(1, .1, .1), (1, .3, .1), (1, .3, .3)])
    plan, context = planned(documents)
    assert plan.positions
    assert rewritten(plan, context)['beams'][2][-1][field] == 'shared_event'
    assert not any(key[0] == 'frame' and key[1] == 'beams' for key in plan.edits)
    assert any({'field': field, 'group': 'shared_event'} in d.get('attachments', {}).get('retainedDamageGroups', [])
               for d in plan.decisions)


@pytest.mark.parametrize('field', ['breakGroup', 'deformGroup'])
@pytest.mark.parametrize('reverse', [False, True])
def test_damage_counterpart_uses_complete_mount_component_and_keeps_disconnected_members(monkeypatch, field, reverse):
    documents = window_net()
    documents['frame']['nodes'].extend([['u', -.3, 2, 0], ['v', -.3, 3, 0]])
    documents['frame']['beams'] = [BEAM_HEADER,
        ['a', 'b', {field: 'event_one', 'beamSpring': 100}],
        ['a_target', 'b_target', {field: 'event_two', 'beamSpring': 100}],
        ['u', 'v', {field: 'event_two', 'beamSpring': 700}]]
    documents['net']['beams'][1][field] = 'event_two' if reverse else 'event_one'
    if reverse:
        for row in documents['net']['nodes'][2:]:
            row[1] *= -1
        for row in documents['net']['beams'][2:5]:
            row[1] += '_target'
    sign = -1 if reverse else 1
    mock_surface_cloud(monkeypatch, lambda *a, **k: [(sign, .1, .1), (sign, .3, .1), (sign, .3, .3)])
    plan, context = planned(documents)
    assert plan.positions
    result = rewritten(plan, context)
    assert all(row[-1].get(field) == ('event_one' if reverse else 'event_two')
               for row in result['beams'][2:] if isinstance(row[-1], dict) and field in row[-1])
    assert rewritten(plan, context, 'frame') == documents['frame']
    assert any(d.get('attachments', {}).get('damageGroupCounterparts') for d in plan.decisions)


@pytest.mark.parametrize('problem', ['missing', 'ambiguous', 'different_force', 'different_role',
                                   'connected_extra', 'opaque_consumer'])
def test_mount_component_damage_proof_rejects_missing_ambiguous_or_changed_relationships(monkeypatch, problem):
    documents = window_net()
    documents['net']['beams'][1]['breakGroup'] = 'event_one'
    documents['frame']['nodes'].extend([['u', -.3, 2, 0], ['v', -.3, 3, 0]])
    fixed = documents['frame']['beams'] = [BEAM_HEADER,
        ['a', 'b', {'breakGroup': 'event_one', 'beamSpring': 100}],
        ['a_target', 'b_target', {'breakGroup': 'event_two', 'beamSpring': 100}],
        ['u', 'v', {'breakGroup': 'event_two', 'beamSpring': 700}]]
    if problem == 'missing':
        fixed.pop(2)
    elif problem == 'ambiguous':
        fixed.append(['a_target', 'b_target', {'breakGroup': 'event_three', 'beamSpring': 100}])
        fixed.append(['u', 'v', {'breakGroup': 'event_three', 'beamSpring': 700}])
    elif problem == 'different_force':
        fixed[2][-1]['beamSpring'] = 101
    elif problem == 'different_role':
        fixed[2][-1]['breakGroupType'] = 1
    elif problem == 'connected_extra':
        fixed[3][0] = 'a_target'
    else:
        documents['frame']['unknown'] = [['id1:', 'id2:'], ['u', 'v', {'breakGroup': 'event_two'}]]
    mock_surface_cloud(monkeypatch, lambda *a, **k: [(1, .1, .1), (1, .3, .1), (1, .3, .3)])
    plan, context = planned(documents)
    assert not plan.positions
    assert rewritten(plan, context) == documents['net']
