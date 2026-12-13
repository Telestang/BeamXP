from concurrent.futures import CancelledError
from types import SimpleNamespace

import pytest
from test_jbeam_preparation import prepare
from test_jbeam_structure_bindings import near_symmetric_cab
from test_jbeam_structures import context_for

from beamxp import hand_drive_core as core
from beamxp.jbeam_structure_assessment import visual_only_meshes
from beamxp.jbeam_structure_attachments import attachment_mapping
from beamxp.jbeam_structure_bindings import _node_counterparts
from beamxp.jbeam_structure_report import structure_concerns
from beamxp.jbeam_structure_tolerance import StructureTolerance
from beamxp.jbeam_tolerance_search import (
    current_trial,
    minimum_settings,
    report_minimums,
    within,
)


def passive_mounts(offset=0.):
    def node(x, y, part, weight):
        return SimpleNamespace(position=(x, y, 0.), part=part, groups=('body',), effective={'nodeWeight': weight})

    nodes = {'net': node(1, .2, 'net', .3), 'left': node(1, 0, 'glass', 2.3),
             'right': node(-1, offset, 'body', 2.1)}
    rows = []

    def beam(a, b):
        rows.append(SimpleNamespace(section='beams', part='body', index=len(rows), refs=(a, b),
                                    key=('body', 'beams', len(rows)), effective={}))

    beam('net', 'left')
    for i in range(3):
        for anchor, sign in [('left', 1), ('right', -1)]:
            peer = f'{anchor}_{i}'
            nodes[peer] = node(sign * .8, i * .3 + .2, 'body', 3)
            beam(anchor, peer)
    return nodes, rows


def match(nodes, rows, percent, **options):
    return attachment_mapping(nodes, rows, {'net'}, (-1., 0.), mount_allowance=(percent / 100, percent), **options)


def test_reviewed_mount_uses_both_position_and_weight_allowances_and_keeps_authored_weight():
    nodes, rows = passive_mounts(.09)
    assert match(nodes, rows, 8.99)[0] is None
    mapping, _, evidence = match(nodes, rows, 9)
    assert mapping['left'] == 'right'
    [review] = evidence['reviewedMounts']
    assert (review['source'], review['target'], review['matchedNeighbours']) == ('left', 'right', 3)
    assert review['error'] == pytest.approx(.09)
    assert nodes['right'].effective['nodeWeight'] == review['targetWeight'] == 2.1
    nodes['right'].position = (-1, 0, 0)
    assert match(nodes, rows, 8.69)[0] is None
    mapping, _, evidence = match(nodes, rows, 8.70)
    assert mapping['left'] == 'right' and not evidence['mountingBeams']
    concerns = structure_concerns({"configs": {"trim": {"candidates": [
        {"meshes": ["net"], "status": "fixed", "attachments": evidence}]}}})
    assert not concerns["visualOnly"]
    [entry] = concerns["remounted"]
    assert not entry["anchors"] and entry["reviewedMounts"][0]["target"] == "right"


@pytest.mark.parametrize('obstacle', ['ambiguous', 'material', 'collision', 'missing beam', 'variable weight',
                                      'special beam', 'external rail', 'excluded', 'no shared group'])
def test_higher_tolerance_cannot_override_structural_blockers(obstacle):
    nodes, rows = passive_mounts()
    options = {}
    if obstacle == 'ambiguous':
        nodes['coincident'] = nodes['right']
    elif obstacle == 'material':
        nodes['right'].effective['nodeMaterial'] = 'metal'
    elif obstacle == 'collision':
        nodes['right'].effective['collision'] = False
    elif obstacle == 'missing beam':
        rows.pop()
    elif obstacle == 'variable weight':
        nodes['right'].effective['nodeWeight'] = '$unresolved'
    elif obstacle == 'special beam':
        rows[0].effective['beamType'] = '|BOUNDED'
    elif obstacle == 'external rail':
        options['extra_refs'] = {'left'}
    elif obstacle == 'excluded':
        options['excluded_parts'] = {'body'}
    else:
        nodes['right'].groups = ('unrelated',)
    assert match(nodes, rows, 100, **options)[0] is None


def test_translated_assembly_needs_a_verified_opposite_side_mount_layout():
    nodes, rows = passive_mounts()
    def moved(delta):
        return attachment_mapping(nodes, rows, {'net'}, (1., delta), mount_allowance=(.1, 10))
    assert moved(-2)[0]['left'] == 'right'
    assert moved(-.3)[0] is None


def test_search_finds_short_acceptance_window_before_pairing_becomes_ambiguous():
    nodes = {n: SimpleNamespace(position=p, effective={}) for n, p in {
        'a': (1., 0., 0.), 'b': (1., 1., 0.),
        'opposite_a': (-1., .125, 0.), 'opposite_b': (-1., 1., 0.),
        'competitor': (-1., .127, 0.)}.items()}
    def accepted(percent):
        match = _node_counterparts(nodes, {'a', 'b'}, (-1., 0.), StructureTolerance(percent),
                                   candidates=['opposite_a', 'opposite_b', 'competitor'])
        return {'net'} if match else set()

    assert not accepted(12.50) and accepted(12.51) and not accepted(13)
    assert minimum_settings(10, {'net', 'unfixable'}, accepted, lambda: None) == {'net': 12.51}
    assert current_trial() is None


def test_review_covers_the_other_anchors_and_keeps_the_existing_beam_length_limit():
    nodes, rows = passive_mounts()
    def node(name, x, y):
        nodes[name] = SimpleNamespace(position=(x, y, 0.), part='body', groups=('other',), effective={'nodeWeight': 4})
    def beam(a, b):
        rows.append(SimpleNamespace(section='beams', part='body', index=len(rows), refs=(a, b),
                                    key=('body', 'beams', len(rows)), effective={}))
    node('a', 1, 1.5)
    node('b', -1, 1.62)
    beam('net', 'a')
    for anchor, side in [('a', 'left'), ('b', 'right')]:
        for i in range(2):
            beam(anchor, f'{side}_{i}')
    mapping, reason, _ = match(nodes, rows, 10)
    assert mapping is None and '100.00 mm allowance' in reason
    assert match(nodes, rows, 15)[0]['a'] == 'b'
    nodes['net'].position = (1, .02, 0.)
    nodes['right'].position = (-1, .014, 0.)
    mapping, reason, _ = match(nodes, rows, 100)
    assert mapping is None and 'excessive length' in reason


def test_minimum_is_checked_with_the_actual_plan_and_cached_per_prepared_revision(tmp_path, monkeypatch):
    context, selected = context_for(near_symmetric_cab(.12))
    context.project_dir = tmp_path
    def at(percent):
        return prepare(context, selected, modes={'trim_mesh': core.MODE_MIRROR}, symmetry_tolerance=StructureTolerance(percent))

    prepared = at(2)
    def read():
        return report_minimums(core, context, 'config', selected, prepared, lambda: None)

    minimum = read()['trim_mesh']
    assert minimum == 5.67
    assert 'trim_mesh' in visual_only_meshes(at(5.66).plan)
    assert 'trim_mesh' not in visual_only_meshes(at(minimum).plan)
    assert 'trim_mesh' in visual_only_meshes(prepared.plan)
    monkeypatch.setattr('beamxp.jbeam_structures.plan_jbeam_structures', lambda *a, **k: pytest.fail('unexpected replay'))
    assert read() == {'trim_mesh': minimum}


def test_cancelled_trial_releases_state_and_upper_limit_is_inclusive():
    def cancelled(percent):
        raise CancelledError
    with pytest.raises(CancelledError):
        minimum_settings(0, {'net'}, cancelled, lambda: None)
    assert current_trial() is None
    def accepted(percent):
        return {'net'} if within(100, percent) else set()
    assert minimum_settings(0, {'net'}, accepted, lambda: None) == {'net': 100}
    assert minimum_settings(100, {'net'}, accepted, lambda: None) == {}
