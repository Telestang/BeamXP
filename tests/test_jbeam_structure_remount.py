"""2026-10-30: A reduced translated mounting patch, with anonymous node/group IDs."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from beamxp.jbeam_structure_remount import improve_passive_mounts


def patch():
    data = json.loads((Path(__file__).parent / 'fixtures/passive_mount_patch.json').read_text())
    nodes = {n: SimpleNamespace(**v) for n, v in data['nodes'].items()}
    rows = [SimpleNamespace(**r, key=(r['part'], r['section'], r['index'])) for r in data['rows']]
    return nodes, rows, set(data['names']), data['mapping']


def test_individual_mounts_improve_length_stiffness_and_damping_without_mutation():
    nodes, rows, names, mapping = patch()
    before = copy.deepcopy((nodes, rows, mapping))
    changes, evidence = improve_passive_mounts(nodes, rows, names, (1, -.71), mapping)
    assert {key[2] for key in changes} == {13, 16, 22}
    assert evidence['changedBeams'] == 3
    assert all(after < .85 * before for after, before in zip(evidence['afterScores'], evidence['beforeScores']))
    assert (nodes, rows, mapping) == before
    assert all(set(value) <= mapping.keys() - names and set(value.values()) <= nodes.keys() - names
               for value in changes.values())


@pytest.mark.parametrize('problem', ['preload', 'range', 'bounded', 'unresolved_damping', 'owner', 'moving_targets', 'disconnected'])
def test_unproven_or_nonpassive_mounts_are_kept(problem):
    nodes, rows, names, mapping = patch()
    boundary = next(r for r in rows if len(set(r.refs) & names) == 1)
    protected = ()
    if problem == 'preload':
        boundary.effective['beamPrecompression'] = .9
    elif problem == 'range':
        boundary.effective['precompressionRange'] = .01
    elif problem == 'bounded':
        boundary.effective['beamType'] = '|BOUNDED'
    elif problem == 'unresolved_damping':
        boundary.effective['beamDamp'] = '$missing'
    elif problem == 'owner':
        nodes[next(n for n in boundary.refs if n not in names)].part = 'other'
    elif problem == 'moving_targets':
        protected = nodes.keys() - names - set(mapping.values())
    elif problem == 'disconnected':
        rows = [r for r in rows if names.intersection(r.refs)]
    changes, evidence = improve_passive_mounts(nodes, rows, names, (1, -.71), mapping, protected_nodes=protected)
    assert not changes and not evidence
