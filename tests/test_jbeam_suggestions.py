"""2026-11-15: Evidence-scoped suggestions change only the reviewed next step."""

import copy
from concurrent.futures import CancelledError
from types import SimpleNamespace

import pytest

from beamxp import hand_drive_core as core
from beamxp.jbeam_preview import StructurePreview
from beamxp.jbeam_suggestions import (
    apply_changes,
    candidates,
    clears_issue,
    issues,
    recommend,
)


def model(*, positions=None, proposals=(), outcomes=None):
    source = {'a': (1., 0., 0.), 'b': (1.2, 0., 0.), 'c': (1., 0., .2)}
    return StructurePreview(source, positions or source.copy(), [], [], {'missed': set(source)}, list(proposals),
                            outcomes=outcomes or {'missed': {'status': 'visual-only', 'reason': 'support mismatch'}})


def setup(monkeypatch, *, transform=(-1, 0)):
    source = model().source
    before = model(positions={n: (transform[0]*p[0]+transform[1], *p[1:]) for n, p in source.items()})
    nodes = {n: SimpleNamespace(groups=('support',), part='owner') for n in source}
    rows = [SimpleNamespace(section='flexbodies', part='owner', effective={'mesh': 'missed'}, key=('owner', 'flexbodies', 1))]
    ctx = SimpleNamespace(objects={'missed': object()}, project_dir='live-project')
    recipe = {'parts': {'missed': {'mode': core.MODE_SKIP, 'viewerVisible': False}},
              'variants': {'config': {'buildMode': 'converted'}, 'other': {'buildMode': 'converted'}}}
    monkeypatch.setattr(core, 'variant_target_hand', lambda *a: core.HAND_RHD)
    monkeypatch.setattr(core, 'part_translate_magnitude', lambda *a: 0)
    from beamxp import source_structure_cache
    monkeypatch.setattr(source_structure_cache, 'source_graph_for_config', lambda *a: (source, (nodes, rows, {}, {}, [])))
    return ctx, recipe, before, nodes, rows


@pytest.mark.parametrize('transform, expected', [((-1, 0), core.MODE_MIRROR), ((1, -2), core.MODE_TRANSLATE)])
def test_missing_transform_is_verified_and_private_files_are_cleaned(monkeypatch, transform, expected):
    ctx, recipe, before, *_ = setup(monkeypatch, transform=transform)
    original = copy.deepcopy(recipe)
    directories = []
    calls = []
    def assess(core, private, proposed, config, check):
        assert private is not ctx and private.project_dir != ctx.project_dir
        directories.append(private.project_dir)
        assert private.project_dir.is_dir()
        (private.project_dir/'disposable').write_text('trial')
        assert core.variant_build_mode(proposed['variants']['other']) == core.BUILD_OFF
        calls.append(proposed)
        if proposed['parts']['missed']['mode'] == expected:
            return model(outcomes={'missed': {'status': 'fixed'}})
        return before
    result = recommend(core, ctx, recipe, 'config', assess=assess)
    assert result['changes'][0]['mode'] == expected
    assert result['changes'][0]['deltaX'] == transform[1]
    assert result['remaining'] == [] and len(calls) == 2
    assert recipe == original and ctx.project_dir == 'live-project'
    assert all(not directory.exists() for directory in directories)
    applied = apply_changes(recipe, result['changes'])
    assert not applied['parts']['missed']['viewerVisible']
    assert applied['variants'] == original['variants']


def test_accepted_support_takes_precedence_over_old_rejected_assembly(monkeypatch):
    ctx, recipe, before, nodes, rows = setup(monkeypatch)
    before.proposals = [{'meshes': ['missed'], 'nodes': ['unrelated'], 'rows': [('other', 'beams', 2)],
                         'targets': {}, 'reason': 'Old assembly failed elsewhere'}]
    first = issues(before)[0]
    assert first['targets'] == before.accepted and not first['rows']
    assert candidates(core, ctx, recipe, 'config', before, first, nodes, rows)[0][0]['mode'] == core.MODE_MIRROR


def test_new_visual_only_meshes_do_not_disqualify_an_immediate_fix(monkeypatch):
    ctx, recipe, before, *_ = setup(monkeypatch)
    after = model(outcomes={'missed': {'status': 'fixed'}, 'new_a': {'status': 'visual-only'}, 'new_b': {'status': 'visual-only'}})
    result = recommend(core, ctx, recipe, 'config', assess=lambda core, ctx, r, *a:
                       before if r['parts']['missed']['mode'] == core.MODE_SKIP else after)
    assert result['introduced'] == ['new_a', 'new_b']
    assert {c['mesh'] for c in result['changes']} == {'missed'}


def test_shared_blocker_can_require_a_batch_of_companions(monkeypatch):
    ctx, recipe, before, _nodes, rows = setup(monkeypatch)
    ctx.objects['second'] = object()
    before.bindings['second'] = set(before.source)
    before.outcomes['second'] = {'status': 'visual-only', 'reason': 'shared support'}
    before.proposals = [{'meshes': ['missed', 'second'], 'nodes': ['a', 'b'], 'rows': [('owner', 'beams', 1)],
                         'targets': before.accepted, 'reason': 'shared support'}]
    before.accepted = before.source.copy()
    rows.append(SimpleNamespace(section='flexbodies', part='owner', effective={'mesh': 'second'}, key=('owner', 'flexbodies', 2)))
    def assess(core, ctx, recipe, *a):
        if all(recipe['parts'].get(m, {}).get('mode') == core.MODE_MIRROR for m in ('missed', 'second')):
            return model(outcomes={'missed': {'status': 'fixed'}, 'second': {'status': 'fixed'}})
        return before
    result = recommend(core, ctx, recipe, 'config', assess=assess)
    assert {c['mesh'] for c in result['changes']} == {'missed', 'second'}


def test_mixed_mirror_and_move_companions_are_checked_together(monkeypatch):
    ctx, recipe, before, nodes, rows = setup(monkeypatch)
    ctx.objects['second'] = object()
    before.source.update(d=(3., 2., 0.), e=(3.4, 2., 0.))
    targets = {**before.accepted, 'd': (2.25, 2., 0.), 'e': (2.65, 2., 0.)}
    before.accepted = before.source.copy()
    before.bindings['second'] = {'d', 'e'}
    before.outcomes = {'host': {'status': 'visual-only', 'reason': 'two missed companions'}}
    before.proposals = [{'meshes': ['host'], 'nodes': ['a', 'd'], 'rows': [('owner', 'beams', 1)],
                         'targets': targets, 'reason': 'two missed companions'}]
    for n in ('d', 'e'):
        nodes[n] = SimpleNamespace(groups=('other',), part='second_owner')
    rows.append(SimpleNamespace(section='flexbodies', part='second_owner', effective={'mesh': 'second'},
                                key=('second_owner', 'flexbodies', 1)))
    def assess(core, ctx, recipe, *a):
        if (recipe['parts']['missed']['mode'] == core.MODE_MIRROR
                and recipe['parts'].get('second', {}).get('mode') == core.MODE_TRANSLATE):
            return model(outcomes={'host': {'status': 'fixed'}, 'second': {'status': 'visual-only'}})
        return before
    result = recommend(core, ctx, recipe, 'config', assess=assess)
    assert {c['mesh']: c['mode'] for c in result['changes']} == {'missed': core.MODE_MIRROR, 'second': core.MODE_TRANSLATE}
    assert result['remaining'] == ['second']


@pytest.mark.parametrize('mode', [core.MODE_MIRROR_STRUCTURAL, core.MODE_REPLACE_SOURCE])
def test_pair_modes_are_not_silently_replaced(monkeypatch, mode):
    ctx, recipe, before, nodes, rows = setup(monkeypatch)
    recipe['parts']['missed']['mode'] = mode
    assert not candidates(core, ctx, recipe, 'config', before, issues(before)[0], nodes, rows)


def test_cancellation_cleans_trials_and_never_returns_partial_suggestions(monkeypatch):
    ctx, recipe, *_ = setup(monkeypatch)
    paths = []
    def assess(core, private, *args):
        paths.append(private.project_dir)
        raise CancelledError()
    with pytest.raises(CancelledError):
        recommend(core, ctx, recipe, 'config', assess=assess)
    assert all(not p.exists() for p in paths)
    assert recipe['parts']['missed']['mode'] == core.MODE_SKIP


def test_changed_rejection_text_is_insufficient_without_repaired_constraint():
    before = model()
    issue = {'meshes': ['missed'], 'targets': {'a': (-1., 0., 0.)}, 'nodes': ['a', 'b'],
             'rows': [('owner', 'beams', 1)], 'reason': 'Constraint stretches'}
    after = model(proposals=[{**issue, 'reason': 'Different rejection'}])
    row = SimpleNamespace(key=('owner', 'beams', 1), section='beams', refs=('a', 'b'))
    assert not clears_issue(before, after, issue, [], [row])


def test_repaired_constraint_can_expose_another_blocker_on_the_same_mesh():
    before = model()
    before.bindings = {'host': {'a'}, 'missed': {'b', 'c'}}
    before.outcomes = {'host': {'status': 'visual-only'}}
    issue = {'meshes': ['host'], 'targets': {'a': (-1., 0., 0.)}, 'nodes': ['a', 'b'],
             'rows': [('owner', 'beams', 1)], 'reason': 'Constraint stretches'}
    targets = {n: (-p[0], *p[1:]) for n, p in before.source.items()}
    after = model(proposals=[{**issue, 'targets': targets, 'reason': 'Different blocker'}],
                  outcomes={**before.outcomes, 'missed': {'status': 'visual-only', 'reason': 'Different blocker'}})
    change = {'mesh': 'missed', 'mode': core.MODE_MIRROR, 'deltaX': 0}
    row = SimpleNamespace(key=('owner', 'beams', 1), section='beams', refs=('a', 'b'))
    assert clears_issue(before, after, issue, [change], [row])


def test_suggested_companion_may_have_a_different_unresolved_blocker():
    before = model()
    before.outcomes = {'host': {'status': 'visual-only'}, 'missed': {'status': 'existing'}}
    outcomes = {'host': {'status': 'fixed'}, 'missed': {'status': 'visual-only', 'reason': 'A different blocker'}}
    after = model(outcomes=outcomes)
    issue = {'meshes': ['host'], 'targets': {}, 'nodes': [], 'rows': []}
    assert clears_issue(before, after, issue, [{'mesh': 'missed', 'mode': core.MODE_MIRROR}], [])
