"""2026-11-14: A failed swap may follow a verified mirrored carrier."""

import copy
from concurrent.futures import CancelledError
from types import SimpleNamespace

import pytest
from test_jbeam_structures import context_for, window_net

from beamxp import hand_drive_core as core
from beamxp import structural_fallback as fallback
from beamxp.jbeam_structures import StructurePlan
from beamxp.source_structure_cache import source_graph_for_config


def plan(unresolved=(), positions=None):
    return StructurePlan(positions=positions or {}, decisions=[
        {'meshes': list(unresolved), 'status': 'visual-only', 'reason': 'Unresolved attachment.'}])


def inputs():
    return SimpleNamespace(object_modes={'a': core.MODE_MIRROR_STRUCTURAL, 'b': core.MODE_MIRROR_STRUCTURAL},
                           structural_sources={'a': 'b', 'b': 'a'}, generated_variant_targets={'one': 'rhd', 'two': 'rhd'})


@pytest.mark.parametrize('problem', [None, 'new_rejection', 'moved_accepted_node', 'local_geometry'])
def test_fallback_keeps_all_trim_guards_and_saved_settings(monkeypatch, problem):
    source = inputs()
    recipe = {'parts': {'a': {'mode': core.MODE_MIRROR_STRUCTURAL, 'viewerVisible': False},
                        'carrier': {'mode': core.MODE_MIRROR}}, 'fixJbeamStructures': True}
    original = copy.deepcopy(recipe)
    before = {'one': plan(['cab'], {'accepted': (1, 2, 3)}), 'two': plan(['cab'])}
    after = copy.deepcopy(before)
    if problem == 'new_rejection':
        after['two'] = plan(['cab', 'other'])
    if problem == 'moved_accepted_node':
        after['one'].positions['accepted'] = (-1, 2, 3)
    calls = iter([(before, {'a'}, {'one': ([], {}), 'two': ([], {})}),
                  (after, set(), {'one': ([], {}), 'two': ([], {})})])
    monkeypatch.setattr(fallback, '_has_mirrored_attachment', lambda *args: True)
    monkeypatch.setattr(fallback, '_assess', lambda *args: next(calls))
    monkeypatch.setattr(fallback, '_locally_supported', lambda *args: problem != 'local_geometry')
    changed = []
    def rebuild(value):
        changed.append(value)
        return SimpleNamespace(object_modes=core.active_part_modes(value), generated_variant_targets=source.generated_variant_targets)
    result = fallback.resolve(core, object(), recipe, source, rebuild, lambda: None)
    assert recipe == original
    assert changed[0]['parts']['a']['viewerVisible'] is False
    assert set(core.active_part_modes(changed[0]).values()) == {core.MODE_MIRROR}
    if problem:
        assert result is source
    else:
        assert result.structural_fallbacks == ('a', 'b')


def test_unchanged_or_disabled_swaps_do_not_retry(monkeypatch):
    source = inputs()
    monkeypatch.setattr(fallback, '_has_mirrored_attachment', lambda *args: False)
    def unexpected(*args):
        raise AssertionError('unnecessary planner call')
    monkeypatch.setattr(fallback, '_assess', unexpected)
    for recipe in ({}, {'fixJbeamStructures': False}):
        assert fallback.resolve(core, object(), recipe, source, unexpected, lambda: None) is source


@pytest.mark.parametrize('problem', [None, 'physical_rejection', 'missing_measurement', 'equal_count', 'mixed_rejection'])
def test_fallback_can_keep_a_corrected_assembly_with_fewer_local_surface_warnings(monkeypatch, problem):
    source = inputs()
    recipe = {'parts': {'a': {'mode': core.MODE_MIRROR_STRUCTURAL},
                        'carrier': {'mode': core.MODE_MIRROR}}, 'fixJbeamStructures': True}
    before = {c: plan(['cab', 'dashboard']) for c in source.generated_variant_targets}
    after = {c: plan(['footrest']) for c in before}
    for p in after.values():
        p.decisions[0].update(physicalAssemblyCorrected=True, meshSupport={'footrest': {'maxDistanceChange': .2}})
    p = after['two']
    if problem == 'physical_rejection':
        p.decisions[0].pop('physicalAssemblyCorrected')
    elif problem == 'missing_measurement':
        p.decisions[0].pop('meshSupport')
    elif problem == 'equal_count':
        before['two'] = plan(['cab'])
    elif problem == 'mixed_rejection':
        p.decisions.append({'status': 'visual-only', 'meshes': ['footrest'], 'reason': 'Broken constraint.'})
    calls = iter([(before, {'a'}, {}), (after, set(), {})])
    monkeypatch.setattr(fallback, '_has_mirrored_attachment', lambda *args: True)
    monkeypatch.setattr(fallback, '_assess', lambda *args: next(calls))
    result = fallback.resolve(core, object(), recipe, source, lambda value: inputs(), lambda: None)
    if problem:
        assert result is source
    else:
        assert result.structural_fallbacks == ('a', 'b')


@pytest.mark.parametrize('problem', [None, 'stretched_mount', 'invalid_mount', 'unknown_consumer', 'excluded', 'unlocated_owner'])
def test_local_attachment_geometry_is_checked_without_accepting_the_carrier(problem):
    documents = window_net()
    if problem == 'unknown_consumer':
        documents['net']['unknownController'] = {'node': 'n1'}
    context, _ = context_for(documents)
    positions, _ = source_graph_for_config(core, context, 'config')
    targets = {n: (-p[0], p[1], p[2]) for n, p in positions.items()}
    if problem == 'stretched_mount':
        targets['a'] = (-1, .01, 0)
    elif problem == 'invalid_mount':
        targets['a'] = (float('nan'), 0, 0)
    elif problem == 'unlocated_owner':
        targets = {n: p for n, p in targets.items() if not n.startswith('n')}
    attempts = [{'targets': targets, 'nodes': []}]
    excluded = {'net'} if problem == 'excluded' else set()
    assert fallback._locally_supported(core, context, 'config', {'net_mesh'}, attempts,
                                       {'excluded': excluded}) == (problem is None)


def test_attachment_precheck_uses_graph_and_obeys_cancellation():
    context, _ = context_for(window_net())
    source = inputs()
    source.generated_variant_targets = {'config': 'rhd'}
    source.object_modes = {'frame_mesh': core.MODE_MIRROR, 'net_mesh': core.MODE_MIRROR_STRUCTURAL}
    assert fallback._has_mirrored_attachment(core, context, source, lambda: None)
    def cancel():
        raise CancelledError()
    with pytest.raises(CancelledError):
        fallback._has_mirrored_attachment(core, context, source, cancel)
    source.object_modes['frame_mesh'] = core.MODE_SKIP
    assert not fallback._has_mirrored_attachment(core, context, source, lambda: None)


@pytest.mark.parametrize('incomplete', [True, False])
def test_preview_retains_editable_incomplete_settings_without_hiding_other_errors(monkeypatch, incomplete):
    from beamxp import prepared_build
    from beamxp.build_preparation import IncompleteBuildInputs

    recipe = {'parts': {'carrier': {'mode': core.MODE_MIRROR}, 'swap': {'mode': core.MODE_MIRROR_STRUCTURAL}}}
    def unavailable(*args):
        raise (IncompleteBuildInputs('Choose a movement distance') if incomplete else RuntimeError('Source changed'))
    monkeypatch.setattr(prepared_build, 'prepare_inputs', unavailable)
    if incomplete:
        assert fallback.preview_recipe(core, object(), recipe, 'config', lambda: None) == (recipe, ())
    else:
        with pytest.raises(RuntimeError, match='Source changed'):
            fallback.preview_recipe(core, object(), recipe, 'config', lambda: None)
