"""2026-11-14: Missing local red nodes cannot look like a successful conversion."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from test_jbeam_preview_scope import fixture

from beamxp import mesh_preview
from beamxp.jbeam_preview_scope import scope_to_scene
from beamxp.jbeam_preview_status import coverage_text, outcomes_for


def test_final_outcomes_include_unlocated_failures_and_supersede_old_rejections():
    plan = SimpleNamespace(decisions=[
        {'meshes': ['fixed', 'blocked'], 'status': 'visual-only', 'reason': 'old rejection'},
        {'meshes': ['fixed'], 'status': 'fixed', 'reason': 'verified'},
        {'meshes': ['blocked'], 'status': 'visual-only', 'reason': 'original', 'assemblyAttempt': 'child blocked'},
        {'meshes': ['replacement'], 'status': 'visual-only', 'reason': 'no unique replacement'},
        {'meshes': ['separate'], 'status': 'separate', 'reason': 'slot plan'},
        {'meshes': ['prop'], 'status': 'prop-visual', 'reason': 'frame verified'}])
    outcomes = outcomes_for(plan, [])
    assert {m for m, r in outcomes.items() if r['status'] == 'visual-only'} == {'blocked', 'replacement'}
    assert outcomes['blocked']['reason'] == 'child blocked'
    assert outcomes['replacement']['reason'] == 'no unique replacement'
    assert outcomes['fixed']['status'] == 'fixed'
    assert outcomes['separate']['status'] == 'separate'
    assert outcomes['prop']['status'] == 'prop-visual'


def test_remote_rejection_is_explicit_without_painting_unrelated_local_nodes_red():
    model, scene = fixture()
    model.proposals[0]['nodes'] = ['remote']
    model.proposals[0]['rows'] = [('occupant_generic', 'beams', 12)]
    model.proposals[0]['reason'] = 'Unresolved attachment.'
    plan = SimpleNamespace(decisions=[{'meshes': ['panel'], 'status': 'visual-only', 'reason': 'earlier rejection'}])
    model = replace(model, outcomes=outcomes_for(plan, model.proposals))
    model = scope_to_scene(model, scene)
    assert not model.drawing()['reasons']
    text = coverage_text(model, ['panel'])
    assert '1 visual-only' in text and '0 local red' in text
    assert 'Selected mesh: Visual only.' in text
    assert 'occupant_generic' in text and 'Unresolved attachment.' in text
    assert 'No local offending node is shown.' in text
    drawing = model.drawing()
    for name, message in zip(drawing['names'], drawing['point_details']):
        if name == 'stationary':
            assert message == "No local rejection recorded; check the selected mesh's result."
        else:
            assert 'correction rejected: Unresolved attachment.' in message


def test_hidden_geometry_does_not_reduce_configuration_failure_count():
    model, scene = fixture()
    model = replace(model, outcomes={
        'panel': {'status': 'visual-only', 'reason': 'blocked'},
        'no_geometry': {'status': 'visual-only', 'reason': 'no proposal'}})
    model = scope_to_scene(model, scene)
    text = coverage_text(model, visible=set())
    assert '2 visual-only' in text and '0 local red' in text
    text = coverage_text(model, ['no_geometry'])
    assert 'Selected mesh: Visual only. no proposal' in text
    assert 'No local offending node is shown.' in text


def test_verified_separate_and_unassessed_results_are_distinct():
    model, _ = fixture()
    model = replace(model, outcomes={
        'panel': {'status': 'fixed', 'reason': 'verified'},
        'separate': {'status': 'separate', 'reason': 'slot plan'}})
    assert 'Physical structure corrected' in coverage_text(model, ['panel'])
    assert 'Managed separately; not verified' in coverage_text(model, ['separate'])
    assert 'no physical assessment' in coverage_text(model, ['unknown'])
    assert '1 unassessed' in coverage_text(model, ['unknown', 'panel'])


def test_selection_updates_status_immediately_and_hover_restore_reuses_summary(monkeypatch):
    from beamxp import jbeam_preview_status

    model, _ = fixture()
    model = replace(model, outcomes={'panel': {'status': 'visual-only', 'reason': 'blocked'}})
    viewer = object.__new__(mesh_preview.MeshPreview)
    viewer.scene = None
    viewer.renderer = SimpleNamespace(structures=SimpleNamespace(model=model))
    viewer.selected_ids, viewer.visible_ids = set(), None
    viewer.show_structures = True
    viewer.show_stock = viewer.show_proposals = False
    viewer.structure_status_var = SimpleNamespace(set=Mock())
    summary = Mock(wraps=coverage_text)
    monkeypatch.setattr(jbeam_preview_status, 'coverage_text', summary)
    viewer.set_selected_ids({'panel'})
    assert 'Selected mesh: Visual only.' in viewer.structure_status_var.set.call_args.args[0]
    viewer._structure_legend()
    assert summary.call_count == 1
    viewer.set_selected_ids({'unknown'})
    assert 'no physical assessment' in viewer.structure_status_var.set.call_args.args[0]
    assert summary.call_count == 2
    viewer.proposals_var = SimpleNamespace(get=lambda: True)
    viewer.request_render = Mock()
    viewer._toggle_proposals()
    assert 'Proposed JBeam positions' in viewer.structure_status_var.set.call_args.args[0]
    viewer.stock_var = SimpleNamespace(get=lambda: True)
    viewer._toggle_stock()
    assert 'Proposals on original JBeam' in viewer.structure_status_var.set.call_args.args[0]
    assert summary.call_count == 4


def test_relocated_preview_selection_uses_its_controlling_rows_result():
    model, _ = fixture()
    model = replace(model, outcomes={'right': {'status': 'jbeam-bound', 'reason': 'Eight supporting nodes.'}})
    viewer = object.__new__(mesh_preview.MeshPreview)
    viewer.scene = SimpleNamespace(alias_to_mesh={'instance': 'left'}, pick_to_row={'left': 'right'})
    viewer.renderer = SimpleNamespace(structures=SimpleNamespace(model=model))
    viewer.selected_ids, viewer.visible_ids = {'instance', 'right'}, None
    viewer.show_stock = viewer.show_proposals = False
    viewer.structure_status_var = SimpleNamespace(set=Mock())
    viewer._structure_legend()
    text = viewer.structure_status_var.set.call_args.args[0]
    assert 'Selected mesh: JBeam support present.' in text
    assert 'unassessed' not in text
    model.outcomes['left'] = {'status': 'visual-only', 'reason': 'Own rejection'}
    viewer._structure_legend_key = None
    viewer._structure_legend()
    assert '1 visual-only; 1 JBeam-bound; 0 unassessed' in viewer.structure_status_var.set.call_args.args[0]


def test_selection_summary_distinguishes_bound_inactive_unresolved_and_unknown():
    model, _ = fixture()
    model = replace(model, outcomes={
        'body': {'status': 'jbeam-bound'}, 'wheel': {'status': 'jbeam-generated'},
        'tierod': {'status': 'jbeam-inactive'}, 'invalid': {'status': 'jbeam-unresolved'}})
    text = coverage_text(model, ['body', 'wheel', 'tierod', 'invalid', 'unknown'])
    assert '2 JBeam-bound; 1 inactive in this config; 1 unresolved binding; 1 unassessed' in text
