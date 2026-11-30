"""2026-11-18: Only changes to actual correction inputs invalidate textures."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from beamxp import build_correction_preview as shared
from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin
from beamxp.preview_texture_dependencies import geometry_edit_scope, reusable_bundle
from beamxp.preview_texture_edits import pending_meshes, pending_recipe_meshes
from beamxp.preview_texture_inputs import recipe_key, reusable_placement
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform.surgery_glyphs import evidence_key, glyph_free_parts


def conversion():
    return {'parts': {'button': {'mode': 'mirror', 'textureCorrection': True}},
            'triggers': [], 'delta': {'magnitude': 1.}}


@pytest.mark.parametrize('field', ['translateOffset', 'translateOffsetY', 'translateOffsetZ'])
def test_ordinary_offsets_keep_provisional_textures_and_do_not_grey(field):
    old, new = conversion(), conversion()
    new['parts']['button'][field] = .04
    payload = {'texture_recipe': old, 'texture_placement_meshes': ['steering', 'dash'],
               'texture_correction_jobs': [{'authoritative': 'scope'}]}
    assert reusable_placement(old, new, payload)
    current = {}
    shared.attach_jobs(core, object(), new, current, lambda: None, provisional=payload)
    assert 'texture_correction_pending' not in current
    assert current['texture_correction_jobs'] == payload['texture_correction_jobs']
    assert pending_recipe_meshes(json.dumps({'conversion': old}), json.dumps({'conversion': new})) == set()


@pytest.mark.parametrize('change', ['trigger', 'quality', 'visible', 'solo'])
def test_editor_and_trigger_changes_do_not_change_correction_recipe(change):
    old, new = conversion(), conversion()
    if change == 'trigger':
        new['triggers'] = [{'id': 'fog', 'mode': 'follow', 'host': 'button'}]
    elif change == 'quality':
        new['textureQuality'] = 'very-slow'
    else:
        new['parts']['button']['viewerVisible' if change == 'visible' else 'viewerSolo'] = True
    assert recipe_key(old) == recipe_key(new)
    assert reusable_placement(old, new, {})


def test_potential_column_and_fallback_placement_changes_wait_for_resolved_inputs():
    old, new = conversion(), conversion()
    new['parts']['button']['translateOffsetY'] = .1
    assert not reusable_placement(old, new, {'texture_placement_meshes': ['button']})
    assert not reusable_placement(old, new, {})
    for recipe in (old, new):
        recipe['parts']['other'] = {'mode': 'mirrorStructural'}
    assert not reusable_placement(old, new, {'texture_placement_meshes': []})


@pytest.mark.parametrize(('before_mode', 'after_mode'), [
    ('skip', 'translate'), ('translate', 'skip'), ('skip', 'mirrorPosition'), ('translate', 'mirrorPosition')])
def test_unreflected_mode_changes_reuse_jobs_without_needing_glyph_absence(before_mode, after_mode, monkeypatch):
    old, new = conversion(), conversion()
    old['parts']['button']['mode'] = before_mode
    new['parts']['button'].update(mode=after_mode, translateOffset=.4)
    payload = {'texture_recipe': old, 'texture_placement_meshes': ['steering'], 'texture_correction_jobs': [job()]}
    encode = lambda value: json.dumps({'conversion': value})
    assert pending_recipe_meshes(encode(old), encode(new)) == set()
    assert pending_recipe_meshes(encode(old), encode(new), {'pending'}) == {'pending'}
    assert reusable_placement(old, new, payload)
    assert not reusable_placement(old, new, {**payload, 'texture_placement_meshes': ['button']})
    context = SimpleNamespace(_build_correction_preview_jobs=(recipe_key(old), payload['texture_correction_jobs']),
                              _build_correction_recipe=old, _texture_placement_meshes=['steering'])
    monkeypatch.setattr('beamxp.prepared_build.prepare_inputs', Mock(side_effect=AssertionError('Repeated texture scope work')))
    assert shared.jobs_for_conversion(core, context, new) is payload['texture_correction_jobs']
    current = {}
    shared.attach_jobs(core, context, new, current, lambda: None, provisional=payload)
    assert 'texture_correction_pending' not in current
    before = SimpleNamespace(texture_payload={
        'dae_files': [{'zip': 'car.zip', 'dae_path': 'car.dae'}],
        'instances': [{'mesh': 'button', 'node': 'button', 'dae': 0, 'mode': before_mode}]})
    after = copy.deepcopy(before)
    after.texture_payload['instances'][0]['mode'] = after_mode
    assert pending_meshes(before, after) == set()
    assert core.active_texture_correction_mesh_ids(old) == core.active_texture_correction_mesh_ids(new) == set()


def test_mirror_to_swap_rechecks_source_and_whole_mesh_correction():
    old, new = conversion(), conversion()
    new['parts']['button'].update(mode='mirrorStructural', mirrorSource='twin')
    context = SimpleNamespace(objects={'twin': SimpleNamespace(dae_path='car.dae')})
    old_modes, new_modes = core.active_part_modes(old), core.active_part_modes(new)
    old_sources = core.structural_mirror_sources(context, old, old_modes)
    new_sources = core.structural_mirror_sources(context, new, new_modes)
    assert old_sources == {} and new_sources == {'button': 'twin'}
    old_scope = core.texture_correction_atlas_dependencies(old_modes, old_sources, {'button'})
    new_scope = core.texture_correction_atlas_dependencies(new_modes, new_sources, {'button'})
    assert old_scope == ({'button': {'button'}}, set())
    assert new_scope == ({'twin': {'button'}}, {'twin'})
    assert not reusable_placement(old, new, {'texture_placement_meshes': []})
    encode = lambda value: json.dumps({'conversion': value})
    assert pending_recipe_meshes(encode(old), encode(new), glyph_free={'button'}) == {'button'}
    # 2026-11-18: Turning Texture Fix off on the replacement removes its
    # correction request, while loading/binding the new source remains necessary.
    new['parts']['button']['textureCorrection'] = False
    assert core.texture_correction_atlas_dependencies(new_modes, new_sources, set()) == ({}, set())


def test_trigger_edits_keep_ready_gpu_maps_and_do_not_queue_provisional_work():
    app = TexturePreparationMixin()
    app.context, app.worker_running = object(), False
    app.viewer = SimpleNamespace(scene=SimpleNamespace(texture_glyph_free_meshes=()),
                                 set_texture_pending=Mock(), set_texture_correction_pending=Mock())
    app._preview_pending_meshes = frozenset()
    old, new = conversion(), conversion()
    new['triggers'] = [{'id': 'fog', 'mode': 'mirror'}]
    app._preview_update_key = id(app.context), json.dumps({'conversion': old})
    app._begin_preview_update(json.dumps({'conversion': new}))
    app.viewer.set_texture_correction_pending.assert_not_called()
    app.viewer.set_texture_pending.assert_called_with(False)
    app._texture_preparer = Mock()
    app.viewer.set_correction_status = Mock()
    scene = SimpleNamespace(texture_sources=('source',), texture_payload={'texture_correction_pending': 'physical'})
    app._schedule_texture_preparation(scene)
    app._texture_preparer.submit.assert_not_called()


def test_pose_and_trigger_boxes_do_not_change_resolved_texture_mask():
    payload = {'appearance': {}, 'dae_files': [{'zip': 'car.zip', 'dae_path': 'car.dae'}],
               'instances': [{'mesh': 'button', 'node': 'button', 'dae': 0, 'mode': 'mirror', 'matrix': [1.]}]}
    before = SimpleNamespace(texture_payload=payload)
    after = copy.deepcopy(before)
    after.texture_payload['instances'][0]['matrix'] = [2.]
    after.texture_payload['trigger_boxes'] = [{'point': [3, 4, 5]}]
    assert pending_meshes(before, after) == set()


def test_identical_correction_jobs_do_not_hide_changed_source_bindings():
    before = SimpleNamespace(texture_payload={
        'dae_files': [{'zip': 'car.zip', 'dae_path': 'car.dae'}], 'texture_correction_jobs': [],
        'instances': [{'mesh': 'button', 'node': 'button', 'dae': 0, 'mode': 'mirror'}]})
    after = copy.deepcopy(before)
    after.texture_payload['instances'][0]['mode'] = 'translate'
    assert pending_meshes(before, after) == set()
    after.texture_payload['dae_files'][0]['zip'] = 'replacement.zip'
    assert pending_meshes(before, after) == {'button'}


def test_changed_column_job_waits_for_its_actual_source_meshes():
    before = SimpleNamespace(texture_payload={
        'dae_files': [{'zip': 'car.zip', 'dae_path': 'car.dae'}], 'texture_correction_jobs': [job()],
        'instances': [{'mesh': name, 'node': name, 'dae': 0, 'mode': 'mirror'} for name in ('dash', 'blank', 'other')]})
    after = copy.deepcopy(before)
    after.texture_payload['texture_correction_jobs'][0]['steering_columns'] = ['new clearance']
    after.texture_glyph_free_meshes = {'blank'}
    assert pending_meshes(before, after) == {'dash'}


def job():
    return {'source': {'source_zip': 'car.zip', 'dae_member': 'car.dae', 'nodes': ['dash', 'blank'],
                       'glyph_nodes': ['dash', 'blank']},
            'build': {'meshes': ['dash', 'blank'], 'dependencies': {'dash': ['dash'], 'blank': ['blank']},
                      'forced': [], 'whole_mirrors': ['blank']}, 'steering_columns': [], 'uv_flipped': {}}


def remove_blank(value):
    new = copy.deepcopy(value)
    for key in ('nodes', 'glyph_nodes'):
        new['source'][key].remove('blank')
    for key in ('meshes', 'whole_mirrors'):
        new['build'][key].remove('blank')
    del new['build']['dependencies']['blank']
    return new


def test_new_unchecked_atlas_neighbour_preserves_active_pixel_scope_and_visible_neighbours():
    before = remove_blank(job())
    after = copy.deepcopy(before)
    after['source']['nodes'].append('blank')
    after['build']['dependencies']['blank'] = ['blank']
    assert geometry_edit_scope([before]) == geometry_edit_scope([after])
    assert geometry_edit_scope([after]) != geometry_edit_scope([job()])
    payload = {'dae_files': [{'zip': 'car.zip', 'dae_path': 'car.dae'}],
               'instances': [{'dae': 0, 'mesh': m, 'node': m, 'mode': 'mirror'} for m in ('dash', 'blank')],
               'texture_correction_jobs': [after], 'texture_correction_meshes': ['dash']}
    mirrored = SimpleNamespace(texture_payload=payload)
    skipped = copy.deepcopy(mirrored)
    skipped.texture_payload['texture_correction_jobs'] = [before]
    skipped.texture_payload['instances'][1]['mode'] = 'skip'
    skipped.retained_texture_materials = ('source and corrected materials',)
    assert pending_meshes(mirrored, skipped, {'blank', 'other'}) == set()
    assert pending_meshes(skipped, mirrored) == {'blank'}


def test_verified_blank_mesh_can_leave_scope_without_recorrecting_neighbours():
    old = job()
    bundle = {'job': old, 'geometry': [{'names': ['blank'], 'glyph_free': True}]}
    assert reusable_bundle(remove_blank(old), [bundle]) is bundle
    unknown = copy.deepcopy(bundle)
    unknown['geometry'][0].pop('glyph_free')
    assert reusable_bundle(remove_blank(old), [unknown]) is None


@pytest.mark.parametrize('changed', ['column', 'uv', 'source', 'marked', 'role'])
def test_actual_correction_dependencies_cannot_be_hidden_by_blank_mesh(changed):
    old = job()
    bundle = {'job': old, 'geometry': [{'names': ['blank'], 'glyph_free': True}]}
    new = remove_blank(old) if changed != 'role' else copy.deepcopy(old)
    if changed == 'column': new['steering_columns'] = ['new obstacle pose']
    elif changed == 'uv': new['uv_flipped'] = {'material': [0]}
    elif changed == 'source': new['source']['dae_member'] = 'other.dae'
    elif changed == 'marked': new['build']['meshes'].remove('dash')
    else: new['build']['forced'].append('blank')
    assert reusable_bundle(new, [bundle]) is None


def test_unshared_dependency_is_not_proof_for_new_explicit_correction():
    old = job()
    old['source']['glyph_nodes'].remove('blank')
    old['build']['meshes'].remove('blank')
    bundle = {'job': old, 'geometry': [], 'unused_dependencies': ['blank']}
    assert reusable_bundle(job(), [bundle]) is None


def test_known_blank_does_not_hide_source_swap_or_an_earlier_pending_edit():
    old, new = conversion(), conversion()
    new['parts']['button']['mode'] = 'translate'
    encode = lambda value: json.dumps({'conversion': value})
    assert pending_recipe_meshes(encode(old), encode(new), glyph_free={'button'}) == set()
    assert pending_recipe_meshes(encode(old), encode(new), {'button'}, glyph_free={'button'}) == {'button'}
    new['parts']['button']['mirrorSource'] = 'marked'
    assert pending_recipe_meshes(encode(old), encode(new), glyph_free={'button'}) == {'button'}


def test_glyph_absence_checks_every_layer_and_rejects_incomplete_evidence(monkeypatch):
    parts = [SimpleNamespace(key=name) for name in ('blank', 'marked', 'missing')]
    tasks = [SimpleNamespace(part_scope=parts, member=member, material='panel', material_layer_scope=('', ''), symbols={'p'})
             for member in ('colour', 'normal')]
    evidence = {}
    for task in tasks:
        for part in parts:
            if part.key == 'missing' and task.member == 'normal':
                continue
            marks = ((0, 0, 2, 2),) if part.key == 'marked' and task.member == 'normal' else ()
            evidence[(*evidence_key(task.member, 'panel', ('', '')), part.key)] = rhd.SharedLayerRegionEvidence(
                (4, 4), marks, (None,) * len(marks), (None,) * len(marks))
    monkeypatch.setattr(rhd, 'uv_triangles_by_source', lambda *_: {0: np.zeros((3, 2))})
    monkeypatch.setattr(rhd, 'rasterise_uv_triangles_crop',
                        lambda *_: SimpleNamespace(mask=np.ones((4, 4), bool), bounds=(0, 0, 4, 4)))
    assert glyph_free_parts(None, tasks, evidence, rhd.DEFAULT_RHD_CONFIG) == {'blank'}
    assert glyph_free_parts(None, tasks, evidence, rhd.DEFAULT_RHD_CONFIG, unknown={'blank'}) == set()
