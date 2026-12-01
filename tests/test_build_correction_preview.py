"""2026-11-18: Preview configuration changes cannot narrow build corrections."""

import copy
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from beamxp import build_correction_preview as shared
from beamxp import corrected_preview
from beamxp import hand_drive_core as core
from beamxp.core import constants
from beamxp.preview_reuse import job_signature
from beamxp.texture_preparation import TextureSource


@pytest.fixture
def case(tmp_path, monkeypatch):
    from beamxp import steering_columns

    archive = tmp_path / 'car.zip'
    archive.touch()
    objects = {name: SimpleNamespace(dae_path='car.dae', dae_source_zip=archive)
               for name in ('panel', 'other', 'neighbour', 'swap')}
    context = SimpleNamespace(source_zip=archive, project_dir=tmp_path / 'project', objects=objects)
    inputs = SimpleNamespace(texture_correction_source_ids={'panel', 'other'},
                             shared_atlas_dependency_targets={'neighbour': {'neighbour'}, 'swap': {'target'}},
                             force_mirrored_dependency_ids={'swap'}, whole_mesh_mirror_ids={'panel'},
                             generated_variant_targets={'config_a': 'rhd', 'config_b': 'rhd'})
    monkeypatch.setattr(core, 'active_texture_correction_mesh_ids', lambda *_a, **_k: {'panel', 'other'})
    monkeypatch.setattr(core, 'display_texture_flip_scope', lambda _: {'screen': frozenset({'display'})})
    columns = Mock(return_value=((('column', 'both configurations'),), frozenset()))
    monkeypatch.setattr(steering_columns, 'column_plan', columns)
    monkeypatch.setattr(constants, 'USER_DATA_DIR', tmp_path / 'data')
    return context, inputs, columns


def test_both_configs_use_one_complete_job_and_global_role_decisions(case):
    context, inputs, columns = case
    jobs = shared.jobs_for_conversion(core, context, {}, inputs=inputs)
    columns.assert_called_once()
    assert columns.call_args.args[:4] == (core, context, {}, inputs.generated_variant_targets)
    signatures = []
    for node in ('panel', 'other', 'neighbour'):
        scene = SimpleNamespace(texture_payload={'texture_correction_jobs': jobs},
                                texture_sources=(TextureSource(str(context.source_zip), 'car.dae', (node,), (node,)),))
        job, = corrected_preview.request_jobs(scene)
        signatures.append(job_signature(job, {'part_textures': [{'names': [node]}]}))
        assert job['build']['meshes'] == ['other', 'panel']
        assert job['build']['whole_mirrors'] == ['panel']
        assert job['build']['forced'] == ['swap']
    assert len(set(signatures)) == 1


def test_factory_or_original_panel_does_not_queue_another_trims_atlas(case):
    context, inputs, _ = case
    jobs = shared.jobs_for_conversion(core, context, {}, inputs=inputs)
    source = jobs[0]['source']
    rows = [{'dae': 0, 'node': 'panel', 'mode': 'equivalent', 'view': 'converted'},
            {'dae': 0, 'node': 'other', 'mode': 'mirror', 'view': 'stock'}]
    scene = SimpleNamespace(texture_payload={
        'dae_files': [{'zip': source['source_zip'], 'dae_path': source['dae_member']}],
        'instances': rows, 'texture_correction_jobs': jobs,
    }, texture_sources=(TextureSource(source['source_zip'], source['dae_member'], ('panel', 'other'), ()),))
    assert corrected_preview.request_jobs(scene) == []
    rows.append({'dae': 0, 'node': 'neighbour', 'mode': 'mirror'})
    assert corrected_preview.request_jobs(scene) == jobs


def test_preview_bundle_reuse_follows_the_fitted_converted_skin(case):
    from beamxp.preview_texture_dependencies import reusable_bundle

    context, inputs, _columns = case
    jobs = shared.jobs_for_conversion(core, context, {}, inputs=inputs)

    def requested(converted, stock):
        def slots(name):
            return [{'slot': '', 'name': 'overridden'}, {'slot': '', 'name': name}]
        scene = SimpleNamespace(texture_payload={'texture_correction_jobs': jobs, 'appearance': {
            'skins': slots(converted), 'stock_skins': slots(stock)}},
            texture_sources=(TextureSource(str(context.source_zip), 'car.dae', ('panel',), ('panel',)),))
        return corrected_preview.request_jobs(scene)[0]

    red = requested('red', 'blue')
    assert red['preview_skins'] == ['.skin.red']
    assert red == requested('red', 'green')
    blue = requested('blue', 'red')
    assert job_signature(red, {}) != job_signature(blue, {})
    assert reusable_bundle(blue, [{'job': red, 'unused_dependencies': ['neighbour']}]) is None
    assert 'preview_skins' not in jobs[0]


def test_invisible_edit_invalidates_recipe_but_viewer_filters_do_not(case, monkeypatch):
    from beamxp import prepared_build

    context, inputs, columns = case
    prepare = Mock(return_value=(inputs, {}))
    monkeypatch.setattr(prepared_build, 'prepare_inputs', prepare)
    conversion = {'parts': {'panel': {'mode': 'mirror', 'textureCorrection': True},
                            'other': {'mode': 'mirror', 'textureCorrection': True}}}
    before = shared.jobs_for_conversion(core, context, conversion)
    conversion['parts']['other']['viewerVisible'] = False
    assert shared.jobs_for_conversion(core, context, conversion) is before
    prepare.assert_called_once()
    conversion['parts']['other']['mode'] = 'skip'
    inputs = copy.deepcopy(inputs)
    inputs.texture_correction_source_ids.remove('other')
    prepare.return_value = inputs, {}
    after = shared.jobs_for_conversion(core, context, conversion)
    assert before != after
    assert len(columns.call_args_list) == 2


def test_build_resolved_mirror_remains_eligible_when_saved_mode_is_not(case, monkeypatch):
    from beamxp import prepared_build

    context, inputs, _columns = case
    prepare = Mock(return_value=(inputs, {}))
    monkeypatch.setattr(prepared_build, 'prepare_inputs', prepare)
    monkeypatch.setattr(core, 'active_texture_correction_mesh_ids', lambda *_a, **_k: set())
    conversion = {'parts': {'panel': {'mode': 'replaceSource', 'textureCorrection': True}}}
    jobs = shared.jobs_for_conversion(core, context, conversion)
    prepare.assert_called_once()
    assert jobs[0]['build']['meshes'] == ['other', 'panel']


def test_provisional_and_incomplete_inputs_never_publish_independent_corrections(case, monkeypatch):
    from beamxp.build_preparation import IncompleteBuildInputs

    context, _inputs, _columns = case
    resolve = Mock(side_effect=IncompleteBuildInputs('choose a source'))
    monkeypatch.setattr(shared, 'jobs_for_conversion', resolve)
    payload = {}
    previous_jobs = [{'previous': 'complete'}]
    shared.attach_jobs(core, context, {}, payload, lambda: None, provisional={'texture_correction_jobs': previous_jobs})
    resolve.assert_not_called()
    assert payload['texture_correction_jobs'] == previous_jobs
    scene = SimpleNamespace(texture_payload=payload)
    result = corrected_preview.prepare_textured_scene(context, scene, Event())
    assert result['pending']
    payload = {}
    shared.attach_jobs(core, context, {}, payload, lambda: None)
    with pytest.raises(RuntimeError, match='choose a source'):
        corrected_preview.prepare_textured_scene(context, SimpleNamespace(texture_payload=payload), Event())


def test_preview_uses_identical_main_and_deferred_export_scopes(case, monkeypatch, tmp_path):
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as sym
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform import prepared_correction

    context, inputs, _columns = case
    context.part_body_index = {
        'fascia': ('"fascia":{"slotType":"dash","flexbodies":[["mesh"],["panel"],["neighbour"]]}', 'car.jbeam'),
        'alternative': ('"alternative":{"slotType":"dash","flexbodies":[["mesh"],["other"],["swap"]]}', 'car.jbeam'),
    }
    context.jbeam_texts = {}
    context.part_mesh_names_cache = {}
    job, = shared.jobs_for_conversion(core, context, {}, inputs=inputs)
    assert job['build']['part_owners'] == {
        'panel': ['fascia'], 'neighbour': ['fascia'], 'other': ['alternative'], 'swap': ['alternative']}
    assert job['build']['owner_slots'] == {'alternative': 'dash', 'fascia': 'dash'}
    # 2026-11-18: Deliberately differ from alphabetical order, as source DAEs do.
    parts = [SimpleNamespace(key=name, node_id=name, node_name=name) for name in ('panel', 'swap', 'other', 'neighbour')]
    monkeypatch.setattr(sym, 'scan_vehicle_archive', lambda *_a, **_k: object())
    extract = Mock(return_value=tmp_path / 'car.dae')
    monkeypatch.setattr(sym, 'extract_archive_member', extract)
    monkeypatch.setattr(sym, 'load_dae', lambda *_: SimpleNamespace(parts=parts))
    monkeypatch.setattr(rhd, 'texture_bindings_for_parts', lambda *_: {'atlas.dds': []})
    calls = []

    def export(_archive, _loaded, selected, output, config, *args, **kwargs):
        scope = ([p.key for p in selected], [p.key for p in kwargs['texture_part_scope']],
                 sorted(kwargs['force_mirrored_part_keys']), sorted(kwargs['texture_member_scope']),
                 kwargs['uv_flipped_materials'], config.steering_columns, config.mesh_part_owners, config.mesh_owner_slots)
        calls.append(scope)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        exported = []
        for part in selected:
            dae = output / f'{part.key}.dae'
            dae.write_text('<COLLADA/>')
            exported.append({'source_part': vars(part), 'dae_path': str(dae),
                             'generated_flexbody_rows': [{'node_id': part.key}]})
        if sink := kwargs.get('pixel_sink'):
            sink('atlas.dds', tuple(selected), (('materials', 'panel'),), np.zeros((4, 4, 4), np.uint8))
        return SimpleNamespace(failed_parts=[], texture_failures=[], textures=[], seconds=1,
                               dae_paths=[Path(e['dae_path']) for e in exported], report_path=None,
                               report={'dae_exports': exported, 'preparation': {'key': 'shared', 'reused': True}})

    monkeypatch.setattr(prepared_correction, 'export_prepared_parts', export)
    manifest = shared.build_bundle(job, [], tmp_path / 'preview')
    assert all(call.kwargs['private_shape'] for call in extract.call_args_list)
    preview_calls = calls[:]
    assert len(preview_calls) == 2
    assert preview_calls[0][0] == ['panel', 'other', 'neighbour']
    assert preview_calls[1][0] == ['swap']
    expected_owners = {name: tuple(owners) for name, owners in job['build']['part_owners'].items()}
    assert all(dict(call[-2]) == expected_owners for call in preview_calls)
    assert all(dict(call[-1]) == dict.fromkeys(expected_owners, 'dash') for call in preview_calls)
    calls.clear()
    core.export_texture_correction_artifacts(
        context, tmp_path / 'build', inputs.texture_correction_source_ids,
        shared_atlas_dependency_targets=inputs.shared_atlas_dependency_targets,
        force_mirrored_dependency_ids=inputs.force_mirrored_dependency_ids,
        whole_mesh_mirror_ids=inputs.whole_mesh_mirror_ids,
        uv_flipped_materials=core.display_texture_flip_scope(context), steering_columns=job['steering_columns'],
        asset_archives=[], extraction_root=tmp_path / 'extract',
    )
    assert calls == preview_calls
    assert len(manifest['geometry']) == 4
    assert len(manifest['maps']) == 2
    loaded = corrected_preview._load_bundle(tmp_path / 'preview')
    assert loaded['preparations'] == manifest['preparations']
    assert json.loads((tmp_path / 'preview/manifest.json').read_text())['source'] == job['source']


def _registered_waiting_worker(job, _assets, _destination, connection):
    import time

    from beamxp.core.temporary_work import report_temporary_work, temporary_directory

    with report_temporary_work(connection), temporary_directory() as directory:
        (directory / 'source.bin').write_bytes(b'private source')
        Path(job['marker']).write_text(str(directory))
        connection.send(('progress', 'source registered'))
        time.sleep(30)


def test_cancelled_preview_cleans_registered_short_extraction_directory(tmp_path, monkeypatch):
    import zipfile
    from concurrent.futures import CancelledError

    archive = tmp_path / 'car.zip'
    with zipfile.ZipFile(archive, 'w'):
        pass
    monkeypatch.setattr(constants, 'USER_DATA_DIR', tmp_path / 'data')
    monkeypatch.setattr(corrected_preview, '_worker', _registered_waiting_worker)
    marker = tmp_path / 'owned-path.txt'
    cancelled = Event()
    with pytest.raises(CancelledError):
        corrected_preview.correction_bundle(
            {'source': {'source_zip': str(archive)}, 'marker': str(marker)}, [], cancelled,
            lambda _: cancelled.set(),
        )
    assert not Path(marker.read_text()).exists()
    assert not list((constants.USER_DATA_DIR / 'cache/corrected_preview').iterdir())


def test_detector_changes_invalidate_both_preview_cache_layers(tmp_path, monkeypatch):
    import zipfile
    from dataclasses import replace

    from beamxp.preview_reuse import correction_settings
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform import prepared_correction

    archive = tmp_path / 'car.zip'
    with zipfile.ZipFile(archive, 'w'):
        pass
    monkeypatch.setattr(constants, 'USER_DATA_DIR', tmp_path / 'data')
    monkeypatch.setattr(corrected_preview, '_correction_bundle_locked', lambda *_args: str(_args[-1]))
    job = {'source': {'source_zip': str(archive)}}

    def identities():
        return correction_settings(), corrected_preview.correction_bundle(job, [], Event())

    before = identities()
    monkeypatch.setattr(rhd, 'DEFAULT_GLYPH_LAB_CONFIG', replace(
        rhd.DEFAULT_GLYPH_LAB_CONFIG, fitted_rotations=not rhd.DEFAULT_GLYPH_LAB_CONFIG.fitted_rotations))
    after = identities()
    assert all(a != b for a, b in zip(before, after, strict=True))
    monkeypatch.setattr(prepared_correction, 'PREPARATION_VERSION', prepared_correction.PREPARATION_VERSION + 1)
    assert all(a != b for a, b in zip(after, identities(), strict=True))
