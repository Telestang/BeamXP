"""2026-11-15: Pipe lists, attachment evidence, nonrigid JBeam and continuous strip UVs."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_jbeam_structures import context_for
from test_outward_pipe import source_pipe

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.exhaust.outward import construct_outward
from beamxp.exhaust.outward_uv import map_extension
from beamxp.exhaust.pipe_physics import (
    attachment_ends,
    effective_row,
    map_outward,
    plan_outward,
)
from beamxp.exhaust.pipes import PipePlans, merge
from beamxp.exhaust.placement import fitted_placement, transform_mesh
from beamxp.exhaust.service import ExhaustPlan, apply_preview
from beamxp.exhaust.settings import entries, normalized, selected_meshes
from beamxp.jbeam_structures import StructurePlan, _read_graph


def test_list_roundtrip_and_legacy_migration(tmp_path):
    context, _ = context_for({'main': {'slotType': 'main'}})
    context.project_dir = tmp_path
    legacy = {'enabled': True, 'mesh': 'old', 'dae': 'a.dae', 'node': 'old', 'source': 'a.zip'}
    pipes = entries(legacy)+[{'mesh': 'new'}]
    setting = normalized({'enabled': True, 'pipes': pipes+[{'mesh': 'new'}, None, {}]})
    assert len(setting['pipes']) == 2
    assert setting['pipes'][0]['legacyExhaust']
    assert 'legacyExhaust' not in setting['pipes'][1]
    recipe = core.base_conversion_config(context)
    recipe['exhaustReroute'] = setting
    saved = core.save_conversion(context, recipe)
    restored = core.merge_with_current_inventory(context, json.loads(saved.read_text()))
    assert restored['exhaustReroute'] == setting
    assert selected_meshes(setting) == {'old', 'new'}
    assert selected_meshes({**setting, 'enabled': False}) == set()


@pytest.mark.parametrize('side', [-1, 1])
def test_uv_extension_preserves_geometry_and_both_atlas_bounds(side):
    original, path = source_pipe(side=side)
    result, report = construct_outward(original, path[0], path[-1])
    before = result.corners.copy()
    map_extension(original, result, report)
    np.testing.assert_array_equal(result.corners[:, :, :6], before[:, :, :6])
    for offset in (6, 8):
        uv = result.corners[result.regions == 2, :, offset:offset+2]
        a, b = uv[:, 1]-uv[:, 0], uv[:, 2]-uv[:, 0]
        assert np.all(np.abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]) > 1e-8)
        assert uv.min() >= original.corners[:, :, offset:offset+2].min()-1e-8
        assert uv.max() <= original.corners[:, :, offset:offset+2].max()+1e-8
    # 2026-11-15: Each generated seam corner must meet the retained face's UV
    # at the identical position; the cylindrical wrap seam has two valid values.
    for triangle in result.corners[result.regions == 2]:
        for corner in triangle:
            retained = result.corners[result.regions != 2].reshape(-1, 10)
            matches = retained[np.linalg.norm(retained[:, :3]-corner[:3], axis=1) < 1e-7]
            assert any(np.allclose(row[6:], corner[6:], atol=1e-7) for row in matches)


def physical_fixture():
    positions = {'fixed': (-.3, 0, -.1), 'anchor': (-.65, .6, .35),
                 'a': (-.314645, 0, .335355), 'b': (-.5, 0, .35),
                 'c': (-.57, .3, .35), 'd': (-.55, .6, .35)}
    documents = {'main': {'slotType': 'main', 'nodes': [['id', 'posX', 'posY', 'posZ'],
                         ['fixed', *positions['fixed']]]},
                 'moving': {'slotType': 'moving', 'nodes': [['id', 'posX', 'posY', 'posZ'],
                            {'group': 'moving'}, ['anchor', *positions['anchor']]],
                            'flexbodies': [['mesh', '[group]:'], ['moving_mesh', ['moving']]]},
                 'pipe': {'slotType': 'pipe', 'nodes': [['id', 'posX', 'posY', 'posZ'],
                          {'group': 'pipe'}, *[[n, *positions[n]] for n in ('a', 'b', 'c', 'd')]],
                          'flexbodies': [['mesh', '[group]:'], ['pipe_mesh', ['pipe']]],
                          'beams': [['id1:', 'id2:'], {'beamSpring': 123, 'beamDamp': 9},
                                    ['a', 'b'], ['b', 'c'], ['c', 'd'], ['a', 'fixed'], ['d', 'anchor'],
                                    ['a', 'fixed', {'beamType': '|SUPPORT', 'beamLongBound': 1.2}]],
                          'triangles': [['id1:', 'id2:', 'id3:'], ['b', 'c', 'd', {'dragCoef': .2}]]}}
    context, selected = context_for(documents)
    nodes, rows, *_ = _read_graph(core, context, selected, positions)
    baseline = StructurePlan()
    baseline.positions = {n: (-p[0], *p[1:]) for n, p in positions.items() if n != 'fixed'}
    return context, nodes, rows, baseline


def test_fitted_pipe_uses_its_bound_nodes_and_retains_the_row_pose_in_export(tmp_path, monkeypatch):
    from beamxp.exhaust.mesh_io import load, write_dae

    context, nodes, rows, _ = physical_fixture()
    selected = context.selected_parts_cache['config']
    mesh = 'pipe_mesh'
    ident = np.eye(4)
    context.objects[mesh] = SimpleNamespace(flexbody_bind_frames=(ident, ident))
    instance = next(i for i in selected['part_instances'] if i['part_id'] == 'pipe')
    instance['inherited_options'] = ('{"pos":{"x":0.05,"y":0,"z":0}}',)
    binding = next(row for row in rows if row.effective.get('mesh') == mesh)
    original, path = source_pipe()
    setting = {'structureSymmetryTolerancePercent': 5}
    narrow = fitted_placement(core, context, selected, binding, nodes, setting)
    assert narrow.support_span == pytest.approx(.6)
    with pytest.raises(ValueError, match=r'50 mm.*5%.*30 mm'):
        narrow.fit(original)

    wider = fitted_placement(core, context, selected, binding, nodes, {'structureSymmetryTolerancePercent': 10})
    fitted, distance = wider.fit(original)
    assert distance == pytest.approx(.05)
    np.testing.assert_allclose(fitted.corners[:, :, :3], original.corners[:, :, :3] + [.05, 0., 0.])
    path += [.05, 0., 0.]
    routed, report = construct_outward(fitted, path[0], path[-1])
    name = 'pipe_generated'
    report.update(node=name, source_node=mesh, generated_matrix=wider.generated.tolist())
    write_dae(tmp_path/'splice.dae', transform_mesh(routed, np.linalg.inv(wider.generated)), name)
    plan = ExhaustPlan(mesh, 'pipe', tmp_path, report, StructurePlan(), {'errors': []}, wider)
    monkeypatch.setattr('beamxp.exhaust.service.prepare', Mock(return_value=plan))
    payload = {'target_hand': 'RHD', 'config_name': 'config', 'dae_files': [{}],
               'instances': [{'mesh': mesh, 'node': mesh, 'dae': 0, 'kind': 'flex', 'part': 'pipe',
                              'slot_path': '/pipe/', 'stock_matrix': wider.source.ravel().tolist()}]}
    for override in ({'slot_path': '/alternate/'}, {'stock_matrix': np.eye(4).ravel().tolist()}):
        alternate = copy.deepcopy(payload)
        alternate['instances'][0].update(override)
        apply_preview(core, context, {'exhaustReroute': {'enabled': True, 'mesh': mesh}}, alternate)
        assert 'unavailable' in alternate['exhaust_status']
        assert len(alternate['instances']) == 1
    apply_preview(core, context, {'exhaustReroute': {'enabled': True, 'mesh': mesh}}, payload)
    replacement, = [i for i in payload['instances'] if i.get('view') == 'converted']
    np.testing.assert_array_equal(np.asarray(replacement['matrix']).reshape(4, 4), wider.generated)
    assert Path(payload['dae_files'][replacement['dae']]['path']).read_bytes() == plan.export(tmp_path/'export').read_bytes()
    installed = transform_mesh(load(tmp_path/'export'/f'{name}.dae', name), wider.generated)
    np.testing.assert_allclose(installed.corners[:, :, :3], routed.corners[:, :, :3], atol=1e-7)
    np.testing.assert_allclose(installed.corners[routed.regions == 0, :, :3], fitted.corners[report['fixed_source_faces'], :, :3], atol=1e-7)
    np.testing.assert_allclose(installed.corners[routed.regions == 1, :, :3], fitted.mirrored().corners[report['mirrored_source_faces'], :, :3], atol=1e-7)


def test_explicit_zero_uses_initialized_shape_frame_and_exact_support_tolerance():
    context, nodes, rows, _ = physical_fixture()
    selected = context.selected_parts_cache['config']
    mesh = 'pipe_mesh'
    bare, initialized = np.eye(4), np.eye(4)
    initialized[:3, 3] = [0., 0., 2.4e-6]
    context.objects[mesh] = SimpleNamespace(flexbody_bind_frames=(bare, initialized))
    instance = next(i for i in selected['part_instances'] if i['part_id'] == 'pipe')
    instance['flexbody_options'] = '{"pos":{"x":0,"y":0,"z":0}}'
    binding = next(row for row in rows if row.effective.get('mesh') == mesh)
    source, _ = source_pipe()
    exact = fitted_placement(core, context, selected, binding, nodes, {'structureSymmetryTolerancePercent': 0})
    with pytest.raises(ValueError, match=r'0\.0024 mm.*0%.*0\.001 mm'):
        exact.fit(source)
    loose = fitted_placement(core, context, selected, binding, nodes, {'structureSymmetryTolerancePercent': 1})
    _, distance = loose.fit(source)
    assert distance == pytest.approx(2.4e-6)
    np.testing.assert_array_equal(loose.generated, np.eye(4))
    instance['flexbody_options'] = '{"scale":{"x":0,"y":1,"z":1}}'
    with pytest.raises(ValueError, match='degenerate placement'):
        fitted_placement(core, context, selected, binding, nodes, {'structureSymmetryTolerancePercent': 100})


def test_attachment_roles_require_accepted_motion_and_connected_mesh():
    _, nodes, rows, baseline = physical_fixture()
    start, finish, evidence = attachment_ends(core, nodes, rows, 'pipe', baseline, {'moving_mesh': core.MODE_MIRROR})
    assert evidence['fixed_anchors'] == ['fixed']
    np.testing.assert_array_equal(start, nodes['fixed'].position)
    np.testing.assert_array_equal(finish, nodes['d'].position)
    for modes, positions in [({}, baseline.positions), ({'moving_mesh': core.MODE_MIRROR}, {})]:
        rejected = copy.deepcopy(baseline); rejected.positions = positions
        with pytest.raises(ValueError, match='accepted mirrored attachment'):
            attachment_ends(core, nodes, rows, 'pipe', rejected, modes)


def test_missing_moving_attachment_names_final_connected_rejection():
    _, nodes, rows, baseline = physical_fixture()
    baseline.positions = {}
    beam = next(r for r in rows if r.section == 'beams' and 'anchor' in r.refs)
    baseline.fallback_attempts = [
        {'targets': {'anchor': (1, 2, 3)}, 'reason': 'Old failed approach', 'rows': []},
        {'targets': {'anchor': (1, 2, 3)}, 'reason': 'Mount would require excessive length or preload changes.',
         'rows': [beam.key]},
        {'targets': {'unrelated': (1, 2, 3)}, 'reason': 'Unrelated error', 'rows': []},
    ]
    with pytest.raises(ValueError) as error:
        attachment_ends(core, nodes, rows, 'pipe', baseline, {'moving_mesh': core.MODE_MIRROR})
    message = str(error.value)
    assert 'excessive length' in message and 'pipe_mesh' in message and 'anchor, d' in message
    assert 'Old failed approach' not in message and 'Unrelated error' not in message


def test_pipe_error_does_not_reuse_an_older_more_specific_rejection():
    from beamxp.exhaust.pipe_physics import rejected_attachment_detail
    _, _, rows, baseline = physical_fixture()
    baseline.fallback_attempts = [
        {'targets': {'anchor': (1, 2, 3)}, 'reason': 'Old beam error', 'rows': [rows[0].key]},
        {'targets': {'anchor': (1, 2, 3)}, 'reason': 'Unsupported controller', 'rows': []},
    ]
    assert rejected_attachment_detail(rows, baseline, {'anchor'}) == ' Connected assembly rejected: Unsupported controller'
    assert rejected_attachment_detail(rows, baseline, {'absent'}) == ''


def test_physical_mapping_retains_ids_force_laws_and_external_nodes():
    context, nodes, rows, baseline = physical_fixture()
    original, path = source_pipe()
    _, geometry = construct_outward(original, path[0], path[-1])
    geometry['mapping_path'] = np.vstack([geometry['source_path'], nodes['d'].position]).tolist()
    plan, report = plan_outward(core, nodes, rows, 'pipe', geometry, baseline, {})
    assert not report['errors']
    assert set(plan.positions) == {'a', 'b', 'c', 'd'}
    assert plan.positions['a'][0] == pytest.approx(-.285355)
    assert plan.positions['d'][0] == .55
    body = context.part_body_index['pipe'][0]
    before = sjson.decode(body)['pipe']
    after = sjson.decode(plan.rewrite('pipe', body))['pipe']
    assert after['beams'] == before['beams']
    assert after['triangles'][1] == ['b', 'd', 'c', {'dragCoef': .2}]
    assert [row[0] for row in after['nodes'] if isinstance(row, list)] == [row[0] for row in before['nodes'] if isinstance(row, list)]
    changed = copy.deepcopy(baseline)
    merge(changed, plan)
    assert changed.positions['anchor'] == baseline.positions['anchor']
    assert 'fixed' not in changed.positions


def test_effective_attachment_keeps_resolved_variables_and_applies_reference_edits():
    row = SimpleNamespace(key=('pipe', 'beams', 1), header=['id1:', 'id2:'],
                          values=['$start', 'former'], effective={'id1:': 'resolved', 'id2:': 'former', 'beamSpring': 12})
    plan = StructurePlan()
    plan.edits[row.key] = {1: 'opposite'}
    assert effective_row(row, plan) == {'id1:': 'resolved', 'id2:': 'opposite', 'beamSpring': 12}


def test_special_mechanism_is_not_silently_stretched():
    _, nodes, rows, baseline = physical_fixture()
    mesh, path = source_pipe()
    _, geometry = construct_outward(mesh, path[0], path[-1])
    beam = next(r for r in rows if r.section == 'beams' and 'fixed' in r.refs)
    beam.effective['beamType'] = '|BOUNDED'
    _, report = plan_outward(core, nodes, rows, 'pipe', geometry, baseline, {})
    assert any('specialised beam' in e for e in report['errors'])


def test_long_non_circular_end_follows_verified_attachment():
    geometry = {'source_path': [[-.3, 0, 0], [-.3, -.3, .2], [-.4, -.3, .3], [-.6, -.2, .3]],
                'entry_loop': [-.3, -.3, .2], 'exit_loop': [-.4, -.3, .3], 'reflection_plane_x': -.3}
    geometry['mapping_path'] = geometry['source_path']+[[-.6, 2., .3]]
    assert map_outward([-.6, 2., .3], geometry) == ((.6, 2., .3), 'mirrored')


def test_multiple_preview_replacements_and_export_share_artifacts(tmp_path, monkeypatch):
    prepared = []
    payload = {'target_hand': 'RHD', 'config_name': 'config', 'dae_files': [{'path': 'stock.dae'}], 'instances': []}
    for mesh in ('one', 'two'):
        directory = tmp_path/mesh; directory.mkdir()
        (directory/'splice.dae').write_text(mesh)
        prepared.append(ExhaustPlan(mesh, mesh, directory, {'node': mesh+'_new', 'source_node': mesh}, StructurePlan(), {'errors': []}))
        payload['instances'].append({'mesh': mesh, 'kind': 'flex', 'dae': 0, 'stock_matrix': np.eye(4).ravel().tolist()})
    bundle = PipePlans(prepared, StructurePlan(), None, {})
    monkeypatch.setattr('beamxp.exhaust.service.prepare', Mock(return_value=bundle))
    result = apply_preview(None, None, {'exhaustReroute': {'enabled': True, 'pipes': [{'mesh': 'one'}, {'mesh': 'two'}]}}, payload)
    assert result['exhaust_status'] == 'Pipe reroute and JBeam correction ready'
    assert len([r for r in result['instances'] if r['view'] == 'stock']) == 2
    converted = [r for r in result['instances'] if r['view'] == 'converted']
    assert {r['node'] for r in converted} == {'one_new', 'two_new'}
    paths = bundle.export(tmp_path/'out')
    assert [p.read_text() for p in paths] == ['one', 'two']


def test_invalid_placement_does_not_partially_replace_list(tmp_path, monkeypatch):
    plans = [SimpleNamespace(mesh=m, errors=[]) for m in ('one', 'two')]
    bundle = PipePlans(plans, None, None, {})
    monkeypatch.setattr('beamxp.exhaust.service.prepare', Mock(return_value=bundle))
    payload = {'target_hand': 'RHD', 'config_name': 'x', 'instances': [
        {'mesh': 'one', 'kind': 'flex', 'stock_matrix': np.eye(4).ravel().tolist()}]}
    apply_preview(None, None, {'exhaustReroute': {'enabled': True, 'pipes': [{'mesh': 'one'}, {'mesh': 'two'}]}}, payload)
    assert 'unavailable' in payload['exhaust_status']
    assert 'view' not in payload['instances'][0]
