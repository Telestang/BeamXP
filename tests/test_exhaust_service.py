"""2026-11-01: Opt-in settings, JBeam attachment ownership and exhaust flow."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from test_jbeam_structures import context_for

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.exhaust.physics import flow_direction, map_node, plan_physics
from beamxp.exhaust.service import apply_preview, prepare
from beamxp.exhaust.settings import normalized
from beamxp.jbeam_structures import _read_graph
from beamxp.texture_preparation import sources_from_payload


def fixture():
    documents = {
        'frame': {'slotType': 'main', 'nodes': [['id', 'posX', 'posY', 'posZ'],
          ['mount', 2, 0, 4], ['opposite', -2, 0, 4]]},
        'engine': {'slotType': 'engine', 'nodes': [['id', 'posX', 'posY', 'posZ'],
          ['root', 1, 0, -1, {'isExhaust': 'mainEngine'}]]},
        'pipe': {'slotType': 'pipe', 'nodes': [['id', 'posX', 'posY', 'posZ'],
          ['a', 1, 0, 0], ['b', 1, 0, 2], ['c', 1, 0, 4]],
          'flexbodies': [['mesh', '[group]:'], ['pipe_mesh', ['pipe']]],
          'beams': [['id1:', 'id2:'], {'beamSpring': 123, 'beamDamp': 9},
          ['root', 'a', {'isExhaust': 'mainEngine'}], ['a', 'b', {'isExhaust': 'mainEngine'}],
          ['b', 'c', {'isExhaust': 'mainEngine'}], ['c', 'mount']]}}
    context, selected = context_for(documents)
    positions = {'root': (1, 0, -1), 'mount': (2, 0, 4), 'opposite': (-2, 0, 4),
                 'a': (1, 0, 0), 'b': (1, 0, 2), 'c': (1, 0, 4)}
    nodes, rows, *_ = _read_graph(core, context, selected, positions)
    mapping = {'source_path': np.array([[1., 0, 0], [1, 0, 4]]),
               'inlet': np.array([1., 0, 1]), 'outlet': np.array([1., 0, 3]),
               'bridge': np.array([[1., 0, 1], [0., 0, 2], [-1., 0, 3]])}
    return context, nodes, rows, mapping


def test_disabled_feature_does_not_resolve_or_mutate_payload():
    payload = {'instances': []}
    assert prepare(None, None, {}, 'irrelevant') is None
    assert apply_preview(None, None, {}, payload) is payload
    assert payload == {'instances': []}
    assert not normalized({'enabled': 'true'})['enabled']


def test_settings_save_merge_and_import(tmp_path):
    context, *_ = fixture()
    context.project_dir = tmp_path
    setting = {'enabled': True, 'mesh': 'pipe', 'dae': 'vehicles/a.dae', 'source': 'a.zip', 'node': 'pipe'}
    conversion = core.base_conversion_config(context)
    conversion['exhaustReroute'] = setting
    path = core.save_conversion(context, conversion)
    restored = core.merge_with_current_inventory(context, json.loads(path.read_text()))
    assert restored['exhaustReroute'] == setting
    assert not core.merge_with_current_inventory(context, {})['exhaustReroute']['enabled']


def test_preserves_flow_ids_and_options_rebinds_mount_by_position():
    context, nodes, rows, mapping = fixture()
    plan, report = plan_physics(core, context, nodes, rows, 'pipe', mapping, {})
    assert report['errors'] == []
    assert plan.positions['a'] == (1, 0, 0)
    assert plan.positions['c'] == (-1, 0, 4)
    before = sjson.decode(context.part_body_index['pipe'][0])['pipe']
    after = sjson.decode(plan.rewrite('pipe', context.part_body_index['pipe'][0]))['pipe']
    assert after['beams'][:-1] == before['beams'][:-1]
    assert after['beams'][-1] == ['c', 'opposite']
    assert 'frame' not in plan.required_parts
    assert set(report['flow_node_ids_preserved']) == {'a', 'b', 'c'}


def test_ambiguous_mount_prevents_exportable_plan():
    context, nodes, rows, mapping = fixture()
    nodes['ambiguous'] = copy.copy(nodes['opposite'])
    _, report = plan_physics(core, context, nodes, rows, 'pipe', mapping, {})
    assert any('No unique positional counterpart' in error for error in report['errors'])


def test_flow_requires_authoritative_flag_not_part_name():
    _, nodes, rows, _ = fixture()
    for row in rows:
        row.effective.pop('isExhaust', None)
    with pytest.raises(ValueError, match='isExhaust'):
        flow_direction(nodes, rows, 'pipe')


def test_invalid_selection_preserves_vehicle_and_reports_error():
    payload = {'target_hand': 'rhd', 'config_name': 'test', 'instances': []}
    context = SimpleNamespace(objects={})
    result = apply_preview(None, context, {'exhaustReroute': {'enabled': True, 'mesh': 'missing'}}, payload)
    assert result['instances'] == []
    assert 'no longer matches' in result['exhaust_status']


def test_material_sources_follow_authored_node_for_generated_geometry():
    sources = sources_from_payload({'dae_files': [{'zip': 'a.zip', 'dae_path': 'a.dae'}],
        'instances': [{'dae': 0, 'node': 'generated', 'node_names': ['generated'],
                       'material_source_node': 'authored', 'mesh': 'pipe'}]})
    assert sources[0].nodes == ('authored',)


def test_mapping_keeps_original_and_reflects_outlet():
    _, _, _, mapping = fixture()
    assert map_node(mapping, [1, 0, 0]) == ((1., 0., 0.), 'original')
    assert map_node(mapping, [1, 0, 4]) == ((-1., 0., 4.), 'mirrored')
    assert map_node(mapping, [1, 0, 2])[1] == 'bridge'


def test_boolean_exhaust_beams_can_connect_named_engine_root():
    _, nodes, rows, _ = fixture()
    for row in rows:
        if row.effective.get('isExhaust'):
            row.effective['isExhaust'] = True
    assert flow_direction(nodes, rows, 'pipe')[:2] == ('a', 'c')
