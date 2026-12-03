import json
import zipfile
from copy import deepcopy

import numpy as np
import pytest
from test_jbeam_structures import context_for

from beamxp import hand_drive_core as core
from beamxp.display_layout import (
    _points,
    overlay_candidates,
    overlay_offsets,
    possible_webview_meshes,
)


def panel_case(tmp_path, condition=None):
    def gauge(name):
        return {'configuration': {'materialName': '@' + name, 'htmlPath': 'vehicles/synthetic/instrument.html',
                                  'displayWidth': 256, 'displayHeight': 256}}

    documents = {
        'display': {'flexbodies': [['mesh', '[group]:'], ['surface', ['axis']], ['readout', ['axis']]],
                    'nodes': [['id', 'posX', 'posY', 'posZ'], {'group': 'axis'}, ['a', 0, 0, 0]],
                    'glowMap': {'unlit': {'on': 'backlit'}}},
        'electronics': {'controller': [['fileName'], ['gauges/genericGauges', {'name': 'one'}],
                                       ['gauges/genericGauges', {'name': 'two'}]],
                        'one': gauge('A'), 'two': gauge('B')},
    }
    rows = documents['display']['flexbodies']
    if condition == 'duplicate':
        rows.append(['readout', ['axis']])
    elif condition == 'offset':
        rows[2].append({'nodeOffset': {'x': .06}})
    elif condition == 'tunable':
        rows[2].append({'pos': {'x': '$position'}})
    elif condition == 'positional':
        rows[0].append('pos')
        rows[1].append({'x': 0})
        rows[2].append({'x': 0})
    elif condition == 'inactive group':
        rows[2][1] = ['empty']
    elif condition == 'second display':
        rows.append(['surface2', ['axis']])
    elif condition == 'unused controller':
        documents['electronics']['controller'].extend([
            ['gauges/genericGauges', {'name': 'unfitted', 'disable': True}],
            [['malformed'], {'disable': True}],
        ])
        documents['electronics']['unfitted'] = gauge('C')
    ctx, selected = context_for(documents)
    selected.update(parts=set(documents), parts_order=list(documents))
    ctx.source_zip = tmp_path / 'vehicle.zip'
    records = {material: {'Stages': [{'emissiveMap': '@' + tag}]} for material, tag in (('backlit', 'A'), ('text', 'B'))}
    with zipfile.ZipFile(ctx.source_zip, 'w') as archive:
        archive.writestr('vehicles/synthetic/example.materials.json', json.dumps(records))
    for mesh, width, center, material in (('surface', .1, 0., 'unlit'), ('surface2', .1, 0., 'unlit'),
                                          ('readout', .01, .06, 'text')):
        # 2026-12-02: All these points are authored scene metres. Their names
        # intentionally carry no indication that two of them draw a live page.
        points = [(center+x, 0., z) for x in (-width, width) for z in (-width / 2, width / 2)]
        frames = [np.eye(4), np.diag([1., -1., 1., 1.])] if mesh == 'readout' and condition == 'different bind' else None
        ctx.objects[mesh] = core.DaeObject(mesh, mesh, 'synthetic.dae', center, 0, 0, (mesh,), flexbody_bind_frames=frames)
        symbols = [material, 'trim'] if condition == 'trim' and mesh == 'readout' else [material]
        ctx.preview_by_id[mesh] = {'materials': symbols, 'authored_surface_points': points}
    return ctx, selected


def test_distinct_runtime_bindings_and_selected_glow_state_identify_composed_screen(tmp_path):
    ctx, selected = panel_case(tmp_path, 'unused controller')
    originals = deepcopy(ctx.preview_by_id)
    assert possible_webview_meshes(core, ctx) == {'surface', 'surface2', 'readout'}
    result = overlay_offsets(core, ctx, selected, {'surface': core.MODE_MIRROR, 'readout': core.MODE_MIRROR})
    assert set(result) == {'readout'} and result['readout'][0] == 'surface'
    assert result['readout'][1] == pytest.approx((.12, 0., 0.))
    assert overlay_offsets(core, ctx, selected, {'surface': core.MODE_TRANSLATE, 'readout': core.MODE_MIRROR}) == {}
    assert ctx.preview_by_id == originals
    selected['part_instances'] = [selected['part_instances'][0]]
    selected['parts'].remove('electronics')
    assert overlay_candidates(core, ctx, selected) == {}


@pytest.mark.parametrize('problem', ['duplicate', 'offset', 'tunable', 'positional', 'inactive group',
                                     'second display', 'trim', 'different bind'])
def test_ambiguous_or_independently_mounted_surfaces_keep_authored_layout(tmp_path, problem):
    ctx, selected = panel_case(tmp_path, problem)
    assert overlay_candidates(core, ctx, selected) == {}


def test_old_context_uses_only_measured_points_from_proven_representative_pose(tmp_path, monkeypatch):
    ctx, selected = panel_case(tmp_path)
    ctx.variants = {'first': None}
    positions = {}
    for mesh in ctx.objects:
        data = ctx.preview_by_id[mesh]
        pts = np.asarray(data.pop('authored_surface_points'))
        corners = core.bounds_corners((pts.min(0), pts.max(0)))
        data['sample_points'] = [*pts, *corners]
        positions[mesh] = core.ResolvedMeshPosition(tuple(pts.mean(axis=0)), (np.eye(4),))
    monkeypatch.setattr(core, 'resolved_mesh_positions_for_config', lambda context, name: positions)
    assert overlay_candidates(core, ctx, selected)['readout'][1] == pytest.approx((.12, 0., 0.))
    ctx.preview_by_id['readout']['sample_points'].pop()
    del ctx._display_layouts
    assert overlay_candidates(core, ctx, selected) == {}


def test_pivot_is_subtracted_in_shape_space_before_the_row_scales_or_rotates_it(tmp_path):
    ctx, _ = panel_case(tmp_path)
    ctx.mesh_pivots['readout'] = (.05, 0., 0.)
    raw = np.asarray(ctx.preview_by_id['readout']['authored_surface_points'])
    row = '["readout",["axis"],{"rot":{"y":90},"scale":{"x":2,"y":1,"z":1}}]'
    matrix = np.asarray(core.flexbody_row_source_matrix(row))
    actual = _points(core, ctx, 'readout', ctx.objects['readout'], row, (), {})
    assert actual == pytest.approx((raw - ctx.mesh_pivots['readout']) @ matrix[:3, :3].T)
