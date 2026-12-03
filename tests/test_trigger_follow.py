"""2026-11-18: Follow retains a live attachment through final mesh correction."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.jbeam_structure_occupants import _trigger_shape
from beamxp.jbeam_structures import _table_rows
from beamxp.trigger_follow import (
    FollowOwner,
    corrected_boxes,
    final_transform,
    patch_export,
    points,
)

NODES = {'ref': (1., 0., 1.), 'x': (2., 0., 1.), 'y': (1., 1., 1.)}
HEADER = ['id', 'idRef:', 'idX:', 'idY:', 'type', 'size', 'baseRotation', 'rotation', 'translation', 'baseTranslation']


def table(shape='box'):
    return [HEADER, ['switch', 'ref', 'x', 'y', shape, {'x': .06, 'y': .08, 'z': .02} if shape == 'box' else .03,
                     {'x': 15., 'y': -12., 'z': 9.}, {'x': 4., 'y': -7., 'z': 3.}, {}, {},
                     {'mesh': 'control', 'baseTranslationGlobal': {'x': 1.2, 'y': .13, 'z': 1.1}}]]


def shape_of(table, nodes=NODES):
    row = next(iter(_table_rows(table)))[-1]
    return _trigger_shape(core, row, nodes, {})


def assert_points(actual, expected):
    distances = np.linalg.norm(np.asarray(actual)[:, None]-np.asarray(expected), axis=2)
    assert max(distances.min(0).max(), distances.min(1).max()) < 2e-6


def owner(transform, **extra):
    return FollowOwner({'host': 'control', 'kind': 'prop', 'mode': 'mirror', 'matrix': np.eye(4).tolist(),
                        'pivot': [0., 0., 0.], 'point': [1.2, .13, 1.1], 'anchor': [1.2, .13, 1.1],
                        'transform': np.asarray(transform).tolist(), **extra})


@pytest.mark.parametrize('reflection', [True, False])
@pytest.mark.parametrize('shape', ['box', 'sphere'])
def test_follow_exports_exact_rigid_pose_with_signed_box_axes(reflection, shape):
    source = table(shape)
    matrix = np.eye(4)
    matrix[:3, :3] = core.euler_matrix3((25., -8., 16.))
    if reflection:
        matrix[:3, 0] *= -1
    matrix[:3, 3] = (-2., .1, .05)
    result = core.rewrite_triggers(json.dumps(source), NODES, {}, follows={'switch': owner(matrix)})
    actual, expected = shape_of(sjson.decode(result)), points(matrix, shape_of(source))
    if shape == 'sphere':
        assert np.allclose(actual.mean(0), expected.mean(0))
        assert np.allclose(np.linalg.norm(actual-actual.mean(0), axis=1), .03)
    else:
        assert_points(actual, expected)
    assert sjson.decode(result)[1][7] == source[1][7]


@pytest.mark.parametrize('global_base', [False, True])
def test_placement_and_follow_use_both_offsets_without_changing_the_answer_key(global_base):
    source = table()
    if not global_base:
        del source[1][-1]['baseTranslationGlobal']
    source[1][9] = {'x': .18}
    before = core.authored_trigger_positions(json.dumps({'triggers2': source}), NODES)
    source[1][8] = {'y': .07}
    source[1][-1]['translation'] = {'y': 9.0}
    body = json.dumps({'triggers2': source})
    anchor, centre = core.authored_trigger_placements(body, NODES)['switch']
    assert anchor == before['switch']
    assert np.allclose(centre, shape_of(source).mean(0))
    reflection = np.diag([-1., 1., 1., 1.])
    result = core.rewrite_triggers(json.dumps(source), NODES, {}, follows={'switch': owner(reflection)})
    assert_points(shape_of(sjson.decode(result)), points(reflection, shape_of(source)))
    moved = core.rewrite_triggers(json.dumps(source), NODES, {}, follows={'switch': ('translate', .2, None)})
    assert_points(shape_of(sjson.decode(moved)), shape_of(source) + (.2, 0, 0))


def test_repeated_id_uses_the_same_winning_row_for_placement_and_highlight(monkeypatch):
    from beamxp import trigger_follow as follow

    def switch(host, x):
        row = table('sphere')[1]
        row[-1].update(mesh=host, baseTranslationGlobal={'x': x, 'y': 0, 'z': 1})
        return row

    body = json.dumps({'triggers2': [HEADER, switch('old', 2), switch('current', 3)],
                       'triggers': [HEADER, switch('legacy', 1)]})
    rows = list(core.iter_trigger_rows(body))
    assert len(rows) == 1
    assert core.authored_trigger_placements(body, NODES)['switch'] == ((3, 0, 1), (3, 0, 1))
    context = SimpleNamespace(objects=dict.fromkeys(('old', 'current', 'legacy')), part_body_index={})
    wanted = []
    monkeypatch.setattr(follow, 'bindings', lambda core, context, body, positions, hosts: wanted.append(hosts) or [])
    follow.resolve(core, context, {}, body, 'switch', NODES, core.HAND_RHD)
    assert wanted == [{'current'}]


def test_final_adoption_matches_preview_export_after_physical_frame_change(tmp_path):
    from beamxp.jbeam_structure_visuals import preserve_structure_visuals
    base = np.diag([-1., 1., 1., 1.])
    base[:3, 3] = (.03, .04, -.02)
    source = table()
    attached = owner(base)
    rewritten = core.rewrite_triggers(json.dumps(source), NODES, {}, follows={'switch': attached})
    body = json.dumps({'panel': {'slotType': 'panel', 'triggers2': sjson.decode(rewritten)}})
    after_nodes = {n: (-p[0]+.02, p[1], p[2]) for n, p in NODES.items()}
    body = preserve_structure_visuals(core, body, NODES, after_nodes)
    path = tmp_path / 'panel.jbeam'
    path.write_text(body)
    rotation = np.eye(4)
    rotation[:3, :3] = core.euler_matrix3((12., 5., -9.))
    rotation[:3, 3] = (-1.8, .03, .02)
    correction = {'mesh_adoption': {'transform': rotation.tolist(), 'prop_local_transform': (np.diag([-1.,1.,1.,1.]) @ rotation).tolist()}}
    # 2026-11-18: The prop correction removes the ordinary geometry reflection.
    expected = final_transform(attached.data, correction)
    stock = shape_of(source)
    boxes = corrected_boxes([{'vertices_stock': stock.tolist(), 'follow': attached.data}], {'control': correction})
    assert patch_export(core, tmp_path, {'control': correction}) == 1
    result = shape_of(sjson.decode(path.read_text())['panel']['triggers2'], after_nodes)
    assert_points(result, points(expected, stock))
    assert_points(result, boxes[0]['vertices'])
    assert_points(stock, boxes[0]['vertices_stock'])


def test_swap_frame_uses_fitted_receiver_group_and_compensates_physical_remount(monkeypatch):
    from beamxp.jbeam_structure_visuals import preserve_structure_visuals
    from beamxp.trigger_follow import swap_frame_nodes

    src = ['ref_l', 'axis_l', 'up_l']
    dst = ['ref_r', 'axis_r', 'up_r']
    nodes = dict(zip(src, NODES.values()))
    nodes.update({name: (-x, y, z) for name, (x, y, z) in zip(dst, NODES.values())})
    selected = {'parts': {'left_door', 'right_door'}, 'part_variables': {'right_door': {'$group': 'right'}}}
    context = SimpleNamespace(part_array_cache={
        (part, 'nodes'): json.dumps([['id', 'posX', 'posY', 'posZ'], {'group': group},
                                     *[[n, *nodes[n]] for n in refs]])
        for part, group, refs in [('left_door', 'left', src), ('right_door', '$group', dst)]})
    source = table()
    source[1][1:4] = src
    row = next(_table_rows(source))[-1]
    receiver = '["other_switch",["right"]]'
    def fitted(kind='flex', receiver_row=receiver, cache=None):
        return swap_frame_nodes(core, context, selected, row, nodes, receiver_row, kind, swap_cache=cache)
    cache = {}
    assert fitted(cache=cache) == tuple(dst)
    with monkeypatch.context() as repeated:
        repeated.setattr(core, 'selected_part_instances', lambda _: pytest.fail('rescanned fitted nodes'))
        assert fitted(cache=cache) == tuple(dst)
        assert fitted('prop', json.dumps(['signal', 'switch', [], *dst[1:]])) is None
        assert fitted('prop', json.dumps(['signal', 'switch', *src])) is None
    assert fitted('prop', json.dumps(['signal', 'switch', *dst])) == tuple(dst)
    selected['part_variables']['right_door']['$group'] = 'body'
    assert fitted() is None
    selected['part_variables']['right_door']['$group'] = 'right'
    selected['parts'].remove('right_door')
    assert fitted() is None
    assert fitted('prop', json.dumps(['signal', 'switch', *dst])) is None
    selected['parts'].add('right_door')
    transform = np.diag([-1., 1., 1., 1.])
    followed = owner(transform, mode=core.MODE_MIRROR_STRUCTURAL, swap_receiver='other_switch', swap_frame=fitted())
    output = core.rewrite_triggers(json.dumps(source), nodes, {}, follows={'switch': followed})
    target = sjson.decode(output)
    assert target[1][1:4] == dst
    expected = points(transform, shape_of(source, nodes))
    assert_points(shape_of(target, nodes), expected)

    moved = {name: (x+.05, y, z) for name, (x, y, z) in nodes.items()}
    remount = ['receiver_' + n for n in dst]
    moved.update({new: (-nodes[n][0], *nodes[n][1:]) for new, n in zip(remount, dst)})
    updated = preserve_structure_visuals(core, json.dumps({'triggers2': target}), nodes, moved,
        source_body=json.dumps({'triggers2': source}), frame_part='left_switch',
        frame_mappings=[{'part': 'right_switch', 'section': 'triggers2', 'sourceNodes': dst, 'targetNodes': remount}])
    final = sjson.decode(updated)['triggers2']
    assert final[1][1:4] == remount
    assert_points(shape_of(final, moved), expected)
    partial = {**nodes, dst[0]: nodes[dst[1]]}
    updated = preserve_structure_visuals(core, json.dumps({'triggers2': target}), nodes, partial,
                                         source_body=json.dumps({'triggers2': source}))
    fallback = sjson.decode(updated)['triggers2']
    assert fallback[1][1:4] == src
    assert_points(shape_of(fallback, partial), expected)


def test_follow_record_keeps_host_but_does_not_take_trigger_offsets():
    conversion = {}
    core.set_trigger_mode(conversion, 'switch', (1, 2, 3), core.MODE_FOLLOW, host='control')
    core.set_trigger_offset(conversion, 'switch', (1, 2, 3), .5)
    core.set_trigger_mode(conversion, 'switch', (1, 2, 3), core.MODE_SKIP)
    core.set_trigger_mode(conversion, 'switch', (1, 2, 3), core.MODE_FOLLOW)
    normalized = core.normalized_trigger_modes(conversion['triggers'])
    assert normalized[0]['host'] == 'control'
    assert normalized[0]['offset'] == .5
    assert core.MODE_FOLLOW not in core.TRIGGER_OFFSET_MODES


def test_resolved_host_transform_is_live_and_uses_mesh_offsets(monkeypatch):
    from beamxp import trigger_follow as follow
    from beamxp.mesh_preview import DaeGeometry
    geometry = DaeGeometry({'g': (np.array([[1.,0.,1.], [1.3,0.,1.], [1.,.3,1.]]), np.array([[0,1,2]]))},
                           {'control': [(np.eye(4), 'g')]}, {'control': np.eye(4)})
    context = SimpleNamespace(objects={'control': object()}, part_body_index={}, mesh_pivots={})
    monkeypatch.setattr(follow, 'source_geometry', lambda *args: geometry)
    monkeypatch.setattr(follow, 'bindings', lambda *args: [('control', 'prop', np.eye(4), '')])
    monkeypatch.setattr(core, 'part_translate_magnitude', lambda *args: .2)
    conversion = {'parts': {'control': {'mode': 'mirror', 'translateOffsetY': .03, 'translateOffsetZ': -.01}}}
    body = json.dumps({'panel': {'triggers2': table()}})
    result = follow.resolve(core, context, conversion, body, 'switch', NODES, core.HAND_RHD)
    assert result.data['host'] == 'control'
    assert np.allclose(points(result[2], [1, 0, 0]), [-1.2, .03, -.01])
    conversion['parts']['control']['mode'] = 'skip'
    assert np.allclose(follow.resolve(core, context, conversion, body, 'switch', NODES, core.HAND_RHD)[2], np.eye(4))


def test_named_disabled_prop_binding_is_preserved_without_enabling_it():
    from beamxp.trigger_follow import bindings
    body = json.dumps({'props': [['func', 'mesh', 'idRef:', 'idX:', 'idY:', 'baseRotation',
                                  'rotation', 'translation', 'min', 'max', 'offset', 'multiplier'],
                                 ['control', 'button', 'ref', 'x', 'y', {}, {}, {}, 0, 1, 0, 1,
                                  {'disable': True, 'baseTranslationGlobal': {'x': 1., 'y': .2, 'z': 1.},
                                   'baseRotationGlobal': {'x': 0, 'y': 0, 'z': 0}}]]})
    context = SimpleNamespace(objects={'button': object()}, mesh_pivots={'button': (1., .2, 1.)})
    result = bindings(core, context, body, NODES, {'button'})
    assert len(result) == 1 and result[0][0] == 'button'
    assert '"disable":true' in result[0][3].replace(' ', '')
    assert bindings(core, context, body, NODES) == []


def test_light_props_are_not_surface_candidates_and_geometryless_props_have_no_surface():
    from beamxp.trigger_follow import bindings, source_geometry

    meshes = ('SPOTLIGHT', 'POINTLIGHT', 'missing_visual', 'button')
    body = json.dumps({'props': [['func', 'mesh', 'idRef:', 'idX:', 'idY:'],
                                 *[['control', mesh, 'ref', 'x', 'y'] for mesh in meshes]]})
    context = SimpleNamespace(objects={mesh: SimpleNamespace(dae_path='' if mesh == 'missing_visual' else 'body.dae')
                                       for mesh in meshes}, mesh_pivots={mesh: (0., 0., 0.) for mesh in meshes})
    candidates = bindings(core, context, body, NODES)
    assert [mesh for mesh, *_ in candidates] == ['missing_visual', 'button']
    assert source_geometry(core, context, 'missing_visual') is None


@pytest.mark.parametrize(('highlight', 'road_declaration', 'expected'), [
    (None, None, 'rally'), (None, 'valid', 'road'), (None, 'unplaced', None),
    ('road', None, None),
])
def test_saved_geometric_host_is_reselected_only_when_absent_from_trim(
        monkeypatch, highlight, road_declaration, expected):
    from beamxp import trigger_follow as follow
    from beamxp.mesh_preview import DaeGeometry

    triggers = table()
    triggers[1][-1]['mesh'] = highlight
    body = json.dumps({'triggers2': triggers})
    _, centre = core.authored_trigger_placements(body, NODES)['switch']
    fitted = {'flexbodies': [['mesh', '[group]:'], ['rally', ['dashboard']]]}
    if road_declaration == 'valid':
        fitted['flexbodies'].append(['road', ['dashboard']])
    elif road_declaration == 'unplaced':
        fitted['props'] = [['func', 'mesh', 'idRef:', 'idX:', 'idY:'],
                           ['control', 'road', 'missing', 'x', 'y']]
    context = SimpleNamespace(objects={'road': object(), 'rally': object()}, mesh_pivots={},
                              jbeam_texts={}, part_body_index={'panel': (json.dumps(fitted), 'panel.jbeam')})
    selected = {'part_instances': [{'part_id': 'panel'}]}
    def geometry(_core, _context, name):
        verts = np.array([[-1., -1., .01], [1., -1., .01], [0., 1., .01]]) + centre
        return DaeGeometry({'g': (verts, np.array([[0, 1, 2]]))},
                           {name: [(np.eye(4), 'g')]}, {name: np.eye(4)})
    monkeypatch.setattr(follow, 'source_geometry', geometry)
    monkeypatch.setattr(core, 'flexbody_row_needs_node_translation', lambda *_: True)
    result = follow.resolve(core, context, {}, body, 'switch', NODES, core.HAND_RHD,
                            record={'host': 'road'}, selected=selected)
    assert (result.data['host'] if result else None) == expected


@pytest.fixture
def frame_latch(monkeypatch):
    from beamxp import trigger_follow as follow
    from beamxp.mesh_preview import DaeGeometry

    triggers = table()
    del triggers[1][-1]['mesh']
    def resolve(panel, glass, other, *, parts=None, glass_group='panel_group', scoped=False,
                shape='box', size=None, extra_surfaces=()):
        triggers[1][4] = shape
        if size is not None:
            triggers[1][5] = size
        body = json.dumps({'test': {'nodes': [['id', 'group'], *[[n, ['panel_group', 'trim_group']] for n in NODES]],
                                    'flexbodies': [['mesh', '[group]:'], ['panel', ['panel_group']]],
                                    'triggers2': triggers}})
        _, centre = core.authored_trigger_placements(body, NODES)['switch']
        glass_id = 'glass_instance' if scoped else 'glass'
        offsets = {'panel': panel, glass_id: glass, 'other': other}
        groups = {'panel': 'panel_group', glass_id: glass_group, 'other': 'other'}
        context = SimpleNamespace(objects=dict.fromkeys(offsets, object()), part_body_index={}, mesh_pivots={},
                                  _instance_mesh_sources={glass_id: 'glass'} if scoped else {})
        candidates = [(name, 'flex', np.eye(4), json.dumps([name, [groups[name]]])) for name in offsets]
        for name, kind, offset in extra_surfaces:
            offsets[name] = offset
            context.objects[name] = object()
            candidates.append((name, kind, np.eye(4), json.dumps([name, ['other']])))
        def geometry(_core, _context, mesh):
            triangles = np.array([[0., -1., -1.], [0., 1., -1.], [0., 0., 1.]]) + centre + (offsets[mesh], 0., 0.)
            node = context._instance_mesh_sources.get(mesh, mesh)
            return DaeGeometry({'g': (triangles, np.array([[0, 1, 2]]))},
                               {node: [(np.eye(4), 'g')]}, {node: np.eye(4)})
        monkeypatch.setattr(follow, 'bindings', lambda *args: candidates)
        monkeypatch.setattr(follow, 'source_geometry', geometry)
        monkeypatch.setattr(core, 'flexbody_row_needs_node_translation', lambda *_: True)
        return follow.resolve(core, context, {'parts': parts or {}}, body, 'switch', NODES, core.HAND_RHD)
    return resolve


@pytest.mark.parametrize('panel,glass,other,expected', [
    (.05, .15, .2, 'panel'), (.0048, .15, .004, 'panel'),
    (.06, .05, .2, None), (.5, .6, .7, None),
])
def test_frame_bound_flexbody_must_be_local_and_within_trigger_reach(frame_latch, panel, glass, other, expected):
    result = frame_latch(panel, glass, other)
    if expected is None:
        assert result is None
    else:
        assert result.data['host'] == expected


@pytest.mark.parametrize('panel,glass,expected', [(.011, .15, 'panel'), (.15, .011, 'glass')])
@pytest.mark.parametrize('shape,size', [('box', {'x': -.12, 'y': .03, 'z': .06}), ('sphere', .015)])
def test_frame_contact_beats_closer_unrelated_surface(frame_latch, panel, glass, expected, shape, size):
    result = frame_latch(panel, glass, .004, parts={expected: {'mode': 'mirror'}}, shape=shape, size=size)
    assert result.data['host'] == expected and result.data['mode'] == 'mirror'
    assert np.array_equal(result[2], np.diag([-1., 1., 1., 1.]))


def test_rotated_long_box_reaches_a_mount_outside_the_centre_distance_limit(frame_latch):
    result = frame_latch(.085, .4, .004, size={'x': .24, 'y': .02, 'z': .03})
    assert result.data['host'] == 'panel'


def test_unrelated_trim_tie_does_not_veto_frame_contact_but_a_possible_control_still_matters(frame_latch):
    result = frame_latch(.011, .15, .0039, extra_surfaces=[('other_trim', 'flex', .0044)])
    assert result.data['host'] == 'panel'
    assert frame_latch(.011, .15, .0039, extra_surfaces=[('control', 'prop', .0044)]) is None


def test_oriented_box_intersects_faces_and_rejects_bounding_box_only_overlap():
    from beamxp.core.surfaces import surface_intersects_box

    half = np.array([.5, .25, .125])
    axes = np.asarray(core.euler_matrix3((32., 13., -42.)))
    centre = np.array([2., -3., .4])
    for triangle, expected in [
        ([[-2, -2, 0], [2, -2, 0], [0, 2, 0]], True),
        ([[.4, .4, 0], [.6, .2, 0], [.6, .4, 0]], False),
        ([[.45, .23, .2], [.45, .4, .1], [.7, .23, .1]], False),
        ([[0, 0, .124]] * 3, True),
    ]:
        world = np.asarray([triangle]) @ axes + centre
        assert surface_intersects_box(world, centre, axes, half) == expected


@pytest.mark.parametrize('distance', [.022, .05])
@pytest.mark.parametrize('scoped', [True, False])
def test_tied_stationary_meshes_keep_the_trigger_on_its_authored_frame(frame_latch, distance, scoped):
    from beamxp.trigger_follow import needs_rewrite

    result = frame_latch(distance, distance + .0005, .2, scoped=scoped)
    assert result.data['kind'] == 'frame' and result.data['host'] is None
    assert result.data['frame_meshes'] == ['glass', 'panel']
    assert not needs_rewrite(result.data)
    assert np.array_equal(result[2], np.eye(4))
    row = json.dumps(table())
    assert core.rewrite_triggers(row, NODES, {}, follows={'switch': result}) == row


@pytest.mark.parametrize('settings,stationary', [
    ({'mode': 'mirror'}, False), ({'mode': core.MODE_MIRROR_STRUCTURAL}, False),
    ({'mode': 'translate', 'translateOffset': .1}, False),
    ({'mode': 'translate', 'translateOffset': 0., 'translateOffsetZ': .1}, False),
    ({'mode': 'translate', 'translateOffset': 0.}, True),
])
def test_tied_frame_uses_the_fitted_instance_transform(frame_latch, settings, stationary):
    result = frame_latch(.022, .0224, .2, parts={'glass_instance': settings}, scoped=True)
    assert (result is not None) == stationary


def test_tied_frame_requires_a_group_shared_by_every_contender(frame_latch):
    assert frame_latch(.022, .0224, .2, glass_group='trim_group') is None
    assert frame_latch(.022, .0224, .0228) is None


def test_follow_bounds_reuse_only_matching_source_and_placement(monkeypatch, tmp_path):
    from beamxp import trigger_follow as follow
    from beamxp.mesh_preview import DaeGeometry

    archive = tmp_path / 'vehicle.zip'
    archive.write_bytes(b'first')
    context = SimpleNamespace(source_zip=archive, objects={'control': SimpleNamespace(dae_path='panel.dae')})
    matrix = np.eye(4)
    surface = np.array([[1., 0., 0.], [1., .1, 0.], [1., 0., .1]])
    geometry = DaeGeometry({'g': (surface, np.array([[0, 1, 2]]))},
                           {'control': [(matrix, 'g')]}, {'control': matrix})
    reads = []
    monkeypatch.setattr(follow, 'source_geometry', lambda *args: reads.append(args[-1]) or geometry)
    def nearby(x, placement):
        return list(follow._placed_surfaces(core, context, [('control', 'prop', placement, '')],
                                            np.array([x, 0., 0.]), set(), {}))
    assert not nearby(8., matrix)
    assert not nearby(7., matrix) and len(reads) == 1
    assert nearby(1., matrix) and len(reads) == 2
    moved = matrix.copy()
    moved[0, 3] = 6.
    assert nearby(7., moved)
    archive.write_bytes(b'updated source')
    assert not nearby(7., matrix) and len(reads) == 4


def test_flexbody_follow_uses_the_nearest_corrected_piece():
    from beamxp.mesh_preview import DaeGeometry
    from beamxp.trigger_follow import REFLECTION
    source = np.array([[1., 0., 1.], [1.3, 0., 1.], [1., .3, 1.]])
    rigid = np.eye(4)
    rigid[:3, 3] = [-2.5, .04, .01]
    geometry = DaeGeometry({'g': (points(rigid, source), np.array([[0, 1, 2]]))},
                           {'piece': [(np.eye(4), 'g')]}, {'piece': np.eye(4)})
    data = owner(REFLECTION, kind='flex').data
    corrected = {'geometry': geometry, 'regions': {'piece': rigid.tolist()}}
    assert np.allclose(final_transform(data, corrected), rigid)
    assert np.allclose(final_transform({**data, 'mode': 'skip'}, corrected), REFLECTION)


def test_unresolved_follow_preserves_box_and_reports_the_reason():
    source = json.dumps(table())
    result = core.rewrite_triggers(source, NODES, {}, follows={'switch': ('follow-unresolved', 0., None)})
    assert 'Follow attachment unresolved' in result
    assert_points(shape_of(sjson.decode(result)), shape_of(table()))


def test_highlight_renaming_keeps_source_attachment_identity():
    table_text = core.rewrite_triggers(json.dumps(table()), NODES, {}, follows={'switch': owner(np.eye(4))})
    renamed = core.rewrite_trigger_meshes(table_text, {'control': 'control_generated_baked'})
    row = next(iter(_table_rows(sjson.decode(renamed))))[-1]
    assert row['mesh'] == 'control_generated_baked'
    assert row['beamxpFollow']['host'] == 'control'


@pytest.mark.parametrize('mode, expected', [('mirror', {'switch'}), ('translate', set()), ('skip', set())])
def test_follow_inherits_reflected_host_display_labels(mode, expected):
    labels = set()
    core.rewrite_triggers(json.dumps(table()), NODES, {}, follows={'switch': owner(np.eye(4), mode=mode)},
                          reflected_labels=labels)
    assert labels == expected


@pytest.mark.parametrize('mode', ['skip', 'translate', 'mirrorPosition'])
def test_unchanged_follow_neither_clones_nor_rewrites_trigger(mode):
    source = json.dumps(table())
    follows = {'switch': owner(np.eye(4), mode=mode)}
    body = json.dumps({'panel': {'slotType': 'panel', 'triggers2': table()}})
    assert not core.part_has_relocatable_trigger(body, NODES, None, follows)
    assert core.rewrite_triggers(source, NODES, {}, follows=follows) == source
    # 2026-11-21: Keep the attachment live: a later host edit must move the
    # same saved Follow rule and require its generated part again.
    moved = np.eye(4)
    moved[0, 3] = -.4
    follows['switch'] = owner(moved, mode='translate')
    assert core.part_has_relocatable_trigger(body, NODES, None, follows)
    assert_points(shape_of(sjson.decode(core.rewrite_triggers(source, NODES, {}, follows=follows))),
                  points(moved, shape_of(table())))


@pytest.mark.parametrize('global_anchor', [False, True])
@pytest.mark.parametrize('rotated', [False, True])
def test_follow_slot_and_table_transforms_survive_initial_and_corrected_export(tmp_path, global_anchor, rotated):
    inherited = [json.dumps({'nodeOffset': {'x': .1, 'y': '$slide', 'z': .2}})]
    if rotated:
        inherited.append(json.dumps({'nodeRotate2': {'x': 12., 'y': -4., 'z': 10.}}))
    modifier = {'nodeMove3': {'x': 0., 'y': 0., 'z': .07}}
    variables = {'$slide': 1.94}
    source = table()
    if not global_anchor:
        source[1][-1].pop('baseTranslationGlobal')
        source[1][9] = {'x': .08, 'y': -.02, 'z': .03}
    source.insert(1, modifier)
    positions = {name: core.pos_after_node_transforms(json.dumps(modifier), point, inherited, variables)
                 for name, point in NODES.items()}

    def placed(table):
        row = next(iter(_table_rows(table, inherited)))[-1]
        return _trigger_shape(core, row, positions, variables)

    reflection = np.diag([-1., 1., 1., 1.])
    attached = owner(reflection)
    rewritten = core.rewrite_triggers(json.dumps(source), positions, {}, follows={'switch': attached},
                                      inherited_options=inherited, variables=variables)
    metadata = next(iter(_table_rows(sjson.decode(rewritten))))[-1]['beamxpFollow']
    assert core.node_transform_ops([json.dumps({'beamxpFollow': metadata})]) == {}
    assert_points(placed(sjson.decode(rewritten)), points(reflection, placed(source)))
    path = tmp_path/'panel.jbeam'
    path.write_text(json.dumps({'panel': {'slotType': 'panel', 'triggers2': sjson.decode(rewritten)}}))
    correction = np.eye(4)
    correction[:3, :3] = core.euler_matrix3((6., -8., 13.))
    correction[:3, 3] = [-2.1, .04, .02]
    info = {'mesh_adoption': {'transform': correction.tolist(),
                             'prop_local_transform': (reflection @ correction).tolist()}}
    assert patch_export(core, tmp_path, {'control': info}) == 1
    final = sjson.decode(path.read_text())['panel']['triggers2']
    assert_points(placed(final), points(final_transform(attached.data, info), placed(source)))
