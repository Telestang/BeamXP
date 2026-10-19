import copy
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as sym
from mesh_segmentation_transform.surgery_stitching import (
    _boundary_paths,
    _pair_loops,
    _pair_open_cut,
    plan_stitches,
)


def fixture(tmp_path, unit_scale=1.0, transformed=False):
    # 2026-09-20: only the left cut edge has a midpoint. After reflection the
    # two rims need subdivisions on opposite sides to close the T junctions.
    inner = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [-1, 0, 0]], float)
    points = np.concatenate((inner, inner * 2, [[0, 0, 0]]))
    rotation = np.eye(3)
    centre = np.zeros(3)
    matrix = np.eye(4)
    if transformed:
        a = 0.3
        rotation[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        rotation = rotation @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        centre = np.array([2.0, 0.3, 0.5])
        matrix[:3, :3] = np.diag([1.2, 0.9, 1.1])
        matrix[:3, 3] = [3, -2, 1]
    world = points @ rotation.T + centre
    local = (world / unit_scale - matrix[:3, 3]) @ np.linalg.inv(matrix[:3, :3]).T
    normal = rotation[:, 2] @ matrix[:3, :3]
    normal /= np.linalg.norm(normal)
    tangent = np.linalg.inv(matrix[:3, :3]) @ rotation[:, 0]
    tangent /= np.linalg.norm(tangent)
    triangles = [[10, i, (i + 1) % 5] for i in range(5)]
    for i in range(5):
        j = (i + 1) % 5
        triangles.extend([[i, i + 5, j + 5], [i, j + 5, j]])
    triangles = np.asarray(triangles)
    root = ET.Element('COLLADA', version='1.4.1')
    ET.SubElement(ET.SubElement(root, 'asset'), 'unit', meter=str(unit_scale))
    geometry = ET.SubElement(ET.SubElement(root, 'library_geometries'), 'geometry', id='panel-mesh')
    mesh = ET.SubElement(geometry, 'mesh')
    for name, values in (
        ('pos', local), ('uv', points[:, :2]), ('uv2', points[:, :2] * 0.2 + 0.5),
        ('normal', np.tile(normal, (len(points), 1))),
        ('tangent', np.tile(tangent, (len(points), 1))),
    ):
        source = ET.SubElement(mesh, 'source', id=name)
        ET.SubElement(source, 'float_array', id=f'{name}-array', count=str(values.size)).text = ' '.join(map(str, values.flat))
        accessor = ET.SubElement(ET.SubElement(source, 'technique_common'), 'accessor',
                                 source=f'#{name}-array', count=str(len(values)), stride=str(values.shape[1]))
        for axis in ('XYZ' if values.shape[1] == 3 else 'ST'):
            ET.SubElement(accessor, 'param', name=axis, type='float')
    vertices = ET.SubElement(mesh, 'vertices', id='vertices')
    ET.SubElement(vertices, 'input', semantic='POSITION', source='#pos')
    ET.SubElement(vertices, 'input', semantic='NORMAL', source='#normal')
    ET.SubElement(vertices, 'input', semantic='TEXTANGENT', source='#tangent', set='0')
    for material, chosen in [('glyph', triangles[:5]), ('husk', triangles[5:])]:
        primitive = ET.SubElement(mesh, 'triangles', material=material, count=str(len(chosen)))
        ET.SubElement(primitive, 'input', semantic='VERTEX', source='#vertices', offset='0')
        ET.SubElement(primitive, 'input', semantic='TEXCOORD', source='#uv', offset='1', set='0')
        ET.SubElement(primitive, 'input', semantic='TEXCOORD', source='#uv2', offset='2', set='1')
        ET.SubElement(primitive, 'p').text = ' '.join(map(str, np.repeat(chosen[..., None], 3, axis=-1).flat))
    scene = ET.SubElement(ET.SubElement(root, 'library_visual_scenes'), 'visual_scene', id='scene')
    node = ET.SubElement(scene, 'node', id='panel', name='panel')
    ET.SubElement(node, 'matrix').text = ' '.join(map(str, matrix.flat))
    ET.SubElement(node, 'instance_geometry', url='#panel-mesh')
    ET.SubElement(ET.SubElement(root, 'scene'), 'instance_visual_scene', url='#scene')
    path = tmp_path / 'source.dae'
    ET.ElementTree(root).write(path)
    loaded = sym.load_dae(path)
    part = loaded.parts[0]
    v, t, refs = sym.mesh_for_part(loaded, part)
    topology = sym.build_topology(v, t, refs)
    measurement = SimpleNamespace(
        centroid=centre, plane_normal=rotation[:, 0], initial_plane_normal=rotation[:, 0],
        max_error=0.0, rms_error=0.0, initial_rms_error=0.0,
        self_reflection_rms_error=0.0, self_reflection_max_error=0.0,
        mirror_plane_y_tilt_degrees=0.0, rigid_y_rotation_correction_degrees=0.0,
        tilt_search_applied=False,
    )
    candidate = SimpleNamespace(candidate_id=1, faces=tuple(range(5)), measurement=measurement, accepted_angle=120.0)
    result = SimpleNamespace(part=part, topology=topology, candidates=[candidate], symmetry_tolerance_metres=1e-5)
    return loaded, result, rotation, centre


def combined_topology(loaded):
    vertices, triangles, refs = [], [], []
    base = 0
    for part in loaded.parts:
        v, t, r = sym.mesh_for_part(loaded, part)
        vertices.extend(v)
        triangles.extend(t + base)
        refs.extend(r)
        base += len(v)
    v, t, refs = sym.weld_vertices(np.asarray(vertices), np.asarray(triangles), refs)
    return sym.build_topology(v, t, refs)


def indexed_topology(loaded):
    # 2026-09-21: inspect what Blender imports, without welding coincident
    # coordinates in the verifier and thereby concealing disconnected indices.
    vertices, triangles, refs = [], [], []
    base = 0
    for part in loaded.parts:
        for instance in part.instances:
            raw = sym.parse_geometry(loaded, instance.geometry_id)
            vertices.extend((raw.vertices @ part.matrix[:3, :3].T + part.matrix[:3, 3]) * loaded.unit_scale)
            triangles.extend(raw.triangles + base)
            refs.extend(sym.SourceFaceRef(0, instance.geometry_id, p, t) for p, t in raw.face_sources)
            base += len(raw.vertices)
    return sym.build_topology(np.asarray(vertices), np.asarray(triangles), refs)


@pytest.mark.parametrize('unit_scale,transformed', [(1.0, False), (0.01, True)])
def test_export_closes_cut_with_unequal_tessellation_and_preserves_attributes(tmp_path, unit_scale, transformed):
    loaded, result, rotation, centre = fixture(tmp_path, unit_scale, transformed)
    source = ET.tostring(loaded.tree.getroot())
    out = tmp_path / 'stitched.dae'
    report = sym.export_transformed_part_dae(loaded, result, out)
    assert report['stitching']['candidates'][0]['status'] == 'stitched'
    exported = sym.load_dae(out)
    topology = combined_topology(exported)
    # 2026-09-20: the outer ring is the only remaining boundary, with its five
    # authored edges. A matching segmented rim also rules out hidden T junctions.
    assert len(topology.boundary_edges) == 5
    assert not topology.nonmanifold_edges
    assert len(topology.triangles) > len(result.topology.triangles)
    assert ET.tostring(loaded.tree.getroot()) == source
    transform = sym._candidate_transform_metres(result.candidates[0])
    inverse = np.linalg.inv(transform)
    for part in exported.parts:
        rigid = '__beamxp_rigid_' in part.node_name
        for instance in part.instances:
            geometry = exported.geometries[instance.geometry_id]
            sources = {}
            for element in geometry.findall('./mesh/source'):
                accessor = element.find('./technique_common/accessor')
                sources[element.get('id')] = np.fromstring(element.find('float_array').text, sep=' ').reshape(-1, int(accessor.get('stride')))
            vertex_sources = {v.get('id'): v.find('input').get('source')[1:] for v in geometry.findall('./mesh/vertices')}
            for primitive in geometry.findall('./mesh/triangles'):
                inputs = primitive.findall('input')
                rows = np.fromstring(primitive.find('p').text, sep=' ', dtype=int).reshape(-1, len(inputs))
                channels = {(i.get('semantic'), i.get('set')): sources[vertex_sources[i.get('source')[1:]] if i.get('semantic') == 'VERTEX' else i.get('source')[1:]][rows[:, int(i.get('offset'))]] for i in inputs}
                positions = channels['VERTEX', None]
                world = (positions @ part.matrix[:3, :3].T + part.matrix[:3, 3]) * unit_scale
                original = world @ inverse[:3, :3].T + inverse[:3, 3] if rigid else world * [-1, 1, 1]
                expected_uv = ((original - centre) @ rotation)[:, :2]
                np.testing.assert_allclose(channels['TEXCOORD', '0'], expected_uv, atol=2e-8)
                np.testing.assert_allclose(channels['TEXCOORD', '1'], expected_uv * 0.2 + 0.5, atol=2e-8)
                expected_normal = (transform[:3, :3] @ rotation[:, 2] if rigid else rotation[:, 2] * [-1, 1, 1]) @ part.matrix[:3, :3]
                expected_normal /= np.linalg.norm(expected_normal)
                np.testing.assert_allclose(channels['NORMAL', None], np.tile(expected_normal, (len(rows), 1)), atol=1e-8)
                expected_tangent = np.linalg.inv(part.matrix[:3, :3]) @ (transform[:3, :3] @ rotation[:, 0] if rigid else rotation[:, 0] * [-1, 1, 1])
                expected_tangent /= np.linalg.norm(expected_tangent)
                np.testing.assert_allclose(channels['TEXTANGENT', '0'], np.tile(expected_tangent, (len(rows), 1)), atol=1e-8)


def test_open_cut_paths_and_unrelated_islands(tmp_path):
    assert _boundary_paths([(0, 1), (1, 2), (4, 5)]) == [((0, 1, 2), False), ((4, 5), False)]
    carrier = np.array([[0, 0, 0], [2, 0, 0]], float)
    rigid = np.array([[2, 0, 0], [1, 0, 0], [0, 0, 0]], float)
    _targets, cuts, shift, count = _pair_loops([0, 1], [2, 3, 4], carrier, rigid, 1, 1e-5, False)
    assert shift == 0 and count == 3
    assert len(cuts[-1, 0, 1]) == 1
    _loaded, result, *_ = fixture(tmp_path)
    result.candidates[0].faces = tuple(range(len(result.topology.triangles)))
    plan = plan_stitches(result)
    assert not plan.patches
    assert plan.report[0]['status'] == 'no shared cut boundary'


def test_unsafe_cut_is_reported_without_partial_changes(tmp_path):
    _loaded, result, *_ = fixture(tmp_path)
    result.candidates[0].measurement.centroid = [10, 0, 0]
    plan = plan_stitches(result)
    assert not plan.patches and not plan.stitched_candidates
    assert 'exceed' in plan.report[0]['status']
    with pytest.raises(ValueError, match='branched'):
        _boundary_paths([(0, 1), (0, 2), (0, 3)])


def test_production_grouping_keeps_stitched_seams_and_material_roles(tmp_path):
    from beamxp import hand_drive_core as core  # noqa: F401
    from beamxp.hand_drive_parts import build_pipeline

    loaded, result, *_ = fixture(tmp_path, 0.01, True)
    output = tmp_path / 'pieces.dae'
    sym.export_transformed_part_dae(loaded, result, output)
    pieces = sym.load_dae(output)
    node_ids = {part.node_id for part in pieces.parts}
    namespace = 'http://www.collada.org/2005/11/COLLADASchema'
    for path in (loaded.path, output):
        tree = ET.parse(path)
        for element in tree.getroot().iter():
            element.tag = f'{{{namespace}}}{element.tag}'
        tree.write(path)
    names, roles = build_pipeline._group_texture_correction_dae(loaded.path, output, node_ids, {}, ['panel'])
    assert names == ['panel']
    assert roles == {'panel__beamxp_mirrored_carrier': {'husk'}, 'panel__beamxp_rigid_001': {'glyph'}}
    grouped = sym.load_dae(loaded.path)
    assert len(grouped.parts) == 1
    assert len(grouped.parts[0].instances) == 1
    topology = indexed_topology(grouped)
    assert len(topology.boundary_edges) == 5
    assert not topology.nonmanifold_edges
    before = combined_topology(pieces)
    from scipy.spatial import cKDTree

    assert cKDTree(before.vertices).query(topology.vertices)[0].max() < 2e-7
    assert cKDTree(topology.vertices).query(before.vertices)[0].max() < 2e-7


@pytest.mark.parametrize('partial', [False, True])
def test_one_sided_cut_joins_opposite_perimeter_and_splits_long_edge(tmp_path, partial):
    loaded, result, *_ = fixture(tmp_path)
    husk = loaded.geometries['panel-mesh'].find('./mesh/triangles[@material="husk"]')
    rows = np.fromstring(husk.find('p').text, sep=' ', dtype=int).reshape(-1, 3, 3)
    # 2026-09-20: retain husk beside only the left edge. Its mirrored cut must
    # join the unshared right edge, including a halfway endpoint when partial.
    selected = rows[6:8] if partial else rows[6:10]
    husk.set('count', str(len(selected)))
    husk.find('p').text = ' '.join(map(str, selected.flat))
    loaded.geometry_cache.clear()
    v, t, refs = sym.mesh_for_part(loaded, result.part)
    result.topology = sym.build_topology(v, t, refs)
    output = tmp_path / 'one-sided.dae'
    report = sym.export_transformed_part_dae(loaded, result, output)
    record = report['stitching']['candidates'][0]
    assert record['status'] == 'stitched'
    assert record['full_perimeter_matches'] == 1
    topology = combined_topology(sym.load_dae(output))
    assert not topology.nonmanifold_edges
    for start, end in ([(0, 1)] if partial else [(-1, 0), (0, 1)]):
        a = np.linalg.norm(topology.vertices - [1, start, 0], axis=1).argmin()
        b = np.linalg.norm(topology.vertices - [1, end, 0], axis=1).argmin()
        np.testing.assert_allclose(topology.vertices[[a, b]], [[1, start, 0], [1, end, 0]], atol=1e-10)
        assert len(topology.edge_faces[tuple(sorted((a, b)))]) == 2
    for patch in plan_stitches(result).patches.values():
        np.testing.assert_allclose(patch.weights.sum(axis=-1), 1)
        assert patch.weights.min() >= 0


def test_cut_with_both_endpoints_inside_one_perimeter_edge():
    topology = SimpleNamespace(vertices=np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float))
    carrier = np.array([[1, -0.5, 0], [1, 0.5, 0]], float)
    targets, cuts, shift, _count = _pair_open_cut(
        [4, 5], carrier, [((0, 1, 2, 3), True)], topology, np.eye(4), 7, 1e-5,
    )
    assert shift == 0
    assert set(cuts) == {(7, 1, 2)}
    np.testing.assert_allclose([t for t, _point in cuts[7, 1, 2]], [0.25, 0.75])
    np.testing.assert_allclose([p for _t, p in cuts[7, 1, 2]], carrier)
    np.testing.assert_allclose([targets[7, 1], targets[7, 2]], topology.vertices[[1, 2]])


def test_welding_uses_approved_anchors_and_keeps_shared_uv_column():
    from mesh_segmentation_transform.stitch_collada import weld_stitched_geometry

    piece = ET.fromstring('''<geometry><mesh>
      <source id="pos"><float_array count="9">0 0 0 1 0 0 0 1 0</float_array>
        <technique_common><accessor count="3" stride="3"/></technique_common></source>
      <vertices id="v"><input semantic="POSITION" source="#pos"/></vertices>
      <extra><technique profile="BEAMXP_STITCH"><vertex_groups source="#pos">
        <v index="0" anchor="a"/><v index="1" anchor="b"/>
      </vertex_groups></technique></extra>
    </mesh></geometry>''')
    merged = copy.deepcopy(piece)
    mesh = merged.find('mesh')
    position = mesh.find('source')
    # 2026-09-21: the third coincident vertex is deliberately not approved for
    # joining. UVs share the original VERTEX column and must retain its indices.
    position.find('float_array').text = '0 0 0 1 0 0 0 1 0 0 0 0 1 0 0 0 1 0'
    position.find('float_array').set('count', '18')
    position.find('./technique_common/accessor').set('count', '6')
    uv = ET.fromstring('''<source id="uv"><float_array count="12">0 0 1 0 0 1 1 1 0 1 1 0</float_array>
        <technique_common><accessor count="6" stride="2"/></technique_common></source>''')
    mesh.insert(1, uv)
    original_uv = ET.tostring(uv)
    primitive = ET.SubElement(mesh, 'triangles', count='2', material='label')
    ET.SubElement(primitive, 'input', semantic='VERTEX', source='#v', offset='0')
    ET.SubElement(primitive, 'input', semantic='TEXCOORD', source='#uv', offset='0')
    ET.SubElement(primitive, 'p').text = '0 1 2 3 4 5'
    weld_stitched_geometry(merged, [piece, piece], '')
    indices = np.fromstring(primitive.find('p').text, sep=' ', dtype=int).reshape(-1, 2)
    np.testing.assert_array_equal(indices[:, 0], range(6))
    np.testing.assert_array_equal(indices[:, 1], [0, 1, 2, 0, 1, 3])
    assert position.find('./technique_common/accessor').get('count') == '4'
    assert ET.tostring(uv) == original_uv
    assert mesh.find('extra') is None
