"""2026-11-18: Optional common meshes need no explicit identity matrix."""

import zipfile
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.core import dae
from beamxp.inactive_parts import inventory


def mesh_document(unit=1):
    return f'''<COLLADA xmlns="{core.NS['c']}">
      <asset><unit meter="{unit}"/></asset>
      <library_geometries><geometry id="g"><mesh>
        <source id="positions"><float_array id="p" count="9">10 0 0 20 0 0 10 10 0</float_array>
          <technique_common><accessor source="#p" count="3" stride="3">
            <param name="X"/><param name="Y"/><param name="Z"/>
          </accessor></technique_common></source>
        <vertices id="v"><input semantic="POSITION" source="#positions"/></vertices>
        <triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
      </mesh></geometry></library_geometries>
      <library_visual_scenes><visual_scene id="scene"><node id="group">
        <node id="node-accessory" name="accessory"><instance_geometry url="#g"/></node>
        <node id="unusable"><instance_geometry url="#g"/></node>
        <node id="unused_art"><instance_geometry url="#g"/></node>
      </node></visual_scene></library_visual_scenes>
    </COLLADA>'''


@pytest.mark.parametrize('unit', [1, .01])
def test_identity_geometry_is_discovered_sampled_and_triangulated_without_mutation(unit):
    tree = ET.ElementTree(ET.fromstring(mesh_document(unit)))
    before = ET.tostring(tree.getroot())
    objects = dae.dae_objects_from_tree(tree, 'shared.DAE')
    preview = dae.preview_data_from_tree(tree)
    surfaces = dae.surface_triangles_from_tree(tree)
    assert objects['accessory'] is objects['node-accessory']
    assert (objects['accessory'].x, objects['accessory'].y, objects['accessory'].z) == (0, 0, 0)
    points = np.array([[10, 0, 0], [20, 0, 0], [10, 10, 0]]) * unit
    np.testing.assert_allclose(surfaces['accessory'][0], points)
    np.testing.assert_allclose(preview['accessory']['sample_points'], points)
    assert 'group' not in objects and 'group' not in surfaces and 'group' not in preview
    assert ET.tostring(tree.getroot()) == before


def test_non_identity_transform_is_not_silently_discarded():
    root = ET.fromstring(mesh_document())
    node = dae.find_dae_node(root, 'accessory')
    ET.SubElement(node, f"{{{core.NS['c']}}}translate").text = '1 2 3'
    assert dae.ensure_dae_node_matrix(node) is None
    assert node.find('c:matrix', core.NS) is None


@pytest.fixture
def optional_context(tmp_path):
    shared = tmp_path / 'common.zip'
    with zipfile.ZipFile(shared, 'w') as archive:
        archive.writestr('vehicles/common/accessory.DAE', mesh_document())
    objects, previews, paths = dae.load_common_dae_objects(
        [shared], {'accessory', 'unusable'}, {})
    source = tmp_path / 'car.zip'
    with zipfile.ZipFile(source, 'w') as archive:
        archive.writestr('vehicles/car/base.pc', '{"mainPartName":"car","parts":{}}')
    parts = {
        'car': ('''"car":{"slotType":"main","slots":[["type","default","description"],
                ["optional","","Option"]]}''', 'car.jbeam'),
        'option': ('''"option":{"slotType":"optional","flexbodies":
                   [["mesh","[group]:"],["accessory",[]]]}''', 'option.jbeam'),
        'orphan': ('''"orphan":{"slotType":"not_fittable","props":
                   [["func","mesh"],["rpm","unusable"]]}''', 'orphan.jbeam'),
    }
    return core.VehicleContext(
        source_zip=source, vehicle_id='car', vehicle_path='vehicles/car', dae_paths=paths,
        variants={'base': core.VariantInfo('base', 'vehicles/car/base.pc', None, 'Base')},
        objects=objects, preview_by_id=previews, jbeam_texts={}, node_positions={},
        project_dir=tmp_path, part_body_index=parts,
    )


def test_common_identity_mesh_reaches_inactive_only_through_a_compatible_slot(optional_context):
    assert set(optional_context.objects) == {'accessory', 'unusable'}
    assert inventory(core, optional_context)['meshes'] == ('accessory',)


@pytest.mark.parametrize('baked', [False, True])
@pytest.mark.parametrize('mode', [core.MODE_TRANSLATE, core.MODE_MIRROR])
def test_generated_mesh_applies_transform_to_an_implicit_identity(optional_context, tmp_path, mode, baked):
    ctx = optional_context
    source = ctx.objects['accessory'].dae_source_zip
    before = source.read_bytes()
    output = tmp_path / 'export'
    vehicle = output / 'vehicles/car'
    vehicle.mkdir(parents=True)
    name = core.generated_mesh_name('accessory', core.HAND_RHD)
    specs = [core.BakedMeshSpec('accessory', 'accessory', name, core.HAND_RHD,
                              mode, np.eye(4).tolist(), True)] if baked else []
    paths = core.generate_daes(
        ctx, output, vehicle, {} if baked else {'accessory': mode}, {}, {core.HAND_RHD},
        {'accessory': 2.5}, set(), {'accessory'}, set(), specs,
    )
    tree = ET.parse(paths[0])
    points = dae.surface_triangles_from_tree(tree)[name][0]
    expected = np.array([[10., 0, 0], [20, 0, 0], [10, 10, 0]])
    if mode == core.MODE_MIRROR:
        expected[:, 0] *= -1
        expected = expected[::-1]
        if baked:
            expected[:, 0] -= 2.5
    else:
        expected[:, 0] -= 2.5
    np.testing.assert_allclose(points, expected)
    assert source.read_bytes() == before
