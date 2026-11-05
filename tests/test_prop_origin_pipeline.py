"""2026-11-04: Repaired prop geometry agrees across preview and generated copies."""

import copy
import zipfile
from collections import OrderedDict
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from test_preview_payload import context, conversion_with

from beamxp import hand_drive_core as core
from beamxp import mesh_preview, prop_origin_repair
from beamxp.prop_origin_repair import repairs

PIVOT = (.3, -2.4, 2.1)
POINTS = np.array([[.29, -2.4, 2.1], [.31, -2.4, 2.1], [.3, -2.4, 2.12]])


def prop_context(tmp_path):
    ctx = context(tmp_path)
    dae = f'''<COLLADA xmlns="{core.NS['c']}">
      <asset><unit meter="1"/></asset>
      <library_materials><material id="paint" name="paint"/></library_materials>
      <library_geometries><geometry id="shape"><mesh>
        <source id="positions"><float_array id="positions-array" count="9">{' '.join(map(str, POINTS.ravel()))}</float_array>
          <technique_common><accessor source="#positions-array" count="3" stride="3">
            <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
          </accessor></technique_common></source>
        <vertices id="vertices"><input semantic="POSITION" source="#positions"/></vertices>
        <triangles count="1" material="paint"><input semantic="VERTEX" source="#vertices" offset="0"/><p>0 1 2</p></triangles>
      </mesh></geometry></library_geometries>
      <library_visual_scenes><visual_scene id="Scene"><node id="mesh_L" name="mesh_L">
        <matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix>
        <instance_geometry url="#shape"><bind_material><technique_common>
          <instance_material symbol="paint" target="#paint"/>
        </technique_common></bind_material></instance_geometry>
      </node></visual_scene></library_visual_scenes>
      <scene><instance_visual_scene url="#Scene"/></scene>
    </COLLADA>'''
    with zipfile.ZipFile(ctx.source_zip, 'w') as archive:
        archive.writestr('vehicle.dae', dae)
    body = '''"panel_L": {"slotType":"panel_L",
      "nodes":[["id","posX","posY","posZ"],["a",0,0,0],["b",1,0,0],["c",0,1,0]],
      "props":[["func","mesh","idRef:","idX:","idY:","baseRotation","rotation","translation","min","max","offset","multiplier"],
        ["rpm","mesh_L","a","b","c",{},{},{},0,1,0,1,
          {"baseTranslationGlobal":{"x":0.3,"y":-2.4,"z":2.1},"baseRotationGlobal":{"x":0,"y":0,"z":0}}]]
    }'''
    ctx.part_body_index = {**ctx.part_body_index, 'panel_L': (body, 'controls.jbeam')}
    ctx.mesh_pivots['mesh_L'] = (0, 0, 0)
    return ctx


@pytest.mark.parametrize('build_mode', [core.BUILD_OFF, core.BUILD_ORIGINAL, core.BUILD_CONVERTED])
@pytest.mark.parametrize('automatic', [False, True])
def test_source_origin_is_correct_in_both_views_without_movement(tmp_path, monkeypatch, build_mode, automatic):
    ctx = prop_context(tmp_path)
    conversion = conversion_with({} if automatic else {'mesh_L': {'propOriginRepair': True}})
    if automatic:
        monkeypatch.setattr(prop_origin_repair, 'automatic_repairs', lambda *_: {'mesh_L': PIVOT})
    core.set_variant_build_mode(conversion['variants']['trim'], build_mode)
    saved_parts = copy.deepcopy(conversion['parts'])
    payload = core.full_vehicle_preview_payload(ctx, conversion, 'trim', tmp_path/'preview')
    payload['instances'] = [item for item in payload['instances'] if item['mesh'] == 'mesh_L']
    payload['trigger_boxes'] = []
    scene = mesh_preview.build_scene(payload)
    np.testing.assert_allclose(scene.verts_stock, POINTS, atol=1e-6)
    np.testing.assert_allclose(scene.verts_converted, POINTS, atol=1e-6)
    assert conversion['parts'] == saved_parts
    assert core.variant_build_mode(conversion['variants']['trim']) == build_mode


def test_warm_texture_reuse_rebuilds_both_repaired_view_buffers(tmp_path, monkeypatch):
    from beamxp import corrected_preview, preview_reuse
    from beamxp.core.work_cache import WorkCache
    from beamxp.texture_preparation import TextureSource

    ctx = prop_context(tmp_path)
    conversion = conversion_with({'mesh_L': {'mode': core.MODE_MIRROR}})

    def scene_for_current_settings():
        payload = core.full_vehicle_preview_payload(ctx, conversion, 'trim', tmp_path/'preview')
        payload['instances'] = [item for item in payload['instances'] if item['mesh'] == 'mesh_L']
        payload['trigger_boxes'] = []
        scene = mesh_preview.build_scene(payload)
        scene.texture_payload = payload
        scene.texture_sources = (TextureSource(str(ctx.source_zip), 'vehicle.dae', ('mesh_L',), ('mesh_L',)),)
        scene.texture_uv_scope = {}
        return scene

    old_scene = scene_for_current_settings()
    np.testing.assert_allclose(old_scene.verts_stock, POINTS+PIVOT, atol=1e-6)
    prepared = {'errors': (), 'render_materials': (), 'pending': False}
    jobs = corrected_preview.request_jobs(old_scene)
    # 2026-11-04: A completed correction may find no glyphs; the cached
    # material result still goes through apply_corrections and rebuild_scene.
    bundles = [{'source': job['source'], 'maps': [], 'geometry': []} for job in jobs]
    monkeypatch.setattr(preview_reuse, '_READY', None)
    monkeypatch.setattr(preview_reuse, '_HISTORY', OrderedDict())
    cache = WorkCache(tmp_path/'metadata', max_bytes=1024**2)
    monkeypatch.setattr(preview_reuse, 'metadata_cache', lambda: cache)
    preview_reuse.remember_preview(ctx, old_scene, preview_reuse.archive_stamps([ctx.source_zip]),
                                  prepared, prepared, jobs, bundles)
    conversion['parts']['mesh_L']['propOriginRepair'] = True
    current = scene_for_current_settings()
    assert preview_reuse.ready_preview(ctx, current) is not None
    reused = preview_reuse.reuse_textured_scene(ctx, current)
    assert reused is not current
    np.testing.assert_allclose(reused.verts_stock, POINTS, atol=1e-6)
    np.testing.assert_allclose(reused.verts_converted, POINTS*[-1, 1, 1], atol=1e-6)
    assert reused.prepared_texture_result == prepared


@pytest.mark.parametrize('mode', [core.MODE_SKIP, core.MODE_TRANSLATE, core.MODE_MIRROR])
def test_preview_and_export_use_same_repair_before_handed_transform(tmp_path, mode):
    ctx = prop_context(tmp_path)
    settings = {'mode': mode, 'propOriginRepair': True, 'translateOffset': .581,
                'translateOffsetY': .02, 'translateOffsetZ': -.03}
    conversion = conversion_with({'mesh_L': settings})
    source_bytes = ctx.source_zip.read_bytes()
    payload = core.full_vehicle_preview_payload(ctx, conversion, 'trim', tmp_path/'preview')
    payload['instances'] = [item for item in payload['instances'] if item['mesh'] == 'mesh_L']
    payload['trigger_boxes'] = []
    scene = mesh_preview.build_scene(payload)
    expected = POINTS.copy()
    if mode == core.MODE_MIRROR:
        expected[:, 0] *= -1
    if mode != core.MODE_SKIP:
        expected += [-.581, .02, -.03]
    np.testing.assert_allclose(scene.verts_converted, expected, atol=1e-6)
    np.testing.assert_allclose(scene.verts_stock, POINTS, atol=1e-6)

    output = tmp_path/'output'
    vehicle = output/'vehicles/acme'
    vehicle.mkdir(parents=True)
    nodes = {'a': (0, 0, 0), 'b': (1, 0, 0), 'c': (0, 1, 0)}
    specs = []
    bake = core.SharedBakeContext(ctx, 'trim', core.HAND_RHD, 'panel_L', {'mesh_L': mode}, {},
                                 {'mesh_L': .581}, specs,
                                 translation_offsets={'mesh_L': (0, .02, -.03)} if mode != core.MODE_SKIP else {})
    action = {} if mode == core.MODE_SKIP else {'mesh_L': ('mirror' if mode == core.MODE_MIRROR else 'translate', -.581)}
    array = core.part_named_array_for_context(ctx, 'panel_L', 'props')
    rewritten = core.rewrite_prop_meshes_with_globals(array, {'mesh_L': 'mesh_L_xp_rhd'}, {}, action,
                                                     nodes, shared_bake=bake, mesh_pivots=ctx.mesh_pivots)
    (vehicle/'generated.jbeam').write_text('"generated":{"props":'+rewritten+'}', encoding='utf-8')
    paths = core.generate_daes(ctx, output, vehicle, {'mesh_L': mode}, {}, {core.HAND_RHD},
                               {'mesh_L': .581}, {'mesh_L'}, set(), set(), specs,
                               origin_repairs=repairs(core, ctx, conversion))
    row = next(row for row in core.iter_active_top_level_rows(rewritten) if core.prop_row_mesh(row))
    mesh = core.prop_row_mesh(row)
    tree = ET.parse(paths[0])
    obj = core.list_dae_objects_for_path(paths[0])[mesh]
    pivot = (obj.x, obj.y, obj.z)
    rotation, _ = core.prop_rest_rotation_override(row, nodes)
    matrix = core.matrix4_flat(core.prop_row_world_matrix(row, nodes, pivot, (), rotation))
    exported = mesh_preview.build_scene({'dae_files': [{'path': str(paths[0])}], 'instances': [
        {'dae': 0, 'node': mesh, 'mesh': mesh, 'kind': 'prop', 'matrix': matrix, 'stock_matrix': matrix}]})
    np.testing.assert_allclose(exported.verts_converted, expected, atol=1e-6)
    assert ctx.source_zip.read_bytes() == source_bytes

    # 2026-11-04: The texture integration path for props changes bindings only.
    before = ET.tostring(tree.getroot().find('c:library_geometries', core.NS))
    matrices = [node.find('c:matrix', core.NS).text for node in tree.getroot().findall('.//c:node', core.NS)]
    namespace = core.integrate_texture_correction_artifacts.__globals__
    namespace['_retarget_texture_correction_generated_nodes'](paths[0], paths[0], {mesh}, {'paint': 'paint_fixed'})
    retargeted = ET.parse(paths[0])
    geometries = copy.deepcopy(retargeted.getroot().find('c:library_geometries', core.NS))
    for primitive in geometries.findall('.//c:triangles', core.NS):
        primitive.set('material', 'paint')
    assert ET.tostring(geometries) == before
    assert [node.find('c:matrix', core.NS).text for node in retargeted.getroot().findall('.//c:node', core.NS)] == matrices


def test_repair_does_not_change_another_alias_of_same_dae_node(tmp_path):
    ctx = prop_context(tmp_path)
    ctx.objects['alias'] = ctx.objects['mesh_L']
    output = tmp_path/'output'
    vehicle = output/'vehicles/acme'
    vehicle.mkdir(parents=True)
    (vehicle/'generated.jbeam').write_text('''"part":{"props":[
        ["func","mesh"],["rpm","mesh_L_xp_rhd"],["rpm","alias_xp_rhd"]]}''', encoding='utf-8')
    paths = core.generate_daes(ctx, output, vehicle, {'mesh_L': core.MODE_SKIP, 'alias': core.MODE_SKIP},
                               {}, {core.HAND_RHD}, {}, set(), set(), set(), [],
                               origin_repairs={'mesh_L': PIVOT})
    root = ET.parse(paths[0]).getroot()
    geometries = {geom.get('id'): geom for geom in root.findall('c:library_geometries/c:geometry', core.NS)}
    for mesh, expected_pivot, expected_local in [('mesh_L', PIVOT, POINTS-PIVOT), ('alias', (0, 0, 0), POINTS)]:
        node = core.find_dae_node(root, mesh+'_xp_rhd')
        matrix = np.array(core.transform_helpers.parse_matrix(node.find('c:matrix', core.NS).text))
        np.testing.assert_allclose(matrix[:3, 3], expected_pivot)
        geometry = geometries[node.find('c:instance_geometry', core.NS).get('url')[1:]]
        positions = core.transform_helpers.source_xyz_array(geometry.find('c:mesh/c:source', core.NS))
        np.testing.assert_allclose(positions, expected_local, atol=1e-9)
