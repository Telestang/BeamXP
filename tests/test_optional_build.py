"""2026-11-19: Configured optional meshes reach the real exported part tree."""

import json
import zipfile
from dataclasses import replace
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from test_dae_implicit_identity import mesh_document
from test_dae_implicit_identity import optional_context as _optional_context

from beamxp import hand_drive_core as core
from beamxp.build_preparation import prepare_build_inputs
from beamxp.core import dae
from beamxp.optional_build import candidates, equipped_part

optional_context = _optional_context


def test_export_mirrors_fitted_pose_from_another_part_in_each_trim(optional_context, tmp_path):
    ctx = optional_context
    ctx.part_body_index["car"] = ('''"car":{"slotType":"main","slots":[["type","default","description"],
        ["frame","frame_a","Frame"],["optional","option","Accessory"]]}''', "car.jbeam")
    ctx.part_body_index["option"] = ('''"option":{"slotType":"optional","flexbodies":[
        // [optional accessory]
        ["mesh","[group]:","nonFlexMaterials"],["accessory",[]]]}''', "option.jbeam")
    for part, x in (("frame_a", .25), ("frame_b", -.45)):
        ctx.part_body_index[part] = (json.dumps({part: {"slotType": "frame", "flexbodies": [
            ["mesh", "[group]:", "nonFlexMaterials"], {"pos": {"x": x, "y": .5, "z": 1}}]}})[1:-1], "frame.jbeam")
    ctx.variants["second"] = replace(ctx.variants["base"], name="second", pc_path="vehicles/car/second.pc")
    ctx.pc_cache[ctx.variants["second"].pc_path] = {"mainPartName": "car", "parts": {"frame": "frame_b"}}
    conversion = recipe()
    conversion["variants"]["second"] = dict(conversion["variants"]["base"])
    conversion["fixJbeamStructures"] = False
    inputs = prepare_build_inputs(core, ctx, conversion)
    output = tmp_path / "generated"
    output.mkdir()
    core.write_generated_jbeam_and_configs(
        ctx, output, conversion, inputs.object_modes, {}, {}, inputs.variant_targets, {},
        set(), set(), set(), set(), set(), set(), [])
    generated = {p.name: p.read_text(encoding="utf-8-sig") for p in (output / "jbeam").glob("*.jbeam")}
    index = {**ctx.part_body_index, **core.build_part_body_index(generated)}
    for trim, x in (("base", -.25), ("second", .45)):
        pc = json.loads((output / f"{trim}_rhd.pc").read_text(encoding="utf-8-sig"))
        selected = core.resolve_selected_parts(pc, generated, vehicle_id="car", part_body_index=index)
        fitted = []
        for instance in core.selected_part_instances(selected):
            part = instance["part_id"]
            section = core.transform_helpers.extract_named_array(index[part][0], "flexbodies")
            if section:
                for row in core.iter_resolved_rows(section, core.part_instance_variable_scope(selected, instance)):
                    if (core.flexbody_row_mesh(row) or "").startswith("accessory_xp_rhd"):
                        fitted.append(json.loads(row))
        row, = fitted
        # 2026-12-03: tableSchema only consumes the fourth cell as options.
        assert row[3]["pos"] == {"x": x, "y": .5, "z": 1}


def recipe():
    return {"variants": {"base": {"build": core.BUILD_CONVERTED, "sourceHandOverride": core.HAND_LHD}},
            "parts": {"accessory": {"mode": core.MODE_MIRROR, "textureCorrection": True},
                      "unusable": {"mode": core.MODE_MIRROR, "textureCorrection": True}}}


def fitted_context(ctx):
    parts = dict(ctx.part_body_index)
    parts['car'] = ('''"car":{"slotType":"main","slots2":[
        ["name","allowTypes","denyTypes","default","description"],
        ["mount",["mount"],[],"mount","Mount"]]}''', 'car.jbeam')
    parts['mount'] = ('''"mount":{"slotType":"mount","slots2":[
        ["name","allowTypes","denyTypes","default","description"],
        ["option_slot",["optional"],["excluded"],"","Option",
         {"nodeMove1":{"x":0.92,"y":-3.1,"z":2.38},"nodeRotate2":{"x":12,"y":0,"z":10}}]]}''', 'mount.jbeam')
    parts['option'] = ('''"option":{"slotType":"optional","information":{"name":"Accessory"},
        "flexbodies":[["mesh","[group]:","nonFlexMaterials"],["accessory",[],[],{"pos":{"x":0,"y":0,"z":0}}]]}''', 'option.jbeam')
    parts['denied'] = ('''"denied":{"slotType":["optional","excluded"],"flexbodies":
        [["mesh","[group]:"],["unusable",[]]]}''', 'denied.jbeam')
    ctx.part_body_index = parts
    return ctx


def test_scope_keeps_optional_texture_settings_and_rejects_incompatible_parts(optional_context):
    ctx = fitted_context(optional_context)
    conversion = recipe()
    before = json.dumps(core.load_context_pc(ctx, ctx.variants['base'].pc_path), sort_keys=True)
    inputs = prepare_build_inputs(core, ctx, conversion)
    assert inputs.object_modes == {'accessory': core.MODE_MIRROR}
    assert inputs.texture_correction_source_ids == {'accessory'}
    assert inputs.flexbody_meshes == {'accessory'}
    selected = core.selected_parts_for_config(ctx, 'base')
    assert 'option' not in selected['parts']
    assert candidates(core, ctx, selected, inputs.object_modes) == {'option'}
    assert not candidates(core, ctx, selected, inputs.object_modes, {'mount'})
    assert not candidates(core, ctx, selected, {})
    assert json.dumps(core.load_context_pc(ctx, ctx.variants['base'].pc_path), sort_keys=True) == before


def test_build_worker_reuses_saved_roles_only_for_source_meshes(optional_context, monkeypatch):
    ctx = fitted_context(optional_context)
    ctx.variants["second"] = replace(ctx.variants["base"], name="second")
    conversion = recipe()
    conversion["variants"]["second"] = dict(conversion["variants"]["base"])
    names = tuple(ctx.variants)
    known = {name: core.mesh_roles_for_config(ctx, name) for name in names}
    core.save_cached_mesh_roles(ctx, known)
    ctx.mesh_roles_cache.clear()

    read_roles = core.selected_mesh_roles
    def checked(context, configs):
        assert all((name in context.mesh_roles_cache) == (not hasattr(context, "_instance_mesh_sources"))
                   for name in configs)
        return read_roles(context, configs)

    monkeypatch.setattr(core, "selected_mesh_roles", checked)
    expected = prepare_build_inputs(core, ctx, conversion, resolve_fallback=False)
    ctx._instance_mesh_sources = {}
    ctx.mesh_roles_cache.clear()
    projected = prepare_build_inputs(core, ctx, conversion, resolve_fallback=False)
    assert projected.texture_correction_source_ids == expected.texture_correction_source_ids == {"accessory"}


@pytest.mark.parametrize('unit', [1, .01])
def test_optional_clone_and_geometry_match_equipped_mirrored_preview(optional_context, tmp_path, unit):
    ctx = fitted_context(optional_context)
    source_obj = ctx.objects['accessory']
    with zipfile.ZipFile(source_obj.dae_source_zip, 'w') as archive:
        archive.writestr(source_obj.dae_path, mesh_document(unit))
    conversion = recipe()
    inputs = prepare_build_inputs(core, ctx, conversion)
    output = tmp_path / 'export'
    vehicle = output / 'vehicles/car'
    vehicle.mkdir(parents=True)
    bakes = []
    core.write_generated_jbeam_and_configs(
        ctx, vehicle, conversion, inputs.object_modes, {}, {}, {'base': core.HAND_RHD}, {},
        set(), set(), set(), set(), set(), set(), bakes)
    docs = core.parse_beamng_json((vehicle / 'jbeam/handdrive_visual_conversion.jbeam').read_text(), label='output')
    assert 'option_xp_rhd' in docs and 'denied_xp_rhd' not in docs
    clone = docs['option_xp_rhd']
    assert len(clone['flexbodies'][1]) == len(clone['flexbodies'][0]) + 1
    assert {'pos', 'rot'} <= clone['flexbodies'][1][-1].keys()
    from beamxp.conversion_family import dependency_type
    assert clone['slotType'] == dependency_type('car', core.HAND_RHD, 'option')
    assert clone['information']['name'] == 'Accessory'
    assert docs['mount_xp_rhd']['slotType'] == 'mount'
    pc = json.loads((vehicle / 'base_rhd.pc').read_text())
    assert 'option_xp_rhd' not in pc['parts'].values()
    selected = core.selected_parts_for_config(ctx, 'base')
    inherited, _ = equipped_part(core, ctx, 'base', 'option')
    assert len(inherited) > 0
    assert len(bakes) == 1 and not bakes[0].bake_transform_into_dae
    row = core.part_named_array_for_context(ctx, 'option', 'flexbodies')
    source_row = next(r for r in core.iter_active_top_level_rows(row) if core.flexbody_row_mesh(r) == 'accessory')
    placement = np.array(core.flexbody_row_source_matrix(source_row, inherited))
    source_obj = ctx.objects['accessory']
    source = dae.surface_triangles_from_tree(dae.parse_dae(source_obj.dae_source_zip, source_obj.dae_path))['accessory']
    paths = core.generate_daes(ctx, output, vehicle, inputs.object_modes, {}, {core.HAND_RHD}, {},
                               set(), set(), set(), bakes)
    surfaces = {name: points for path in paths for name, points in dae.surface_triangles_from_tree(ET.parse(path)).items()}
    emitted_mesh = clone['flexbodies'][1][0]
    assert emitted_mesh in surfaces

    target = np.array(core.flexbody_row_source_matrix(json.dumps(clone['flexbodies'][1]), inherited))
    actual = surfaces[emitted_mesh] @ target[:3, :3].T + target[:3, 3]
    expected = (source[:, ::-1] @ placement[:3, :3].T + placement[:3, 3]) * [-1, 1, 1]
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    # 2026-11-19: Pin the native engine-validated representation as well as
    # its mathematical result: no mounting offset in the COLLADA node origin.
    emitted_node = dae.find_dae_node(ET.parse(paths[0]).getroot(), emitted_mesh)
    np.testing.assert_allclose(core.transform_helpers.parse_matrix(emitted_node.find('c:matrix', core.NS).text),
                               np.eye(4), atol=1e-8)
    np.testing.assert_allclose(target[:3, 3], [-.92, -3.1, 2.38], atol=1e-6)
    assert 'option' not in selected['parts']


def test_reachability_invalidates_when_the_source_graph_changes(optional_context):
    ctx = fitted_context(optional_context)
    selected = core.selected_parts_for_config(ctx, 'base')
    assert candidates(core, ctx, selected, {'accessory': core.MODE_MIRROR}) == {'option'}
    ctx.part_body_index = {**ctx.part_body_index, 'option': ('"option":{"slotType":"unreachable"}', 'option.jbeam')}
    assert not candidates(core, ctx, selected, {'accessory': core.MODE_MIRROR})


def test_optional_follow_binds_to_the_dashboard_when_equipped(optional_context, tmp_path):
    from test_trigger_follow import NODES, table

    ctx = optional_context
    triggers = table('sphere')
    triggers[1][-1]['mesh'] = 'accessory'
    triggers[1][triggers[0].index('rotation')]['x'] = '$switchAngle'
    dashboard = {'slotType': 'optional', 'nodes': [['id', 'posX', 'posY', 'posZ'],
                 *[[name, *point] for name, point in NODES.items()]],
                 'variables': [['name', 'type', 'default', 'min', 'max'], ['$switchAngle', 'range', 7, 0, 20]],
                 'flexbodies': [['mesh', '[group]:'], ['accessory', []]], 'triggers2': triggers}
    body = json.dumps({'option': dashboard})[1:-1]
    ctx.part_body_index['option'] = (body, 'option.jbeam')
    conversion = recipe()
    core.set_trigger_mode(conversion, 'switch', core.authored_trigger_positions(body, NODES)['switch'],
                          core.MODE_FOLLOW)
    inputs = prepare_build_inputs(core, ctx, conversion)
    core.write_generated_jbeam_and_configs(
        ctx, tmp_path, conversion, inputs.object_modes, {}, {}, {'base': core.HAND_RHD}, {},
        set(), set(), set(), set(), set(), set(), [])
    parts = core.parse_beamng_json((tmp_path / 'jbeam/handdrive_visual_conversion.jbeam').read_text(), label='output')
    [switch] = core.iter_jbeam_table_rows(json.dumps(parts['option_xp_rhd']['triggers2']))
    assert switch['beamxpFollow']['host'] == 'accessory'
    assert switch['beamxpFollow']['rotation'][0] == 7
    assert switch['baseTranslationGlobal']['x'] == pytest.approx(-1.2)
    pc = json.loads((tmp_path / 'base_rhd.pc').read_text())
    assert 'option_xp_rhd' not in pc['parts'].values()


@pytest.mark.parametrize('slot_rotation,row_rotation', [
    ((12, 0, 10), (0, 0, 0)), ((12, -24, 36), (5, 21, -9)),
    ((-31, 42, -15), (70, -26, 80)), ((90, 0, 0), (0, 0, 0)),
    ((-90, 0, 0), (0, 0, 0)),
])
def test_mirrored_slot_frame_matches_engine_rotation(slot_rotation, row_rotation):
    from scipy.spatial.transform import Rotation
    from test_seat_occupants import (
        lua_quat_mul,
        lua_quat_to_euler,
        lua_set_rotate,
        node_quat,
    )

    row = json.dumps(['accessory', [], [], {'pos': {'x': .15, 'y': .08, 'z': -.03},
                                          'rot': dict(zip('xyz', row_rotation)),
                                          'scale': {'x': 2, 'y': .75, 'z': 1.2}}])
    inherited = [json.dumps({'nodeMove1': {'x': .92, 'y': -3.1, 'z': 2.38},
                            'nodeRotate2': dict(zip('xyz', slot_rotation))})]
    rewritten = core.transform_flexbody_row(row, 'mirror', -.05, inherited)
    emitted = json.loads(rewritten)[-1]

    def engine_rotation(angles):
        radians = lua_quat_to_euler(lua_quat_mul(node_quat(slot_rotation), node_quat(angles)))
        x, y, z = -np.degrees(radians)
        return Rotation.from_euler('zxy', [z, x, y], degrees=True).as_matrix()

    mirror = np.diag([-1., 1, 1])
    np.testing.assert_allclose(engine_rotation(tuple(emitted['rot'][axis] for axis in 'xyz')),
                               mirror @ engine_rotation(row_rotation) @ mirror, atol=2e-7)
    expected = (np.array(lua_set_rotate(node_quat(slot_rotation), (.15, .08, -.03)))
                + [.92, -3.1, 2.38]) * [-1, 1, 1] + [-.05, 0, 0]
    actual = np.array(lua_set_rotate(node_quat(slot_rotation), tuple(emitted['pos'][axis] for axis in 'xyz')))
    np.testing.assert_allclose(actual + [.92, -3.1, 2.38], expected, atol=2e-6)
    assert emitted['scale'] == {'x': 2, 'y': .75, 'z': 1.2}


def test_optional_fitment_is_cancellable(optional_context):
    ctx = fitted_context(optional_context)

    def stop():
        raise InterruptedError('cancelled')

    with pytest.raises(InterruptedError):
        equipped_part(core, ctx, 'base', 'option', stop)


def test_optional_placement_resolves_inherited_variables(optional_context):
    ctx = fitted_context(optional_context)
    body, name = ctx.part_body_index['mount']
    body = body.replace('"nodeMove1":', '"variables":{"$mountX":0.92},"nodeMove1":')
    body = body.replace('"x":.92', '"x":"$mountX"')
    ctx.part_body_index = {**ctx.part_body_index, 'mount': (body, name)}
    options, _ = equipped_part(core, ctx, 'base', 'option')
    assert any('nodeMove1' in option and '.92' in option for option in options)
    assert all('"x":"$mountX"' not in option for option in options)


def test_part_equipped_by_another_output_keeps_its_selected_generation(optional_context):
    from beamxp.optional_build import converted_parts

    ctx = fitted_context(optional_context)
    ctx.variants['equipped'] = replace(ctx.variants['base'], name='equipped', pc_path='equipped.pc')
    ctx.pc_cache['equipped.pc'] = {'mainPartName': 'car', 'parts': {'option_slot': 'option'}}
    conversion = recipe()
    conversion['variants']['equipped'] = dict(conversion['variants']['base'])
    handled = converted_parts(core, ctx, conversion)
    assert 'option' in handled
    selected = core.selected_parts_for_config(ctx, 'base')
    assert not candidates(core, ctx, selected, {'accessory': core.MODE_MIRROR}, handled_parts=handled)


def test_relocation_does_not_cover_the_original_slot_counterpart(optional_context):
    from beamxp.hand_drive_parts.generation import _generated_clone_plan
    from beamxp.optional_build import converted_parts

    ctx = fitted_context(optional_context)
    ctx.pc_cache[ctx.variants['base'].pc_path] = {'mainPartName': 'car', 'parts': {'option_slot': 'option'}}
    conversion = recipe()
    selected = core.selected_parts_for_config(ctx, 'base')
    assert 'option' in selected['parts']
    plans = {'base': {'sourceParts': ['option'], 'relocations': [{'partId': 'option', 'slotId': 'other'}]}}
    handled = converted_parts(core, ctx, conversion, slot_pair_plans=plans)
    assert 'option' not in handled
    optional = candidates(core, ctx, selected, {'accessory': core.MODE_MIRROR}, {'option'},
                          handled_parts=handled, relocated_parts={'option'})
    assert optional == {'option'}
    clones = _generated_clone_plan(ctx, selected, core.HAND_RHD, 'base',
        {'accessory': core.MODE_MIRROR}, {}, {'option'}, conversion=conversion, optional_parts=optional)
    assert clones['option'] == 'option_xp_rhd'
    fitted_options, _ = equipped_part(core, ctx, 'base', 'option')
    assert any('nodeMove1' in option for option in fitted_options)
    ctx.variants['ordinary'] = replace(ctx.variants['base'], name='ordinary')
    conversion['variants']['ordinary'] = dict(conversion['variants']['base'])
    handled = converted_parts(core, ctx, conversion, slot_pair_plans=plans)
    assert 'option' in handled
    assert not candidates(core, ctx, selected, {'accessory': core.MODE_MIRROR}, {'option'},
                          handled_parts=handled, relocated_parts={'option'})


@pytest.mark.parametrize('source_unit,target_unit', [(1, .01), (.01, .01), (.01, 1)])
def test_corrected_common_geometry_keeps_units_and_baked_placement(tmp_path, source_unit, target_unit):
    from beamxp.hand_drive_parts import build_pipeline

    source, target = tmp_path / 'corrected.dae', tmp_path / 'target.dae'
    source.write_text(mesh_document(source_unit))
    tree = ET.ElementTree(ET.fromstring(mesh_document(target_unit)))
    scene = tree.getroot().find('c:library_visual_scenes/c:visual_scene', core.NS)
    group = scene[0]
    scene.remove(group)
    scene.extend(list(group))
    tree.write(target)
    placement = core.translation_matrix((-1.84, .2, -.1))
    build_pipeline._group_texture_correction_dae(
        target, source, {'node-accessory'}, {}, ['corrected'], copies={'node-accessory': placement})
    before = dae.surface_triangles_from_tree(ET.parse(source))['accessory']
    after = dae.surface_triangles_from_tree(ET.parse(target))
    np.testing.assert_allclose(after['corrected'], before, atol=1e-6)
    np.testing.assert_allclose(after['node-accessory'], before + [-1.84, .2, -.1], atol=1e-6)


@pytest.mark.parametrize('metadata_name', [False, True])
def test_correction_node_id_resolves_to_configured_name_and_drawn_copy(optional_context, tmp_path, metadata_name):
    ctx = optional_context
    output = tmp_path / 'out'
    vehicle = output / 'vehicles/car'
    vehicle.mkdir(parents=True)
    member = ctx.objects['accessory'].dae_path
    target = core.generated_dae_output_path(output, vehicle, ctx, member)
    copy_name = 'accessory_xp_rhd__copy'
    target.parent.mkdir(parents=True, exist_ok=True)
    tree = ET.ElementTree(ET.fromstring(mesh_document()))
    scene = tree.getroot().find('c:library_visual_scenes/c:visual_scene', core.NS)
    node = dae.find_dae_node(tree.getroot(), 'accessory')
    node.set('id', copy_name)
    node.set('name', copy_name)
    scene.clear()
    scene.append(node)
    tree.write(target)
    artifacts = tmp_path / 'correction'
    artifacts.mkdir()
    corrected = artifacts / 'corrected.dae'
    corrected.write_text(mesh_document())
    source_part = {'key': 'node-accessory', 'node_id': 'node-accessory'}
    if metadata_name:
        source_part['node_name'] = 'accessory'
    report = artifacts / 'report.json'
    report.write_text(json.dumps({'dae_exports': [{'source_part': source_part, 'dae_path': str(corrected),
                                                  'generated_flexbody_rows': [{'node_id': 'node-accessory'}]}]}))
    integrated = core.integrate_texture_correction_artifacts(
        ctx, output, vehicle, {'jobs': [{'dae': member, 'outputDirectory': str(artifacts), 'reportPath': str(report)}]},
        {core.HAND_RHD}, texture_correction_targets={'accessory': {'accessory'}}, flexbody_meshes={'accessory'},
        baked_flexbody_copies={'accessory_xp_rhd': {copy_name: core.translation_matrix((-1, 0, 0))}})
    assert copy_name in integrated['groupedMeshes']
    assert 'node-accessory_xp_rhd' not in integrated['groupedMeshes']
    after = dae.surface_triangles_from_tree(ET.parse(target))
    before = dae.surface_triangles_from_tree(ET.parse(corrected))['accessory']
    np.testing.assert_allclose(after[copy_name], before + [-1, 0, 0])
