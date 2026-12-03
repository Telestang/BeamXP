"""2026-12-02: Reflect a live overlay around the screen it is fitted to."""

import json
import zipfile
from dataclasses import replace

import pytest
from test_dae_implicit_identity import optional_context as _optional_context

from beamxp import display_layout, shape_materials
from beamxp import hand_drive_core as core
from beamxp.core import sjson

optional_context = _optional_context


@pytest.fixture(autouse=True)
def fixture_material_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(shape_materials, 'USER_DATA_DIR', tmp_path)


def test_only_fitted_overlay_moves_in_vehicle_coordinates(optional_context):
    ctx = optional_context
    # 2026-12-02: Local art takes the ordinary emitted mesh path. With manual
    # Y/Z nudges it can also acquire a per-row baked copy.
    for mesh, obj in list(ctx.objects.items()):
        ctx.objects[mesh] = replace(obj, dae_source_zip=ctx.source_zip, dae_path='vehicles/car/dashboard.dae')
    meshes = dict.fromkeys(ctx.objects, core.MODE_MIRROR)
    bake = core.SharedBakeContext(ctx, 'base', core.HAND_RHD, 'dashboard', meshes, {}, {}, [],
                                  translation_offsets={'accessory': (0., .03, .02)})
    table = '''[["mesh", "[group]:", "nonFlexMaterials"],
        // ["accessory", ["body"]]
        ["accessory", ["body"], null, {"disable":"$inactive"}],
        ["unusable", ["body"]], ["accessory", ["body"]]]'''
    options = (json.dumps({'nodeRotate': {'x': 0, 'y': 0, 'z': 13},
                           'pos': {'x': .2, 'y': .4, 'z': .2}}),)
    shift = (.12, .01, -.005)
    rows = {'accessory': ('mirror', .015), 'unusable': ('mirror', 0.)}
    mapping = {mesh: mesh + '_xp_rhd' for mesh in meshes}
    bake.display_offsets = {'accessory': shift}
    result = core.rewrite_flexbody_meshes_with_transforms(table, mapping, rows, options, bake, {'$inactive': True})
    header, inactive, carrier, active = sjson.decode(result)
    assert header == ['mesh', '[group]:', 'nonFlexMaterials']
    assert active[1:3] == [['body'], None] and len(active) == 4
    assert inactive[-1]['disable'] == '$inactive'
    assert carrier[0] == mapping['unusable']
    active_row = json.dumps(active)
    actual = core.pos_after_node_transforms(active_row, core.vector_from_row(active_row, 'pos'), options)
    initial = core.pos_after_node_transforms('[]', (.2, .4, .2), options)
    assert actual == pytest.approx((-initial[0] + .015 + shift[0], initial[1] + .03 + shift[1],
                                    initial[2] + .02 + shift[2]), abs=2e-6)
    inactive_row = json.dumps(inactive)
    inactive_pos = core.pos_after_node_transforms(inactive_row, core.vector_from_row(inactive_row, 'pos'), options)
    assert inactive_pos == pytest.approx(tuple(a-b for a, b in zip(actual, shift)), abs=2e-6)


def test_shared_overlay_moves_only_in_trim_with_carrier(optional_context, tmp_path, monkeypatch):
    ctx = optional_context
    docs = {
        'car': {'slotType': 'main', 'slots': [['type', 'default', 'description'],
                ['readout', 'readout', 'Clock'], ['screen', 'screen', 'Map']]},
        'readout': {'slotType': 'readout', 'flexbodies': [['mesh', '[group]:', 'nonFlexMaterials'],
                                                         ['accessory', ['body']]]},
        'screen': {'slotType': 'screen', 'flexbodies': [['mesh', '[group]:'], ['unusable', ['body']]]},
    }
    ctx.part_body_index = {name: (json.dumps({name: doc})[1:-1], 'car.jbeam') for name, doc in docs.items()}
    empty = 'vehicles/car/empty.pc'
    with zipfile.ZipFile(ctx.source_zip, 'a') as archive:
        archive.writestr(empty, '{"mainPartName":"car","parts":{"screen":""}}')
    ctx.variants['empty'] = core.VariantInfo('empty', empty, None, 'Clock only')
    monkeypatch.setattr(display_layout, 'overlay_offsets', lambda core, ctx, selected, modes:
                        {'accessory': ('unusable', (.127, 0., 0.))} if 'screen' in selected['parts'] else {})
    modes = dict.fromkeys(ctx.objects, core.MODE_MIRROR)
    conversion = {'parts': {mesh: {'mode': mode} for mesh, mode in modes.items()}}
    core.write_generated_jbeam_and_configs(
        ctx, tmp_path, conversion, modes, {}, {}, dict.fromkeys(ctx.variants, core.HAND_RHD),
        {}, set(), set(modes), set(), set(), set(), set(), [])
    emitted = sjson.decode((tmp_path / 'jbeam/handdrive_visual_conversion.jbeam').read_text())
    for config in ('base', 'empty'):
        pc = sjson.decode((tmp_path / (config + '_rhd.pc')).read_text())
        clone = emitted[pc['parts']['readout']]
        active = core.drop_disabled_rows(json.dumps(clone['flexbodies']), pc.get('vars', {}))
        [row] = core.iter_jbeam_table_rows(active)
        assert row['[group]:'] == ['body']
        if config == 'base':
            assert row['pos'] == {'x': .127, 'y': 0., 'z': 0.}
        else:
            assert 'pos' not in row


def test_optional_overlay_is_corrected_in_its_equipped_slot(optional_context, tmp_path, monkeypatch):
    ctx = optional_context
    ctx.part_body_index['car'] = ('''"car":{"slotType":"main","slots":[["type","default","description"],
        ["optional","","Accessory"]],"flexbodies":[["mesh","[group]:"],["unusable", ["body"]]]}''', 'car.jbeam')
    fits = []
    def offsets(core, context, selected, modes):
        fits.append(set(selected['parts']))
        return {'accessory': ('unusable', (-.12, .003, .001))} if 'option' in selected['parts'] else {}
    monkeypatch.setattr(display_layout, 'overlay_offsets', offsets)
    monkeypatch.setattr(display_layout, 'possible_webview_meshes', lambda *args: {'accessory', 'unusable'})
    modes = dict.fromkeys(ctx.objects, core.MODE_MIRROR)
    conversion = {'parts': {mesh: {'mode': mode} for mesh, mode in modes.items()}}
    core.write_generated_jbeam_and_configs(
        ctx, tmp_path, conversion, modes, {}, {}, {'base': core.HAND_RHD},
        {}, set(), set(modes), set(), set(), set(), set(), [])
    emitted = sjson.decode((tmp_path / 'jbeam/handdrive_visual_conversion.jbeam').read_text())
    [row] = core.iter_jbeam_table_rows(json.dumps(emitted['option_xp_rhd']['flexbodies']))
    assert fits == [{'car'}, {'car', 'option'}]
    assert row['pos'] == {'x': -.12, 'y': .003, 'z': .001}
