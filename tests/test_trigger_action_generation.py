import json
import zipfile
from dataclasses import replace

import pytest
from test_dae_implicit_identity import optional_context as _optional_context
from test_trigger_action_remap import command, switch
from test_trigger_follow import NODES

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.trigger_action_features import native_mirror_target

optional_context = _optional_context


@pytest.fixture(autouse=True)
def fixture_material_cache(monkeypatch, tmp_path):
    from beamxp import shape_materials
    monkeypatch.setattr(shape_materials, 'USER_DATA_DIR', tmp_path)


def _active(table, variables):
    return core.iter_jbeam_table_rows(core.drop_disabled_rows(json.dumps(table), variables))


@pytest.mark.parametrize('panel,separate_highlights,offset', [('dashboard', False, 0), ('doorcard', True, 0),
                                                            ('doorcard', True, .12)])
def test_separate_fitted_button_parts_on_one_reflected_panel(optional_context, tmp_path, panel, separate_highlights,
                                                            offset):
    ctx = optional_context
    docs = {
        'car': {'slotType': 'main', 'slots': [['type', 'default', 'description'], [panel, panel, panel]],
                'nodes': [['id', 'posX', 'posY', 'posZ'], *[[key, *point] for key, point in NODES.items()]]},
        panel: {'slotType': panel, 'slots': [['type', 'default', 'description'],
               *[[part, part, part] for part in ('bank', 'remote', 'firstDevice', 'secondDevice')]],
                'flexbodies': [['mesh', '[group]:'], ['accessory', []]]},
        'firstDevice': {'slotType': 'firstDevice', 'controller': [['fileName'], ['motor', {'name': 'amber'}]]},
        'secondDevice': {'slotType': 'secondDevice', 'controller': [['fileName'], ['motor', {'name': 'indigo'}]]},
    }
    meshes = ['accessory', 'unusable'] if separate_highlights else ['accessory']
    if separate_highlights:
        docs[panel]['flexbodies'].append(['unusable', []])
    conversion = {'parts': {mesh: {'mode': core.MODE_MIRROR} for mesh in meshes},
                  'sidePairs': [{'left': 'firstDevice', 'right': 'secondDevice'}]}
    # 2026-12-02: Both buttons refer to a common physical panel; each owns its
    # own linked event. On a reflected doorcard even their highlight meshes differ.
    for i, (part, button, device) in enumerate([('bank', 'square', 'amber'), ('remote', 'circle', 'indigo')]):
        doc = switch([(button, device + 'Event', device)])
        x = .51 + i * .04
        doc.update(slotType=part, triggers=[
            ['id', 'label', 'idRef:', 'idX:', 'idY:', 'type', 'size'],
            [button, '', 'ref', 'x', 'y', 'sphere', .012,
             {'baseTranslationGlobal': {'x': x, 'y': .125, 'z': .34}, 'mesh': meshes[i % len(meshes)]}]])
        docs[part] = doc
        core.set_trigger_mode(conversion, button, (x, .125, .34), core.MODE_MIRROR if i else core.MODE_FOLLOW)
        if i and offset:
            core.set_trigger_offset(conversion, button, (x, .125, .34), offset)
    ctx.part_body_index = {name: (json.dumps({name: doc})[1:-1], 'car.jbeam') for name, doc in docs.items()}
    ctx.node_positions = dict(NODES)
    single = 'vehicles/car/single.pc'
    with zipfile.ZipFile(ctx.source_zip, 'a') as archive:
        archive.writestr(single, json.dumps({'mainPartName': 'car', 'parts': {'remote': ''}}))
    ctx.variants['single'] = core.VariantInfo('single', single, None, 'Single')
    core.write_generated_jbeam_and_configs(
        ctx, tmp_path, conversion, {mesh: core.MODE_MIRROR for mesh in meshes}, {}, {},
        dict.fromkeys(ctx.variants, core.HAND_RHD), {},
        set(), set(meshes), set(), set(), set(), set(), [])
    emitted = sjson.decode((tmp_path / 'jbeam/handdrive_visual_conversion.jbeam').read_text())
    for config, source, button in [('base', 'bank', 'square'), ('base', 'remote', 'circle'), ('single', 'bank', 'square')]:
        pc = sjson.decode((tmp_path / (config + '_rhd.pc')).read_text())
        variables = pc.get('vars', {})
        paired = config == 'base' and not offset
        devices = {'bank': 'indigo', 'remote': 'amber'} if paired else {'bank': 'amber', 'remote': 'indigo'}
        device = devices[source]
        clone = emitted[source + '_xp_rhd']
        [link] = _active(clone['triggerEventLinks'], variables)
        events = {e['id']: e for e in _active(clone['events'], variables)}
        assert link['triggerId:triggers'] == button
        assert events[link['targetEventId:events']]['onDown'] == command(device)['onDown']
        [trigger] = _active(clone['triggers'], variables)
        assert bool(trigger.get('beamxpMirrorLabel')) == (not paired)


@pytest.mark.parametrize('modern', [False, True], ids=['legacy-events', 'interaction-file'])
def test_mirror_selector_follows_fitted_glass_through_texture_correction(optional_context, tmp_path, modern):
    from beamxp import prepared_generation

    ctx = optional_context
    ctx.objects['bronze'] = replace(ctx.objects['unusable'], id='bronze', name='bronze')
    glasses = {'port': 'bronze', 'starboard': 'unusable'}
    inputs = [('buttonA', 'actionA', 'port'), ('buttonB', 'actionB', 'starboard')]
    panel = switch(inputs, modern=modern)
    panel.update(slotType='controls', flexbodies=[['mesh', '[group]:'], ['accessory', []]])
    docs = {'car': {'slotType': 'main', 'slots': [['type', 'default', 'description'],
                    *[[part, part, part] for part in ('controls', *glasses)]],
                    'nodes': [['id', 'posX', 'posY', 'posZ'], *[[n, *p] for n, p in NODES.items()]]},
            'controls': panel}
    for part, mesh in glasses.items():
        docs[part] = {'slotType': part, 'flexbodies': [['mesh', '[group]:'], [mesh, []]],
                      'mirrors': [['mesh', 'idRef:', 'id1:', 'id2:'], [mesh, 'ref', 'x', 'y']]}
    modes = {'accessory': core.MODE_MIRROR, **dict.fromkeys(glasses.values(), core.MODE_TRANSLATE)}
    conversion = {'parts': {m: {'mode': mode} for m, mode in modes.items()},
                  'sidePairs': [{'left': 'port', 'right': 'starboard'}]}
    section = 'triggers2' if modern else 'triggers'
    panel[section] = [['id', 'label', 'idRef:', 'idX:', 'idY:', 'type', 'size']]
    actions = {}
    for i, (button, event, part) in enumerate(inputs):
        x = .51 + .04 * i
        panel[section].append([button, '', 'ref', 'x', 'y', 'sphere', .012,
                               {'mesh': 'accessory', 'baseTranslationGlobal': {'x': x, 'y': .125, 'z': .34}}])
        command = {'ctx': 'elua', 'onDown': f"core_vehicle_mirror.focusOnMirror('{glasses[part]}')",
                   'onUp': 'core_vehicle_mirror.focusOnMirror(nil)'}
        if modern:
            actions[event] = command
        else:
            panel['events'][i + 1][-1] = command
        core.set_trigger_mode(conversion, button, (x, .125, .34), core.MODE_FOLLOW)
    if modern:
        with zipfile.ZipFile(ctx.source_zip, 'a') as archive:
            archive.writestr('vehicles/car/source.interaction.json', json.dumps({'fileversion': 2, 'actions': actions}))
    ctx.part_body_index = {part: (json.dumps({part: body})[1:-1].replace('], [', '],\n['), 'car.jbeam')
                           for part, body in docs.items()}
    ctx.node_positions = dict(NODES)
    output = tmp_path / 'overlay'
    core.write_generated_jbeam_and_configs(
        ctx, output, conversion, modes, {}, {}, {'base': core.HAND_RHD}, dict.fromkeys(glasses.values(), .01),
        set(glasses.values()), {'accessory'}, set(), set(), set(), set(), [])
    saved = prepared_generation._files(output)
    restored = tmp_path / 'restored'
    prepared_generation._restore_files(saved, restored, lambda: None)
    jbeam = restored / 'jbeam/handdrive_visual_conversion.jbeam'
    def verify(expected):
        parts = sjson.decode(jbeam.read_text(encoding='utf-8'))
        clone = parts['controls_xp_rhd']
        links = clone['triggerEventLinks2' if modern else 'triggerEventLinks'][1:]
        for (_, target, part), link in zip(inputs, links):
            opposite = 'port' if part == 'starboard' else 'starboard'
            bound = expected[opposite]
            emitted_glass = parts[opposite + '_xp_rhd']['mirrors'][1][0]
            assert emitted_glass == bound
            name = link[2].split(':')[-1]
            assert name.startswith('beamxp_control_')
            document = json.loads((restored / 'beamxp_controls' / (name + '.interaction.json')).read_text())
            assert native_mirror_target(document['actions'][name]) == bound
            if not modern:
                events = {e['id']: e for e in _active(clone['events'], {})}
                assert native_mirror_target(events[name]) == bound
                assert native_mirror_target(events[target]) == glasses[part]
    names = {part: core.generated_mesh_name(mesh, core.HAND_RHD) for part, mesh in glasses.items()}
    verify(names)
    # 2026-12-02: Late texture grouping can move the glass onto a corrected
    # copy while a prop keeps using its old name.
    corrected = 'corrected_glass_variant'
    core.build_pipeline._patch_texture_correction_jbeams(restored, [corrected], row_renames={names['port']: corrected})
    verify({**names, 'port': corrected})


def test_texture_rename_preserves_mirror_comments_and_unrelated_events():
    from beamxp.trigger_action_outputs import rebind_events, rebind_glass

    mirrors = '[["mesh", "description"],\n// ["amber", "disabled"],\n[\n"amber", "amber"\n]]'
    changed, count = rebind_glass(mirrors, {'amber': 'glass'})
    assert count == 1
    assert changed == mirrors.replace('[\n"amber"', '[\n"glass"')
    events = json.dumps([['id', 'ctx', 'onDown'],
                         ['beamxp_control_authored', 'elua', "core_vehicle_mirror.focusOnMirror('amber')"]])
    assert rebind_events(events, {'amber': 'glass'}, {'beamxp_control_generated'}) == (events, 0)


@pytest.mark.parametrize('field', ['translationOffset', 'baseTranslationGlobalElastic', 'baseTranslationGlobalRigid'])
def test_dynamic_follow_retains_attachment_without_using_its_corner_as_a_button_centre(field):
    from test_jbeam_structures import context_for

    from beamxp.trigger_action_poses import collect

    source = {'triggers': [['id', 'idRef:', 'idX:', 'idY:'], ['button', 'ref', 'x', 'y', {field: 0.3}]]}
    ctx, selected = context_for({'panel': source})
    follow = {'host': 'panel', 'mode': core.MODE_MIRROR, 'anchor_world': [1, 0, 1]}
    table = [source['triggers'][0], ['button', 'ref', 'x', 'y', {field: 0.3, 'beamxpFollow': follow}]]
    clone = json.dumps({'panel_xp_rhd': {'triggers': table}})
    features = {}
    assert not collect(core, ctx, selected, {}, 'panel', clone, {'button': ('follow',)},
                       NODES, {}, core.HAND_RHD, features)
    assert not features['poses']
    assert sjson.decode(clone)['panel_xp_rhd']['triggers'][1][-1]['beamxpFollow'] == follow
