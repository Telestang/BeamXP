"""2026-11-25: Optional includes equippable slots and conditional rows across all trims."""

import copy
import json
import zipfile
from concurrent.futures import CancelledError
from dataclasses import replace
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin
from beamxp.hand_drive_ui.shared import inactive_preview_selected
from beamxp.hand_drive_ui.variant_workflow import VariantWorkflowMixin
from beamxp.inactive_parts import inventory, preview_payload, restore_inventory


def part(name, slot_type, sections):
    return f'"{name}": {{\n"slotType": {json.dumps(slot_type)},\n{sections}\n}}', 'car.jbeam'


@pytest.fixture
def context(tmp_path):
    parts = {
        'car': part('car', 'main', '''
            "slots2": [
                ["name", "allowTypes", "denyTypes", "default", "description"],
                ["dash", ["dash"], [], "dash", "Dashboard"],
                ["option", ["option"], ["banned"], "", "Optional"],
            ],'''),
        'dash': part('dash', 'dash', '''
            "nodes": [["id", "posX", "posY", "posZ"],
                      ["n0", 0, 0, 0], ["nx", 1, 0, 0], ["ny", 0, 1, 0]],
            "flexbodies": [
                ["mesh", "[group]:"],
                ["dashboard", []],
                ["hidden_panel", [], {"disable":"$=$components.pump ~= true"}],
                ["$=round(random()) == 0 and 'blank' or 'storage'", []],
            ],
            "props": [
                ["func", "mesh", "idRef:", "idX:", "idY:"],
                {"disable":"$=$components.pump ~= true"},
                ["rpm", "hidden_lever", "n0", "nx", "ny"],
            ],'''),
        'fitted': part('fitted', 'option', '"flexbodies": [["mesh", "[group]:"], ["other_trim", []]],'),
        'optional': part('optional', 'option', '''
            "slots": [["type", "default", "description"], ["child", "", "Child"]],
            "flexbodies": [["mesh", "[group]:"], ["optional_mesh", []]],'''),
        'pump': part('pump', 'option', '"components": {"pump": true},'),
        'child': part('child', 'child', '"flexbodies": [["mesh", "[group]:"], ["nested_mesh", []]],'),
        'denied': part('denied', ['option', 'banned'], '"flexbodies": [["mesh", "[group]:"], ["denied_mesh", []]],'),
        'orphan': part('orphan', 'unreachable', '"flexbodies": [["mesh", "[group]:"], ["orphan_mesh", []]],'),
    }
    meshes = ['dashboard', 'hidden_panel', 'hidden_lever', 'blank', 'storage',
              'other_trim', 'optional_mesh', 'nested_mesh', 'denied_mesh', 'orphan_mesh', 'unused_art']
    source_zip = tmp_path / 'vehicle.zip'
    configs = {'base': {'mainPartName': 'car', 'parts': {}},
               'other': {'mainPartName': 'car', 'parts': {'option': 'fitted'}}}
    with zipfile.ZipFile(source_zip, 'w') as archive:
        archive.writestr('vehicle.dae', '<COLLADA/>')
        for name, config in configs.items():
            archive.writestr(f'vehicles/car/{name}.pc', json.dumps(config))
    return core.VehicleContext(
        source_zip=source_zip, vehicle_id='car', vehicle_path='vehicles/car',
        dae_paths=['vehicle.dae'],
        variants={name: core.VariantInfo(name, f'vehicles/car/{name}.pc', None, name) for name in configs},
        objects={name: core.DaeObject(name, name, 'vehicle.dae', 0, 0, 0, ()) for name in meshes},
        preview_by_id={}, jbeam_texts={}, node_positions={}, project_dir=tmp_path,
        part_body_index=parts,
        mesh_pivots={name: (0, 0, 0) for name in meshes},
    )


EXPECTED = {'hidden_panel', 'hidden_lever', 'optional_mesh', 'nested_mesh'}


def test_inactive_uses_all_configs_and_recurses_compatible_optional_slots(context):
    assert set(inventory(core, context)['meshes']) == EXPECTED


def test_missing_component_filters_both_inline_and_inherited_disabled_rows(context):
    context.part_body_index.pop('pump')
    data = inventory(core, context)
    assert set(data['meshes']) == {'optional_mesh', 'nested_mesh'}
    assert set(data['unavailable']) == {'hidden_panel', 'hidden_lever'}
    table = PartsWorkflowMixin._build_part_table_snapshot_worker(context, {}, 'base', (), ('base',), True)
    assert set(table['label_universe']) == set(data['meshes'])
    payload = preview_payload(core, context, {'parts': {}, 'variants': {}}, 'base', context.project_dir / 'inactive')
    assert {item['mesh'] for item in payload['instances']} == set(data['meshes'])


def test_unreachable_component_provider_does_not_enable_mesh(context):
    context.part_body_index['pump'] = part('pump', 'unreachable', '"components": {"pump": true},')
    assert set(inventory(core, context)['unavailable']) == {'hidden_panel', 'hidden_lever'}


@pytest.mark.parametrize(('value', 'visible'), [
    ({'sedan': True}, False), ({'hatch': True}, True), ({'$variant': True}, True), ('$bodyOptions', True),
])
def test_nested_component_gate_respects_reachable_fields_and_dynamic_providers(context, value, visible):
    context.part_body_index['pump'] = part('pump', 'option', '"components": ' + json.dumps({'bodyType': value}))
    body, path = context.part_body_index['dash']
    context.part_body_index['dash'] = body.replace('$components.pump', '$components.bodyType.hatch'), path
    data = inventory(core, context)
    assert ('hidden_panel' in data['meshes']) == visible
    assert ('hidden_panel' in data['unavailable']) != visible


def test_another_equippable_declaration_retains_mesh_without_component(context):
    context.part_body_index.pop('pump')
    context.part_body_index['reuse'] = part('reuse', 'option',
        '"flexbodies": [["mesh", "[group]:"], ["hidden_panel", []]],')
    data = inventory(core, context)
    assert 'hidden_panel' in data['meshes']
    assert data['owners']['hidden_panel'] == ['reuse']
    assert data['unavailable'] == ('hidden_lever',)


@pytest.mark.parametrize('components', [
    '{"pump": "$=someFunction()"}', '{"$componentName": true}',
])
def test_uncertain_component_providers_remain_inspectable(context, components):
    context.part_body_index['pump'] = part('pump', 'option', '"components": ' + components + ',')
    assert set(inventory(core, context)['meshes']) == EXPECTED


@pytest.mark.parametrize(('options', 'excluded'), [
    ({'disable': True}, True),
    ({'variables': {'disable': True}}, True),
    ({'disable': '$=$unknown ~= true'}, False),
    ({'disable': '$=$components.pump ~= true or $unknown'}, False),
    ({'disable': '$=$components.pump ~= true', '$optionName': False}, False),
])
def test_only_provably_disabled_declarations_are_removed(context, options, excluded):
    context.part_body_index.pop('pump')
    context.part_body_index['child'] = part('child', 'child', '"flexbodies": ' + json.dumps([
        ['mesh', '[group]:'], ['nested_mesh', [], options]]) + ',')
    data = inventory(core, context)
    assert ('nested_mesh' in data['unavailable']) == excluded
    assert ('nested_mesh' in data['meshes']) != excluded


def test_inactive_is_cached_and_config_scope_invalidates_it(context):
    first = inventory(core, context)
    with patch.object(core, 'mesh_roles_for_config', side_effect=AssertionError('rescanned')):
        assert inventory(core, context) is first
    context.variants.pop('other')
    assert 'other_trim' not in inventory(core, context)['meshes']


def test_cancelled_scan_is_not_cached(context):
    with pytest.raises(CancelledError):
        inventory(core, context, Mock(side_effect=CancelledError))
    assert not hasattr(context, '_inactive_mesh_inventory')


@pytest.mark.parametrize('has_options', [True, False])
def test_warm_inventory_restored_before_dropdown_without_scanning(context, has_options):
    if not has_options:
        context.objects = {'dashboard': context.objects['dashboard']}
    reopened = copy.deepcopy(context)
    expected = inventory(core, context)
    with patch.object(core, 'mesh_roles_for_config', side_effect=AssertionError('rescanned')):
        assert restore_inventory(core, reopened, lambda: None) == expected
        app = DropdownHarness(reopened)
        app._refresh_preview_outputs()
        assert ('Optional' in app.preview_output_to_config) is has_options


def test_warm_fitments_restore_poses_and_reuse_discovery_after_an_edit(context):
    original = copy.deepcopy(context)
    body, path = context.part_body_index['dash']
    context.part_body_index['dash'] = (body.replace('["ny", 0, 1, 0]', '["other", 0, 1, 0]'), path)
    reopened = copy.deepcopy(context)
    edited = copy.deepcopy(context)
    recipe = {'parts': {}, 'variants': {'base': {'build': core.BUILD_CONVERTED, 'sourceHandOverride': core.HAND_LHD}}}
    def preview(ctx, conversion, source_only=True):
        return preview_payload(core, ctx, conversion, 'base', ctx.project_dir / 'preview', source_only=source_only)

    cold = preview(context, recipe)
    assert 'hidden_lever' in cold['inactive_unpositioned']
    with patch('beamxp.optional_fitments.optional_fitments', side_effect=AssertionError('repeated fitment search')):
        warm = preview(reopened, recipe, source_only=False)
        for field in ('instances', 'inactive_unpositioned', 'dae_files', 'skipped_meshes', 'rotation_calibration'):
            assert warm[field] == cold[field]
    recipe['parts']['optional_mesh'] = {'mode': core.MODE_TRANSLATE, 'translateOffset': 0.4}
    with patch('beamxp.optional_fitments._source_index', side_effect=AssertionError('repeated discovery')):
        changed = preview(edited, recipe)
    old = next(row for row in cold['instances'] if row['mesh'] == 'optional_mesh')
    new = next(row for row in changed['instances'] if row['mesh'] == 'optional_mesh')
    assert old['stock_matrix'] == new['stock_matrix'] and old['matrix'] != new['matrix']
    repaired = preview(original, recipe)
    assert 'hidden_lever' in {row['mesh'] for row in repaired['instances']}


def test_changed_pc_invalidates_persisted_optional_inventory(context):
    reopened = copy.deepcopy(context)
    assert 'hidden_panel' in inventory(core, context)['meshes']
    reopened.pc_cache['vehicles/car/base.pc'] = {'mainPartName': 'car', 'parts': {'option': 'pump'}}
    assert restore_inventory(core, reopened, lambda: None) is None
    assert 'hidden_panel' not in inventory(core, reopened)['meshes']


def test_optional_cache_rebinds_swapped_dae_in_each_layout(context):
    with zipfile.ZipFile(context.source_zip, 'a') as archive:
        archive.writestr('spare.dae', '<COLLADA/>')
    context.objects['unused_art'] = replace(context.objects['unused_art'], dae_path='spare.dae')
    reopened = copy.deepcopy(context)
    recipe = {'parts': {'optional_mesh': {'mode': core.MODE_MIRROR_STRUCTURAL, 'mirrorSource': 'unused_art'}},
              'variants': {'base': {'build': core.BUILD_CONVERTED, 'sourceHandOverride': core.HAND_LHD}}}
    def bindings(ctx):
        scene = preview_payload(core, ctx, recipe, 'base', ctx.project_dir, source_only=True)
        return {r['view']: (r['node'], scene['dae_files'][r['dae']]['dae_path'])
                for r in scene['instances'] if r['mesh'] == 'optional_mesh'}
    expected = {'converted': ('unused_art', 'spare.dae'), 'stock': ('optional_mesh', 'vehicle.dae')}
    assert bindings(context) == expected
    with patch('beamxp.optional_fitments.optional_fitments', side_effect=AssertionError('did not reuse placements')):
        assert bindings(reopened) == expected


def test_damaged_inventory_is_replaced_on_next_scan(context):
    reopened = copy.deepcopy(context)
    expected = inventory(core, context)
    record, = (context.project_dir / 'prepared' / 'optional_preview').glob('*.npz')
    record.write_bytes(b'interrupted record')
    assert restore_inventory(core, reopened, lambda: None) is None
    assert inventory(core, reopened) == expected
    assert restore_inventory(core, copy.deepcopy(context), lambda: None) == expected


def test_conditional_meshes_used_by_one_config_are_not_inactive(context):
    context.part_body_index['pump'] = part('pump', 'option', '"components": {"pump": true},')
    context.variants['pump'] = core.VariantInfo('pump', 'pump.pc', None, 'Pump')
    context.pc_cache['pump.pc'] = {'mainPartName': 'car', 'parts': {'option': 'pump'}}
    assert set(inventory(core, context)['meshes']) == {'optional_mesh', 'nested_mesh'}


def test_payload_contains_inactive_only_and_retains_normal_payload(context):
    conversion = {'parts': {}, 'variants': {'base': {'build': core.BUILD_OFF}, 'other': {'build': core.BUILD_OFF}}}
    inactive = preview_payload(core, context, conversion, 'base', context.project_dir / 'inactive')
    assert {item['mesh'] for item in inactive['instances']} == EXPECTED
    assert inactive['trigger_boxes'] == []
    assert inactive['output_name'] == 'Optional'
    assert all(item['extra'] for item in inactive['instances'])
    assert all(item['mode'] == core.MODE_SKIP for item in inactive['instances'])
    normal = core.full_vehicle_preview_payload(context, conversion, 'base', context.project_dir / 'normal')
    assert {item['mesh'] for item in normal['instances']} == {'dashboard', 'blank', 'storage'}


@pytest.mark.parametrize('source_only', [False, True])
def test_inactive_positions_match_equipped_flexbodies_props_and_nested_slot_transforms(context, source_only):
    context.part_body_index['car'] = part('car', 'main', '''
        "slots": [["type","default","description"], ["dash","dash","Dashboard"],
            ["option","","Optional", {"nodeRotate1":{"z":90},"nodeMove2":{"x":2,"y":3,"z":4}}]],''')
    context.part_body_index['optional'] = part('optional', 'option', '''
        "slots": [["type","default","description"],
                  ["child","","Child", {"nodeMove3":{"z":0.7}}]],
        "nodes": [["id","posX","posY","posZ"], ["a",0,0,0],["b",1,0,0],["c",0,1,0]],
        "flexbodies": [["mesh","[group]:"],
            ["optional_mesh",[],{"pos":{"x":0.5,"y":0,"z":0}, "materialOverride":[["paint","trim"]]}]],
        "props": [["func","mesh","idRef:","idX:","idY:","baseRotation","rotation","translation"],
            ["rpm","optional_prop","a","b","c",{"z":15},{},{},
             {"baseTranslation":{"x":0.1,"y":0.2,"z":0.3}}]],''')
    context.objects['optional_prop'] = replace(context.objects['optional_mesh'], id='optional_prop', name='optional_prop')
    context.mesh_pivots['optional_prop'] = (0, 0, 0)
    context.variants = {'base': context.variants['base']}
    context.source_zip = context.project_dir / 'only_this_model.zip'
    with zipfile.ZipFile(context.source_zip, 'w') as archive:
        archive.writestr('vehicle.dae', '<COLLADA/>')
    context.pc_cache = {'vehicles/car/base.pc': {'mainPartName': 'car', 'parts': {}}}
    conversion = {'parts': {
        'optional_mesh': {'mode': core.MODE_MIRROR, 'translateOffsetY': .3},
        'optional_prop': {'mode': core.MODE_TRANSLATE, 'translateOffset': .6},
        'nested_mesh': {'mode': core.MODE_MIRROR},
    }, 'variants': {'base': {'build': core.BUILD_CONVERTED, 'sourceHandOverride': core.HAND_LHD}}}
    original = copy.deepcopy(context.pc_cache), copy.deepcopy(conversion)
    equipped = copy.deepcopy(context)
    equipped.pc_cache['vehicles/car/base.pc']['parts'] = {'option': 'optional', 'child': 'child'}
    reference = core.full_vehicle_preview_payload(equipped, copy.deepcopy(conversion), 'base', context.project_dir / 'equipped')
    inactive = preview_payload(core, context, conversion, 'base', context.project_dir / 'inactive', source_only=source_only)
    expected = {row['mesh']: row for row in reference['instances']}
    actual = {row['mesh']: row for row in inactive['instances']}
    for mesh in ('optional_mesh', 'optional_prop', 'nested_mesh'):
        np.testing.assert_allclose(actual[mesh]['stock_matrix'], expected[mesh]['stock_matrix'])
        np.testing.assert_allclose(actual[mesh]['matrix'], expected[mesh]['matrix'])
        assert actual[mesh]['material_overrides'] == expected[mesh]['material_overrides']
        assert actual[mesh]['extra']
    np.testing.assert_allclose(np.array(actual['optional_mesh']['stock_matrix']).reshape(4, 4)[:3, 3], [-3, 2.5, 4])
    assert (context.pc_cache, conversion) == original


def test_unresolved_inactive_prop_is_reported_without_an_origin_fallback(context):
    body, path = context.part_body_index['dash']
    context.part_body_index['dash'] = (body.replace('["ny", 0, 1, 0]', '["other", 0, 1, 0]'), path)
    payload = preview_payload(core, context, {'parts': {}, 'variants': {}}, 'base', context.project_dir / 'inactive')
    assert 'hidden_lever' not in {row['mesh'] for row in payload['instances']}
    assert 'hidden_lever' in payload['inactive_unpositioned']
    assert 'hidden_lever' in payload['inactive_meshes']


def test_inactive_table_has_owners_and_uses_inventory_not_build_selection(context):
    table = PartsWorkflowMixin._build_part_table_snapshot_worker(context, {}, 'base', (), ('base',), True)
    assert {row['mesh_id'] for row in table['rows']} == EXPECTED
    assert {row['mesh_id']: row['part_id'] for row in table['rows']} == {
        'hidden_panel': 'dash', 'hidden_lever': 'dash', 'optional_mesh': 'optional', 'nested_mesh': 'child'}
    assert set(table['label_universe']) == EXPECTED


class DropdownHarness(VariantWorkflowMixin, BuildAndPreviewMixin, PartsWorkflowMixin):
    def __init__(self, context):
        self.context = context
        self.conversion = {'variants': {name: {'build': core.BUILD_OFF} for name in context.variants}}
        self.settings = {}
        self.preview_output_var = SimpleNamespace(get=lambda: self.label, set=lambda value: setattr(self, 'label', value))
        self.preview_output_hover = None
        self.preview_output_combo = Mock()
        self.variant_tree = Mock(selection=lambda: ())
        self.worker_running = False
        self.worker_queue = Queue()
        self.label = ''

    def _detected_hand_for_ui(self, _config):
        return core.HAND_LHD


def test_dropdown_offers_optional_when_all_builds_off_and_remembers_it(context):
    app = DropdownHarness(context)
    inventory(core, context)
    app._refresh_preview_outputs()
    assert app.preview_output_to_config == {'Optional': ''}
    assert app.preview_output_to_output == {}
    assert app.label == 'Optional'
    assert app._mesh_scene_config() in context.variants
    with patch.object(core, 'save_app_settings'):
        app._remember_preview_output()
    assert app.settings['previewOutputByVehicle'][app._preview_output_cache_key()] == {'view': 'inactive'}
    assert app._cached_preview_output(app.preview_output_to_config, {}) == 'Optional'


def test_select_config_during_hand_detection_and_restore_it_when_ready(context):
    app = DropdownHarness(context)
    inventory(core, context)
    for settings in app.conversion['variants'].values():
        core.set_variant_build_mode(settings, core.BUILD_CONVERTED)
    app.label = 'other'
    hands = {}
    app._detected_hand_for_ui = lambda name: hands.get(name, '...')
    app._refresh_preview_outputs()
    assert app.preview_output_to_config == {'base': 'base', 'other': 'other', 'Optional': ''}
    assert app.label == 'other' and app.preview_output_to_output == {}

    with patch('beamxp.hand_drive_ui.variant_workflow.save_settings'):
        app._remember_preview_output()
    hands.update(base=core.HAND_UNKNOWN, other=core.HAND_RHD)
    app.label = ''
    app._refresh_preview_outputs()
    assert app.label == 'other'
    assert app.preview_output_to_config == {'other': 'other', 'Optional': ''}
    assert app._selected_preview_output_name() == 'other_lhd'


def test_real_config_named_optional_is_distinct_and_hover_restores_view(context):
    app = DropdownHarness(context)
    context.variants['base'] = replace(context.variants['base'], display_name='Optional')
    inventory(core, context)
    app.conversion['variants']['base']['build'] = core.BUILD_CONVERTED
    app._refresh_preview_outputs()
    assert app.preview_output_to_config == {'Optional (config)': 'base', 'Optional': ''}
    assert app.label == 'Optional (config)'
    assert not inactive_preview_selected(app)
    app.preview_output_hover = 'Optional'
    assert inactive_preview_selected(app)
    app._schedule_mesh_scene = Mock()
    app._refresh_parts = Mock()
    app._end_preview_hover_watch()
    assert not inactive_preview_selected(app)
    app._refresh_parts.assert_called_once()


@pytest.mark.parametrize('occupant_only', [False, True])
def test_empty_optional_view_is_hidden_even_if_previously_selected(context, occupant_only):
    app = DropdownHarness(context)
    context.objects = {'dashboard': context.objects['dashboard']}
    if occupant_only:
        context.objects['character_head'] = replace(context.objects['dashboard'], id='character_head', name='character_head')
        context.part_body_index['child'] = part('child', 'child', '"flexbodies": [["mesh", "[group]:"], ["character_head", []]],')
    assert inventory(core, context)['meshes'] == (('character_head',) if occupant_only else ())
    app.settings['previewOutputByVehicle'] = {app._preview_output_cache_key(): {'view': 'inactive'}}
    app.label = app.preview_output_hover = 'Optional'
    app._refresh_preview_outputs()
    assert app.label == '' and app.preview_output_to_config == {}
    assert app.preview_output_hover is None
    app.preview_output_combo.configure.assert_called_with(state='disabled')
    app.conversion['variants']['base']['build'] = core.BUILD_CONVERTED
    app._refresh_preview_outputs()
    assert app.preview_output_to_config == {'base': 'base'} and app.label == 'base'
    assert not inactive_preview_selected(app)


@pytest.mark.parametrize('has_output', [False, True])
def test_optional_inventory_arrives_once_without_interrupting_a_selected_trim(context, has_output):
    from beamxp.hand_drive_ui import workflow_tasks
    from beamxp.hand_drive_ui.worker_handlers import WorkerHandlersMixin

    app = DropdownHarness(context)
    app._schedule_mesh_scene, app._refresh_parts = Mock(), Mock()
    if has_output:
        app.conversion['variants']['base']['build'] = core.BUILD_CONVERTED
    release = Event()
    def delayed(*args):
        assert release.wait(5)
        return inventory(*args)
    try:
        with patch('beamxp.inactive_parts.inventory', side_effect=delayed) as scan:
            app._refresh_preview_outputs()
            app._refresh_preview_outputs()
            assert 'Optional' not in app.preview_output_to_config
            assert app.label == ('base' if has_output else '')
            release.set()
            event = app.worker_queue.get(timeout=5)
            WorkerHandlersMixin._handle_worker_message(app, *event)
            app._refresh_preview_outputs()
            scan.assert_called_once()
        assert app.label == ('base' if has_output else 'Optional')
        assert 'Optional' in app.preview_output_to_config
        assert app._refresh_parts.call_count == app._schedule_mesh_scene.call_count == int(not has_output)
        app.context = None
        WorkerHandlersMixin._handle_worker_message(app, *event)
        assert app.label == ('base' if has_output else 'Optional')
    finally:
        release.set()
        workflow_tasks.close(app)


def test_inactive_visibility_and_active_cells(context):
    app = DropdownHarness(context)
    app.label = 'Optional'
    app.part_table_snapshot = {'inactive': True, 'label_universe': list(EXPECTED)}
    app.part_table_snapshot_key = 'ready'
    app._part_table_snapshot_key = lambda: 'ready'
    app.conversion['parts'] = {'hidden_panel': {'viewerVisible': False}}
    assert app._resolved_visible_ids() == EXPECTED - {'hidden_panel'}
    assert app._preview_active_ids() == set()
    assert app._selected_extra_preview_ids() == []
    app.conversion['parts']['hidden_lever'] = {'viewerSolo': True}
    assert app._resolved_visible_ids() == {'hidden_lever'}


def test_inactive_scene_is_visible_before_table_arrives(context):
    app = DropdownHarness(context)
    app.label = 'Optional'
    app.part_table_snapshot = None
    app.part_table_snapshot_key = None
    app._part_table_snapshot_key = lambda: 'pending'
    app.viewer = SimpleNamespace(scene=SimpleNamespace(texture_payload={'inactive_meshes': EXPECTED}))
    assert app._resolved_visible_ids() == EXPECTED
