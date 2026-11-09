"""2026-11-03: Inactive includes optional slots and disabled rows across all trims."""

import json
import zipfile
from concurrent.futures import CancelledError
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin
from beamxp.hand_drive_ui.shared import inactive_preview_selected
from beamxp.hand_drive_ui.variant_workflow import VariantWorkflowMixin
from beamxp.inactive_parts import inventory, preview_payload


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
    assert inactive['output_name'] == 'Inactive'
    assert all(item['extra'] for item in inactive['instances'])
    assert all(item['mode'] == core.MODE_SKIP for item in inactive['instances'])
    normal = core.full_vehicle_preview_payload(context, conversion, 'base', context.project_dir / 'normal')
    assert {item['mesh'] for item in normal['instances']} == {'dashboard', 'blank', 'storage'}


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
        self.label = ''

    def _detected_hand_for_ui(self, _config):
        return core.HAND_LHD


def test_dropdown_offers_inactive_when_all_builds_off_and_remembers_it(context):
    app = DropdownHarness(context)
    app._refresh_preview_outputs()
    assert app.preview_output_to_config == {'Inactive': ''}
    assert app.preview_output_to_output == {}
    assert app.label == 'Inactive'
    assert app._mesh_scene_config() in context.variants
    with patch.object(core, 'save_app_settings'):
        app._remember_preview_output()
    assert app._cached_preview_output(app.preview_output_to_config, {}) == 'Inactive'


def test_real_config_named_inactive_is_distinct_and_hover_restores_view(context):
    app = DropdownHarness(context)
    context.variants['base'] = replace(context.variants['base'], display_name='Inactive')
    app.conversion['variants']['base']['build'] = core.BUILD_CONVERTED
    app._refresh_preview_outputs()
    assert app.preview_output_to_config == {'Inactive (config)': 'base', 'Inactive': ''}
    assert app.label == 'Inactive (config)'
    assert not inactive_preview_selected(app)
    app.preview_output_hover = 'Inactive'
    assert inactive_preview_selected(app)
    app._schedule_mesh_scene = Mock()
    app._refresh_parts = Mock()
    app._end_preview_hover_watch()
    assert not inactive_preview_selected(app)
    app._refresh_parts.assert_called_once()


def test_inactive_visibility_and_active_cells(context):
    app = DropdownHarness(context)
    app.label = 'Inactive'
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
    app.label = 'Inactive'
    app.part_table_snapshot = None
    app.part_table_snapshot_key = None
    app._part_table_snapshot_key = lambda: 'pending'
    app.viewer = SimpleNamespace(scene=SimpleNamespace(texture_payload={'inactive_meshes': EXPECTED}))
    assert app._resolved_visible_ids() == EXPECTED
