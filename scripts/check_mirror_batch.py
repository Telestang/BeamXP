"""2026-10-25: Check every selected trim against reflected stock mirror assemblies.

Writes shared batch JBeam/configs and mirror DAEs in a new scratch directory.
No texture encoding, installation, or saved-project changes. Uses a trusted local
context cache. Example: python scripts/check_mirror_batch.py <project> --output <new-dir>
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pickle
import sys
from dataclasses import fields
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from beamxp import hand_drive_core as core
from beamxp import mesh_preview
from beamxp.core import sjson
from beamxp.core.geometry import base_rotation_global_matrix3
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin
from beamxp.jbeam_structures import _table_rows
from scripts.check_jbeam_structures import reload_generated


def mirror_inventory(context, config):
    selected = core.selected_parts_for_config(context, config)
    nodes = core.selected_node_positions_for_config(context, config)
    planes, parts, meshes = [], set(), set()
    for instance in core.selected_part_instances(selected):
        part = instance['part_id']
        text = core.part_named_array_for_context(context, part, 'mirrors')
        if not text:
            continue
        variables = core.part_instance_variable_scope(selected, instance)
        resolved = sjson.decode(core.resolve_jbeam_row_strings(text, variables))
        for _, _, _, row in _table_rows(resolved, core.part_instance_options(instance)):
            if row.get('disable') is True:
                continue
            refs = [row.get(key + ':', row.get(key)) for key in ('idRef', 'id1', 'id2')]
            if not row.get('mesh'):
                continue
            if not all(ref in nodes for ref in refs):
                raise AssertionError((config, part, 'missing mirror references', refs))
            offset = row.get('refBaseTranslation', row.get('offset', {}))
            rotation = row.get('baseRotationGlobal', {})
            point = np.array(nodes[refs[0]]) + [offset.get(axis, 0) for axis in 'xyz']
            normal = np.array(base_rotation_global_matrix3(tuple(rotation.get(axis, 0) for axis in 'xyz'))) @ [0, 1, 0]
            planes.append({'mesh': row['mesh'], 'point': point.tolist(), 'normal': normal.tolist()})
            parts.add(part)
            meshes.update(core.part_mesh_names_for_context(context, part))
    return {'parts': sorted(parts), 'meshes': sorted(meshes), 'planes': planes}


def mirror_payload(payload, inventory):
    result = dict(payload)
    result['instances'] = [i for i in payload['instances'] if i['part'] in inventory['parts']]
    result.pop('trigger_boxes', None)
    return result


def surface(scene, stock=False):
    points = (scene.verts_stock if stock else scene.verts_converted)[scene.triangles]
    active = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1) > 1e-12
    return points[active]


def geometry_error(expected, actual):
    if expected.shape != actual.shape:
        raise AssertionError(f'triangle counts differ: {len(expected)} expected, {len(actual)} actual')
    a, b = expected.reshape(-1, 3), actual.reshape(-1, 3)
    error = max(cKDTree(a).query(b)[0].max(), cKDTree(b).query(a)[0].max())
    if error > 1e-5:
        raise AssertionError(f'reflected geometry differs by {error:.9f} m')
    return float(error)


def plane_error(expected, actual):
    from scipy.optimize import linear_sum_assignment
    if len(expected) != len(actual):
        raise AssertionError(f'mirror counts differ: {len(expected)} expected, {len(actual)} actual')
    a = np.array([p['point'] + p['normal'] for p in expected]) * [-1, 1, 1, -1, 1, 1]
    b = np.array([p['point'] + p['normal'] for p in actual])
    distance = np.linalg.norm(a[:, None] - b[None], axis=2)
    rows, cols = linear_sum_assignment(distance)
    error = distance[rows, cols].max()
    if error > 1e-5:
        raise AssertionError(f'mirror plane position/normal mismatch: {error:.9f}; expected={a.tolist()}; actual={b.tolist()}')
    return float(error)


def generate_batch(context, conversion, output, mirror_meshes):
    targets, _ = core.selected_variant_targets(context, conversion)
    generated, authored = core.split_authored_hand_drive_targets(context, conversion, targets)
    plans = core.slot_pair_plans_for_variants(context, conversion, targets)
    configs = sorted(generated)
    flex, props, _ = core.selected_mesh_roles(context, configs)
    modes = core.active_part_modes(conversion)
    scope = core.generated_mesh_scope(context, configs, authored, plans)
    filter_scope = bool(scope)
    placed_modes = core.placed_swap_mesh_modes(modes)
    for config in configs:
        for part in core.slot_plan_placed_parts(context, config, plans.get(config)):
            scope.update(core.part_mesh_names_for_context(context, part) & placed_modes.keys())
    reflections = core.swap_mesh_reflections(modes, core.structural_mirror_sources(context, conversion, modes))
    relocated = core.relocation_meshes(context, plans)
    reflected_by_twin = {mesh for mesh in relocated if mesh in reflections and mesh not in props}
    scope.update(reflections[mesh] for mesh in reflected_by_twin)
    if filter_scope:
        modes = {mesh: mode for mesh, mode in modes.items() if mesh in scope}
    for mesh in relocated - reflected_by_twin:
        modes[mesh] = core.MODE_MIRROR
    modes = core.fallback_structural_part_modes(context, conversion, modes, selected_configs=configs)
    sources = core.structural_mirror_sources(context, conversion, modes)
    magnitudes = core.part_translate_magnitudes(context, conversion, modes)

    def meshes(mode, role):
        return {mesh for mesh, value in modes.items() if value == mode and mesh in role}

    translated_props = meshes(core.MODE_TRANSLATE, props)
    translated_flex = meshes(core.MODE_TRANSLATE, flex) - translated_props
    position_props = meshes(core.MODE_MIRROR_POSITION, props)
    bakes = []
    vehicle_dir = output / context.vehicle_path
    written = core.write_generated_jbeam_and_configs(
        context, vehicle_dir, conversion, modes, sources,
        core.build_node_mirror_map(context.node_positions), targets, magnitudes,
        translated_props, translated_flex, meshes(core.MODE_MIRROR, props), position_props,
        meshes(core.MODE_MIRROR_POSITION, flex) - position_props,
        meshes(core.MODE_MIRROR_STRUCTURAL, props) | meshes(core.MODE_REPLACE_SOURCE, props),
        bakes, authored, plans,
    )
    mirror_modes = {mesh: mode for mesh, mode in modes.items()
                    if mesh in mirror_meshes or sources.get(mesh) in mirror_meshes}
    daes = core.generate_daes(
        context, output, vehicle_dir, mirror_modes, sources, set(generated.values()), magnitudes,
        translated_props, translated_flex, context.jbeam_positioned_flexbodies,
        [bake for bake in bakes if bake.source_mesh in mirror_meshes],
    )
    return written, daes


def check_ui(scene, context, config, conversion):
    used = core.used_meshes_for_config(context, config)
    refs = {instance.instance_id for instance in core.selected_mesh_transform_instances_for_config(context, config)}
    modes = core.active_part_modes(conversion)
    app = Mock()
    app.viewer.scene = scene
    app._resolved_visible_ids.side_effect = lambda: set(used)
    app._selected_part_mesh_ids.return_value = set()
    app._selected_preview_ids.return_value = set()
    app._selected_trigger_scene_ids.return_value = set()
    app._part_row_mesh_id.side_effect = lambda row: row
    app._part_table_snapshot_key.return_value = 'ready'
    app.part_table_snapshot_key = 'ready'
    app.part_table_snapshot = {}
    app.current_part_ids = list(used)
    PartsWorkflowMixin._refresh_viewer(app)
    dimmed = app.viewer.set_dimmed_ids.call_args.args[0]
    if dimmed:
        raise AssertionError(f'active rows dimmed: {sorted(dimmed)}')
    for name in scene.pick_names:
        row = scene.pick_to_row.get(name, scene.alias_to_mesh.get(name, name))
        if row not in used:
            raise AssertionError(f'no table row for {name}: {row}')
        picked = scene.pick_to_row.get(name, name)
        if picked not in used and picked not in refs:
            raise AssertionError(f'pick does not resolve to a table row: {picked}')
        if row in modes and scene.modes[name] != modes[row]:
            raise AssertionError(f'{name} displays {scene.modes[name]}, expected {modes[row]}')
    return {'picks': len(scene.pick_names), 'dimmed': sorted(dimmed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--all-configs', action='store_true', help='Convert every indexed trim in the scratch copy')
    parser.add_argument('--preview-only', action='store_true', help='Check preview geometry and UI without exporting')
    parser.add_argument('--resume', action='store_true', help='Reuse completed exports from this scratch run')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.resume)
    os.environ['BEAMXP_DATA_DIR'] = str(args.output / 'data')
    original = (args.project / 'conversion.json').read_bytes()
    previous = json.loads((args.output / 'report.json').read_text()) if args.resume else {}
    if previous and previous['input_sha256'] != hashlib.sha256(original).hexdigest():
        raise RuntimeError('Cannot resume with changed saved input')
    cached = pickle.loads((args.project / 'context.cache').read_bytes())
    context = cached['context']
    if cached.get('fingerprint') != core.context_cache_fingerprint(context.source_zip):
        raise RuntimeError('Saved context is stale; rebuild before running this harness')
    for field in fields(context):
        if field.name.endswith('_cache'):
            setattr(context, field.name, {})
    context.project_dir = args.output / 'project'
    context.project_dir.mkdir(exist_ok=args.resume)
    conversion = core.merge_with_current_inventory(context, json.loads(original))
    if args.all_configs:
        for config in context.variants:
            core.set_variant_build_mode(conversion['variants'].setdefault(config, {}), core.BUILD_CONVERTED)
    targets, _ = core.selected_variant_targets(context, conversion)
    inventories = {cfg: mirror_inventory(context, cfg) for cfg in targets}
    mirror_meshes = {mesh for item in inventories.values() for mesh in item['meshes']}
    report = {'configs': {}, 'failures': [], 'input_sha256': hashlib.sha256(original).hexdigest()}
    expected = {}

    def check(cfg, label, action, *args):
        try:
            return action(*args)
        except AssertionError as exc:
            report['failures'].append({'config': cfg, 'check': label, 'error': str(exc)})
            return None

    for cfg in targets:
        stock_conversion = copy.deepcopy(conversion)
        stock_conversion['parts'] = {}
        stock_conversion['sidePairs'] = []
        stock_conversion['slotPairs'] = []
        stock_payload = core.full_vehicle_preview_payload(context, stock_conversion, cfg, args.output / 'stock')
        stock_scene = mesh_preview.build_scene(mirror_payload(stock_payload, inventories[cfg]), args.output / 'cache')
        expected[cfg] = surface(stock_scene, stock=True) * [-1, 1, 1]
        conversion['fixJbeamStructures'] = False
        payload = core.full_vehicle_preview_payload(context, conversion, cfg, args.output / 'preview')
        conversion['fixJbeamStructures'] = True
        other = core.full_vehicle_preview_payload(context, conversion, cfg, args.output / 'preview')
        if payload != other:
            report['failures'].append({'config': cfg, 'check': 'toggle changed preview'})
        # 2026-10-25: include selected counterpart parts as well as stock owners.
        mirror_instances = [i for i in payload['instances']
                            if i['mesh'] in mirror_meshes or i['node'] in mirror_meshes]
        scene = mesh_preview.build_scene({**payload, 'instances': mirror_instances, 'trigger_boxes': []}, args.output / 'cache')
        result = {'stock': inventories[cfg]}
        result['preview_error'] = check(cfg, 'preview', geometry_error, expected[cfg], surface(scene))
        result['stock_preview_error'] = check(cfg, 'stock preview', geometry_error,
                                             expected[cfg] * [-1, 1, 1], surface(scene, stock=True))
        result['ui'] = check(cfg, 'preview UI', check_ui, scene, context, cfg, conversion)
        report['configs'][cfg] = result
        print('preview', cfg, flush=True)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))

    for label, enabled in (() if args.preview_only else (('off', False), ('on', True))):
        conversion['fixJbeamStructures'] = enabled
        output = args.output / label
        print('writing shared batch', label, len(targets), flush=True)
        if previous and set(previous['configs']) == set(targets) and all(
            label in previous['configs'][config] for config in targets
        ):
            written = [path.stem for path in (output / context.vehicle_path).glob('*.pc')]
            daes = list((output / context.vehicle_path).rglob('*.dae'))
        else:
            written, daes = generate_batch(context, conversion, output, mirror_meshes)
        output_sources = core.output_config_sources(context, conversion)
        if len(written) != len(targets) or {output_sources[name] for name in written} != set(targets):
            raise AssertionError(f'{label}: exported configs do not match the requested batch')
        for output_name in written:
            cfg = output_sources[output_name]
            reloaded = reload_generated(core, context, output / context.vehicle_path, output_name)
            inventory = mirror_inventory(reloaded, output_name)
            payload = core.output_vehicle_preview_payload(context, conversion, output_name, output, daes, args.output / 'generated')
            rendered = {instance['mesh'] for instance in payload['instances']}
            missing = {plane['mesh'] for plane in inventory['planes']} - rendered
            if missing:
                report['failures'].append({'config': cfg, 'check': label + ' glass bindings', 'missing': sorted(missing)})
            scene = mesh_preview.build_scene(mirror_payload(payload, inventory), args.output / 'cache')
            result = {'mirrors': inventory}
            result['geometry_error'] = check(cfg, label + ' geometry', geometry_error, expected[cfg], surface(scene))
            result['plane_error'] = check(cfg, label + ' planes', plane_error, inventories[cfg]['planes'], inventory['planes'])
            report['configs'][cfg][label] = result
            print(label, cfg, 'checked', flush=True)
        (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    report['saved_input_unchanged'] = original == (args.project / 'conversion.json').read_bytes()
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    print('Failures:', len(report['failures']), flush=True)
    if report['failures'] or not report['saved_input_unchanged']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
