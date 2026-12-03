"""Match the layers of a fitted, live dashboard display in vehicle coordinates."""

import hashlib
import json
import zipfile
from collections import OrderedDict, defaultdict
from functools import lru_cache
from threading import Lock

import numpy as np

from beamxp.core import sjson
from beamxp.core.material_script import parse_material_script
from beamxp.display_layout_geometry import screen_offset
from beamxp.jbeam_structures import _table_rows
from beamxp.preview_displays import selected_displays
from beamxp.preview_map_specs import stages
from beamxp.preview_plates import part_data

_CACHE_LOCK = Lock()


@lru_cache(maxsize=8)
def _web_materials(path, vehicle, size, modified):
    # 2026-12-02: htmlTexture.lua/create publishes an @tag read by an actual
    # material stage. A material with the same name can instead be static.
    bindings = defaultdict(set)
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            key = name.replace('\\', '/').lower()
            if (not key.startswith((vehicle, 'vehicles/common/'))
                    or not key.endswith(('.materials.json', 'materials.cs'))):
                continue
            raw = archive.read(name)
            if b'@' not in raw:
                continue
            try:
                text = raw.decode('utf-8-sig')
                records = parse_material_script(text) if key.endswith('materials.cs') else sjson.decode(text)
            except ValueError:
                continue
            if not isinstance(records, dict):
                continue
            for material, record in records.items():
                if not isinstance(record, dict):
                    continue
                try:
                    layers = stages(record)
                except (TypeError, ValueError, OverflowError):
                    continue
                for stage in layers:
                    for field in ('baseColorMap', 'colorMap', 'diffuseMap', 'emissiveMap'):
                        tag = stage.get(field)
                        if isinstance(tag, str) and tag.startswith('@'):
                            for alias in (material, record.get('mapTo'), record.get('name')):
                                if isinstance(alias, str) and alias:
                                    bindings[alias.lower()].add(tag.lower())
    return bindings


def _all_web_materials(core, context):
    known = getattr(context, '_web_material_aliases', None)
    if known is not None:
        return known
    aliases = defaultdict(set)
    for path in core.common_zip_candidates(context.source_zip):
        try:
            stat = path.stat()
            vehicle = context.vehicle_path.strip('/').lower() + '/'
            bindings = _web_materials(path, vehicle, stat.st_size, stat.st_mtime_ns)
        except (OSError, zipfile.BadZipFile):
            continue
        for name, tags in bindings.items():
            aliases[name].update(tags)
    context._web_material_aliases = aliases
    return aliases


def possible_webview_meshes(core, context):
    """Cheap source-wide upper bound for parts requiring an optional fitment check."""
    result = getattr(context, '_possible_webview_meshes', None)
    if result is not None:
        return result
    known = _all_web_materials(core, context)
    names = set(known)
    if len(set().union(*known.values())) < 2:
        names.clear()
    else:
        for body, _ in context.part_body_index.values():
            if '"glowMap"' not in body:
                continue
            try:
                field = core.transform_helpers.extract_keyed_object(body, 'glowMap')
                if not field:
                    continue
                states = sjson.decode(field).get('glowMap', {})
            except ValueError:
                continue
            if isinstance(states, dict):
                names.update(base.lower() for base, row in states.items() if isinstance(row, dict)
                             and any(str(row.get(state, '')).lower() in known for state in ('off', 'on', 'on_intense')))
    result = frozenset(mesh for mesh, data in context.preview_by_id.items()
                       if len(symbols := data.get('materials') or ()) == 1 and symbols[0].lower() in names)
    context._possible_webview_meshes = result
    return result


def _material_tags(core, context, selected):
    displays = selected_displays(context, selected)
    if len(displays) < 2:
        return {}
    known = _all_web_materials(core, context)
    aliases = defaultdict(set, {k: set(v) for k, v in known.items()})
    # 2026-12-02: materials.lua switches the material bound to the shape from
    # the selected part's glowMap. A different optional nav unit is irrelevant.
    glow = {}
    uncertain = set()
    for instance in core.selected_part_instances(selected):
        part = instance['part_id']
        found = core.part_body_for_context(context, part)
        if not found or not any(token in found[0] for token in ('"glowMap"', '"controller"')):
            continue
        doc = part_data(part, found[0])
        states = doc.get('glowMap')
        for name, value in states.items() if isinstance(states, dict) else ():
            if isinstance(name, str) and isinstance(value, dict):
                glow.setdefault(name.lower(), {}).update(value)
        for *_, row in _table_rows(doc.get('controller'), core.part_instance_options(instance)):
            if row.get('disable') or (isinstance(row.get('variables'), dict) and row['variables'].get('disable')):
                name = row.get('name', row.get('fileName'))
                if isinstance(name, str):
                    uncertain.add(name)
    if uncertain:
        displays = selected_displays(context, selected, exclude_controllers=uncertain)
    for base, states in glow.items():
        for state in ('off', 'on', 'on_intense'):
            material = states.get(state)
            if isinstance(material, str):
                aliases[base].update(known.get(material.lower(), ()))
    return {name: tag for name, tags in aliases.items() if len(tags) == 1 for tag in tags if tag in displays}


def _legacy_points(core, context, mesh, preview):
    # 2026-12-02: representative_mesh_positions retains the first alphabetical
    # trim for each rounded centre. If that very first trim fits the cached
    # centre, its placement matrix is the exact one used to build these samples.
    if not context.variants:
        return None
    first = min(context.variants)
    baseline = core.resolved_mesh_positions_for_config(context, first).get(mesh)
    obj = context.objects[mesh]
    if (not baseline or len(baseline.matrices) != 1
            or not np.allclose(baseline.position, (obj.x, obj.y, obj.z), atol=5e-7, rtol=0)):
        return None
    pivot = context.mesh_pivots.get(mesh, (0, 0, 0))
    if not core.flexbody_row_needs_node_translation(context, mesh) and np.any(pivot):
        return None
    points = np.asarray(preview.get('sample_points', ()), dtype=float)
    if not 11 <= len(points) < 350 or points.ndim != 2 or points.shape[1] != 3:
        return None
    try:
        inverse = np.linalg.inv(np.asarray(baseline.matrices[0]))
    except np.linalg.LinAlgError:
        return None
    authored = points @ inverse[:3, :3].T + inverse[:3, 3]
    raw = authored[:-8]
    bounds = (raw.min(axis=0), raw.max(axis=0))
    if not np.allclose(authored[-8:], core.bounds_corners(bounds), atol=1e-7, rtol=0):
        return None
    return raw


def _points(core, context, mesh, obj, row, options, variables):
    data = context.preview_by_id[mesh]
    raw = data.get('authored_surface_points')
    if raw is None:
        raw = _legacy_points(core, context, mesh, data)
    if raw is None:
        return None
    matrix = np.asarray(core.flexbody_row_source_matrix(row, options, variables, source_object=obj))
    points = np.asarray(raw, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        return None
    # 2026-12-02: mesh_preview.build_scene subtracts the legacy shape pivot
    # before applying the flexbody's rotation/scale and slot pose.
    if not core.flexbody_row_needs_node_translation(context, mesh):
        points = points - context.mesh_pivots.get(mesh, (0, 0, 0))
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _unstable_rows(core, array, options):
    if not (any('$' in text or '"disable"' in text for text in (array, *options))
            or any(key in array for key in ('"pos"', '"rot"', '"scale"'))):
        return set()
    result = set()
    for index, (_, header, _, row) in enumerate(_table_rows(sjson.decode(array), options), 1):
        # 2026-12-02: The conversion writes a constant offset. Keep tunable
        # positions and reference frames under the original author's control.
        if (any(field in header for field in ('pos', 'rot', 'scale')) or '$' in str(row.get('mesh', ''))
                or row.get('disable') or (isinstance(row.get('variables'), dict) and row['variables'].get('disable'))
                or any('$' in str(value) for key, value in row.items()
                       if key in ('pos', 'rot', 'scale') or core.node_transform_kind(key) is not None)):
            result.add(index)
    return result


def _candidates(core, context, selected):
    tags = _material_tags(core, context, selected)
    if len(set(tags.values())) < 2:
        return {}
    meshes = {}
    for mesh, preview in context.preview_by_id.items():
        symbols = preview.get('materials') or ()
        if len(symbols) == 1 and (tag := tags.get(symbols[0].lower())) and mesh in context.objects:
            meshes[mesh] = tag
    if len(set(meshes.values())) < 2:
        return {}
    populated = core.node_groups_for_selection(selected, lambda p, s: core.part_named_array_for_context(context, p, s))
    members = defaultdict(list)
    seen = set()
    repeated = set()
    for instance in core.selected_part_instances(selected):
        part = instance['part_id']
        options = core.part_instance_options(instance, 'flexbodies')
        variables = core.part_instance_variable_scope(selected, instance)
        for section, mesh_name in (('props', core.prop_row_mesh), ('flexbodies', core.flexbody_row_mesh)):
            array = core.part_named_array_for_context(context, part, section)
            if not array:
                continue
            unstable = _unstable_rows(core, array, options) if section == 'flexbodies' else set()
            for index, row in core.indexed_resolved_rows(array, variables):
                mesh = mesh_name(row)
                if mesh not in meshes:
                    continue
                if mesh in seen or section == 'props':
                    repeated.add(mesh)
                    continue
                seen.add(mesh)
                groups = frozenset(core.flexbody_row_groups(row) or ())
                if index in unstable or not (groups & populated):
                    continue
                obj = context.objects[mesh]
                frames = obj.flexbody_bind_frames
                ops = core.node_transform_ops(core.node_transform_source_texts(row, options), variables)
                initialized = ops or core.jbeam_syntax._FLEXBODY_POSE.search(core._flexbody_slot_pose(row, options))
                can_shift = ((initialized or frames is None or np.allclose(frames[0], frames[1], atol=1e-9, rtol=0))
                             and not any(kind == 'nodeOffset' and xyz.get('x') for (kind, _), xyz in ops.items()))
                points = _points(core, context, mesh, obj, row, options, variables)
                if points is not None:
                    members[groups].append((mesh, points, can_shift))

    result = {}
    for layers in members.values():
        for mesh, overlay, can_shift in layers:
            if not can_shift or mesh in repeated:
                continue
            matches = [(host, delta) for host, carrier, _ in layers if host not in repeated and meshes[host] != meshes[mesh]
                       and (delta := screen_offset(carrier, overlay)) is not None]
            if len(matches) == 1 and np.linalg.norm(matches[0][1]) > 1e-7:
                result[mesh] = matches[0]
    return result


def overlay_candidates(core, context, selected):
    """Return layout corrections for uniquely fitted live display layers."""
    # 2026-12-02: Source geometry belongs to this context. The slot paths,
    # inherited options and resolved variable scopes distinguish active fitments.
    instances = core.selected_part_instances(selected)
    fitment = ([(i['part_id'], i['instance_id'], core.part_instance_options(i, 'flexbodies')) for i in instances],
               selected.get('part_instance_variables'), selected.get('part_variables'))
    key = hashlib.sha256(json.dumps(fitment, sort_keys=True).encode()).digest()
    with _CACHE_LOCK:
        cache = getattr(context, '_display_layouts', None)
        if cache is None:
            cache = context._display_layouts = OrderedDict()
        if key in cache:
            cache.move_to_end(key)
            return dict(cache[key])
    result = _candidates(core, context, selected)
    with _CACHE_LOCK:
        cache[key] = result
        if len(cache) > 24:
            cache.popitem(last=False)
    return dict(result)


def overlay_offsets(core, context, selected, object_modes):
    """Return offsets only when both visible meshes undergo the same reflection."""
    if sum(mode == core.MODE_MIRROR for mode in object_modes.values()) < 2:
        return {}
    return {mesh: item for mesh, item in overlay_candidates(core, context, selected).items()
            if object_modes.get(mesh) == object_modes.get(item[0]) == core.MODE_MIRROR}
