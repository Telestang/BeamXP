"""2026-11-19: Show source geometry immediately while corrections resolve."""

import copy
import json
import weakref
from collections import Counter, defaultdict

import numpy as np

from beamxp.mesh_preview import (
    MODE_PALETTE_INDEX,
    preview_instance_name,
    trigger_palette_index,
    vertex_normals,
)
from beamxp.preview_pose import display_layout_edited, mesh_transform
from beamxp.preview_scene_cache import _ranges


def source_spans(scene):
    """Match retained stock pieces and their corrected companions by instance."""
    rows = getattr(scene, 'pose_instances', scene.texture_payload.get('instances', ()))
    counts = Counter(row['mesh'] for row in rows)
    ordinals, used = Counter(), Counter()
    result = defaultdict(list)
    for row in rows:
        mesh = row['mesh']
        ordinals[mesh] += 1
        name = preview_instance_name(mesh, row.get('instance_ref'), counts[mesh], ordinals[mesh])
        occurrence = used[name]
        used[name] += 1
        spans = scene.groups.get(name, ())
        if occurrence >= len(spans):
            continue
        key = mesh, row.get('instance_ref') or mesh
        item = name, spans[occurrence][2:]
        if row.get('view') == 'converted':
            if result[key]:
                result[key][-1][1].append(item)
        else:
            result[key].append((item, []))
    return result


def draft_scene(core, context, scene, snapshot):
    if getattr(scene, 'preview_snapshot', None) == snapshot:
        return None
    try:
        before, after = json.loads(scene.preview_snapshot), json.loads(snapshot)
    except (AttributeError, TypeError, ValueError):
        return None
    if {k: v for k, v in before.items() if k != 'conversion'} != {k: v for k, v in after.items() if k != 'conversion'}:
        return None
    old, new = before['conversion'], after['conversion']
    if old.get("instanceTransforms") or new.get("instanceTransforms"):
        return None
    controls = {'parts', 'triggers', 'delta'}
    if {k: v for k, v in old.items() if k not in controls} != {k: v for k, v in new.items() if k not in controls}:
        return None
    payload = scene.texture_payload
    if payload.get('target_hand') not in {core.HAND_LHD, core.HAND_RHD}:
        return None
    ordinary = {core.MODE_SKIP, core.MODE_TRANSLATE, core.MODE_MIRROR, core.MODE_MIRROR_POSITION}
    old_parts, new_parts = old.get('parts', {}), new.get('parts', {})
    changed = {}
    for mesh in old_parts.keys() | new_parts.keys():
        left = {**core.default_part_setting(mesh), **old_parts.get(mesh, {})}
        right = {**core.default_part_setting(mesh), **new_parts.get(mesh, {})}
        for key in ('viewerVisible', 'viewerSolo'):
            left.pop(key, None)
            right.pop(key, None)
        inherited = (old.get('delta') != new.get('delta') and right['mode'] == core.MODE_TRANSLATE
                     and right.get('translateOffset') in (None, ''))
        if left == right and not inherited:
            continue
        modes = left.pop('mode'), right.pop('mode')
        for key in ('translateOffset', 'translateOffsetY', 'translateOffsetZ', 'textureCorrection'):
            left.pop(key, None)
            right.pop(key, None)
        if not set(modes) <= ordinary or left != right or right.get('mirrorSource') or right.get('includeChildren'):
            return None
        changed[mesh] = modes
    if not changed or display_layout_edited(payload, changed):
        return None
    from beamxp.exhaust.settings import selected_meshes
    if set(changed) & selected_meshes(new.get('exhaustReroute')):
        return None

    # 2026-11-19: Original stock vertices survive correction surgery. Draw
    # those immediately; collapse the old corrected pieces until the worker
    # supplies the new layout. Never load/parse a DAE or analyse glyphs on Tk.
    basis = getattr(scene, 'pose_raw_basis', getattr(scene, 'pose_basis', scene))
    layouts = source_spans(basis)
    occurrences = Counter()
    edits = []
    for index, row in enumerate(payload.get('instances', ())):
        mesh = row['mesh']
        key = mesh, row.get('instance_ref') or mesh
        ordinal = occurrences[key]
        occurrences[key] += 1
        if mesh not in changed:
            continue
        if (row.get('view') or row.get('relocated') or row.get('row_mesh') or row.get('row_parent_mesh')
                or row.get('preview_mode') or row.get('kind') not in {'prop', 'flex'}
                or row.get('mode') != changed[mesh][0]):
            return None
        candidates = layouts.get(key, ())
        if ordinal >= len(candidates):
            continue
        source, hidden = candidates[ordinal]
        stock = np.asarray(row.get('stock_matrix'), dtype=float)
        if stock.size != 16:
            return None
        mode = changed[mesh][1]
        transform = mesh_transform(core, context, new, payload, mesh, mode, stock.reshape(4, 4))
        if transform is None or not np.isfinite(transform).all():
            return None
        edits.append((index, mesh, mode, transform, (transform @ stock.reshape(4, 4)).reshape(-1).tolist(), source, hidden))
    if not edits:
        return None
    result = copy.copy(scene)
    for field in ('verts_converted', 'normals_converted', 'color_ids'):
        setattr(result, field, getattr(scene, field).copy())
    result.modes = dict(scene.modes)
    rows, ranges, names = list(payload['instances']), [], set()
    for index, mesh, mode, transform, matrix, (name, (start, end)), hidden in edits:
        rows[index] = {**rows[index], 'mode': mode, 'matrix': matrix}
        points = basis.verts_stock[start:end]
        draw = transform.copy()
        if mode == core.MODE_MIRROR_POSITION:
            draw = np.eye(4)
            draw[0, 3] = -float(points[:, 0].min() + points[:, 0].max())
        result.verts_converted[start:end] = points @ draw[:3, :3].T + draw[:3, 3]
        result.normals_converted[start:end] = basis.normals_stock[start:end] @ draw[:3, :3].T
        result.color_ids[start:end] = MODE_PALETTE_INDEX[mode]
        result.modes[mesh] = result.modes[name] = mode
        if rows[index].get('plate_side'):
            result.set_plate_winding_from_stock(name, mode == core.MODE_MIRROR)
        ranges.append((start, end))
        names.update((mesh, name))
        for hidden_name, (first, last) in hidden:
            result.verts_converted[first:last] = result.verts_converted[start]
            result.modes[hidden_name] = mode
            ranges.append((first, last))
            names.add(hidden_name)
    from beamxp.preview_trigger_pose import trigger_edits

    probe = copy.copy(scene)
    probe.corrected_geometry_meshes = set(getattr(scene, 'corrected_geometry_meshes', ())) - set(changed)
    triggers = trigger_edits(core, context, probe, old, new, changed, old.get('delta') != new.get('delta')) or ()
    boxes = list(payload.get('trigger_boxes', ()))
    for index, name, (start, end), box in triggers:
        points = np.asarray(box['vertices'], dtype=np.float32)
        result.verts_converted[start:end] = points
        result.normals_converted[start:end] = vertex_normals(points, np.asarray(box['faces'], dtype=np.int32))
        result.color_ids[start:end] = trigger_palette_index(box['action'])
        result.modes[name] = str(box.get('mode') or '')
        boxes[index] = box
        ranges.append((start, end))
        names.add(name)
    result.texture_payload = {**payload, 'instances': rows, 'trigger_boxes': boxes, 'physical_preparation_pending': True}
    result.preview_snapshot = snapshot
    result.pose_raw_basis = basis
    result.pose_raw_meshes = frozenset(getattr(scene, 'pose_raw_meshes', ())) | {mesh for _, mesh, *_ in edits}
    result.immediate_pose_meshes = frozenset(mesh for _, mesh, *_ in edits)
    # 2026-11-24: These displayed pieces have their authored UVs. An unchecked
    # mesh can show its original map while possible atlas/adoption work finishes.
    result.pose_source_texture_meshes = (frozenset(getattr(scene, 'pose_source_texture_meshes', ())) - changed.keys()
                                         | {mesh for _, mesh, *_ in edits
                                            if not new_parts.get(mesh, {}).get('textureCorrection')})
    result.immediate_pose_triggers = frozenset(name for _, name, _, _ in triggers)
    result.immediate_pose_complete = False
    result.incremental_base = weakref.ref(scene)
    result.incremental_ranges = {field: _ranges(sorted(ranges))
                                 for field in ('verts_converted', 'normals_converted', 'color_ids')}
    result.incremental_meshes = names
    # 2026-11-19: Cached ready results describe the earlier recipe. The second
    # pass owns correction completion, including any unresolved trigger binding.
    result.__dict__.pop('prepared_texture_result', None)
    return result
