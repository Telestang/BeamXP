"""2026-11-19: Update resident mesh and trigger poses without rebuilding a scene."""

import copy
import json
import weakref
from collections import Counter

import numpy as np

from beamxp.mesh_preview import MODE_PALETTE_INDEX, preview_instance_name
from beamxp.preview_scene_cache import _ranges


def needs_preparation(core, conversion, scene):
    # 2026-11-19: Independent rigid placement is already complete. Physical
    # planning, Follow/automatic triggers and shared corrections may affect
    # companions, so keep their existing completion checks when present.
    from beamxp.exhaust.settings import normalized
    from beamxp.preview_texture_inputs import has_texture_fixes

    if getattr(scene, 'pose_raw_meshes', ()):
        return True
    if getattr(scene, 'immediate_pose_complete', False):
        return False
    payload = scene.texture_payload
    return bool(core.jbeam_fixes_enabled(conversion)
                or normalized(conversion.get('exhaustReroute'))['enabled']
                or payload.get('trigger_boxes') or payload.get('texture_correction_jobs')
                or payload.get('texture_correction_pending') or payload.get('texture_correction_error')
                or getattr(scene, 'corrected_geometry_meshes', ())
                or has_texture_fixes(conversion))


def shared_delta(core, conversion, payload):
    if conversion.get('delta', {}).get('manual'):
        return core.delta_magnitude(None, conversion)
    return payload.get('pose_auto_delta_magnitude')


def fitted_mount_edited(payload, changed):
    # 2026-12-08: A host edit can also move its display overlay or light
    # projector. The fitted assembly worker updates their transforms together.
    affected = set(payload.get('display_layout_meshes', ()))
    affected.update(payload.get('projector_mount_meshes', ()))
    return any(key.split('@@', 1)[0] in affected for key in changed)


def mesh_transform(core, context, conversion, payload, mesh, mode, stock):
    transform = np.eye(4)
    if mode == core.MODE_SKIP:
        return transform
    settings = conversion.get('parts', {}).get(mesh, {})
    if mode == core.MODE_TRANSLATE and settings.get('translateOffset') in (None, ''):
        magnitude = shared_delta(core, conversion, payload)
        if magnitude is None:
            return None
    else:
        magnitude = core.part_translate_magnitude(context, conversion, mesh, mode)
    delta = core.signed_delta_for_target(payload['target_hand'], magnitude)
    transform[:3, 3] = core.add_offset((delta, 0., 0.), core.additional_translation(conversion, mesh, mode))
    if mode == core.MODE_MIRROR:
        transform[0, 0] = -1
    elif mode == core.MODE_MIRROR_POSITION:
        transform[0, 3] -= 2 * stock[0, 3]
    return transform


def transform_scene(core, context, scene, snapshot):
    """Return an isolated vertex update; dependent preparation remains separate."""
    if getattr(scene, 'preview_snapshot', None) == snapshot:
        return None
    try:
        before, after = json.loads(scene.preview_snapshot), json.loads(snapshot)
    except (AttributeError, TypeError, ValueError):
        return None
    if {k: v for k, v in before.items() if k != 'conversion'} != {
            k: v for k, v in after.items() if k != 'conversion'}:
        return None
    old, new = before['conversion'], after['conversion']
    from beamxp.instance_transforms import pose_recipe, preview_key
    scoped = old.get("instanceTransforms", {}).keys() | new.get("instanceTransforms", {}).keys()
    old, new = pose_recipe(old, scoped), pose_recipe(new, scoped)
    if targets := getattr(scene, "texture_payload", {}).get("island_targets"):
        from beamxp.island_transforms import pose_recipe as island_pose
        old, new = island_pose(old, targets), island_pose(new, targets)
    controls = {'parts', 'triggers', 'delta'}
    if {k: v for k, v in old.items() if k not in controls} != {k: v for k, v in new.items() if k not in controls}:
        return None
    delta_changed = old.get('delta') != new.get('delta')
    changed = {}
    old_parts, new_parts = old.get('parts', {}), new.get('parts', {})
    for mesh in old_parts.keys() | new_parts.keys():
        left = {**core.default_part_setting(mesh), **old_parts.get(mesh, {})}
        right = {**core.default_part_setting(mesh), **new_parts.get(mesh, {})}
        for key in ('viewerVisible', 'viewerSolo'):
            left.pop(key, None)
            right.pop(key, None)
        inherited_move = (delta_changed and right['mode'] == core.MODE_TRANSLATE
                          and right.get('translateOffset') in (None, ''))
        if left == right and not inherited_move:
            continue
        modes = left.pop('mode'), right.pop('mode')
        for key in ('translateOffset', 'translateOffsetY', 'translateOffsetZ'):
            left.pop(key, None)
            right.pop(key, None)
        ordinary = {core.MODE_SKIP, core.MODE_TRANSLATE, core.MODE_MIRROR, core.MODE_MIRROR_POSITION}
        texture_change = (right.get('textureCorrection') and modes[0] != modes[1]
                          and core.MODE_MIRROR in modes)
        if (not set(modes) <= ordinary or left != right or texture_change
                or right.get('mirrorSource') or right.get('includeChildren')):
            return None
        changed[mesh] = modes
    if fitted_mount_edited(scene.texture_payload, changed) or set(changed) & set(getattr(scene, 'pose_raw_meshes', ())):
        return None
    scoped_meshes = {key.split("@@", 1)[0] for key in scoped}
    if scoped_meshes & (set(getattr(scene, 'pose_raw_meshes', ())) | set(getattr(scene, 'corrected_geometry_meshes', ()))):
        return None
    corrected = set(changed) & set(getattr(scene, 'corrected_geometry_meshes', ()))
    if any(changed[mesh][0] != changed[mesh][1] or changed[mesh][1] == core.MODE_MIRROR_POSITION
           for mesh in corrected):
        return None
    if corrected and not hasattr(scene, 'pose_instances'):
        return None
    payload = scene.texture_payload
    hand = payload.get('target_hand')
    if hand not in {core.HAND_LHD, core.HAND_RHD}:
        return None
    from beamxp.exhaust.settings import selected_meshes
    if set(changed) & selected_meshes(new.get('exhaustReroute')):
        return None
    instances = payload.get('instances', ())
    counts = Counter(row['mesh'] for row in instances)
    ordinals = Counter()
    edits, found, corrected_shifts = [], set(), {}
    basis = getattr(scene, 'pose_basis', scene)
    for index, row in enumerate(instances):
        mesh = row['mesh']
        ordinals[mesh] += 1
        ordinal = ordinals[mesh]
        key = preview_key(row) if mesh in scoped_meshes else mesh
        target = key if key in scoped else mesh
        if target not in changed:
            continue
        old_mode, mode = changed[target]
        # 2026-11-19: Stock buffers are the source for every toggle, avoiding
        # drift. Replacement/relocated geometry has different owners; corrected
        # geometry uses its retained rendered layout below.
        if (row.get('mode') != old_mode or row.get('view') or row.get('relocated')
                or row.get('row_mesh') or row.get('row_parent_mesh') or row.get('preview_mode')
                or row.get('kind') not in {'flex', 'prop'}):
            return None
        name = preview_instance_name(mesh, row.get('instance_ref'), counts[mesh], ordinal)
        spans = scene.groups.get(name, ())
        if len(spans) != 1 and mesh not in corrected:
            return None
        stock = np.asarray(row.get('stock_matrix'), dtype=float)
        if stock.size != 16:
            return None
        transform = mesh_transform(core, context, new, payload, target, mode, stock.reshape(4, 4))
        if transform is None:
            return None
        matrix = transform @ stock.reshape(4, 4)
        if not np.isfinite(matrix).all():
            return None
        if mesh in corrected:
            original = np.asarray(basis.texture_payload['instances'][index]['matrix']).reshape(4, 4)
            if not np.allclose(matrix[:3, :3], original[:3, :3], atol=1e-12):
                return None
            shift = matrix[:3, 3] - original[:3, 3]
            if mesh in corrected_shifts and not np.allclose(shift, corrected_shifts[mesh], atol=1e-12):
                return None
            corrected_shifts[mesh] = shift
        edits.append((index, name, mesh, spans[0][2:] if spans else (), mode, transform, matrix.reshape(-1).tolist()))
        found.add(target)
    if found != set(changed):
        return None
    from beamxp.preview_trigger_pose import trigger_edits
    triggers = trigger_edits(core, context, scene, old, new, changed, delta_changed)
    if triggers is None or not edits and not triggers:
        return None
    result = copy.copy(scene)
    for field in ('verts_converted', 'normals_converted', 'color_ids'):
        setattr(result, field, getattr(scene, field).copy())
    result.modes = dict(scene.modes)
    rows, spans, names = list(instances), [], set()
    for index, name, mesh, span, mode, transform, matrix in edits:
        rows[index] = {**rows[index], 'mode': mode, 'matrix': matrix}
        if mesh in corrected:
            continue
        start, end = span
        draw = transform.copy()
        if mode == core.MODE_MIRROR_POSITION:
            # 2026-11-19: The existing scene builder reflects the rendered
            # bounding centre for this legacy mode, independently of row pivot.
            source = scene.verts_stock[start:end]
            draw = np.eye(4)
            draw[0, 3] = -float(source[:, 0].min() + source[:, 0].max())
        result.verts_converted[start:end] = scene.verts_stock[start:end] @ draw[:3, :3].T + draw[:3, 3]
        result.normals_converted[start:end] = scene.normals_stock[start:end] @ draw[:3, :3].T
        result.color_ids[start:end] = MODE_PALETTE_INDEX[mode]
        result.modes[mesh] = result.modes[name] = mode
        if rows[index].get('plate_side'):
            result.set_plate_winding_from_stock(name, mode == core.MODE_MIRROR)
        spans.append((start, end))
        names.update((name, mesh))
    stock_spans = []
    if corrected:
        # 2026-11-19: A same-mode nudge is a world translation even for stitched
        # or adopted geometry. Retain one immutable basis to avoid repeated
        # float32 rounding; never recreate these pieces from raw stock buffers.
        rendered = basis.pose_instances
        counts = Counter(row['mesh'] for row in rendered)
        ordinals, used = Counter(), Counter()
        positioned = set()
        for row in rendered:
            mesh = row['mesh']
            ordinals[mesh] += 1
            name = preview_instance_name(mesh, row.get('instance_ref'), counts[mesh], ordinals[mesh])
            occurrence = used[name]
            used[name] += 1
            if mesh not in corrected or row.get('view') == 'stock':
                continue
            group = scene.groups.get(name, ())
            if occurrence >= len(group):
                return None
            start, end = group[occurrence][2:]
            result.verts_converted[start:end] = basis.verts_converted[start:end] + corrected_shifts[mesh]
            if row.get('view') == 'converted':
                if not stock_spans:
                    result.verts_stock = scene.verts_stock.copy()
                result.verts_stock[start:end] = basis.verts_stock[start:end] + corrected_shifts[mesh]
                stock_spans.append((start, end))
            positioned.add(mesh)
            spans.append((start, end))
            names.update((mesh, name))
        if positioned != corrected:
            return None
        result.pose_basis = basis
    boxes = list(payload.get('trigger_boxes', ()))
    for index, name, (start, end), box in triggers:
        from beamxp.mesh_preview import trigger_palette_index, vertex_normals

        points = np.asarray(box['vertices'], dtype=np.float32)
        result.verts_converted[start:end] = points
        result.normals_converted[start:end] = vertex_normals(points, np.asarray(box['faces'], dtype=np.int32))
        result.color_ids[start:end] = trigger_palette_index(box['action'])
        result.modes[name] = str(box.get('mode') or '')
        boxes[index] = box
        spans.append((start, end))
        names.add(name)
    result.texture_payload = {**payload, 'instances': rows, 'trigger_boxes': boxes, 'physical_preparation_pending': True}
    result.preview_snapshot = snapshot
    result.immediate_pose_meshes = frozenset(key.split("@@", 1)[0] for key in changed)
    result.pose_source_texture_meshes = (frozenset(getattr(scene, 'pose_source_texture_meshes', ())) - changed.keys()
                                         | {mesh for mesh in changed if mesh not in corrected
                                            and not new_parts.get(mesh, {}).get('textureCorrection')})
    result.immediate_pose_triggers = frozenset(name for _, name, _, _ in triggers)
    result.immediate_pose_complete = not changed and not payload.get('physical_preparation_pending')
    result.incremental_base = weakref.ref(scene)
    result.incremental_ranges = {field: _ranges(sorted(spans))
                                 for field in ('verts_converted', 'normals_converted', 'color_ids')}
    if stock_spans:
        result.incremental_ranges['verts_stock'] = _ranges(sorted(stock_spans))
    result.incremental_meshes = names
    return result


# 2026-11-19: Keep existing headless replay callers using the generalized path.
mirror_scene = transform_scene
