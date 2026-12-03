"""2026-11-18: Persistent trigger attachments and final corrected mesh placement."""

import json
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np

from beamxp.core import sjson
from beamxp.core.geometry import swapped_mesh_matrix
from beamxp.core.surfaces import surface_distance, surface_intersects_box

REFLECTION = np.diag([-1., 1., 1., 1.])
HOST_TIE_METRES = .001


class FollowOwner(tuple):
    def __new__(cls, data):
        obj = super().__new__(cls, ('follow', 0., data['transform']))
        obj.data = data
        return obj

    def __getnewargs__(self):
        return (self.data,)


def points(matrix, values):
    matrix = np.asarray(matrix).reshape(4, 4)
    return np.asarray(values) @ matrix[:3, :3].T + matrix[:3, 3]


def needs_rewrite(data):
    """2026-11-21: Follow is an attachment, not necessarily a change of pose."""
    # 2026-11-21: Mirrored geometry can still receive adoption/segmentation
    # corrections after generation. Keep its attachment for that final pass.
    # 2026-12-02: Even a co-located swap can change the live frame or highlight.
    return (bool(data.get('swap_receiver')) or data['mode'] == 'mirror'
            or not np.allclose(data['transform'], np.eye(4), atol=1e-12, rtol=0))


def source_geometry(core, context, mesh):
    from beamxp.mesh_preview import geometry_from_root, load_dae_geometry

    obj = context.objects.get(mesh)
    # 2026-11-29: JBeam-only props have a preview position but no DAE surface.
    if obj is None or not obj.dae_path:
        return None
    archive = obj.dae_source_zip or context.source_zip
    key = (str(archive), obj.dae_path)
    cache = getattr(context, '_trigger_follow_geometry', None)
    if cache is None:
        cache = context._trigger_follow_geometry = {}
    geometry = cache.pop(key, None)
    if geometry is None:
        project = getattr(context, 'project_dir', None)
        if project is not None:
            directory = Path(project) / 'blender_preview' / 'dae_cache'
            try:
                dae = core.extract_preview_dae(archive, obj.dae_path, directory)
                geometry = load_dae_geometry(dae, directory / 'mesh_cache', retain=False)
            except OSError:
                pass
        if geometry is None:
            geometry = geometry_from_root(core.parse_dae(archive, obj.dae_path).getroot())
        # 2026-12-01: A missing host can inspect the whole fitted trim. Keep the
        # four most recent shapes without pinning every candidate in the renderer.
        if len(cache) >= 4:
            cache.pop(next(iter(cache)))
    cache[key] = geometry
    return geometry


def triangles_for(geometry, mesh, *, prop=False):
    from beamxp.mesh_preview import derotated_matrix

    node = geometry.node_matrices[mesh]
    adjust = derotated_matrix(node) @ np.linalg.inv(node) if prop else np.eye(4)
    surfaces = [points(adjust @ matrix, vertices)[indices] for matrix, gid in geometry.nodes[mesh]
                for vertices, indices in [geometry.geoms[gid]] if len(indices)]
    return np.concatenate(surfaces) if surfaces else np.empty((0, 3, 3))


def _indexed_bindings(core, context, body, positions, wanted, inherited, variables, *, declared=None,
                      swap_sources=None, flexbody_options=None):
    for kind, section, reader in [('prop', 'props', core.prop_row_mesh), ('flex', 'flexbodies', core.flexbody_row_mesh)]:
        array = core.transform_helpers.extract_named_array(body, section)
        # 2026-11-18: A named optional control and its disabled trigger still
        # ship in generated JBeam. Preserve their binding without enabling it.
        if wanted and swap_sources is None:
            array = array or '[]'
            transformed = core._section_node_transform_rows(array)
            rows = ((index, core.resolve_jbeam_row_strings(transformed.get(start, array[start:end]), variables or {}))
                    for index, (start, end) in enumerate(core._active_top_level_spans(array, modifiers=False)))
        else:
            rows = core.indexed_resolved_rows(array or '[]', variables or {})
        for index, row in rows:
            mesh = reader(row)
            if not mesh or mesh not in context.objects or wanted and mesh not in wanted:
                continue
            # 2026-11-29: meshs.lua::process excludes light emitters from requestMesh.
            if kind == 'prop' and mesh in ('SPOTLIGHT', 'POINTLIGHT'):
                continue
            if declared is not None:
                declared.add(mesh)
            if kind == 'prop':
                rotation, _ = core.prop_rest_rotation_override(row, positions)
                matrix = core.prop_row_world_matrix(row, positions, context.mesh_pivots.get(mesh), inherited, rotation, variables)
            else:
                source = swap_sources[mesh] if swap_sources is not None else mesh
                options = inherited if flexbody_options is None else flexbody_options
                matrix = core.flexbody_row_source_matrix(row, options, variables, source_object=context.objects[source])
            if matrix is not None:
                yield index, (mesh, kind, np.asarray(matrix), row)


def bindings(core, context, body, positions, wanted=(), inherited=(), variables=None, *, declared=None,
             flexbody_options=None):
    return [binding for _, binding in _indexed_bindings(core, context, body, positions, wanted, inherited, variables,
                                                        declared=declared, flexbody_options=flexbody_options)]


def _placed_surfaces(core, context, candidates, centre, wanted, shifts, *, frame_rows=(), frame_reach=0.):
    # 2026-11-24: An unhighlighted Rally control can have over 200 fitted
    # candidates. Visit each DAE together, and reuse exact world-space bounds
    # to reject distant meshes before parsing their geometry for another box.
    sources = {}
    stamps = {}
    for mesh, *_ in candidates:
        if mesh in sources:
            continue
        obj = context.objects[mesh]
        archive = getattr(obj, 'dae_source_zip', None) or getattr(context, 'source_zip', None)
        if archive not in stamps:
            try:
                stat = Path(archive).stat()
                stamps[archive] = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
            except (TypeError, OSError):
                stamps[archive] = None
        sources[mesh] = (str(archive), getattr(obj, 'dae_path', ''))
    cached = getattr(context, '_trigger_follow_bounds', None)
    if cached is None or any(path in cached[0] and cached[0][path] != stamp for path, stamp in stamps.items()):
        context._trigger_follow_geometry = {}
        cached = context._trigger_follow_bounds = ({}, {})
    cached[0].update(stamps)
    bounds = cached[1]
    seen = set()
    for mesh, kind, matrix, row in sorted(candidates, key=lambda item: sources[item[0]]):
        on_frame = kind == 'flex' and row in frame_rows
        reach = max(.04, frame_reach) if on_frame else .04
        rebase = kind == 'flex' and not core.flexbody_row_needs_node_translation(context, mesh)
        shift = tuple(shifts[mesh]) if kind == 'prop' and mesh in shifts else ()
        key = sources[mesh], mesh, kind, matrix.tobytes(), rebase, shift
        if (key, on_frame) in seen:
            continue
        seen.add((key, on_frame))
        if not wanted and key in bounds:
            low, high = bounds[key]
            if np.linalg.norm(np.maximum(np.maximum(low - centre, centre - high), 0)) > reach:
                continue
        geometry = source_geometry(core, context, mesh)
        node = getattr(context, '_instance_mesh_sources', {}).get(mesh, mesh)
        if geometry is None or node not in geometry.nodes:
            continue
        if rebase or shift:
            matrix = matrix.copy()
            offset = -geometry.node_matrices[node][:3, 3] if rebase else shift
            matrix[:3, 3] += matrix[:3, :3] @ offset
        surface = points(matrix, triangles_for(geometry, node, prop=kind == 'prop'))
        if not len(surface):
            continue
        low, high = surface.reshape(-1, 3).min(0), surface.reshape(-1, 3).max(0)
        if len(bounds) >= 4096 and key not in bounds:
            bounds.pop(next(iter(bounds)))
        bounds[key] = low, high
        if wanted or np.linalg.norm(np.maximum(np.maximum(low - centre, centre - high), 0)) <= reach:
            yield mesh, kind, matrix, geometry, surface, low, high, on_frame


def _frame_mounts(core, body, trigger, candidates):
    # 2026-11-24: events.lua::processTriggers attaches the trigger to three
    # nodes. meshs.lua::processFlexbodies binds meshes to node groups. A door
    # or latch can put its interaction volume ahead of that shared surface.
    refs = tuple(trigger.get(key) for key in ('idRef:', 'idX:', 'idY:'))
    if not all(isinstance(ref, str) for ref in refs) or len(set(refs)) != 3:
        return set(), set(), {}
    nodes = core.transform_helpers.extract_named_array(body, 'nodes') or '[]'
    memberships = {}
    for row in core.iter_jbeam_table_rows(nodes):
        ref = row.get('id')
        if ref in refs and not row.get('disable'):
            if ref in memberships:
                return set(), set(), {}
            memberships[ref] = set(core.jbeam_group_names(row.get('group')))
    if len(memberships) != 3:
        return set(), set(), {}
    groups = {g for g in set.intersection(*memberships.values()) if not g.startswith('$')}
    if not groups:
        return set(), set(), {}
    local = {row['mesh'] for row in core.iter_jbeam_table_rows(
        core.transform_helpers.extract_named_array(body, 'flexbodies') or '[]')
        if isinstance(row.get('mesh'), str) and groups.intersection(core.jbeam_group_names(row.get('[group]:')))}
    mounts, mesh_groups = set(), {}
    for mesh, kind, _, row in candidates:
        shared = groups.intersection(core.flexbody_row_groups(row) or ()) if kind == 'flex' else set()
        if shared:
            mounts.add(row)
        if mesh in mesh_groups:
            mesh_groups[mesh].intersection_update(shared)
        else:
            mesh_groups[mesh] = shared
    return local, mounts, mesh_groups


def _unique_nearest(ranked):
    if not ranked:
        return None
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    best = ranked[0]
    if any(abs(item[0]-best[0]) < HOST_TIE_METRES and (item[2] != best[2] or not np.allclose(item[4], best[4]))
           for item in ranked[1:]):
        return None
    return best


def _interaction_volume(core, row, positions):
    size = row.get('size')
    if row.get('type') == 'sphere':
        radius = abs(size) if isinstance(size, (int, float)) else 0.
        return None, None, radius, radius
    if row.get('type', 'box') != 'box' or not isinstance(size, dict) or not all(
            isinstance(size.get(k), (int, float)) for k in 'xyz'):
        return None, None, 0., 0.
    rotations = [row.get(key, {}) for key in ('baseRotation', 'rotation')]
    if not all(isinstance(v, dict) and all(isinstance(n, (int, float)) for n in v.values()) for v in rotations):
        return None, None, 0., 0.
    refs = [row[key] for key in ('idRef:', 'idX:', 'idY:')]
    frame = core.trigger_frame(*(positions[ref] for ref in refs)) if all(ref in positions for ref in refs) else None
    if frame is None:
        return None, None, 0., 0.
    axes = core.trigger_box_axes(frame, *(tuple(v.get(k, 0.) for k in 'xyz') for v in rotations))
    half = np.asarray(core.trigger_box_extents(size)) * .5
    return axes, half, min(half), np.linalg.norm(half)


def _stationary_frame(core, context, conversion, local, mesh_groups, ranked, mounted):
    # 2026-11-28: events.lua/processTriggers fixes the box to its three nodes.
    # A panel and its trim can be equally close and share those same nodes.
    # In that case an unchanged pose needs no individual mesh owner.
    tied = {item[2] for items in (mounted, ranked) for item in items
            if item[0] - items[0][0] < HOST_TIE_METRES}
    if not local.intersection(tied) or not set.intersection(*(mesh_groups[name] for name in tied)):
        return None
    modes = core.active_part_modes(conversion)
    for mesh in tied:
        mode = modes.get(mesh, core.MODE_SKIP)
        if mode == core.MODE_SKIP:
            continue
        if (mode != core.MODE_TRANSLATE or core.part_translate_magnitude(context, conversion, mesh, mode)
                or any(core.additional_translation(conversion, mesh, mode))):
            return None
    sources = getattr(context, '_instance_mesh_sources', {})
    return FollowOwner({'kind': 'frame', 'host': None, 'mode': core.MODE_SKIP, 'transform': np.eye(4).tolist(),
                        'frame_meshes': sorted({sources.get(mesh, mesh) for mesh in tied})})


class SwapReceiver(NamedTuple):
    mesh: str
    kind: str
    matrix: np.ndarray
    row: str
    part: str
    index: int


class FittedSwaps:
    """Receiving rows that actually render the source control in this selection."""

    def __init__(self, core, context, conversion, selected, positions, *, swap_cache=None):
        modes = core.active_part_modes(conversion)
        sources = {receiver: donor for receiver, donor in core.structural_mirror_sources(context, conversion, modes).items()
                   if modes[receiver] == core.MODE_MIRROR_STRUCTURAL}
        self.by_source = {}
        self.fitted = set()
        if not sources or selected is None:
            return
        if swap_cache is None:
            swap_cache = {}
        groups = core.node_groups_for_selection(selected, lambda part, section:
            core.part_named_array_for_context(context, part, section))
        for instance in core.selected_part_instances(selected):
            part = str(instance.get('part_id') or '')
            found = core.part_body_for_context(context, part)
            if not found:
                continue
            names = core.transform_helpers.extract_part_mesh_names(found[0])
            if sources.keys().isdisjoint(names) and not any(name.startswith('$') for name in names):
                continue
            rows = _indexed_bindings(core, context, found[0], positions, sources, core.part_instance_options(instance),
                                     core.part_instance_variable_scope(selected, instance), swap_sources=sources,
                                     flexbody_options=core.part_instance_options(instance, 'flexbodies'))
            for index, (receiver, kind, matrix, row) in rows:
                if kind == 'flex' and not core.flexbody_row_is_bound(row, groups):
                    continue
                if kind == 'prop' and not core.prop_row_nodes_present(
                        row, _swap_node_groups(core, context, selected, swap_cache)):
                    continue
                self.fitted.add((receiver, kind))
                target = SwapReceiver(receiver, kind, matrix, row, part, index)
                self.by_source.setdefault(sources[receiver], []).append(target)

    def destination(self, mesh, kind, stock_matrix, pivot, rebase, shifts):
        # 2026-12-02: A one-way copy leaves its original control in place. A
        # source drawn by several fitted rows has no unique receiving control.
        targets = self.by_source.get(mesh, ())
        if (mesh, kind) not in self.fitted or len(targets) != 1:
            return None
        receiver = targets[0]
        if receiver.kind != kind:
            return None
        target = receiver.matrix.copy()
        if kind == 'prop':
            target[:3, 3] += target[:3, :3] @ shifts.get(receiver.mesh, (0., 0., 0.))
        elif rebase:
            target[:3, 3] -= target[:3, :3] @ pivot
        target = np.asarray(swapped_mesh_matrix(target.tolist(), kind))
        try:
            relative = target @ np.linalg.inv(stock_matrix)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(relative).all() or not np.allclose(relative[:3, :3].T @ relative[:3, :3], np.eye(3),
                                                            rtol=0, atol=1e-5):
            return None
        return receiver, relative


def resolve(core, context, conversion, body, trigger_id, positions, target_hand, *, record=None, selected=None,
            swap_cache=None):
    """2026-11-18: Authoritative highlight first, saved geometric host otherwise."""
    from beamxp.jbeam_structures import _table_rows

    placements = core.authored_trigger_placements(body, positions)
    if trigger_id not in placements:
        return None
    anchor, centre = placements[trigger_id]
    effective_row = None
    for section in core.TRIGGER_SECTIONS:
        table = core.transform_helpers.extract_named_array(body, section)
        if not table:
            continue
        try:
            decoded = sjson.decode(table)
        except ValueError:
            continue
        for _, _, _, row in _table_rows(decoded):
            if row.get('id') == trigger_id:
                effective_row = row
        if effective_row is not None:
            break
    if effective_row is None:
        return None
    # 2026-11-18: events.lua/processTriggers passes mesh to setHighlightMeshes;
    # names here are exact engine references, never substring classifications.
    raw = effective_row.get('mesh') or []
    highlights = {v for v in ([raw] if isinstance(raw, str) else raw) if isinstance(v, str) and v in context.objects}
    host = (record or {}).get('host')
    wanted = ({host} if host in highlights else highlights) or ({host} if host in context.objects else set())
    if selected is not None:
        # 2026-11-18: Mesh names can be instanced or refer to an inactive option.
        # Resolve actual slot instances before attributing to a nearby surface.
        def fitted(names, declared=None):
            result = []
            for instance in core.selected_part_instances(selected):
                found = core.part_body_for_context(context, str(instance.get('part_id') or ''))
                if found:
                    result.extend(bindings(core, context, found[0], positions, names,
                                           core.part_instance_options(instance),
                                           core.part_instance_variable_scope(selected, instance), declared=declared,
                                           flexbody_options=core.part_instance_options(instance, 'flexbodies')))
            return result

        declared = set() if wanted and not raw else None
        candidates = fitted(wanted, declared)
        # 2026-11-28: A project-wide geometric host can belong to a different trim.
        # Only its absence from the fitted declarations allows a fresh proximity lookup.
        if declared is not None and not declared:
            wanted = set()
            candidates = fitted(wanted)
    else:
        candidates = bindings(core, context, body, positions, wanted)
    if selected is None and wanted - {item[0] for item in candidates}:
        for other, _filename in context.part_body_index.values():
            if other != body:
                candidates.extend(bindings(core, context, other, positions, wanted))
    from beamxp.prop_origin_repair import preview_shifts, repairs

    shifts = preview_shifts(core, context, repairs(core, context, conversion)) if hasattr(context, 'preview_by_id') else {}
    local, mounts, mesh_groups = _frame_mounts(core, body, effective_row, candidates) if not wanted else (set(), set(), {})
    axes, half, inner, outer = _interaction_volume(core, effective_row, positions) if mounts else (None, None, 0., 0.)
    reach = .04 + np.linalg.norm(np.subtract(anchor, centre))
    ranked, mounted, contacts = [], [], []
    for mesh, kind, matrix, geometry, surface, low, high, on_frame in _placed_surfaces(
            core, context, candidates, centre, wanted, shifts,
            frame_rows=mounts, frame_reach=max(outer, reach)):
        distance = surface_distance(centre, surface)
        candidate = (distance, float(np.linalg.norm(high-low)), mesh, kind, matrix, geometry)
        if wanted or distance <= .04:
            ranked.append(candidate)
        if on_frame:
            mounted.append(candidate)
            if outer > 0 and distance <= outer and (
                    distance <= inner or surface_intersects_box(surface, centre, axes, half)):
                contacts.append(candidate)
    best = _unique_nearest(ranked)
    # 2026-11-29: events.lua/processTriggers mounts the volume on idRef/idX/idY.
    # A single fitted flexbody both sharing those nodes and intersecting the actual
    # volume is stronger evidence than the nearest incidental body or trim surface.
    if len(contacts) == 1:
        nearest_prop = any(item[3] == 'prop' and item[0] - ranked[0][0] < HOST_TIE_METRES for item in ranked)
        if not nearest_prop:
            best = contacts[0]
    if best is None and not wanted:
        # 2026-11-24: A shared node frame alone cannot attach a remote switch.
        # Compare all fitted surfaces on that frame, including child parts.
        reach = ranked[0][0] + HOST_TIE_METRES if ranked else reach
        mounted = [item for item in mounted if item[0] <= reach]
        best = _unique_nearest(mounted)
        if best is None and mounted:
            return _stationary_frame(core, context, conversion, local, mesh_groups, ranked, mounted)
        if best is not None and best[2] not in local:
            best = None
    if best is None:
        return None
    _, _, mesh, kind, matrix, geometry = best
    mode = core.active_part_modes(conversion).get(mesh, core.MODE_SKIP)
    transform = np.eye(4)
    node = getattr(context, '_instance_mesh_sources', {}).get(mesh, mesh)
    pivot = geometry.node_matrices[node][:3, 3]
    attachment = {}
    if mode == core.MODE_MIRROR_STRUCTURAL and selected is not None:
        from beamxp.trigger_latches import operates_part_latch

        if not operates_part_latch(core, context, body, trigger_id):
            if swap_cache is None:
                swap_cache = {}
            if 'rows' not in swap_cache:
                swap_cache['rows'] = FittedSwaps(core, context, conversion, selected, positions, swap_cache=swap_cache)
            rebase = kind == 'flex' and not core.flexbody_row_needs_node_translation(context, mesh)
            target = swap_cache['rows'].destination(mesh, kind, matrix, pivot, rebase, shifts)
            if target is not None:
                receiver, transform = target
                attachment.update(swap_receiver=receiver.mesh, swap_receiver_part=receiver.part,
                                  swap_receiver_index=receiver.index)
                refs = swap_frame_nodes(core, context, selected, effective_row, positions, receiver.row, kind,
                                        swap_cache=swap_cache)
                if refs is not None:
                    attachment['swap_frame'] = refs
    elif mode in {core.MODE_MIRROR, core.MODE_TRANSLATE, core.MODE_MIRROR_POSITION}:
        delta = core.signed_delta_for_target(target_hand, core.part_translate_magnitude(context, conversion, mesh, mode))
        transform[:3, 3] = core.add_offset((delta, 0., 0.), core.additional_translation(conversion, mesh, mode))
        if mode == core.MODE_MIRROR:
            transform[0, 0] = -1.
        elif mode == core.MODE_MIRROR_POSITION:
            transform[0, 3] -= 2 * matrix[0, 3]
    return FollowOwner({'host': mesh, 'kind': kind, 'mode': mode, 'transform': transform.tolist(),
                        **attachment,
                        **({'source_mesh': node} if node != mesh else {}),
                        'matrix': matrix.tolist(), 'pivot': pivot.tolist(),
                        'point': list(centre), 'anchor': list(anchor)})


def correction_regions(export_info):
    result = {}
    carrier = export_info.get('carrier', {}).get('node_id')
    if carrier:
        result[carrier] = REFLECTION.tolist()
    for item in export_info.get('rigid_symmetric_nodes', []):
        matrix = np.eye(4)
        matrix[:3, :3] = item['rigid_rotation_matrix_world']
        matrix[:3, 3] = item['rigid_translation_world_metres']
        result[item['node_id']] = matrix.tolist()
    return result


def final_transform(data, correction=None):
    base = np.asarray(data['transform'])
    if not correction or data['mode'] != 'mirror':
        return base
    placement = np.asarray(data['matrix'])
    adoption = correction.get('mesh_adoption')
    if data['kind'] == 'prop':
        if not adoption:
            return base
        from beamxp.mesh_adoption import preview_prop_matrix

        node = np.eye(4)
        node[:3, 3] = data['pivot']
        return preview_prop_matrix(base @ placement, node, adoption) @ np.linalg.inv(placement)
    if adoption:
        rigid = np.asarray(adoption['transform'])
    else:
        if 'geometry' not in correction:
            from beamxp.mesh_preview import load_dae_geometry

            correction['geometry'] = load_dae_geometry(correction['path'])
        geometry = correction['geometry']
        point = points(np.linalg.inv(placement), data['point'])
        ranked = []
        for node, matrix in correction.get('regions', {}).items():
            if node not in geometry.nodes:
                continue
            matrix = np.asarray(matrix)
            source = points(np.linalg.inv(matrix), triangles_for(geometry, node))
            ranked.append((surface_distance(point, source), matrix))
        if not ranked:
            return base
        ranked.sort(key=lambda item: item[0])
        rigid = ranked[0][1]
        if any(abs(distance-ranked[0][0]) < 1e-5 and not np.allclose(matrix, rigid) for distance, matrix in ranked[1:]):
            return base
    return base @ placement @ REFLECTION @ rigid @ np.linalg.inv(placement)


def _set(core, values, columns, key, value):
    from beamxp.jbeam_structure_visuals import _set_field

    _set_field(values, columns, key, value)


def _xyz(values):
    return dict(zip('xyz', map(float, values)))


def write_pose(core, row, columns, data, transform, frame, *, mark=True):
    """2026-11-18: Preserve trigger orientation as well as its corner anchor."""
    values = sjson.decode(row)
    axes = np.asarray(data['axes']).T
    target = np.asarray(transform)[:3, :3] @ axes
    basis = np.asarray(frame).T
    signs = np.ones(3)
    if np.linalg.det(basis.T @ target) < 0:
        target[:, 0] *= -1
        signs[0] = -1
    # 2026-11-18: triggerLabelPlacement.lua/applyTriggerRotationsInPlace uses
    # Rz(y) Ry(-z) Rx(-x). Factor out the unchanged action rotation.
    rotation = data['rotation']
    action = np.asarray(core.euler_matrix3((-rotation[0], -rotation[2], rotation[1])))
    base = basis.T @ target @ action.T
    angles = core.euler_from_matrix3(base.tolist())
    _set(core, values, columns, 'baseRotation', _xyz((-angles[0], angles[2], -angles[1])))
    anchor = points(transform, data['anchor_world'])
    # 2026-11-21: events.lua/_globalBaseTranslation applies inherited slot
    # transforms too. Undo the complete resolved stack on both export passes.
    transform_row = json.dumps({f'{kind}{index}': vector for kind, index, vector in data['node_transforms']}) \
        if 'node_transforms' in data else row
    _set(core, values, columns, 'baseTranslationGlobal', _xyz(core.pos_before_node_transforms(transform_row, tuple(anchor))))
    _set(core, values, columns, 'baseTranslation', _xyz((0, 0, 0)))
    _set(core, values, columns, 'translation', _xyz((0, 0, 0)))
    if isinstance(data['size'], dict):
        size = dict(data['size'])
        size['x'] = float(size.get('x', 0)) * signs[0]
        _set(core, values, columns, 'size', size)
    if mark:
        _set(core, values, columns, 'beamxpFollow', {**data, 'frame': frame})
    return json.dumps(values, separators=(',', ':'))


def _fitted_swap_node_groups(core, context, selected):
    from beamxp.jbeam_structures import _table_rows
    from beamxp.source_analysis_inputs import source_analysis_inputs

    # 2026-12-02: A child control often uses nodes declared in its parent door.
    # The global position index can include unfitted parts; use only the final
    # fitted declaration of each node, with its table and slot group options.
    inputs = source_analysis_inputs(context)
    memberships = {}
    for instance in core.selected_part_instances(selected):
        part_id = str(instance.get('part_id') or '')
        array = core.part_named_array_for_context(context, part_id, 'nodes')
        if not array:
            continue
        inherited = core.part_instance_options(instance)
        variables = core.part_instance_variable_scope(selected, instance)
        def node_groups(array=array, inherited=inherited, variables=variables):
            try:
                table = sjson.decode(core.resolve_jbeam_row_strings(array, variables))
            except ValueError:
                return {}
            inherited = tuple(core.resolve_jbeam_row_strings(text, variables) for text in inherited)
            return {row['id']: core.jbeam_group_names(row.get('group'))
                    for *_, row in _table_rows(table, inherited) if isinstance(row.get('id'), str)
                    and row.get('disable') is not True
                    and not (isinstance(row.get('variables'), dict) and row['variables'].get('disable') is True)}
        memberships.update(inputs.get(core, 'trigger-swap-node-groups', (array, *inherited), variables, node_groups))
    return memberships


def _swap_node_groups(core, context, selected, swap_cache):
    if 'node_groups' not in swap_cache:
        swap_cache['node_groups'] = _fitted_swap_node_groups(core, context, selected)
    return swap_cache['node_groups']


def swap_frame_nodes(core, context, selected, trigger, positions, receiver_row, kind, *, swap_cache=None):
    """2026-12-02: Locate the live node frame of a fitted Swap Mesh receiver."""
    source = tuple(trigger.get(key) for key in ('idRef:', 'idX:', 'idY:'))
    if selected is None or not all(isinstance(n, str) and n in positions for n in source):
        return None
    groups = set(core.flexbody_row_groups(receiver_row) or ()) if kind == 'flex' else set()
    prop_refs = ()
    if kind == 'prop':
        try:
            values = sjson.decode(receiver_row)
        except ValueError:
            return None
        prop_refs = tuple(values[2:5]) if isinstance(values, list) else ()
        if (len(prop_refs) != 3 or not all(isinstance(n, str) and n in positions for n in prop_refs)
                or len(set(prop_refs)) != 3 or prop_refs == source):
            return None
    if not groups and not prop_refs:
        return None

    if swap_cache is None:
        swap_cache = {}
    memberships = _swap_node_groups(core, context, selected, swap_cache)

    if kind == 'prop':
        target = prop_refs
    else:
        # 2026-12-02: Prefer authored lateral IDs on the receiving group. For
        # arbitrary IDs accept only a unique geometric match on that same group.
        candidates = {n: positions[n] for n, joined in memberships.items()
                      if n in positions and not groups.isdisjoint(joined)}
        target = []
        for ref in source:
            twin = core.mirror_lateral_node_id(ref)
            if twin != ref and twin in candidates:
                target.append(twin)
                continue
            x, y, z = positions[ref]
            near = [n for n, p in candidates.items()
                    if max(abs(p[0]+x), abs(p[1]-y), abs(p[2]-z)) <= core.rewriting._MIRROR_NODE_TOLERANCE]
            if len(near) != 1:
                return None
            target.append(near[0])
        if not groups.intersection(*[memberships[n] for n in target]):
            return None
    if (len(target) != 3 or not all(isinstance(n, str) and n in memberships and n in positions for n in target)
            or len(set(target)) != 3 or tuple(target) == source or core.trigger_frame(*(positions[n] for n in target)) is None):
        return None
    return tuple(target)


def rewrite(core, row, columns, positions, owner, inherited_options=(), variables=None):
    from beamxp.jbeam_structures import _table_rows

    values = sjson.decode(core.resolve_jbeam_row_strings(row, variables or {}))
    _, _, _, effective = next(_table_rows([list(columns), values]))
    refs = [effective.get(key, effective.get(key + ':')) for key in ('idRef', 'idX', 'idY')]
    frame = core.trigger_frame(*(positions[n] for n in refs))
    placement = core.trigger_placement_frame(*(positions[n] for n in refs)) or frame
    rotation = tuple(float(effective.get('rotation', {}).get(a, 0)) for a in 'xyz')
    base = tuple(float(effective.get('baseRotation', {}).get(a, 0)) for a in 'xyz')
    # 2026-11-21: Keep only resolved node operations, not the whole variable
    # scope, so final correction can repeat the inverse without another scan.
    operations = core.node_transform_ops(core.node_transform_source_texts(row, inherited_options), variables)
    # 2026-11-21: Store tuples, not nodeOffset/nodeMove dictionary keys: the
    # lexical node-operation reader must not treat attachment metadata as JBeam.
    node_transforms = [[kind, index, vector] for (kind, index), vector in operations.items()]
    # 2026-11-18: Explicit global anchors are authored before node transforms.
    global_anchor = effective.get('baseTranslationGlobal')
    if global_anchor is not None:
        transform_row = json.dumps({f'{kind}{index}': vector for kind, index, vector in node_transforms})
        anchor = core.pos_after_node_transforms(transform_row, tuple(global_anchor.get(a, 0) for a in 'xyz'))
    else:
        anchor = core.local_to_world(placement, tuple(effective.get('baseTranslation', {}).get(a, 0) for a in 'xyz'))
    translation = np.asarray([effective.get('translation', {}).get(a, 0) for a in 'xyz'])
    anchor = np.asarray(anchor) + np.asarray(placement[1:]).T @ translation
    data = {**owner.data, 'anchor_world': anchor.tolist(), 'axes': core.trigger_box_axes(frame, base, rotation),
            'rotation': rotation, 'size': effective.get('size', {}), 'node_transforms': node_transforms}
    if target := data.get('swap_frame'):
        # 2026-12-02: events.lua/processTriggers calls set(idRef,idX,idY)
        # before applying the global rest anchor. Rebind all three or the
        # control still travels with the old door once either door opens.
        output = sjson.decode(row)
        for key, node in zip(('idRef', 'idX', 'idY'), target):
            _set(core, output, columns, key, node)
        row = json.dumps(output, separators=(',', ':'))
        frame = core.trigger_frame(*(positions[n] for n in target))
    return write_pose(core, row, columns, data, owner[2], frame[1:])


def patch_export(core, directory, corrections):
    """2026-11-18: Reuse the accepted texture preparation after JBeam generation."""
    changed = 0
    for path in sorted(directory.rglob('*.jbeam')):
        text = path.read_text(encoding='utf-8')
        if 'beamxpFollow' not in text:
            continue
        output = text
        masked = core.transform_helpers.mask_comments_preserve_offsets(text)
        for match in reversed(list(re.finditer(r'"triggers2?"\s*:[\s,]*\[', masked))):
            start = match.end()-1
            end = core.transform_helpers.find_matching(text, start, '[', ']')+1
            array = text[start:end]
            columns = core.trigger_column_names(array)
            edits = []
            for lo, hi in core._active_top_level_spans(array, modifiers=False):
                row = array[lo:hi]
                if 'beamxpFollow' not in row:
                    continue
                values = sjson.decode(row)
                data = next((v['beamxpFollow'] for v in values if isinstance(v, dict) and 'beamxpFollow' in v), None)
                if data is None or data['host'] not in corrections:
                    continue
                transform = final_transform(data, corrections[data['host']])
                edits.append((lo, hi, write_pose(core, row, columns, data, transform, data['frame'])))
            for lo, hi, replacement in reversed(edits):
                array = array[:lo] + replacement + array[hi:]
            changed += len(edits)
            output = output[:start]+array+output[end:]
        if output != text:
            path.write_text(output, encoding='utf-8')
    return changed


def corrected_boxes(boxes, corrections):
    result = []
    for box in boxes:
        data = box.get('follow')
        if data is not None:
            matrix = final_transform(data, corrections.get(data['host']))
            box = {**box, 'vertices': points(matrix, box['vertices_stock']).tolist()}
        result.append(box)
    return result
