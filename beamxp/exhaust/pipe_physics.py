"""2026-11-15: Resolve pipe attachments from accepted JBeam movement and reshape its own nodes."""

import copy
import heapq
import json
from collections import defaultdict

import numpy as np

from beamxp.jbeam_structure_bindings import groups_for
from beamxp.jbeam_structures import StructurePlan

from .physics import project_path


def effective_row(row, plan):
    effective = copy.deepcopy(row.effective)
    for column, value in plan.edits.get(row.key, {}).items():
        if column < len(row.header):
            effective[row.header[column]] = copy.deepcopy(value)
        elif isinstance(value, dict):
            effective.update(copy.deepcopy(value))
    return effective


def rejected_attachment_detail(rows, baseline, anchors):
    # 2026-11-15: Report the latest rejected proposal involving the missing
    # moving attachment. A failure elsewhere in the vehicle is not evidence
    # against this pipe, and an earlier failed attempt is not its final result.
    for attempt in reversed(getattr(baseline, 'fallback_attempts', ())):
        if not anchors.intersection(attempt.get('targets', ())):
            continue
        keys = {tuple(key) for key in attempt.get('rows', ())}
        affected = [row for row in rows if row.key in keys]
        meshes = sorted({row.effective['mesh'] for row in rows if row.section in ('flexbodies', 'props')
                         and any(row.part == other.part for other in affected)
                         and isinstance(row.effective.get('mesh'), str)})
        owners = meshes or sorted({row.part for row in affected})
        names = sorted({name for row in affected for name in row.refs})
        location = ', '.join(owners)
        if names:
            location += ' (nodes '+', '.join(names)+')'
        reason = str(attempt.get('reason') or '')
        return (' Connected assembly rejected: '+reason + (' Affected: '+location+'.' if location else '')) if reason else ''
    return ''


def attachment_ends(core, nodes, rows, owner, baseline, modes):
    own = {name for name, node in nodes.items() if node.part == owner}
    if len(own) < 2 or any(not nodes[name].editable for name in own):
        raise ValueError('Pipe requires uniquely owned, editable supporting nodes')
    groups = groups_for(nodes)
    reflected_evidence = set()
    for row in rows:
        if row.section != 'flexbodies' or modes.get(row.effective.get('mesh')) != core.MODE_MIRROR:
            continue
        if row.part == owner:
            continue
        for group in core.jbeam_group_names(row.effective.get('[group]:')):
            reflected_evidence.update(groups.get(group, ()))
    fixed, moving, links = [], [], []
    adjacency = defaultdict(list)
    for row in rows:
        if row.section != 'beams' or len(row.refs) != 2 or not set(row.refs) <= nodes.keys():
            continue
        inside = own.intersection(row.refs)
        if len(inside) == 2:
            a, b = row.refs
            distance = float(np.linalg.norm(np.asarray(nodes[a].position)-nodes[b].position))
            adjacency[a].append((b, distance)); adjacency[b].append((a, distance))
            continue
        if len(inside) != 1:
            continue
        internal = next(iter(inside))
        external = next(n for n in row.refs if n not in own)
        effective = effective_row(row, baseline)
        fields = [key for key, value in row.effective.items() if key.endswith((':', ':nodes')) and value == external]
        if len(fields) != 1:
            raise ValueError(f'Ambiguous pipe attachment reference {external}')
        target_name = effective.get(fields[0])
        if target_name not in nodes:
            raise ValueError(f'Unresolved final pipe attachment {target_name}')
        before = np.asarray(nodes[external].position, dtype=float)
        after = np.asarray(baseline.positions.get(target_name, nodes[target_name].position), dtype=float)
        identity = bool(np.linalg.norm(after-before) <= 1e-6)
        reflection = bool(np.linalg.norm(after-before*[-1, 1, 1]) <= 1e-6)
        role = 'mount'
        if identity and external not in reflected_evidence:
            fixed.append((internal, external)); role = 'fixed'
        elif reflection and external in reflected_evidence and np.linalg.norm(after-before) > 1e-6:
            moving.append((internal, external)); role = 'mirrored'
        links.append({'part': row.part, 'index': row.index, 'node': internal, 'source_anchor': external,
                      'target_anchor': target_name, 'before': before.tolist(), 'after': after.tolist(), 'role': role})
    if not fixed or not moving:
        blocked = {link['source_anchor'] for link in links
                   if link['role'] == 'mount' and link['source_anchor'] in reflected_evidence}
        detail = rejected_attachment_detail(rows, baseline, blocked) if not moving else ''
        raise ValueError('Pipe needs a fixed attachment and an accepted mirrored attachment on a connected mesh.'+detail)
    roots = {name for name, _ in fixed}
    distances = {name: 0. for name in roots}
    queue = [(0., name) for name in roots]
    heapq.heapify(queue)
    while queue:
        distance, name = heapq.heappop(queue)
        if distance != distances[name]:
            continue
        for other, length in adjacency[name]:
            candidate = distance+length
            if candidate < distances.get(other, float('inf')):
                distances[other] = candidate
                heapq.heappush(queue, (candidate, other))
    candidates = {name for name, _ in moving}
    if not candidates <= distances.keys():
        raise ValueError('Pipe supporting nodes have no connected route between the attachments')
    maximum = max(distances[name] for name in candidates)
    distal = sorted(name for name in candidates if distances[name] >= maximum-1e-7)
    if maximum <= 1e-7 or any(np.linalg.norm(np.asarray(nodes[name].position)-nodes[distal[0]].position) > .001 for name in distal[1:]):
        raise ValueError('Pipe moving-end attachment is ambiguous')
    fixed_anchors = sorted({name for _, name in fixed})
    start = np.mean([nodes[name].position for name in fixed_anchors], axis=0)
    finish = np.asarray(nodes[distal[0]].position, dtype=float)
    return start, finish, {'fixed_anchors': fixed_anchors, 'moving_node': distal[0], 'attachments': links}


def map_outward(point, geometry):
    path = np.asarray(geometry.get('mapping_path', geometry['source_path']))
    entry = project_path(path, np.asarray(geometry['entry_loop']))[1]
    finish = project_path(path, np.asarray(geometry['exit_loop']))[1]
    distance = project_path(path, np.asarray(point))[1]
    point = np.asarray(point, dtype=float)
    if distance <= entry+1e-8:
        return tuple(point), 'original'
    result = point*[-1, 1, 1]
    if distance < finish-1e-8:
        result[0] += 2*geometry['reflection_plane_x']
        return tuple(result), 'elbow'
    return tuple(result), 'mirrored'


def plan_outward(core, nodes, rows, owner, geometry, baseline, attachment_report):
    own = {name for name, node in nodes.items() if node.part == owner}
    targets, regions = {}, {}
    plan = StructurePlan()
    errors, beams = [], []
    for name in sorted(own):
        node = nodes[name]
        target, region = map_outward(node.position, geometry)
        targets[name], regions[name] = target, region
        if not node.editable:
            errors.append(f'Pipe node {name} is not uniquely editable'); continue
        # 2026-11-15: nodeBeam.lua/processNodes applies rotate/offset/move before
        # stage2.lua/addBeamByData derives rest lengths from the final endpoints.
        local = core.pos_before_node_transforms(json.dumps(node.raw), target, (), node.variables)
        actual = core.pos_after_node_transforms(json.dumps(node.raw), local, (), node.variables)
        if not np.isfinite(local).all() or np.linalg.norm(np.asarray(actual)-target) > 1e-7:
            errors.append(f'Cannot represent pipe node {name} through its authored transforms'); continue
        row = next(r for r in rows if r.part == owner and r.section == 'nodes' and r.index == node.index)
        plan.edits[row.key] = {row.header.index(key): round(float(value), 9)
                               for key, value in zip(('posX', 'posY', 'posZ'), local)}
        plan.positions[name] = target
        plan.before_positions[name] = node.position
    # 2026-11-15: Keep the pipe's authored node graph; an arbitrary path
    # projection must never merge previously distinct supporting nodes.
    identifiers = sorted(targets)
    for i, name in enumerate(identifiers):
        for other in identifiers[:i]:
            if (np.linalg.norm(np.asarray(nodes[name].position)-nodes[other].position) > 1e-6
                    and np.linalg.norm(np.asarray(targets[name])-targets[other]) < 1e-6):
                errors.append(f'Pipe correction merges supporting nodes {name} and {other}')
    final_positions = {name: targets.get(name, baseline.positions.get(name, node.position)) for name, node in nodes.items()}
    for row in rows:
        if not own.intersection(row.refs):
            continue
        if row.section not in ('beams', 'triangles', 'quads', 'nodes', 'flexbodies'):
            errors.append(f'Unsupported pipe-linked {row.section} in {row.part}'); continue
        effective = effective_row(row, baseline)
        fields = [key for key in row.header if key.endswith((':', ':nodes'))]
        refs = [effective.get(key) for key in fields]
        if row.section == 'beams':
            if len(refs) != 2 or not set(refs) <= nodes.keys():
                errors.append(f'Unresolved pipe mounting beam in {row.part}'); continue
            before = np.array([baseline.positions.get(n, nodes[n].position) for n in refs])
            after = np.array([final_positions[n] for n in refs])
            old_length, new_length = [float(np.linalg.norm(p[1]-p[0])) for p in (before, after)]
            if new_length < 1e-6:
                errors.append(f'Pipe correction collapses beam {refs}')
            # 2026-11-15: stage2.lua/addBeamByData derives SUPPORT rest length
            # from the endpoints too; preserve its authored bounds and spring law.
            if effective.get('beamType', '|NORMAL') not in ('|NORMAL', 'NORMAL', 0, '|SUPPORT', 7) and abs(new_length-old_length) > 1e-6:
                errors.append(f'Pipe correction changes a specialised beam in {row.part}')
            beams.append({'part': row.part, 'index': row.index, 'nodes': refs,
                          'before_length': old_length, 'after_length': new_length})
        if row.section in ('triangles', 'quads'):
            if row.part != owner or not set(row.refs) <= own:
                errors.append(f'Collision face crosses the pipe boundary in {row.part}'); continue
            source = np.array([nodes[n].position for n in row.refs])
            destination = np.array([targets[n] for n in row.refs])
            normal = np.cross(source[1]-source[0], source[2]-source[0])
            area = float(np.linalg.norm(normal))
            new_normal = np.cross(destination[1]-destination[0], destination[2]-destination[0])
            if area < 1e-10 or np.linalg.norm(new_normal) < 1e-10:
                errors.append(f'Pipe collision face collapses in {row.part}'); continue
            center = source.mean(0)
            epsilon = max(float(np.ptp(source, axis=0).max())*1e-5, 1e-6)
            mapped, region = map_outward(center, geometry)
            support, support_region = map_outward(center+normal/area*epsilon, geometry)
            orientation = float(new_normal @ (np.asarray(support)-mapped))
            if region != support_region or abs(orientation) < np.linalg.norm(new_normal)*epsilon*1e-5:
                errors.append(f'Pipe collision orientation is ambiguous in {row.part}'); continue
            columns = [i for i, key in enumerate(row.header) if key.endswith((':', ':nodes'))]
            # 2026-11-15: Use the mapping's oriented side, including planar
            # source structures, to preserve collision winding after bending.
            order = [columns[0], *reversed(columns[1:])] if orientation < 0 else columns
            plan.edits[row.key] = {column: row.values[source_column] for column, source_column in zip(columns, order)}
    plan.visual_parts.add(owner)
    report = {**attachment_report, 'nodes': {name: {'before': list(nodes[name].position), 'after': list(targets[name]),
                                                   'region': regions[name]} for name in sorted(own)},
              'beams': beams, 'errors': sorted(set(errors)), 'node_ids_preserved': sorted(own)}
    return plan, report
