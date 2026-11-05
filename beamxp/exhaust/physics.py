"""2026-11-01: Targeted node/attachment plan retaining the authored exhaust graph."""

import json
from collections import defaultdict, deque

import numpy as np

from beamxp.jbeam_structures import StructurePlan

from .splice import rotate, unit


def flow_direction(nodes, rows, owner):
    # 2026-11-01: combustionEngineThermals.lua/buildExhaustTree consumes
    # isExhaust on nodes and beams; names and mesh orientation do not establish flow.
    flags = {row.effective.get('isExhaust') for row in rows if row.part == owner and row.section == 'beams'
             and row.effective.get('isExhaust')}
    labels = flags - {True}
    if not flags or len(labels) > 1:
        raise ValueError('Selected part has no unambiguous isExhaust flow graph')
    if not labels:
        labels = {node.effective.get('isExhaust') for node in nodes.values()
                  if node.effective.get('isExhaust') and node.effective.get('isExhaust') is not True} or {True}
    candidates = []
    for label in sorted(labels, key=str):
        adjacency = defaultdict(set)
        for row in rows:
            if row.section == 'beams' and row.effective.get('isExhaust') in (True, label) and len(row.refs) == 2:
                a, b = row.refs
                if a in nodes and b in nodes:
                    adjacency[a].add(b)
                    adjacency[b].add(a)
        roots = [name for name, node in nodes.items() if node.effective.get('isExhaust') in (True, label)]
        distances = {name: 0 for name in roots}
        queue = deque(roots)
        while queue:
            current = queue.popleft()
            for neighbour in adjacency[current]:
                if neighbour not in distances:
                    distances[neighbour] = distances[current]+1
                    queue.append(neighbour)
        own = sorted((name for name in adjacency if nodes[name].part == owner and name in distances), key=distances.get)
        if len(own) >= 2:
            candidates.append((own, distances, adjacency))
    if len(candidates) != 1:
        raise ValueError('No unique engine-connected isExhaust flow graph')
    own, distances, adjacency = candidates[0]
    if any(len(adjacency[name]) > 2 for name in own):
        raise ValueError('Branched exhaust sections are not supported yet')
    if sum(distances[name] == distances[own[0]] for name in own) != 1:
        raise ValueError('Ambiguous engine-side exhaust attachment')
    upstream = {nodes[name].part for name, distance in distances.items() if distance < distances[own[0]]}
    return own[0], own[-1], upstream, set(own), adjacency


def project_path(path, point):
    vectors = np.diff(path, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths < 1e-9):
        raise ValueError('Degenerate exhaust centreline')
    fractions = np.clip(np.sum((point-path[:-1])*vectors, axis=1)/(lengths**2), 0, 1)
    points = path[:-1]+fractions[:, None]*vectors
    index = np.linalg.norm(points-point, axis=1).argmin()
    return points[index], float(np.r_[0., np.cumsum(lengths)][index]+fractions[index]*lengths[index]), unit(vectors[index])


def sample_path(path, fraction):
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    distance = np.clip(fraction, 0, 1)*cumulative[-1]
    i = min(int(np.searchsorted(cumulative, distance, side='right')-1), len(lengths)-1)
    return path[i]+(path[i+1]-path[i])*(distance-cumulative[i])/lengths[i], unit(path[i+1]-path[i])


def map_node(mapping, point):
    path, bridge = mapping['source_path'], mapping['bridge']
    a = project_path(path, mapping['inlet'])[1]
    b = project_path(path, mapping['outlet'])[1]
    if b <= a+1e-6:
        raise ValueError('Exhaust splice reverses source flow')
    point = np.asarray(point, dtype=float)
    anchor, distance, tangent = project_path(path, point)
    if distance <= a:
        return tuple(point), 'original'
    if distance >= b:
        return tuple(point*[-1, 1, 1]), 'mirrored'
    destination, new_tangent = sample_path(bridge, (distance-a)/(b-a))
    return tuple(destination+rotate((point-anchor)[None], tangent, new_tangent)[0]), 'bridge'


def plan_physics(core, context, nodes, rows, owner, mapping, object_modes):
    start, finish, upstream, flow_nodes, adjacency = flow_direction(nodes, rows, owner)
    plan = StructurePlan()
    errors, attachments, regions = [], [], {}
    targets = {}
    owner_meshes = [row for row in rows if row.part == owner and row.section == 'flexbodies']
    if len(owner_meshes) != 1:
        errors.append('Selected exhaust part shares its structure with multiple meshes')
    for name, node in nodes.items():
        if node.part == owner:
            targets[name], regions[name] = map_node(mapping, node.position)
    # 2026-11-01: A downstream assembly moves only when ALL its active meshes
    # already have an explicit mirror choice. Selecting a pipe is not consent
    # to relocate an otherwise unchanged exhaust filter/box.
    downstream = {nodes[n].part for n in adjacency[finish] if nodes[n].part != owner and nodes[n].part not in upstream}
    already_placed = set()
    for part in downstream:
        meshes = [row.effective.get('mesh') for row in rows if row.part == part and row.section == 'flexbodies']
        if not meshes or any(object_modes.get(mesh) != core.MODE_MIRROR for mesh in meshes):
            anchors = [n for n in adjacency[finish] if nodes[n].part == part]
            # 2026-11-01: An externally corrected downstream assembly can
            # already sit at the new outlet. Accept that only when its flow
            # attachment is demonstrably closer after this reroute.
            if meshes and all(object_modes.get(mesh, core.MODE_SKIP) == core.MODE_SKIP for mesh in meshes) and anchors and all(np.linalg.norm(np.array(nodes[n].position)-targets[finish])+.01 <
                               np.linalg.norm(np.array(nodes[n].position)-nodes[finish].position) for n in anchors):
                already_placed.add(part)
                continue
            errors.append(f'Downstream connection to {part} does not follow the mirrored outlet; check its actual placement/transform')
            continue
        for name, node in nodes.items():
            if node.part == part:
                targets[name] = tuple(np.asarray(node.position)*[-1, 1, 1])
                regions[name] = 'mirrored'
    for name, target in targets.items():
        node = nodes[name]
        if not node.editable:
            errors.append(f'Node {name} has an unsupported expression, repeated instance or transform')
            continue
        local = core.pos_before_node_transforms(json.dumps(node.raw), target, (), node.variables)
        actual = core.pos_after_node_transforms(json.dumps(node.raw), local, (), node.variables)
        if not np.isfinite(local).all() or np.linalg.norm(np.array(actual)-target) > 1e-7:
            errors.append(f'Cannot represent node {name} through its authored transforms')
            continue
        row = next(row for row in rows if row.part == node.part and row.section == 'nodes' and row.index == node.index)
        plan.edits[row.key] = {row.header.index(key): round(float(value), 9)
                               for key, value in zip(('posX', 'posY', 'posZ'), local)}
        plan.positions[name] = tuple(map(float, target))
        plan.before_positions[name] = node.position
    for row in rows:
        touched = set(row.refs) & targets.keys()
        if not touched:
            continue
        if row.section not in ('beams', 'triangles', 'quads', 'nodes'):
            if row.section not in ('flexbodies',):
                errors.append(f'Unsupported exhaust-linked {row.section} in {row.part}')
            continue
        replacements = {}
        if row.section == 'beams' and len(row.refs) == 2 and len(touched) == 1:
            moved = next(iter(touched))
            external = next(ref for ref in row.refs if ref not in touched)
            if external not in nodes:
                if not row.effective.get('optional'):
                    errors.append(f'Unresolved attachment node {external}')
                continue
            if regions[moved] == 'mirrored' and nodes[external].part not in upstream | already_placed and not row.effective.get('isExhaust'):
                desired = np.array(nodes[external].position)*[-1, 1, 1]
                candidates = [n for n, node in nodes.items() if node.part == nodes[external].part
                              and np.linalg.norm(np.array(node.position)-desired) < .001]
                if len(candidates) == 1:
                    counterpart = candidates[0]
                    for column, key in enumerate(row.header):
                        if key.endswith(':') and row.effective.get(key) == external:
                            replacements[column] = counterpart
                    attachments.append({'part': row.part, 'from': external, 'to': counterpart})
                elif np.linalg.norm(np.array(targets[moved])-nodes[moved].position) > .001:
                    errors.append(f'No unique positional counterpart for mount {external}')
        if row.section in ('triangles', 'quads'):
            if not set(row.refs) <= targets.keys():
                errors.append(f'Collision face crosses the exhaust boundary in {row.part}')
                continue
            before = np.array([nodes[n].position for n in row.refs])
            after = np.array([targets[n] for n in row.refs])
            if np.linalg.norm(np.cross(after[1]-after[0], after[2]-after[0])) < 1e-8:
                errors.append(f'Collapsed collision face in {row.part}')
            if all(regions[n] == 'mirrored' for n in row.refs):
                columns = [i for i, key in enumerate(row.header) if key.endswith(':')]
                for destination, source in zip(columns[1:], reversed(columns[1:])):
                    replacements[destination] = row.values[source]
            elif any(regions[n] != 'original' for n in row.refs):
                # 2026-11-01: A signed volume tracks orientation relative to
                # a nearby support node, unlike a world-normal dot product
                # which mistakes a rigid bend beyond 90 degrees for inversion.
                normal = np.cross(before[1]-before[0], before[2]-before[0])
                supports = [n for n in targets if nodes[n].part == row.part and n not in row.refs
                            and abs(normal @ (np.array(nodes[n].position)-before[0])) > 1e-9]
                if not supports:
                    errors.append(f'Cannot establish collision winding in {row.part}')
                    continue
                support = min(supports, key=lambda n: np.linalg.norm(np.array(nodes[n].position)-before.mean(0)))
                old_volume = normal @ (np.array(nodes[support].position)-before[0])
                new_volume = np.cross(after[1]-after[0], after[2]-after[0]) @ (np.array(targets[support])-after[0])
                if abs(new_volume) < 1e-9:
                    errors.append(f'Collapsed support volume in {row.part}')
                elif old_volume * new_volume < 0:
                    columns = [i for i, key in enumerate(row.header) if key.endswith(':')]
                    for destination, source in zip(columns[1:], reversed(columns[1:])):
                        replacements[destination] = row.values[source]
        if replacements:
            plan.edits.setdefault(row.key, {}).update(replacements)
    for row in rows:
        if row.section == 'beams' and len(row.refs) == 2 and set(row.refs) <= nodes.keys():
            a, b = [targets.get(n, nodes[n].position) for n in row.refs]
            if set(row.refs) & targets.keys() and np.linalg.norm(np.array(a)-b) < 1e-6:
                errors.append(f'Exhaust correction collapses beam {row.refs}')
    plan.visual_parts.add(owner)
    report = {'nodes': {n: {'before': list(nodes[n].position), 'after': list(map(float, p)), 'region': regions[n]}
                        for n, p in targets.items()}, 'attachments': attachments,
              'errors': sorted(set(errors)), 'engine_node': start, 'outlet_node': finish,
              'flow_node_ids_preserved': sorted(flow_nodes)}
    return plan, report
