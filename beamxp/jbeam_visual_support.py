"""2026-11-17: Assess visual reach for reporting without changing physical plans."""

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from beamxp.jbeam_structure_assessment import visual_only_meshes
from beamxp.jbeam_structure_bindings import (
    bound_members,
    generated_node_groups,
    groups_for,
)
from beamxp.jbeam_structure_diagnostics import checkpoint

VERSION = 2


def refresh(core, context, config, selected, modes, magnitudes, hand, excluded, plan):
    """2026-11-17: Refresh report evidence without invalidating physical artifact IDs."""
    if getattr(plan, 'visual_support_revision', 0) == VERSION:
        return False
    from beamxp.jbeam_structures import _mesh_transform
    from beamxp.source_structure_cache import source_graph_for_selection

    positions = core.selected_node_positions_for_config(context, config)
    nodes, rows, *_ = source_graph_for_selection(core, context, selected, positions)
    plan.visual_support = assess(core, nodes, rows, plan,
        lambda mesh: _mesh_transform(core, context, config, mesh, modes, magnitudes, hand),
        excluded, surface_reader(core, context), getattr(plan, 'fallback_attempts', ()))
    plan.visual_support_revision = VERSION
    return True


def surface_reader(core, context):
    from beamxp.jbeam_structure_geometry import surface_vertices
    from beamxp.jbeam_structure_visuals import effective_row_text

    def read(row):
        try:
            matrix = core.flexbody_row_source_matrix(
                effective_row_text(row.header, row.effective), source_object=context.objects.get(row.effective["mesh"])
            )
        except (TypeError, ValueError, KeyError):
            return None
        placement = core.ResolvedMeshPosition((0., 0., 0.), (tuple(tuple(line) for line in matrix),))
        return surface_vertices(core.surface_triangles_for_resolved_placement(context, row.effective['mesh'], placement))
    return read


def _effective(row, edits):
    result = dict(row.effective)
    for column, value in edits.get(row.key, {}).items():
        if column < len(row.header):
            result[row.header[column]] = value
        elif isinstance(value, dict):
            result.update(value)
    return result


def _reach(points, nodes):
    if not np.isfinite(nodes).all():
        return None
    nodes = np.unique(nodes, axis=0)
    if len(nodes) < 3 or np.linalg.matrix_rank(nodes - nodes[0]) < 2:
        return None
    # 2026-11-17: common/jbeam/sections/meshs.lua::processFlexbodies binds
    # declared _group_nodes. Compare the mesh's authored reach to those nodes,
    # including three-node coverage so one nearby node cannot pass alone.
    # This measures visual proximity, not the engine's deformation weights.
    distances = cKDTree(nodes).query(points, k=3)[0]
    return distances[:, (0, 2)].max(axis=0)


def assess(core, nodes, rows, plan, transform_for, excluded, row_cloud, attempts=(), *, generated_groups=None):
    from beamxp.jbeam_structures import RIDES_ON_MOVED_REASON, SHARED_BINDING_REASON

    if plan.graph_errors:
        return {}
    blocked = visual_only_meshes(plan)
    by_mesh, decisions = defaultdict(list), defaultdict(list)
    for row in rows:
        if row.section in {'flexbodies', 'props'}:
            by_mesh[row.effective.get('mesh')].append(row)
    for decision in plan.decisions:
        for mesh in decision['meshes']:
            decisions[mesh].append(decision)
    eligible = {mesh for mesh in blocked if by_mesh[mesh]
                and all(row.section == 'flexbodies' and row.part not in excluded for row in by_mesh[mesh])
                and all(d.get('reason') in {RIDES_ON_MOVED_REASON, SHARED_BINDING_REASON}
                        or d.get('physicalAssemblyCorrected') for d in decisions[mesh])}
    original = groups_for(nodes)
    groups = {group: set(names) for group, names in original.items()}
    for row in rows:
        if row.section == 'nodes' and row.key in plan.edits:
            effective = _effective(row, plan.edits)
            name = effective.get('id')
            if name not in nodes:
                continue
            for members in groups.values():
                members.discard(name)
            for group in core.jbeam_group_names(effective.get('group')):
                groups.setdefault(group, set()).add(name)
    before = {name: node.position for name, node in nodes.items()}
    generated = generated_node_groups(core, rows) if generated_groups is None else generated_groups
    after = {**before, **plan.positions}
    results = {}
    for mesh in sorted(eligible):
        checkpoint()
        transform = transform_for(mesh)
        if transform is None or not np.isfinite(transform).all():
            continue
        instances = []
        for row in by_mesh[mesh]:
            source = core.jbeam_group_names(row.effective.get('[group]:'))
            target = core.jbeam_group_names(_effective(row, plan.edits).get('[group]:'))
            source_names = sorted(bound_members(source, original, generated))
            target_names = sorted(bound_members(target, groups, generated))
            if not source_names or not target_names:
                break
            cloud = row_cloud(row)
            if cloud is None or not len(cloud):
                break
            points = np.asarray(cloud, dtype=float)[:, :3]
            if not np.isfinite(points).all():
                break
            reach = _reach(points, np.asarray([before[n] for n in source_names], dtype=float))
            if reach is None:
                break
            moved = points.copy()
            moved[:, 0] = transform[0] * moved[:, 0] + transform[1]
            if not np.isfinite(moved).all():
                break
            instances.append((row, target_names, moved, reach))
        else:
            candidates = [('accepted', after, (), None)]
            bound = {n for _, names, _, _ in instances for n in names}
            for index, attempt in enumerate(attempts):
                # 2026-11-17: A provisional fit needs another unresolved host.
                # Never use this mesh's own failed move, combine incompatible
                # attempts, override accepted positions, or clear both sides
                # of a circular dependency through visual reassessment.
                dependencies = sorted(set(attempt['meshes']) & (blocked - eligible))
                targets = attempt['targets']
                if (not dependencies or not bound.intersection(targets) or not targets.keys() <= before.keys()
                        or any(not np.isfinite(p).all() for p in targets.values())
                        or any(np.linalg.norm(np.asarray(p) - plan.positions[n]) > 1e-6
                               for n, p in targets.items() if n in plan.positions)):
                    continue
                candidates.append(('proposed', {**after, **targets}, dependencies, index))
            for basis, positions, dependencies, index in candidates:
                checkpoint()
                measurements = []
                for row, names, moved, reach in instances:
                    target_reach = _reach(moved, np.asarray([positions[n] for n in names], dtype=float))
                    if target_reach is None or np.any(target_reach > reach + 1e-6):
                        break
                    measurements.append({'part': row.part, 'row': row.index, 'vertices': len(moved),
                                         'sourceReach': float(reach[0]), 'supportReach': float(target_reach[0]),
                                         'sourceThirdReach': float(reach[1]), 'supportThirdReach': float(target_reach[1])})
                else:
                    results[mesh] = {'basis': basis, 'dependencies': list(dependencies), 'instances': measurements}
                    if index is not None:
                        results[mesh]['proposalIndex'] = index
                    break
    return results


def description(evidence):
    if evidence['basis'] == 'proposed':
        return ('The flexbody stays within its original support reach on proposed JBeam. '
                'Physical correction is still pending for: ' + ', '.join(evidence['dependencies']) + '.')
    return 'The flexbody stays within its original support reach on the final JBeam; no additional physical correction is needed.'
