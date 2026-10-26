"""2026-10-26: Recover small assemblies embedded in broader visual groups."""

from __future__ import annotations

import math

from beamxp.jbeam_structure_bindings import (
    EXACT_MIRROR_TOLERANCE,
    SUPPORT_EXACT,
    groups_for,
)


def _signature(node):
    return tuple(repr(node.effective.get(key)) for key in
                 ("nodeWeight", "nodeMaterial", "collision", "selfCollision", "fixed"))


def _point(transform, point):
    return (transform[0] * point[0] + transform[1], point[1], point[2])


def shared_binding_candidates(core, nodes, rows, transform_for, rejected, covered, excluded_parts, row_cloud,
                              blocked_meshes=()):
    """Split a dedicated reflected binding into moving nodes and existing supports.

    2026-10-26: meshs.lua/processFlexbodies supplies every declared group node
    to addNodeBinding; group overlap alone does not establish physical ownership.
    Require a dedicated, consistently transformed group within one part. Its
    exactly mirrored members remain fixed supports; only unmatched nodes move.
    Differently transformed meshes must bind through broader groups and retain
    exact nearest-node distances at every vertex. Physical mounts still use the
    ordinary validator.
    """
    groups = groups_for(nodes)
    flex = [(row, set(core.jbeam_group_names(row.effective.get("[group]:"))))
            for row in rows if row.section == "flexbodies"]
    candidates, seen = [], set()
    for row, declared in flex:
        mesh = row.effective.get("mesh")
        if not isinstance(mesh, str):
            continue
        transform = transform_for(mesh)
        if mesh not in rejected or transform is None or transform[0] != -1 or row.part in excluded_parts:
            continue
        for group in sorted(declared):
            key = (row.part, group, transform)
            if key in seen:
                continue
            seen.add(key)
            members = groups.get(group, set())
            if (not members or members & covered
                    or any(nodes[name].part != row.part or not nodes[name].editable for name in members)):
                continue
            own_rows = [other for other, names in flex if group in names]
            if any(other.part in excluded_parts or transform_for(other.effective.get("mesh")) != transform
                   for other in own_rows):
                continue
            anchors, moving = {}, set()
            for name in sorted(members):
                expected = _point(transform, nodes[name].position)
                matches = [other for other, node in nodes.items()
                           if node.part == row.part and _signature(node) == _signature(nodes[name])
                           and math.dist(expected, node.position) <= EXACT_MIRROR_TOLERANCE]
                if len(matches) > 1:
                    break
                if matches:
                    anchors[name] = matches[0]
                else:
                    moving.add(name)
            else:
                if not moving or not anchors or moving & set(anchors.values()):
                    continue
                # 2026-10-26: A prop frame is an explicit positional dependency,
                # not a broad skinning group; it cannot use this exception.
                if any(other.section == "props" and moving.intersection(other.refs) for other in rows):
                    continue
                protected = _protected_support(nodes, flex, groups, members, moving, transform,
                                               transform_for, excluded_parts, row_cloud, blocked_meshes)
                if protected is None:
                    continue
                candidates.append({"meshes": {other.effective["mesh"] for other in own_rows},
                                   "nodes": moving, "transform": transform, "anchors": anchors,
                                   "evidence": {"sourceGroup": group, "fixedSupports": anchors,
                                                "protectedMeshes": protected}})
    return candidates


def shared_binding_support(core, nodes, rows, candidate, transform_for, excluded_parts, row_cloud,
                           other_positions, blocked_meshes=()):
    """2026-10-26: Recheck support with every other accepted candidate in place."""
    groups = groups_for(nodes)
    flex = [(row, set(core.jbeam_group_names(row.effective.get("[group]:"))))
            for row in rows if row.section == "flexbodies"]
    return _protected_support(nodes, flex, groups, groups[candidate["evidence"]["sourceGroup"]],
                              candidate["nodes"], candidate["transform"], transform_for,
                              excluded_parts, row_cloud, blocked_meshes, other_positions)


def _protected_support(nodes, flex, groups, members, moving, transform, transform_for, excluded_parts, row_cloud,
                       blocked_meshes=(), other_positions=None):
    import numpy as np
    from scipy.spatial import cKDTree

    checked = []
    for row, declared in flex:
        bound = set().union(*(groups.get(group, set()) for group in declared))
        if not bound & moving:
            continue
        mesh = row.effective.get("mesh")
        if not isinstance(mesh, str):
            return None
        other_transform = transform_for(mesh)
        if other_transform == transform:
            continue
        if (row.part in excluded_parts or mesh in blocked_meshes or any(group not in groups for group in declared)
                or any(groups[group] <= members for group in declared if groups[group] & moving)
                or len(bound - moving) < 3):
            return None
        cloud = row_cloud(row)
        if cloud is None or len(cloud) == 0:
            return None
        points = np.asarray(cloud, dtype=float)[:, :3]
        if not np.isfinite(points).all():
            return None
        positions = {name: (other_positions or {}).get(name, nodes[name].position) for name in bound}
        before = cKDTree([positions[name] for name in sorted(bound)])
        after = cKDTree([_point(transform, nodes[name].position) if name in moving else positions[name]
                        for name in sorted(bound)])
        worst = 0.0
        # 2026-10-26: Check both stock art and its requested placement, so a
        # differently moved child cannot lose support at its new location.
        for placement in {(1.0, 0.0), other_transform or (1.0, 0.0)}:
            placed = points.copy()
            placed[:, 0] = placement[0] * placed[:, 0] + placement[1]
            change = float(np.abs(before.query(placed)[0] - after.query(placed)[0]).max())
            if change > SUPPORT_EXACT:
                return None
            worst = max(worst, change)
        checked.append({"part": row.part, "mesh": mesh, "vertices": len(points), "supportChange": worst})
    return checked
