"""2026-10-25: Bind reflected art to verified existing physical node groups."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict

from beamxp.jbeam_structure_motion import option_replacements

# 2026-10-25: A mirror image this close is the same node, give or take float
# noise in the authored coordinates. The user's symmetry tolerance can widen
# it; anything accepted beyond this is reported as a concern.
EXACT_MIRROR_TOLERANCE = 1e-7


def groups_for(nodes):
    groups = defaultdict(set)
    for name, node in nodes.items():
        for group in node.groups:
            groups[group].add(name)
    return groups


def _signature(node):
    # 2026-10-25: The declaring part is not compared. A handed twin is always
    # another part (Percheron door_L/door_R), so keying on it refused every
    # door although its nodes mirror to 0.00 mm with identical properties.
    return tuple(repr(node.effective.get(key)) for key in
                 ("nodeWeight", "nodeMaterial", "collision", "selfCollision", "fixed"))


def _node_counterparts(nodes, members, transform, tolerance, diagnostics=None):
    tolerance = max(tolerance, EXACT_MIRROR_TOLERANCE)
    mapping = {}
    found = {}
    for name in sorted(members):
        point = nodes[name].position
        expected = (transform[0] * point[0] + transform[1], point[1], point[2])
        matches = [(math.dist(node.position, expected), other) for other, node in nodes.items()
                   if _signature(node) == _signature(nodes[name])
                   and math.dist(node.position, expected) < tolerance]
        compatible = bool(matches)
        if len(matches) > 1:
            # 2026-10-25: a wider tolerance may take in neighbours; only an
            # exact image still settles which one is meant.
            matches = [match for match in matches if match[0] < EXACT_MIRROR_TOLERANCE]
        if len(matches) != 1:
            if diagnostics is not None:
                geometric = [other for other, node in nodes.items() if math.dist(node.position, expected) < tolerance]
                diagnostics.update(failure="node-properties" if geometric and not compatible else "node-geometry",
                                   node=name)
            return None
        found[name] = matches[0][0]
        mapping[name] = matches[0][1]
    if not mapping or len(set(mapping.values())) != len(mapping):
        return None
    return mapping, found


def equivalent_group(nodes, rows, groups, source, transform, tolerance=EXACT_MIRROR_TOLERANCE, deviations=None,
                     diagnostics=None):
    """Match the complete bound set and its internal passive constraints."""
    matched = _node_counterparts(nodes, groups[source], transform, tolerance, diagnostics)
    if matched is None:
        return None
    mapping, found = matched
    matches = [group for group, names in groups.items() if names == set(mapping.values())]
    if source in matches:
        # 2026-10-25: Rebinding to exactly the same nodes changes neither
        # physics nor visual support; asymmetric internal beam tuning stays
        # where authored. Only spatial coverage is asserted in this case.
        target = source
    elif len(matches) == 1:
        target = matches[0]
    else:
        return None
    if deviations is not None:
        deviations.update({name: error for name, error in found.items() if error >= EXACT_MIRROR_TOLERANCE})
    if target == source:
        return source

    def constraints(names, remap):
        result = Counter()
        for row in rows:
            if not row.refs or not set(row.refs) <= names or row.section not in {"beams", "triangles", "quads", "hydros", "torsionbars", "torsionHydros"}:
                continue
            # 2026-10-25: Reusing support must not equate actuators through
            # geometry alone. Passive beams, triangles and quads supply
            # sufficient evidence; a collision triangle on the Percheron's
            # off-road knuckles is compared, not treated as an actuator.
            if row.section not in {"beams", "triangles", "quads"}:
                if diagnostics is not None:
                    diagnostics.update(failure="actuator", section=row.section)
                return None
            refs = tuple(sorted(remap.get(name, name) for name in row.refs))
            # 2026-10-25: Damage-group labels stay with the existing support;
            # this operation changes no physics or mesh damage-group fields.
            # So does a triangle's own ``group``: each Percheron door labels its
            # collision triangles with its own side's group.
            options = {key: value for key, value in row.effective.items()
                       if key not in {"breakGroup", "deformGroup", "group"}
                       and not (":" in key and key.split(":", 1)[1] in ("", "nodes"))}
            if row.section == "beams":
                # 2026-10-30: vehicle/jbeam/stage2.lua/pushToPhysics uses
                # checkNum(beam.beamPrecompression, 1). Explicit unity and
                # an absent value are equivalent; other force-law fields stay.
                options.setdefault("beamPrecompression", 1)
            result[(row.section, refs, json.dumps(options, sort_keys=True))] += 1
        return result

    before = constraints(groups[source], mapping)
    after = constraints(groups[target], {})
    if before and after and before != after and diagnostics is not None:
        old = {(section, refs): json.loads(options) for section, refs, options in before}
        new = {(section, refs): json.loads(options) for section, refs, options in after}
        fields = sorted({key for record in old.keys() & new.keys()
                         for key in old[record].keys() | new[record].keys()
                         if old[record].get(key) != new[record].get(key)})
        diagnostics.update(failure="constraint-properties" if fields else "constraint-topology", fields=fields)
    return target if before and before == after else None


def swapped_support(core, nodes, rows, groups, row, twin, tolerance=EXACT_MIRROR_TOLERANCE):
    """Whether a Swap Mesh row's own groups support its twin's reflected art.

    2026-10-25: generation.py renames a swapped flexbody to ``<twin>_xp_rhd``
    (the twin's geometry reflected) and leaves its ``[group]`` alone, so the
    art lands on this side's nodes. Those nodes support it when the twin's
    groups, reflected, are this row's groups: the two handed structures are
    mirror images, within the user's tolerance. Nothing is edited.
    """
    names = list(core.jbeam_group_names(row.effective.get("[group]:")))
    if not names or any(group not in groups for group in names):
        return None
    twin_rows = [other for other in rows if other.section == "flexbodies" and other.effective.get("mesh") == twin]
    if not twin_rows:
        return {"meshes": [row.effective.get("mesh")], "status": "visual-only",
                "reason": "Swap Mesh twin is not bound in this trim."}
    misses = []
    failures = []
    for other in twin_rows:
        twin_groups = list(core.jbeam_group_names(other.effective.get("[group]:")))
        if not twin_groups or any(group not in groups for group in twin_groups):
            continue
        deviations = {}
        diagnostic = {}
        reflected = [equivalent_group(nodes, rows, groups, group, (-1.0, 0.0), tolerance, deviations, diagnostic)
                     for group in twin_groups]
        if diagnostic:
            failures.append(diagnostic)
        if sorted(map(str, reflected)) == sorted(names):
            decision = {"meshes": [row.effective.get("mesh")], "status": "existing",
                        "reason": "Verified the twin's physical groups mirror this row's own.",
                        "sourceGroups": twin_groups, "targetGroups": names}
            if deviations:
                decision["mirrorDeviations"] = {name: round(error, 6) for name, error in sorted(deviations.items())}
            return decision
        if len(twin_groups) == len(names):
            misses.append(mirror_miss(nodes, set().union(*(groups[group] for group in twin_groups)),
                                      set().union(*(groups[group] for group in names))))
    decision = {"meshes": [row.effective.get("mesh")], "status": "visual-only",
                "reason": "Swap Mesh twin's physical groups are not a mirror image of this row's own."}
    property_failure = next((item for item in failures if item["failure"] == "constraint-properties"), None)
    if property_failure:
        decision.update(reason="Swap Mesh support has different physical constraint properties: "
                        + ", ".join(property_failure["fields"]) + ".", equivalenceFailure=property_failure)
    elif failures and all(item["failure"] == "node-properties" for item in failures):
        decision.update(reason="Swap Mesh support has different physical node properties.", equivalenceFailure=failures[0])
    if misses and math.isfinite(min(misses)):
        decision["mirrorMiss"] = round(min(misses), 6)
    return decision


def mirror_miss(nodes, source, target):
    """The furthest any source node's reflection sits from a target node.

    2026-10-25: Only for reporting a refusal, so geometry alone: the
    Percheron's right mirror arm weighs its nodes 0.5 against the left's 0.4,
    and comparing like nodes only hid its 146 mm miss entirely.
    """
    worst = 0.0
    for name in source:
        point = nodes[name].position
        expected = (-point[0], point[1], point[2])
        worst = max(worst, min((math.dist(nodes[other].position, expected) for other in target), default=math.inf))
    return worst


def existing_bindings(core, nodes, rows, transform_for, excluded_parts, tolerance=EXACT_MIRROR_TOLERANCE,
                      swap_sources=None):
    groups = groups_for(nodes)
    edits, decisions, handled = {}, [], set()
    memberships = defaultdict(set)
    for row in rows:
        if row.section != "flexbodies" or row.part in excluded_parts:
            continue
        mesh = row.effective.get("mesh")
        if mesh in (swap_sources or {}):
            decision = swapped_support(core, nodes, rows, groups, row, swap_sources[mesh], tolerance)
            if decision is not None:
                decisions.append(decision)
                handled.add(row.key)
            continue
        transform = transform_for(mesh)
        if transform is None or any(row.effective.get(key) for key in ("breakGroup", "deformGroup")):
            continue
        names = core.jbeam_group_names(row.effective.get("[group]:"))
        if not names or any(group not in groups for group in names):
            continue
        bound = set().union(*(groups[group] for group in names))
        if any(nodes[name].part in excluded_parts for name in bound):
            continue
        deviations = {}
        replacements = [equivalent_group(nodes, rows, groups, group, transform, tolerance, deviations) for group in names]
        proposed = {name: set(values) for name, values in memberships.items()}
        virtual = {}
        for index, source in enumerate(names):
            if replacements[index] is not None:
                continue
            match = _node_counterparts(nodes, groups[source], transform, tolerance)
            if match is None:
                continue
            destination = set(match[0].values())
            # 2026-10-30: An unnamed exact counterpart can acquire a private
            # binding. Ambiguous existing labels retain their previous guard.
            if any(members == destination for members in groups.values()):
                continue
            if any(nodes[n].part in excluded_parts for n in destination):
                continue
            digest = hashlib.sha256(json.dumps([source, sorted(destination)]).encode()).hexdigest()[:16]
            target = "beamxp_binding_" + digest
            if target in groups and groups[target] != destination:
                continue
            if equivalent_group(nodes, rows, {**groups, target: destination}, source, transform,
                                tolerance, deviations) != target:
                continue
            virtual[target] = destination
            replacements[index] = target
            for name in destination:
                proposed.setdefault(name, set()).add(target)
        if any(group is None for group in replacements):
            continue
        combined = {**groups, **virtual}
        if any(nodes[name].part in excluded_parts for group in replacements for name in combined[group]):
            continue
        membership_edits = _membership_edits(nodes, rows, proposed)
        if membership_edits is None:
            continue
        # 2026-10-25: No ownership gate. A flexbody's [group] only chooses the
        # nodes that deform it (meshs.lua/processFlexbodies); it moves no
        # physics, so a mesh on its own part's nodes is held to the same
        # evidence as any other. The gate kept the Percheron's off-road
        # knuckles (FL/FR on axle_F_live) from swapping onto each other's
        # exactly mirrored groups.
        column = row.header.index("[group]:")
        if column >= len(row.values):
            continue
        memberships = proposed
        groups.update(virtual)
        for key, values in membership_edits.items():
            edits.setdefault(key, {}).update(values)
        if replacements != list(names):
            edits[row.key] = {column: replacements}
        handled.add(row.key)
        decision = {"meshes": [mesh], "status": "rebound" if replacements != list(names) else "existing",
                    "reason": "Verified existing physical groups support the transformed mesh.",
                    "sourceGroups": list(names), "targetGroups": replacements}
        if virtual:
            decision["bindingNodes"] = sorted({n for members in virtual.values() for n in members})
        if deviations:
            decision["mirrorDeviations"] = {name: round(error, 6) for name, error in sorted(deviations.items())}
        decisions.append(decision)
    return edits, decisions, handled


def _membership_edits(nodes, rows, memberships):
    """2026-10-30: Stage literal memberships atomically, preserving old groups."""
    edits = {}
    for name, additions in memberships.items():
        node = nodes[name]
        matches = [row for row in rows if row.section == "nodes" and row.effective.get("id") == name]
        if (len(matches) != 1 or matches[0].part != node.part
                or "$" in json.dumps(node.raw.get("group"))):
            return None
        row = matches[0]
        edits[row.key] = option_replacements(row.header, row.values, {"group": sorted(set(node.groups) | additions)})
    return edits


# 2026-10-25: Ashley's allowance for a rider's new support: its vertices may sit
# on average up to 110% as far from their nearest node as on their old group.
SUPPORT_REACH_ALLOWANCE = 1.1
# Vertex coordinates are authored floats; a change below this is no change.
SUPPORT_EXACT = 1e-6
# Evenly strided vertices measured per row; keeps the vertex-by-node distance
# matrix to tens of megabytes on a dense mesh.
SUPPORT_MAX_VERTICES = 4000


def _distances(points, nodes_xyz):
    import numpy as np

    squared = (points ** 2).sum(1)[:, None] + (nodes_xyz ** 2).sum(1)[None] - 2 * points @ nodes_xyz.T
    return np.sqrt(np.maximum(squared, 0.0))


def vertex_support_bindings(core, nodes, rows, after, transform_for, meshes, riders, excluded_parts, row_cloud,
                            tolerance=EXACT_MIRROR_TOLERANCE, row_correspondence=None):
    """Verify, or rebind, the visual support of meshes no physical plan moved.

    2026-10-25: meshs.lua/processFlexbodies skins a flexbody to its declared
    groups' nodes and nothing else, so its ``[group]`` is visual support only.
    A row's art is supported when each vertex's distance to its nearest node
    of the group changes by no more than the symmetry tolerance once the mesh
    (``transform_for``) and the nodes (``after``) are both converted. That
    holds for the Percheron's cab trim on its handed cab group and its leaf
    U-bolts on axles whose driveline nodes sit off centre.

    A mesh in ``riders`` sits on nodes another transform moved -- a Move mesh
    on the mirrored dash cage -- and may also rebind onto the existing group
    that fits it best: the column, where Move and mirror coincide, or the
    console, moved by the same Move. A replacement may reach no further than
    ``SUPPORT_REACH_ALLOWANCE`` times the current support, and the current
    groups stay unless another fits better.

    ``row_cloud(row)`` gives that row's own vertex placement, so a mesh on two
    axles is measured on both. Every row of a mesh must pass. Returns
    (edits, decisions).
    """
    import numpy as np
    from scipy.spatial import cKDTree

    groups = groups_for(nodes)
    names = sorted(nodes)
    position = {name: index for index, name in enumerate(names)}
    before_points = np.array([nodes[name].position for name in names], dtype=float)
    after_points = np.array([after.get(name, nodes[name].position) for name in names], dtype=float)
    columns = {group: [position[name] for name in sorted(members)] for group, members in groups.items()
               if len(members) >= 3 and not any(nodes[name].part in excluded_parts for name in members)}
    flexbodies = defaultdict(list)
    for row in rows:
        if row.section == "flexbodies" and row.effective.get("mesh") in meshes:
            flexbodies[row.effective["mesh"]].append(row)
    allowed = max(tolerance, SUPPORT_EXACT)
    edits, decisions = {}, []
    for mesh, mesh_rows in sorted(flexbodies.items()):
        transform = transform_for(mesh)
        if transform is None or any(row.part in excluded_parts for row in mesh_rows):
            continue
        outcomes = []
        for row in mesh_rows:
            current = list(core.jbeam_group_names(row.effective.get("[group]:")))
            cloud = row_cloud(row)
            if (not current or any(group not in groups for group in current) or "[group]:" not in row.header
                    or cloud is None or len(cloud) == 0):
                break
            source = np.asarray(cloud, dtype=float)[:, :3]
            moved = source.copy()
            moved[:, 0] = transform[0] * moved[:, 0] + transform[1]
            correspondence = row_correspondence(row, transform) if row_correspondence else None

            def support(index, source=source, moved=moved, correspondence=correspondence):
                # 2026-10-30: Query all indexed vertices without allocating
                # two vertices-by-entire-vehicle-node distance matrices.
                near = cKDTree(before_points[index]).query(source)[0]
                destination = cKDTree(after_points[index]).query(moved)[0]
                change = float(np.abs(destination - near).max())
                if correspondence is not None:
                    order, surface_offset = correspondence
                    alternative = max(float(np.abs(destination - near[order]).max()), surface_offset)
                    change = min(change, alternative)
                return change, float(near.mean())

            kept_change, kept_reach = support(sorted({position[name] for group in current for name in groups[group]}))
            best = None
            if mesh in riders:
                for group, index in columns.items():
                    if group in current:
                        continue
                    change, reach = support(index)
                    if reach > SUPPORT_REACH_ALLOWANCE * kept_reach or change > allowed:
                        continue
                    if best is None or (change, reach, group) < best:
                        best = (change, reach, group)
            # 2026-10-25: The current groups stay unless another fits better; the
            # Percheron shift base is within a 50 mm tolerance on the dash cage
            # (22.7 mm) but sits exactly on the console that moved with it.
            if kept_change <= allowed and (best is None or kept_change <= max(best[0], SUPPORT_EXACT)):
                outcomes.append((row, current, current, kept_change, kept_reach))
            elif best is not None:
                outcomes.append((row, current, [best[2]], best[0], best[1]))
            else:
                break
        else:
            rebound = False
            for row, current, target, _, _ in outcomes:
                if target != current:
                    edits[row.key] = {row.header.index("[group]:"): target}
                    rebound = True
            change = max(outcome[3] for outcome in outcomes)
            decision = {"meshes": [mesh], "status": "rebound" if rebound else "existing",
                        "reason": ("Rebound onto an existing group that moved with its art." if rebound
                                   else "Its art still sits on its existing groups once converted."),
                        "sourceGroups": [group for outcome in outcomes for group in outcome[1]],
                        "targetGroups": [group for outcome in outcomes for group in outcome[2]],
                        "supportReach": round(max(outcome[4] for outcome in outcomes), 6)}
            if change > SUPPORT_EXACT:
                decision["supportChange"] = round(change, 6)
            decisions.append(decision)
    return edits, decisions


def moved_bindings(core, nodes, rows, meshes, targets, mapping, edits, *, map_stationary_groups=False):
    """Carry an assembly's external group anchors to its verified mounts."""
    groups = groups_for(nodes)
    new_groups = defaultdict(set)
    evidence = []
    for row in rows:
        if row.section != "flexbodies" or row.effective.get("mesh") not in meshes:
            continue
        source = core.jbeam_group_names(row.effective.get("[group]:"))
        if any(group not in groups for group in source) or "[group]:" not in row.header:
            return None
        result = list(source)
        for index, group in enumerate(source):
            names = groups[group]
            if (not map_stationary_groups and not names.intersection(targets)) or not names <= mapping.keys():
                continue
            destination = {name if name in targets else mapping[name] for name in names}
            if names == destination:
                continue
            existing = [key for key, members in groups.items() if members == destination]
            if len(existing) == 1:
                result[index] = existing[0]
            else:
                # 2026-10-25: meshs.lua/processFlexbodies binds every node in
                # the declared groups. Use a private group rather than moving
                # the source group's membership for unrelated consumers.
                digest = hashlib.sha256(json.dumps([group, sorted(destination)]).encode()).hexdigest()[:16]
                result[index] = "beamxp_binding_" + digest
                for name in destination:
                    new_groups[name].add(result[index])
            evidence.append({"part": row.part, "mesh": row.effective["mesh"],
                             "sourceGroup": group, "targetGroup": result[index], "nodes": sorted(destination)})
        if result != list(source):
            edits.setdefault(row.key, {})[row.header.index("[group]:")] = result
    for name, additions in new_groups.items():
        node = nodes[name]
        row = next(row for row in rows if row.part == node.part and row.section == "nodes" and row.index == node.index)
        # 2026-10-25: Adding a literal group does not rewrite coordinates;
        # a cab-size expression can remain intact. Duplicate declarations
        # and variable-dependent group membership still cannot be edited.
        if (sum(other.section == "nodes" and other.effective.get("id") == name for other in rows) != 1
                or "$" in json.dumps(node.raw.get("group"))):
            return None
        replacement = option_replacements(row.header, row.values, {"group": sorted(set(node.groups) | additions)})
        edits.setdefault(row.key, {}).update(replacement)
    return evidence
