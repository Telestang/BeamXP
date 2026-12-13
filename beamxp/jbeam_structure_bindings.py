"""2026-10-25: Bind reflected art to verified existing physical node groups."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from heapq import nsmallest

from beamxp.jbeam_structure_motion import option_replacements
from beamxp.jbeam_structure_tolerance import (
    StructureTolerance,
    node_tolerance,
    support_measurement,
    support_severity,
)
from beamxp.jbeam_tolerance_search import current_trial, within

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


def generated_node_groups(core, rows):
    # 2026-11-29: loader.lua creates wheel, rope and camera nodes before
    # links.lua/resolveGroupLinks takes the union. Their positions are absent
    # from the authored graph, even when a named node shares their group.
    wheels = {"wheels", "monoHubWheels", "hubWheelsTSV", "hubWheelsTSI", "hubWheels", "pressureWheels"}
    result = set()
    for row in rows:
        if row.section in wheels:
            fields = ("group", "hubGroup", "hubcapGroup")
        elif row.section in {"ropes", "camerasInternal"}:
            fields = ("group",)
        else:
            continue
        for field in fields:
            value = row.effective.get(field)
            names = core.jbeam_group_names(value)
            if (isinstance(value, dict) and value) or any("$" in name for name in names):
                result.add(None)
            result.update(names)
    return result


def bound_members(labels, groups, generated):
    if not labels or any(label in generated or "$" in label for label in labels):
        return set()
    if None in generated and any(label not in groups for label in labels):
        return set()
    return {name for label in labels for name in groups.get(label, ())}


def _signature(node):
    # 2026-10-25: The declaring part is not compared. A handed twin is always
    # another part (Percheron door_L/door_R), so keying on it refused every
    # door although its nodes mirror to 0.00 mm with identical properties.
    return tuple(repr(node.effective.get(key)) for key in
                 ("nodeWeight", "nodeMaterial", "collision", "selfCollision", "fixed"))


def _match_interval(nodes, members, transform, signatures, candidates):
    # 2026-12-12: A unique exact twin stays unique under the exact-match
    # preference. Each other node matches only between its first two distances.
    lower, upper = 0., math.inf
    targets = set()
    for name in members:
        x, y, z = nodes[name].position
        point = (transform[0] * x + transform[1], y, z)
        choices = nsmallest(2, ((math.dist(point, nodes[n].position), n) for n in candidates
                               if signatures[n] == signatures[name]))
        if not choices or choices[0][1] in targets:
            return ()
        targets.add(choices[0][1])
        first = choices[0][0]
        second = choices[1][0] if len(choices) > 1 else math.inf
        if second < EXACT_MIRROR_TOLERANCE:
            return ()
        if first >= EXACT_MIRROR_TOLERANCE:
            lower, upper = max(lower, first), min(upper, second)
    return (lower, upper) if lower < upper else ()


def _node_counterparts(nodes, members, transform, tolerance, diagnostics=None, *, signatures=None, candidates=None):
    allowance = node_tolerance(tolerance, nodes, members)
    if signatures is None:
        signatures = {name: _signature(node) for name, node in nodes.items()}
    if candidates is None:
        candidates = nodes
    trial = current_trial()
    if trial is not None and isinstance(tolerance, StructureTolerance) and allowance > 0:
        key = ('binding interval', frozenset(members), transform, None if candidates is nodes else frozenset(candidates))
        if key not in trial.cache:
            trial.cache[key] = _match_interval(nodes, members, transform, signatures, candidates)
        for distance in trial.cache[key]:
            if distance >= allowance and math.isfinite(distance):
                trial.boundary(trial.percent * distance / allowance)
    tolerance = max(allowance, EXACT_MIRROR_TOLERANCE)
    mapping = {}
    found = {}
    for name in sorted(members):
        point = nodes[name].position
        expected = (transform[0] * point[0] + transform[1], point[1], point[2])
        matches = [(distance, other) for other in candidates
                   if signatures[other] == signatures[name]
                   and (distance := math.dist(nodes[other].position, expected)) < tolerance]
        compatible = bool(matches)
        if len(matches) > 1:
            # 2026-10-25: a wider tolerance may take in neighbours; only an
            # exact image still settles which one is meant.
            matches = [match for match in matches if match[0] < EXACT_MIRROR_TOLERANCE]
        if len(matches) != 1:
            if diagnostics is not None:
                geometric = any(math.dist(nodes[other].position, expected) < tolerance for other in candidates)
                diagnostics.update(failure="node-properties" if geometric and not compatible else "node-geometry",
                                   node=name)
            return None
        found[name] = matches[0][0]
        mapping[name] = matches[0][1]
    if not mapping or len(set(mapping.values())) != len(mapping):
        return None
    return mapping, found


def equivalent_group(nodes, rows, groups, source, transform, tolerance=EXACT_MIRROR_TOLERANCE, deviations=None,
                     diagnostics=None, *, signatures=None, target_groups=None, candidates=None, correspondence=None,
                     swap_parts=()):
    """Match the complete bound set and its internal passive constraints."""
    matched = _node_counterparts(nodes, groups[source], transform, tolerance, diagnostics,
                                 signatures=signatures, candidates=candidates)
    if matched is None:
        return None
    mapping, found = matched
    destination = set(mapping.values())
    matches = [group for group in (groups if target_groups is None else target_groups)
               if groups[group] == destination]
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
    if target != source and not _matching_constraints(rows, groups[source], groups[target], mapping, diagnostics,
                                                       nodes=nodes, swap_parts=swap_parts):
        return None
    if correspondence is not None:
        correspondence.update(mapping)
    return target


def _rigid_beam_framework(points, edges):
    """2026-11-29: Independent rest-length constraints leave only six rigid-body motions."""
    import numpy as np

    count = len(points)
    rank = 3 * count - 6
    if len(edges) < rank:
        return False
    i, j = np.asarray(edges).T
    directions = points[i] - points[j]
    lengths = np.linalg.norm(directions, axis=1)
    if np.any(lengths <= 1e-9):
        return False
    matrix = np.zeros((len(edges), count, 3))
    matrix[np.arange(len(edges)), i] = directions / lengths[:, None]
    matrix[np.arange(len(edges)), j] = -directions / lengths[:, None]
    return np.linalg.matrix_rank(matrix.reshape(len(edges), -1), tol=1e-7) == rank


def _normal_spring(options):
    spring = options.get("beamSpring")
    return options.get("beamType") in (None, "|NORMAL") and type(spring) in (int, float) and spring > 0


def _common_rigid_framework(common, nodes, mapping):
    import numpy as np

    targets = list(mapping.values())
    indices = {n: i for i, n in enumerate(targets)}
    edges = {tuple(indices[n] for n in refs) for section, refs, options in common
             if section == "beams" and len(refs) == 2 and _normal_spring(json.loads(options))}
    pairs = sorted(edges)
    return all(_rigid_beam_framework(np.asarray([nodes[n].position for n in names]), pairs)
               for names in (mapping, targets))


def _passive_external_brace(key, row, nodes):
    options = json.loads(key[2])
    passive_fields = {"beamSpring", "beamDamp", "beamDeform", "beamStrength", "beamType", "beamPrecompression",
                      "beamLongBound", "beamShortBound", "deformLimit", "deformLimitExpansion", "coreSlot"}
    return (len(row.refs) == 2 and row.refs[0] != row.refs[1] and all(nodes[n].part == row.part for n in row.refs)
            and _normal_spring(options) and math.isfinite(options["beamSpring"]) and options["beamPrecompression"] == 1
            and not row.effective.get("breakGroup") and not row.effective.get("deformGroup")
            and options.keys() <= passive_fields)


def _retained_braces(before, after, nodes, mapping, swap_parts, beam_rows):
    """2026-11-29: Verify extra passive bracing on a cage borrowed by a swapped flexbody."""
    # 2026-11-29: Retain strict equivalence for large cages to bound the dense rank check in preview.
    if not 4 <= len(mapping) <= 64 or not (before < after or after < before):
        return ()
    if any(nodes[n].part in swap_parts for n in (*mapping, *mapping.values())):
        return ()
    common = before & after
    extras = (before - after) or (after - before)
    common_beams = {refs for section, refs, _ in common if section == "beams"}
    extra_edges = {refs for section, refs, _ in extras if section == "beams"}
    if len(extra_edges) != extras.total() or extra_edges & common_beams:
        return ()
    if not all(_passive_external_brace(key, beam_rows[key], nodes) for key in extras):
        return ()
    return sorted(extra_edges) if _common_rigid_framework(common, nodes, mapping) else ()


def _retained_springs(before, after, nodes, mapping, swap_parts, beam_rows):
    """Verify different stock stiffnesses on redundant braces outside both swapped parts."""
    if not 4 <= len(mapping) <= 64 or before.total() != after.total():
        return ()
    common = before & after
    common_edges = {refs for section, refs, _ in common if section == "beams"}

    def changed_braces(difference):
        braces = {}
        for key, count in difference.items():
            section, refs, options = key
            if section != "beams" or count != 1 or refs in braces or refs in common_edges:
                return None
            row = beam_rows[key]
            if row.part in swap_parts or not _passive_external_brace(key, row, nodes):
                return None
            properties = json.loads(options)
            del properties["beamSpring"]
            braces[refs] = properties
        return braces

    old = changed_braces(before - common)
    if not old or old != changed_braces(after - common):
        return ()
    return sorted(old) if _common_rigid_framework(common, nodes, mapping) else ()


def _matching_constraints(rows, source, target, mapping, diagnostics, *, nodes=None, swap_parts=()):
    beam_rows = {}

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
                if swap_parts:
                    # 2026-11-29: stage2.lua/addBeamByData sets this damage-event
                    # threshold separately from the beam force law. Swap Mesh
                    # keeps the fitted beams and their authored damage response.
                    options.pop("deformationTriggerRatio", None)
            key = row.section, refs, json.dumps(options, sort_keys=True)
            result[key] += 1
            if swap_parts and row.section == "beams":
                beam_rows[key] = row
        return result

    before = constraints(source, mapping)
    after = constraints(target, {})
    if not before or not after:
        return False
    if before == after:
        return True
    if swap_parts and (braces := _retained_braces(before, after, nodes, mapping, swap_parts, beam_rows)):
        if diagnostics is not None:
            diagnostics.setdefault('retainedBraces', set()).update(braces)
        return True
    if swap_parts and (springs := _retained_springs(before, after, nodes, mapping, swap_parts, beam_rows)):
        if diagnostics is not None:
            diagnostics.setdefault("retainedSprings", set()).update(springs)
        return True
    if diagnostics is not None:
        old = {(section, refs): json.loads(options) for section, refs, options in before}
        new = {(section, refs): json.loads(options) for section, refs, options in after}
        fields = sorted({key for record in old.keys() & new.keys()
                         for key in old[record].keys() | new[record].keys()
                         if old[record].get(key) != new[record].get(key)})
        diagnostics.update(failure="constraint-properties" if fields else "constraint-topology", fields=fields)
    return False


def swapped_support(core, nodes, rows, groups, row, twin, tolerance=EXACT_MIRROR_TOLERANCE, *, signatures=None):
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
    # 2026-11-26: meshs.lua/processFlexbodies uses this fitted row's [group].
    # Nearby nodes outside that binding cannot support the swapped art.
    candidates = set().union(*(groups[group] for group in names))
    for other in twin_rows:
        twin_groups = list(core.jbeam_group_names(other.effective.get("[group]:")))
        if not twin_groups or any(group not in groups for group in twin_groups):
            continue
        deviations = {}
        diagnostic = {}
        swap_parts = (row.part, other.part)
        correspondence = {} if len(twin_groups) > 1 else None
        reflected = [equivalent_group(nodes, rows, groups, group, (-1.0, 0.0), tolerance, deviations, diagnostic,
                                     signatures=signatures, target_groups=names, candidates=candidates,
                                     correspondence=correspondence, swap_parts=swap_parts)
                     for group in twin_groups]
        twin_nodes = set().union(*(groups[group] for group in twin_groups))
        complete = None not in reflected and sorted(reflected) == sorted(names) and len(twin_nodes) == len(candidates)
        if complete and correspondence is not None and twin_nodes != candidates:
            # 2026-11-26: Individually equivalent groups can still have
            # different beams or actuators connecting one group to another.
            complete = _matching_constraints(rows, twin_nodes, candidates, correspondence, diagnostic,
                                             nodes=nodes, swap_parts=swap_parts)
        if complete:
            decision = {"meshes": [row.effective.get("mesh")], "status": "existing",
                        "reason": "Verified the twin's physical groups mirror this row's own.",
                        "sourceGroups": twin_groups, "targetGroups": names}
            if deviations:
                decision["mirrorDeviations"] = {name: round(error, 6) for name, error in sorted(deviations.items())}
            if diagnostic.get('retainedBraces'):
                decision["reason"] = "Verified existing node support on both sides. Each cage retains its stock bracing."
                decision["retainedBraceCount"] = len(diagnostic['retainedBraces'])
            if diagnostic.get("retainedSprings"):
                decision["reason"] = "Verified matching mounts and rigid support. Each side retains its stock brace stiffness."
                decision["retainedSpringCount"] = len(diagnostic["retainedSprings"])
            return decision
        if "failure" in diagnostic:
            failures.append({k: v for k, v in diagnostic.items() if k not in {"retainedBraces", "retainedSprings"}})
        if len(twin_groups) == len(names):
            misses.append(mirror_miss(nodes, twin_nodes, candidates))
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
        if (len(twin_rows) == 1 and len(twin_groups) == len(names) == 1 and failures
                and failures[0]["failure"] == "node-geometry"):
            allowed = max(node_tolerance(tolerance, nodes, twin_nodes), EXACT_MIRROR_TOLERANCE)
            if misses[0] > allowed:
                decision["reason"] = (f"Reflected support nodes fall outside the fitted group's "
                                      f"{allowed * 1000:g} mm tolerance.")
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
    # 2026-11-15: Source node properties stay fixed for this planning pass.
    # Reuse their exact signatures across all group/counterpart searches.
    signatures = {name: _signature(node) for name, node in nodes.items()}
    edits, decisions, handled = {}, [], set()
    memberships = defaultdict(set)
    for row in rows:
        if row.section != "flexbodies" or row.part in excluded_parts:
            continue
        mesh = row.effective.get("mesh")
        if mesh in (swap_sources or {}):
            decision = swapped_support(core, nodes, rows, groups, row, swap_sources[mesh], tolerance,
                                       signatures=signatures)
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
        replacements = [equivalent_group(nodes, rows, groups, group, transform, tolerance, deviations,
                                         signatures=signatures) for group in names]
        proposed = {name: set(values) for name, values in memberships.items()}
        virtual = {}
        for index, source in enumerate(names):
            if replacements[index] is not None:
                continue
            match = _node_counterparts(nodes, groups[source], transform, tolerance, signatures=signatures)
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
                                tolerance, deviations, signatures=signatures) != target:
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


def _prop_frames_by_part(rows):
    from beamxp.jbeam_structure_visuals import _frame_ids

    frames = defaultdict(set)
    for row in rows:
        if row.section == "props":
            try:
                frames[row.part].add(frozenset(_frame_ids(row.effective)))
            except ValueError:
                continue
    return frames


def vertex_support_bindings(core, nodes, rows, after, transform_for, meshes, riders, excluded_parts, row_cloud,
                            tolerance=EXACT_MIRROR_TOLERANCE, row_correspondence=None, *, generated_groups=None):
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
    groups stay unless another fits better. 2026-11-10: A replacement also
    retains complete prop frames authored on this part's original binding;
    geometric proximity cannot separate a panel from its attached props.

    ``row_cloud(row)`` gives that row's own vertex placement, so a mesh on two
    axles is measured on both. Every row of a mesh must pass. Returns
    (edits, decisions).
    """
    import numpy as np
    from scipy.spatial import cKDTree

    groups = groups_for(nodes)
    generated = generated_node_groups(core, rows) if generated_groups is None else generated_groups
    prop_frames = _prop_frames_by_part(rows)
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
    edits, decisions = {}, []
    for mesh, mesh_rows in sorted(flexbodies.items()):
        transform = transform_for(mesh)
        if transform is None or any(row.part in excluded_parts for row in mesh_rows):
            continue
        outcomes = []
        for row in mesh_rows:
            current = list(core.jbeam_group_names(row.effective.get("[group]:")))
            bound = bound_members(current, groups, generated)
            cloud = row_cloud(row)
            if (not bound or "[group]:" not in row.header
                    or cloud is None or len(cloud) == 0):
                break
            partial = any(group not in groups for group in current)
            if partial:
                points = before_points[[position[n] for n in sorted(bound)]]
                if (any(nodes[n].part in excluded_parts for n in bound)
                        or len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2):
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

            allowed = node_tolerance(tolerance, nodes, bound)
            kept_change, kept_reach = support(sorted(position[name] for name in bound))
            attached_frames = [frame for frame in prop_frames[row.part] if frame <= bound]
            best = None
            if mesh in riders and not partial:
                for group, index in columns.items():
                    if group in current or group in generated:
                        continue
                    # 2026-11-10: meshs.lua/processFlexbodies binds the panel
                    # to [group], while processProps/setRefNodes binds its
                    # props to their own triads. Keep an authored shared frame
                    # together: Percheron's gauges must not follow the column
                    # while their needles still follow the dashboard. This
                    # fallback does not remap or compensate prop references.
                    if any(not frame <= groups[group] for frame in attached_frames):
                        continue
                    change, reach = support(index)
                    if reach > SUPPORT_REACH_ALLOWANCE * kept_reach or not within(change, allowed, SUPPORT_EXACT):
                        continue
                    if best is None or (change, reach, group) < best:
                        best = (change, reach, group)
            # 2026-10-25: The current groups stay unless another fits better; the
            # Percheron shift base is within a 50 mm tolerance on the dash cage
            # (22.7 mm) but sits exactly on the console that moved with it.
            if within(kept_change, allowed, SUPPORT_EXACT) and (best is None or kept_change <= max(best[0], SUPPORT_EXACT)):
                outcomes.append((row, current, current, kept_change, kept_reach))
            elif best is not None:
                outcomes.append((row, current, [best[2]], best[0], best[1]))
            else:
                break
            measurement = {"vertices": len(source), "maxDistanceChange": outcomes[-1][3],
                           **support_measurement(tolerance, nodes, bound, outcomes[-1][3])}
            outcomes[-1] += (measurement,)
        else:
            rebound = False
            for row, current, target, _, _, _ in outcomes:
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
            if "tolerancePercent" in outcomes[0][5]:
                decision["meshSupport"] = {mesh: max((o[5] for o in outcomes), key=support_severity)}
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
