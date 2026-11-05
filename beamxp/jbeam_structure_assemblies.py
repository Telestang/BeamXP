"""2026-11-02: Atomic reflection across shared supports and named rails."""

import copy
import math
from collections import defaultdict

from beamxp.jbeam_structure_attachments import _signature


def recover_assemblies(core, nodes, rows, documents, repeated, plan, transform_for,
                       row_cloud, excluded, couplers, controller_fields, blocked_meshes=()):
    from beamxp import jbeam_structures as structures
    from beamxp.jbeam_structure_bindings import groups_for, moved_bindings

    groups = groups_for(nodes)
    consumers = defaultdict(set)
    for row in rows:
        if row.section == "flexbodies":
            binding = set().union(*(groups.get(g, set()) for g in core.jbeam_group_names(row.effective.get("[group]:"))))
        elif row.section == "props":
            binding = set(row.refs)
        else:
            continue
        for name in binding:
            consumers[name].add(row.effective.get("mesh"))
    neighbours = defaultdict(set)
    for row in rows:
        if row.section == "beams" and len(row.refs) == 2:
            a, b = row.refs
            neighbours[a].add(b)
            neighbours[b].add(a)

    def point(name, transform):
        return structures._apply(transform, nodes[name].position)

    def mount_equivalent(a, b, transform):
        # 2026-11-02: A stationary mount need not carry the same mass as its
        # opposite (stage2.lua/processNodes sends nodeWeight independently of
        # beam endpoints). Require exact geometry, same owner/material and
        # three distinct geometrically paired beam neighbours instead. This
        # does not move or exchange either mount's authored properties.
        left, right = nodes[a], nodes[b]
        if (left.part != right.part or _signature(left)[1:] != _signature(right)[1:]
                or math.dist(point(a, transform), right.position) > 1e-7):
            return False
        pairs = {}
        for source in neighbours[a]:
            if source not in nodes:
                continue
            matches = [target for target in neighbours[b] if target in nodes
                       and nodes[source].part == nodes[target].part
                       and _signature(nodes[source]) == _signature(nodes[target])
                       and math.dist(point(source, transform), nodes[target].position) <= 1e-7]
            if len(matches) == 1:
                pairs[source] = matches[0]
        return len(pairs) >= 3 and len(set(pairs.values())) == len(pairs)

    def opposite(name, transform, occupied=()):
        source = nodes[name]
        matches = [other for other, node in nodes.items() if other not in occupied
                   and node.part == source.part and node.part not in excluded
                   and math.dist(point(name, transform), node.position) <= 1e-7
                   and (_signature(source) == _signature(node) or mount_equivalent(name, other, transform))]
        return matches[0] if len(matches) == 1 else None

    settled = {mesh for d in plan.decisions if d["status"] in {"fixed", "existing", "rebound", "separate"}
               for mesh in d["meshes"]}
    needed = {mesh for d in plan.decisions if d["status"] == "visual-only" for mesh in d["meshes"]} - settled
    seeds = []
    for row in rows:
        mesh = row.effective.get("mesh")
        transform = transform_for(mesh)
        if (row.section != "flexbodies" or mesh not in needed or row.part in excluded
                or transform is None or transform[0] != -1):
            continue
        bound = set().union(*(groups.get(g, set()) for g in core.jbeam_group_names(row.effective.get("[group]:"))))
        owned = {n for n in bound if nodes[n].part == row.part}
        moving = {n for n in owned if opposite(n, transform) is None}
        if moving:
            seeds.append(({mesh}, moving, bound, transform))
    # 2026-11-02: Existing ownership seeds include dedicated mounting groups
    # authored in a parent part. Retain that evidence rather than guessing an
    # owner from mesh or node names.
    for decision in plan.decisions:
        meshes = set(decision["meshes"]) & needed
        transforms = {transform_for(mesh) for mesh in meshes}
        names = set(decision.get("nodes", []))
        if names and len(transforms) == 1:
            transform = next(iter(transforms))
            if transform is not None and transform[0] == -1:
                moving = {n for n in names if opposite(n, transform) is None}
                if moving:
                    seeds.append((meshes, moving, names, transform))
    connections = [set(row.refs) for row in rows if row.section in structures.PHYSICAL_SECTIONS | structures.FRAME_SECTIONS]
    connections += [{n for row in rails + sliders for n in row.refs}
                    for _, rails, sliders in structures._rail_mechanisms(rows)]
    changed = True
    while changed:
        changed = False
        for i, (meshes, names, bound, transform) in enumerate(seeds):
            for j in range(i + 1, len(seeds)):
                other_meshes, other, other_bound, other_transform = seeds[j]
                if transform == other_transform and (names & other or any(c & names and c & other for c in connections)):
                    seeds[i] = meshes | other_meshes, names | other, bound | other_bound, transform
                    seeds.pop(j)
                    changed = True
                    break
            if changed:
                break
    for meshes, names, bound, transform in seeds:
        names = set(names)
        owners = {nodes[n].part for n in names}
        # 2026-11-02: Adopt hidden rail sliders and internal bracing only
        # within the seeded owners. Every consumer is checked again below.
        for _, rails, sliders in structures._rail_mechanisms(rows):
            if any(names.intersection(row.refs) for row in rails + sliders):
                names.update(n for row in sliders for n in row.refs if n in nodes
                             and nodes[n].part in owners and opposite(n, transform) is None)
        names.update(n for n, node in nodes.items() if node.part in owners and not node.groups
                     and len(neighbours[n] & bound) >= 3 and neighbours[n] & names
                     and opposite(n, transform) is None)
        # 2026-11-02: A dedicated mount can be declared by a parent frame
        # even when this trim has no mesh for it. Adopt only beam-connected,
        # asymmetric mounts without a differently placed visual consumer.
        # Attachment/rail/controller validation still covers every new node.
        while True:
            external = {n for row in rows if row.section in structures.PHYSICAL_SECTIONS
                        and names.intersection(row.refs) for n in row.refs} - names
            added = {n for n in external if n in nodes and nodes[n].editable and nodes[n].part not in excluded
                     and len(neighbours[n]) >= 3 and opposite(n, transform) is None
                     and all(mesh not in blocked_meshes and transform_for(mesh) == transform for mesh in consumers[n])}
            if not added:
                break
            names.update(added)
        # 2026-11-02: A mirrored parent cage may have been accepted using
        # visual tolerance while its asymmetric mounting pair stayed put.
        # Recover the complete asymmetric set of an explicitly mirrored,
        # same-owner binding touched by this assembly. Unchanged consumers
        # are not presumed compatible: _candidate_edits and _support below
        # must prove their frames and every affected surface remain supported.
        external = {n for row in rows if row.section in structures.PHYSICAL_SECTIONS
                    and names.intersection(row.refs) for n in row.refs} - names
        parent_nodes = set()
        for row in rows:
            if (row.section != "flexbodies" or row.part in excluded
                    or transform_for(row.effective.get("mesh")) != transform):
                continue
            owned = {n for group in core.jbeam_group_names(row.effective.get("[group]:"))
                     for n in groups.get(group, ()) if nodes[n].part == row.part}
            asymmetric = {n for n in owned if opposite(n, transform) is None}
            if asymmetric & external:
                parent_nodes.update(asymmetric)
        from beamxp.jbeam_structure_actuators import translated_control_arms
        if parent_nodes - names:
            # 2026-11-02: Preserve an already valid attachment plan. Parent
            # cage recovery is a fallback, not a replacement for an accepted
            # exact or explicitly reported approximate remount.
            baseline_controls = translated_control_arms(
                nodes, rows, names, transform, transform_for, consumers, opposite)
            baseline, _ = structures._candidate_edits(
                core, nodes, rows, documents, repeated, names | baseline_controls.keys(), transform,
                excluded, couplers, controller_fields=controller_fields,
                equivalent_mounts=mount_equivalent, remap_rails=True, node_targets=baseline_controls)
            if baseline is None:
                names.update(parent_nodes)
        if names & plan.positions.keys():
            continue
        control_targets = translated_control_arms(nodes, rows, names, transform, transform_for, consumers, opposite)
        names.update(control_targets)
        result, reason = structures._candidate_edits(
            core, nodes, rows, documents, repeated, names, transform, excluded, couplers,
            controller_fields=controller_fields, equivalent_mounts=mount_equivalent, remap_rails=True,
            node_targets=control_targets)
        if result:
            targets, edits, mapping, evidence = result
            reserved = {n for d in plan.decisions if d["status"] == "fixed"
                        for a in d.get("attachments", {}).get("anchors", [])
                        for n in (a["source"], a["target"])}
            if names & reserved or (set(mapping.values()) - names) & plan.positions.keys():
                continue
            # 2026-11-02: Include equally reflected consumers, even if their old binding
            # was already classified as supported.
            meshes.update(row.effective["mesh"] for row in rows if row.section == "flexbodies"
                          and transform_for(row.effective.get("mesh")) == transform
                          and any(names & groups.get(g, set()) for g in core.jbeam_group_names(row.effective.get("[group]:"))))
            bound = bound | {n for row in rows if row.section == "flexbodies" and row.effective.get("mesh") in meshes
                             for g in core.jbeam_group_names(row.effective.get("[group]:")) for n in groups.get(g, set())}
            for n in bound - names:
                target = opposite(n, transform, names)
                if target is not None:
                    mapping.setdefault(n, target)
            bindings = moved_bindings(core, nodes, rows, meshes, targets, mapping, edits, map_stationary_groups=True)
            merged = _merge_edits(plan.edits, edits)
            if bindings is None or merged is None:
                result, reason = None, "Assembly conflicts with existing binding edits."
            else:
                support, reason = _support(core, nodes, rows, plan, targets, merged, transform_for, row_cloud, excluded,
                                           blocked_meshes, meshes)
                if support is None:
                    result = None
                else:
                    evidence.update(bindings=bindings, assemblySupport=support,
                                    mountMassDifferences=[{"source": a, "target": b,
                                        "sourceWeight": nodes[a].effective.get("nodeWeight"),
                                        "targetWeight": nodes[b].effective.get("nodeWeight")}
                                        for a, b in mapping.items() if a not in names
                                        and nodes[a].effective.get("nodeWeight") != nodes[b].effective.get("nodeWeight")])
                    plan.positions.update(targets)
                    plan.edits = merged
                    plan.visual_parts.update(evidence["visualParts"])
                    for decision in plan.decisions:
                        decision["meshes"] = [m for m in decision["meshes"] if m not in meshes]
                    plan.decisions = [d for d in plan.decisions if d["meshes"]]
                    plan.decisions.append({"meshes": sorted(meshes), "nodes": sorted(names), "status": "fixed",
                                           "reason": "Verified connected assembly with equivalent stationary supports.",
                                           "attachments": evidence})
        if result is None:
            for decision in plan.decisions:
                if set(decision["meshes"]) & meshes and decision["status"] == "visual-only":
                    decision["assemblyAttempt"] = reason


def _merge_edits(existing, proposed):
    merged = copy.deepcopy(existing)
    for key, replacements in proposed.items():
        for column, value in replacements.items():
            old = merged.setdefault(key, {}).get(column)
            if old is not None and old != value:
                if key[1] != "nodes" or not isinstance(old, dict) or not isinstance(value, dict):
                    return None
                combined = dict(old)
                for option, setting in value.items():
                    if option in combined and combined[option] != setting:
                        if option != "group" or not isinstance(setting, list) or not isinstance(combined[option], list):
                            return None
                        setting = sorted(set(setting) | set(combined[option]))
                    combined[option] = setting
                value = combined
            merged[key][column] = copy.deepcopy(value)
    return merged


def _support(core, nodes, rows, plan, targets, edits, transform_for, row_cloud, excluded, blocked_meshes,
             corrected_meshes=()):
    import numpy as np
    from scipy.spatial import cKDTree

    from beamxp.jbeam_structure_bindings import groups_for
    from beamxp.jbeam_structure_visuals import supported_structure_visual_frame

    original = groups_for(nodes)
    groups = defaultdict(set)
    for row in rows:
        if row.section != "nodes":
            continue
        effective = dict(row.effective)
        for column, value in edits.get(row.key, {}).items():
            if column < len(row.header):
                effective[row.header[column]] = value
            elif isinstance(value, dict):
                effective.update(value)
        for group in core.jbeam_group_names(effective.get("group")):
            groups[group].add(effective["id"])
    before = {n: node.position for n, node in nodes.items()}
    after = {**before, **plan.positions, **targets}
    checked = []
    for row in rows:
        mesh = row.effective.get("mesh")
        if (row.section == "props" and set(row.refs) & targets.keys()
                and (row.part in excluded or mesh in blocked_meshes
                     or not supported_structure_visual_frame(core, "props", row.header, row.effective, before, after))):
            return None, f"Assembly cannot preserve prop frame: {mesh}."
        if row.section != "flexbodies":
            continue
        declared = core.jbeam_group_names(row.effective.get("[group]:"))
        source = set().union(*(original.get(g, set()) for g in declared))
        if not source & targets.keys() and edits.get(row.key) == plan.edits.get(row.key):
            continue
        if (row.part in excluded or mesh in blocked_meshes or any(g not in original for g in declared)
                or "[group]:" not in row.header):
            return None, f"Assembly touches an excluded or unresolved binding: {mesh}."
        column = row.header.index("[group]:")
        destination_groups = edits.get(row.key, {}).get(column, declared)
        destination = set().union(*(groups.get(g, set()) for g in destination_groups))
        cloud = row_cloud(row)
        if not destination or cloud is None or not len(cloud):
            return None, f"Assembly lacks surface support evidence: {mesh}."
        points = np.asarray(cloud)[:, :3]
        placed = points.copy()
        transform = transform_for(mesh)
        if transform is not None:
            placed[:, 0] = placed[:, 0] * transform[0] + transform[1]
        old_distance = cKDTree([before[n] for n in source]).query(points)[0]
        new_distance = cKDTree([after[n] for n in destination]).query(placed)[0]
        error = float(np.abs(old_distance - new_distance).max())
        if error > 1e-6 and mesh not in corrected_meshes:
            # 2026-11-02: An independently moved consumer can already have
            # imperfect support. Correcting a shared column must not worsen
            # any of its vertices; its existing visual-only warning remains.
            previous_groups = plan.edits.get(row.key, {}).get(column, declared)
            previous_nodes = set().union(*(original.get(g, set()) for g in previous_groups))
            if previous_nodes:
                previous = {**before, **plan.positions}
                distance = cKDTree([previous[n] for n in previous_nodes]).query(placed)[0]
                if np.all(np.abs(new_distance - old_distance) <= np.abs(distance - old_distance) + 1e-6):
                    checked.append({"mesh": mesh, "vertices": len(points), "supportChange": error,
                                    "existingSupportPreserved": True})
                    continue
        if not math.isfinite(error) or error > 1e-6:
            return None, f"Assembly changes vertex support for {mesh} ({error:.6f} m)."
        checked.append({"mesh": mesh, "vertices": len(points), "supportChange": error})
    return checked, ""
