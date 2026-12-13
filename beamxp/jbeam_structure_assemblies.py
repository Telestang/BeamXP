"""2026-11-02: Atomic reflection across shared supports and named rails."""

import copy
import math
from collections import defaultdict
from functools import cache, partial

from beamxp.jbeam_structure_attachments import _signature
from beamxp.jbeam_structure_tolerance import (
    mesh_tolerances,
    mount_allowance,
    node_tolerance,
    support_measurement,
    support_severity,
)
from beamxp.jbeam_tolerance_search import within


def _carried_steering_frame(rows, nodes, moving, transform, transform_for, neighbours, consumers, occupied):
    # 2026-12-10: meshs.lua/processProps sets the wheel's live reference triad
    # separately from its mesh pose. Move and Mirror can put the hub on the
    # same mount while requiring different handedness for the rim artwork.
    extra = set()
    for row in rows:
        if row.section != "props" or row.effective.get("func") != "steering":
            continue
        mesh = row.effective.get("mesh")
        move = transform_for(mesh)
        if move is None or move[0] != 1 or len(set(row.refs)) != 3:
            continue
        ref = row.effective.get("idRef:", row.effective.get("idRef:nodes"))
        if ref not in moving or abs(nodes[ref].position[0] * 2 + move[1] - transform[1]) > 1e-6:
            continue
        remaining = set(row.refs) - moving
        if (remaining and remaining <= neighbours[ref] and not remaining.intersection(occupied)
                and all(n in nodes and nodes[n].editable and not nodes[n].groups
                        and nodes[n].part == nodes[ref].part and consumers[n] == {mesh} for n in remaining)):
            extra.update(remaining)
    return extra


def recover_assemblies(core, nodes, rows, documents, repeated, plan, transform_for,
                       row_cloud, excluded, couplers, controller_fields, blocked_meshes=(), tolerance=0.0,
                       *, seat_candidates=(), occupant_follower=None, h_pattern_axes=None, row_correspondence=None):
    from beamxp import jbeam_structures as structures
    from beamxp.jbeam_structure_assessment import visual_only_meshes
    from beamxp.jbeam_structure_bindings import groups_for, moved_bindings

    groups = groups_for(nodes)
    limits = mesh_tolerances(core, tolerance, nodes, rows, groups)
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

    @cache
    def opposite_candidates(name, transform):
        source = nodes[name]
        expected = point(name, transform)
        return tuple(other for other, node in nodes.items() if node.part == source.part and node.part not in excluded
                     and math.dist(expected, node.position) <= 1e-7
                     and (_signature(source) == _signature(node) or mount_equivalent(name, other, transform)))

    def opposite(name, transform, occupied=()):
        matches = [n for n in opposite_candidates(name, transform) if n not in occupied]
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
    seeds.sort(key=lambda seed: (seed[3], sorted(seed[0])))
    connections = [set(row.refs) for row in rows if row.section in structures.PHYSICAL_SECTIONS | structures.FRAME_SECTIONS]
    connections += [{n for row in rails + sliders for n in row.refs}
                    for _, rails, sliders in structures._rail_mechanisms(rows)]
    changed = True
    while changed:
        changed = False
        for i, (meshes, names, bound, transform) in enumerate(seeds):
            for j in range(i + 1, len(seeds)):
                other_meshes, other, other_bound, other_transform = seeds[j]
                if (structures._compatible_transforms(transform, other_transform, min(
                        node_tolerance(tolerance, nodes, bound), node_tolerance(tolerance, nodes, other_bound),
                        *(limits.get(mesh, 0.0) for mesh in meshes | other_meshes)))
                        and (names & other or any(c & names and c & other for c in connections))):
                    seeds[i] = meshes | other_meshes, names | other, bound | other_bound, transform
                    seeds.pop(j)
                    changed = True
                    break
            if changed:
                break
    # 2026-12-10: Two explicitly reflected sides of one carrier can share
    # damage dependencies through their opposite stationary mounts. Try the
    # pair atomically after both separate assemblies have had their turn.
    from beamxp.jbeam_structure_panels import paired_seeds, prepare_panels
    candidates = [(*seed, set()) for seed in seeds]
    candidates.extend(paired_seeds(core, nodes, rows, seeds, groups, opposite))
    for meshes, names, bound, transform, side_groups in candidates:
        names = set(names)
        admitted, seat_slots = set(), set()
        candidate_excluded = set(excluded)
        if seat_candidates:
            from beamxp.jbeam_structure_seats import expand
            names, admitted, seat_meshes, seat_slots = expand(
                nodes, rows, documents, names, transform, transform_for, seat_candidates, plan.positions)
            if not admitted:
                continue
            meshes.update(seat_meshes)
            bound.update(names)
            candidate_excluded.difference_update(admitted)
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
            added = {n for n in external if n in nodes and nodes[n].editable and nodes[n].part not in candidate_excluded
                     and len(neighbours[n]) >= 3 and opposite(n, transform) is None
                     and all(mesh not in blocked_meshes
                             and structures._compatible_transforms(transform_for(mesh), transform, limits.get(mesh, 0.0))
                             for mesh in consumers[n])}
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
            if (row.section != "flexbodies" or row.part in candidate_excluded
                    or not structures._compatible_transforms(transform_for(row.effective.get("mesh")), transform,
                                                               limits.get(row.effective.get("mesh"), 0.0))):
                continue
            owned = {n for group in core.jbeam_group_names(row.effective.get("[group]:"))
                     for n in groups.get(group, ()) if nodes[n].part == row.part}
            asymmetric = {n for n in owned if opposite(n, transform) is None}
            if asymmetric & external:
                parent_nodes.update(asymmetric)
        from beamxp.jbeam_structure_actuators import (
            carried_control_frames,
            translated_control_arms,
        )
        candidate_edits = partial(structures._candidate_edits, mount_allowance=mount_allowance(tolerance, limits, meshes))
        if parent_nodes - names:
            # 2026-11-02: Preserve an already valid attachment plan. Parent
            # cage recovery is a fallback, not a replacement for an accepted
            # exact or explicitly reported approximate remount.
            baseline_controls = translated_control_arms(
                nodes, rows, names, transform, transform_for, consumers, opposite)
            baseline, _ = candidate_edits(
                core, nodes, rows, documents, repeated, names | baseline_controls.keys(), transform,
                candidate_excluded, couplers, controller_fields=controller_fields,
                equivalent_mounts=mount_equivalent, remap_rails=True, node_targets=baseline_controls, seat_slots=seat_slots,
                h_pattern_axes=h_pattern_axes)
            if baseline is None:
                names.update(parent_nodes)
        if names & plan.positions.keys():
            continue
        control_targets = translated_control_arms(nodes, rows, names, transform, transform_for, consumers, opposite)
        names.update(control_targets)
        followers, candidate_rows = None, rows
        follower_error = ''
        if admitted and occupant_follower is not None:
            try:
                followers = occupant_follower(admitted, names, transform)
                candidate_rows = followers.remaining_rows(rows)
            except (ValueError, TypeError, KeyError) as error:
                follower_error = f'Occupant following: {error}'
        if follower_error:
            result, reason = None, follower_error
        elif side_groups:
            panels = prepare_panels(core, nodes, candidate_rows, documents, repeated, candidate_excluded,
                                    transform_for, side_groups, transform)
            if panels is None:
                continue
            result, reason = candidate_edits(
                core, nodes, candidate_rows, documents, repeated, names, transform, candidate_excluded, couplers,
                controller_fields=controller_fields, equivalent_mounts=mount_equivalent, remap_rails=True,
                node_targets=control_targets, seat_slots=seat_slots, retain_fixed_mounts=True,
                h_pattern_axes=h_pattern_axes, panels=(panels, opposite))
        else:
            result, reason = candidate_edits(
                core, nodes, candidate_rows, documents, repeated, names, transform, candidate_excluded, couplers,
                controller_fields=controller_fields, equivalent_mounts=mount_equivalent, remap_rails=True,
                node_targets=control_targets, seat_slots=seat_slots, h_pattern_axes=h_pattern_axes)
            if result is None:
                # 2026-11-14: Preserve accepted plans. A control may translate
                # rigidly with the reflected carrier only after its complete
                # actuator frame is proved; validate all its consumers again.
                carried = carried_control_frames(
                    nodes, candidate_rows, names, transform, transform_for, consumers, opposite,
                    limits, candidate_excluded, plan.positions, blocked_meshes)
                if carried:
                    names.update(carried)
                    control_targets.update(carried)
                    result, reason = candidate_edits(
                        core, nodes, candidate_rows, documents, repeated, names, transform, candidate_excluded, couplers,
                        controller_fields=controller_fields, equivalent_mounts=mount_equivalent, remap_rails=True,
                        node_targets=control_targets, seat_slots=seat_slots, h_pattern_axes=h_pattern_axes)
            if result is None:
                wheel_frame = _carried_steering_frame(candidate_rows, nodes, names, transform, transform_for,
                                                      neighbours, consumers, plan.positions)
                if wheel_frame:
                    result, wheel_reason = candidate_edits(
                        core, nodes, candidate_rows, documents, repeated, names | wheel_frame, transform,
                        candidate_excluded, couplers, controller_fields=controller_fields, equivalent_mounts=mount_equivalent,
                        remap_rails=True, node_targets=control_targets, seat_slots=seat_slots, h_pattern_axes=h_pattern_axes)
                    if result:
                        names.update(wheel_frame)
                        reason = wheel_reason
            if result is None:
                # 2026-11-14: Keep all existing successful plans. A final retry
                # may retain missing fixed mounts, with ordinary beam limits
                # and the complete assembly's other validators still enforced.
                result, reason = candidate_edits(
                    core, nodes, candidate_rows, documents, repeated, names, transform, candidate_excluded, couplers,
                    controller_fields=controller_fields, equivalent_mounts=mount_equivalent, remap_rails=True,
                    node_targets=control_targets, seat_slots=seat_slots, retain_fixed_mounts=True,
                    h_pattern_axes=h_pattern_axes)
        if result and followers is not None and any(
                math.dist(result[0][name], expected) > 1e-7 for name, expected in followers.anchors.items()):
            result, reason = None, 'Occupant attachment does not follow the final seat transform.'
        if result:
            targets, edits, mapping, evidence = result
            reserved = {n for d in plan.decisions if d["status"] == "fixed"
                        for a in d.get("attachments", {}).get("anchors", [])
                        for n in (a["source"], a["target"])}
            if names & reserved or (set(mapping.values()) - names) & plan.positions.keys():
                continue
            if side_groups and (mapping.keys() - names) & plan.positions.keys():
                continue
            # 2026-11-02: Include equally reflected consumers, even if their old binding
            # was already classified as supported.
            meshes.update(row.effective["mesh"] for row in rows if row.section == "flexbodies"
                          and structures._compatible_transforms(transform_for(row.effective.get("mesh")), transform,
                                                               limits.get(row.effective.get("mesh"), 0.0))
                          and any(names & groups.get(g, set()) for g in core.jbeam_group_names(row.effective.get("[group]:"))))
            bound = bound | {n for row in rows if row.section == "flexbodies" and row.effective.get("mesh") in meshes
                             for g in core.jbeam_group_names(row.effective.get("[group]:")) for n in groups.get(g, set())}
            for n in bound - names:
                target = opposite(n, transform, names)
                if target is not None:
                    mapping.setdefault(n, target)
            bindings = moved_bindings(core, nodes, rows, meshes, targets, mapping, edits, map_stationary_groups=True)
            if followers is not None:
                edits = _merge_edits(edits, followers.edits)
            merged = _merge_edits(plan.edits, edits) if edits is not None else None
            if bindings is None or merged is None:
                result, reason = None, "Assembly conflicts with existing binding edits."
            else:
                support, reason = _support(core, nodes, candidate_rows, plan, targets, merged, transform_for, row_cloud, candidate_excluded,
                                           blocked_meshes, meshes, tolerance, row_correspondence=row_correspondence,
                                           mirror_offset=transform[1])
                if support is None:
                    result = None
                else:
                    evidence.update(bindings=bindings, assemblySupport=support,
                                    mountMassDifferences=[{"source": a, "target": b,
                                        "sourceWeight": nodes[a].effective.get("nodeWeight"),
                                        "targetWeight": nodes[b].effective.get("nodeWeight")}
                                        for a, b in mapping.items() if a not in names
                                        and nodes[a].effective.get("nodeWeight") != nodes[b].effective.get("nodeWeight")])
                    proposed = _supported_proposal(plan, meshes, names, targets, merged, evidence, support, tolerance)
                    before, after = visual_only_meshes(plan), visual_only_meshes(proposed)
                    if len(after) < len(before):
                        evidence["visualOnlyImprovement"] = {"before": len(before), "after": len(after),
                            "resolved": sorted(before - after), "introduced": sorted(after - before)}
                        plan.positions = proposed.positions
                        plan.edits = proposed.edits
                        plan.visual_parts = proposed.visual_parts
                        plan.decisions = proposed.decisions
                        plan.carried_seats.update(admitted)
                        if followers is not None:
                            plan.positions.update(followers.targets)
                            plan.carried_occupants.extend(followers.details)
                    else:
                        result, reason = None, "Connected assembly does not reduce visual-only meshes."
        if result is None:
            from beamxp.jbeam_structure_diagnostics import record
            targets = {n: point(n, transform) for n in names}
            targets.update(control_targets)
            if followers is not None:
                targets.update(followers.targets)
            record(nodes, names, transform, reason, targets=targets, meshes=meshes)
            for decision in plan.decisions:
                if set(decision["meshes"]) & meshes and decision["status"] == "visual-only":
                    decision["assemblyAttempt"] = reason


def _supported_proposal(plan, meshes, names, targets, edits, evidence, support, tolerance):
    """2026-11-09: Retain individual warnings while evaluating a physical plan."""
    proposed = copy.deepcopy(plan)
    outcomes = defaultdict(list)
    for entry in support:
        outcomes[entry["mesh"]].append(entry)
    failed = {mesh for mesh, entries in outcomes.items() if any(e.get("visualOnly") for e in entries)}
    replaced = set(meshes) | outcomes.keys()
    for decision in proposed.decisions:
        decision["meshes"] = [m for m in decision["meshes"] if m not in replaced]
    # 2026-11-09: An earlier physical edit still needs its constraint evidence
    # even if a later support assessment supersedes its mesh classifications.
    proposed.decisions = [d for d in proposed.decisions if d["meshes"] or d.get("attachments")]
    proposed.positions.update(targets)
    proposed.edits = edits
    proposed.visual_parts.update(evidence["visualParts"])
    reason = 'Verified connected assembly with equivalent stationary supports.'
    if evidence.get('retainedAnchors'):
        reason = ('Physical assembly corrected; original fixed mounts retained with bounded mounting-beam changes: '
                  + ', '.join(evidence['retainedAnchors']) + '.')
    proposed.decisions.append({"meshes": sorted(set(meshes) - failed), "nodes": sorted(names), "status": "fixed",
                               "reason": reason,
                               "attachments": evidence})
    for mesh, entries in sorted(outcomes.items()):
        worst = max(entries, key=support_severity)
        error = worst.get("supportChange", 0.0)
        measurement = {"vertices": sum(e.get("vertices", 0) for e in entries),
                       "maxDistanceChange": error, "tolerance": worst.get("tolerance", 1e-6),
                       **{key: worst[key] for key in ("structureSize", "tolerancePercent", "distanceChangePercent",
                                                      "vertexIdentityChange", "matchedDistanceChange", "surfaceOffset",
                                                      "correspondence")
                          if key in worst}}
        if mesh in failed:
            proposed.decisions.append({"meshes": [mesh], "status": "visual-only",
                "reason": "Physical assembly corrected; this mesh's support exceeds the configured tolerance.",
                "physicalAssemblyCorrected": True,
                "meshSupport": {mesh: measurement}})
        elif mesh not in meshes:
            prop = all(e.get("propFrame") for e in entries)
            proposed.decisions.append({"meshes": [mesh], "status": "prop-visual" if prop else "existing",
                "reason": ("Animated prop retained on verified reference nodes with visual frame compensation." if prop
                           else "Its art retains support on the corrected assembly within the configured tolerance."),
                **({"supportChange": error, "meshSupport": {mesh: measurement}} if error > 1e-6 else {})})
        elif error > 1e-6:
            proposed.decisions.append({"meshes": [mesh], "status": "existing", "supportChange": error,
                "reason": "Assembly support is within the configured tolerance.", "meshSupport": {mesh: measurement}})
    return proposed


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


def _reflected_node_group(source_tree, target_tree, mirror_offset):
    from beamxp.jbeam_structure_bindings import EXACT_MIRROR_TOLERANCE

    if source_tree.n != target_tree.n:
        return False
    reflected = source_tree.data.copy()
    reflected[:, 0] = mirror_offset - reflected[:, 0]
    distances, indices = target_tree.query(reflected)
    return distances.max() <= EXACT_MIRROR_TOLERANCE and len(set(indices)) == source_tree.n


def _support(core, nodes, rows, plan, targets, edits, transform_for, row_cloud, excluded, blocked_meshes,
             corrected_meshes=(), tolerance=0.0, *, row_correspondence=None, mirror_offset=0.0):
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
    # 2026-11-09: Judge every instance of an affected mesh before changing
    # its final status. One passing row cannot hide another unsupported row.
    affected = set()
    for row in rows:
        if row.section not in {"props", "flexbodies"}:
            continue
        declared = core.jbeam_group_names(row.effective.get("[group]:"))
        source = set(row.refs) if row.section == "props" else set().union(*(original.get(g, set()) for g in declared))
        if source & targets.keys() or edits.get(row.key) != plan.edits.get(row.key):
            affected.add(row.effective.get("mesh"))
    for row in rows:
        mesh = row.effective.get("mesh")
        if mesh not in affected:
            continue
        if row.section == "props":
            if (row.part in excluded or mesh in blocked_meshes
                    or not supported_structure_visual_frame(core, "props", row.header, row.effective, before, after)):
                return None, f"Assembly cannot preserve prop frame: {mesh}."
            checked.append({"mesh": mesh, "propFrame": True})
            continue
        if row.section != "flexbodies":
            continue
        declared = core.jbeam_group_names(row.effective.get("[group]:"))
        source = set().union(*(original.get(g, set()) for g in declared))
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
        if not np.isfinite(points).all():
            return None, f"Assembly lacks finite surface support evidence: {mesh}."
        placed = points.copy()
        transform = transform_for(mesh)
        if transform is not None:
            placed[:, 0] = placed[:, 0] * transform[0] + transform[1]
        source_tree = cKDTree([before[n] for n in source])
        target_tree = cKDTree([after[n] for n in destination])
        old_distance = source_tree.query(points)[0]
        new_distance = target_tree.query(placed)[0]
        error = float(np.abs(old_distance - new_distance).max())
        measurement = support_measurement(tolerance, nodes, source, error)
        allowed = node_tolerance(tolerance, nodes, source)
        fits = within(error, allowed, 1e-6)
        # 2026-11-28: Opposite edges can trade places on a translated symmetric panel.
        # Require its complete support group to reflect with the carrier as well.
        if (not fits and row_correspondence and transform and transform[0] == 1
                and _reflected_node_group(source_tree, target_tree, mirror_offset)):
            correspondence = row_correspondence(row, transform, mirror_offset)
            if correspondence is not None:
                order, offset = correspondence
                matched = float(np.abs(new_distance - old_distance[order]).max())
                bound = max(matched, offset)
                if bound < error:
                    measurement = support_measurement(tolerance, nodes, source, bound)
                    measurement.update(vertexIdentityChange=error, matchedDistanceChange=matched,
                                       surfaceOffset=offset, correspondence="verified surface symmetry")
                    error = bound
                    fits = within(error, allowed, 1e-6)
        preserved = False
        if not fits and mesh not in corrected_meshes:
            # 2026-11-09: Keep the per-vertex comparison as evidence of an
            # existing discrepancy. It remains a warning; acceptance now
            # depends on the complete proposal's final visual-only count.
            previous_groups = plan.edits.get(row.key, {}).get(column, declared)
            previous_nodes = set().union(*(original.get(g, set()) for g in previous_groups))
            if previous_nodes:
                previous = {**before, **plan.positions}
                distance = cKDTree([previous[n] for n in previous_nodes]).query(placed)[0]
                if np.all(np.abs(new_distance - old_distance) <= np.abs(distance - old_distance) + 1e-6):
                    preserved = True
        if not math.isfinite(error):
            return None, f"Assembly changes vertex support for {mesh} ({error:.6f} m)."
        # 2026-11-09: A surface miss is a per-mesh warning. The caller accepts
        # the physical proposal only if its final distinct warning count falls.
        checked.append({"mesh": mesh, "vertices": len(points), "supportChange": error,
                        "visualOnly": not fits, **measurement,
                        **({"existingSupportPreserved": True} if preserved else {})})
    return checked, ""
