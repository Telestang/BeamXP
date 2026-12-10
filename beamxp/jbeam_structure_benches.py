"""Reflect a fitted bench that shares the destination mounts of a remounted pneumatic door."""

from beamxp.jbeam_structure_motion import option_replacements
from beamxp.jbeam_structure_occupants import (
    ATTACHMENTS,
    CAMERA,
    OPPOSITE,
    mirrored_options,
    prepare,
)
from beamxp.jbeam_structure_seats import bench_slots


def _door_mounts(plan, controller_fields):
    mechanisms = [beams for _, _, beams in controller_fields.pressure_emitters]
    rails = set()
    for decision in plan.decisions:
        evidence = decision.get("attachments", {})
        constraints = evidence.get("constraints", ())
        keys = {(c["part"], c["section"], c["index"]) for c in constraints}
        for beams in mechanisms:
            if not beams <= keys:
                continue
            owners = {part for part, _, _ in beams}
            for row in constraints:
                if row["section"] == "slidenodes" and row["part"] in owners:
                    targets = frozenset(row["targetNodes"][1:])
                    if len(targets) >= 2 and targets.isdisjoint(row["sourceNodes"][1:]):
                        rails.add(targets)
    return rails


def _slot_updates(core, rows, names):
    from beamxp.jbeam_structures import _strings

    result = {}
    for index, header, values, row in rows:
        variables = row.get("variables", {})
        if not names.intersection(_strings(variables)):
            continue
        # 2026-12-10: Empty slots can be populated in the parts selector.
        # Carry their authored placement and paired attachment IDs too.
        allowed = {"$occupant_attachnode" + role for role in (*ATTACHMENTS, "Rigifier")}
        if (any(k in variables for k in (*CAMERA, "$isDriver"))
                or names.intersection(_strings({k: v for k, v in variables.items() if k not in allowed}))
                or names.intersection(_strings({k: v for k, v in row.items() if k != "variables"}))):
            return None
        updated = dict(variables)
        for role in ATTACHMENTS:
            key = "$occupant_attachnode" + role
            other = variables.get("$occupant_attachnode" + OPPOSITE[role])
            if not isinstance(other, str) or other not in names:
                return None
            updated[key] = other
        rigifier = variables.get("$occupant_attachnodeRigifier")
        if rigifier is not None and (not isinstance(rigifier, str) or rigifier not in names):
            return None
        options = {**mirrored_options(core, row), "variables": updated}
        result[index] = option_replacements(header, values, options)
    return result


def recover(core, context, selected, nodes, rows, documents, repeated, plan, candidates, transform_for,
            row_cloud, excluded, couplers, controllers, blocked_meshes, tolerance):
    from beamxp.jbeam_structure_assemblies import (
        _merge_edits,
        _support,
        _supported_proposal,
    )
    from beamxp.jbeam_structure_bindings import groups_for
    from beamxp.jbeam_structures import _candidate_edits

    rails = _door_mounts(plan, controllers)
    if not rails:
        return
    groups = groups_for(nodes)
    for part in sorted(candidates):
        slots = bench_slots(documents[part])
        if not slots:
            continue
        instance = next(i for i in core.selected_part_instances(selected) if i.get("part_id") == part)
        # 2026-12-10: The empty occupant slots below reflect in the vehicle
        # frame. A transformed upstream slot needs its own placement proof.
        from beamxp.core import sjson
        if any(core.node_transform_kind(k) for scope in core.part_instance_options(instance)
               for k in sjson.decode(scope)):
            continue
        for row in rows:
            mesh = row.effective.get("mesh")
            transform = (-1, 0)
            if row.part != part or row.section != "flexbodies" or transform_for(mesh) != transform:
                continue
            names = {n for g in core.jbeam_group_names(row.effective.get("[group]:"))
                     for n in groups.get(g, ()) if nodes[n].part == part}
            if not names or names.intersection(plan.positions):
                continue
            xs = [nodes[n].position[0] for n in names]
            if min(xs) <= 0 <= max(xs):
                continue
            anchors = {n for r in rows if r.part == part and r.section == "beams" and names.intersection(r.refs)
                       for n in r.refs if n not in names}
            if not any(rail <= anchors for rail in rails) or any(n not in nodes or nodes[n].part == part for n in anchors):
                continue
            try:
                options = _slot_updates(core, slots, names)
                if not options:
                    continue
                slot_edits = {(part, "slots2", i): updates for i, updates in options.items()}
                fitted = {(part, item[3]["name"]): item for item in slots if item[0] in options}
                followers = prepare(core, context, selected, nodes, rows, documents, {part}, names, transform,
                                    selected_slots=fitted)
            except (TypeError, ValueError, KeyError):
                continue
            slot_edits.update(followers.edits)
            remaining = followers.remaining_rows(rows)
            excluded_others = set(excluded) - {part}
            result, _ = _candidate_edits(core, nodes, remaining, documents, repeated, names, transform,
                                         excluded_others, couplers, plan.positions, controllers, seat_slots=slot_edits)
            if result is None:
                continue
            targets, edits, _, evidence = result
            if any(targets.get(n) != point for n, point in followers.anchors.items()):
                continue
            edits.update(slot_edits)
            merged = _merge_edits(plan.edits, edits)
            if merged is None:
                continue
            support, _ = _support(core, nodes, remaining, plan, targets, merged, transform_for, row_cloud,
                                  excluded_others, blocked_meshes, {mesh}, tolerance)
            if not support or any(entry.get("visualOnly") for entry in support):
                continue
            evidence["occupantSlots"] = sorted(slot for _, slot in fitted)
            proposal = _supported_proposal(plan, {mesh}, names, targets, merged, evidence, support, tolerance)
            plan.positions, plan.edits, plan.decisions = proposal.positions, proposal.edits, proposal.decisions
            plan.visual_parts.update(proposal.visual_parts)
            plan.positions.update(followers.targets)
            plan.carried_seats.add(part)
            plan.bench_slots_by_mesh.setdefault(part, {})[mesh] = sorted(slot for _, slot in fitted)
            plan.carried_occupants.extend(followers.details)
