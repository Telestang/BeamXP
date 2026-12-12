"""Reflect a fitted bench that shares the destination mounts of a remounted pneumatic door."""

from beamxp.jbeam_structure_occupants import mirrored_slot_edits, prepare
from beamxp.jbeam_structure_seats import apply_seat_reflection, bench_slots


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


def recover(core, context, selected, nodes, rows, documents, repeated, plan, candidates, transform_for,
            row_cloud, excluded, couplers, controllers, blocked_meshes, tolerance):
    from beamxp.jbeam_structure_bindings import groups_for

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
                options = mirrored_slot_edits(core, slots, names)
                if not options:
                    continue
                slot_edits = {(part, "slots2", i): updates for i, updates in options.items()}
                fitted = {(part, item[3]["name"]): item for item in slots if item[0] in options}
                followers = prepare(core, context, selected, nodes, rows, documents, {part}, names, transform,
                                    selected_slots=fitted)
            except (TypeError, ValueError, KeyError):
                continue
            slot_edits.update(followers.edits)
            slot_names = sorted(slot for _, slot in fitted)
            reason = apply_seat_reflection(core, nodes, rows, documents, repeated, plan, part, names, {mesh}, followers,
                                           slot_edits, slot_names, transform_for, row_cloud, excluded, couplers,
                                           controllers, blocked_meshes, tolerance)
            if reason is None:
                plan.bench_slots_by_mesh.setdefault(part, {})[mesh] = slot_names
