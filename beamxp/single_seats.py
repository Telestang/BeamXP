"""Resolve a fitted front seat against the empty sibling slot in its own trim."""

import math
import re
from collections import defaultdict
from dataclasses import dataclass

from beamxp.core import sjson
from beamxp.jbeam_structures import _table_rows
from beamxp.optional_fitments import _canonical_pc
from beamxp.recommendation_progress import cancel_check
from beamxp.seat_swaps import occupant
from beamxp.source_structure_cache import source_graph_for_selection


@dataclass(frozen=True)
class SeatMove:
    part: str
    path: str
    slot: str
    target: str
    action: str
    reason: str
    choice: str = ""

    @property
    def ref(self):
        return f"{self.part}@@{self.path}"


def _document(body, part):
    try:
        decoded = sjson.decode(body[0]) if body else None
    except sjson.SJSONError:
        return {}
    doc = decoded.get(part) if isinstance(decoded, dict) else None
    return doc if isinstance(doc, dict) else {}


def _front_seat_slot(core, context, slot, part):
    tokens = re.split(r"[_\-.]", slot.lower())
    sides = {"fl", "fr", "l", "r", "left", "right", "frontleft", "frontright"}
    if len(tokens) < 2 or tokens[-1] not in sides or {"rear", "back"}.intersection(tokens):
        return False
    if tokens[-2] in {"seat", "racingseat"}:
        return True
    body = core.part_body_for_context(context, part)
    return bool(body and '"seat_occupant"' in body[0] and occupant(_document(body, part)))


def _mount_problem(core, context, selected, config, part, document):
    if document.keys() - {"information", "slotType", "nodes", "beams", "flexbodies"}:
        return "The seat has additional systems or child parts that need review."
    meshes = core.part_mesh_names_for_context(context, part)
    if not meshes or any(mesh not in context.objects or not context.objects[mesh].dae_path for mesh in meshes):
        return "Seat geometry is missing."
    positions = core.selected_node_positions_for_config(context, config)
    inactive = []
    nodes, rows, _, repeated, unreadable = source_graph_for_selection(
        core, context, selected, positions, inactive_source_rows=inactive)
    own = {name for name, node in nodes.items() if node.part == part}
    declared = {r.get("id") for _, _, _, r in _table_rows(document.get("nodes"))}
    if (not own or own != declared or part in unreadable or repeated[part] != 1
            or any(row["part"] == part for row in inactive)
            or any(not nodes[name].editable for name in own)):
        return "Seat node ownership or placement could not be verified."
    mounts = set()
    for row in rows:
        refs = set(row.refs)
        if row.part != part and own & refs:
            return "Another fitted part depends on the seat nodes."
        if row.part == part and row.section == "beams":
            if not refs & own:
                return "A seat constraint joins two external nodes."
            mounts.update(refs - own)
    if not mounts:
        return "The seat has no verifiable external chassis mounts."
    mapping = core.build_node_mirror_map(context.node_positions, node_ids=own | mounts)
    targets = {name: core.relocated_reference(name, mapping, context.node_positions) for name in own | mounts}
    if len(set(targets.values())) != len(targets) or any(targets[n] in nodes and targets[n] not in own for n in own):
        return "The generated seat node IDs collide with fitted nodes."
    # 2026-11-30: Compare the exact endpoints relocate_part_for_slot writes
    # with the fitted chassis. A nearby point on a different part is not a mount.
    for name in sorted(mounts):
        node = nodes.get(name)
        target = nodes.get(targets[name])
        if not node or not target or target.part != node.part or repeated[node.part] != 1:
            return f"Chassis mount {name} has no verified opposite on its owning part."
        x, y, z = node.position
        point = (-x, y, z)
        error = math.dist(point, target.position)
        if (error > 0.025 or (abs(x) > 1e-5 and x * target.position[0] >= 0)
                or any(other != targets[name] and candidate.part == node.part
                       and math.dist(point, candidate.position) <= error + 1e-6
                       for other, candidate in nodes.items())):
            return f"Chassis mount {name} has no unique reflected match within 25 mm."
    return ""


def _opposite_fitment(core, context, config, selected, instance, dest, choice):
    """Compare actual slot-resolved mesh positions for seats sharing artwork."""
    source_path = instance["slot_path"]
    target_path = source_path.rsplit("/", 2)[0] + "/" + dest.slot_type + "/"
    source_pc = core.load_context_pc(context, context.variants[config].pc_path)
    pc = _canonical_pc(core, context, source_pc, selected)
    pc["parts"].update({source_path: "", target_path: choice})
    fitted = core.resolve_selected_parts(pc, context.jbeam_texts, vehicle_id=context.source_vehicle_id,
                                         part_body_index=context.part_body_index)
    if fitted["selected_by_path"].get(target_path) != choice or source_path in fitted["selected_by_path"]:
        return False

    def placements(tree, path, sign):
        return sorted((i.mesh_id, round(sign * i.position[0], 4), *[round(p, 4) for p in i.position[1:]])
                      for i in core.selected_mesh_transform_instances_for_selection(context, tree)
                      if i.slot_path == path)

    placed = placements(selected, source_path, -1)
    if not placed or not any(abs(row[1]) > 0.001 for row in placed) or placed != placements(fitted, target_path, 1):
        return False
    if choice != instance["part_id"]:
        return True
    # 2026-11-30: A shared seat can move visually via slot options while its
    # beams still name the original chassis mounts. Compare the fitted beams
    # as well, including their endpoints outside the moving part.
    doc = _document(core.part_body_for_context(context, choice), choice)
    if not doc or doc.keys() - {"information", "slotType", "nodes", "beams", "flexbodies"}:
        return False

    def geometry(tree, sign):
        positions = core.selected_node_positions_for_parts(tree, context.jbeam_texts, context.part_body_index)
        inactive = []
        nodes, rows, _, repeated, unreadable = source_graph_for_selection(
            core, context, tree, positions, inactive_source_rows=inactive)
        if choice in unreadable or repeated[choice] != 1 or any(r["part"] == choice for r in inactive):
            return None
        owned = {n for n, item in nodes.items() if item.part == choice}
        def point(name):
            x, y, z = positions[name]
            return round(sign * x, 4), round(y, 4), round(z, 4)
        beams = [tuple(sorted(point(name) for name in row.refs)) for row in rows if row.section == "beams"
                 and (row.part == choice or owned.intersection(row.refs))]
        return sorted(map(point, owned)), sorted(beams)

    before = geometry(selected, -1)
    return before is not None and before == geometry(fitted, 1)


def _seat_choice(core, context, selected, config, instance, dest):
    part = instance["part_id"]
    candidates = set(core.parts_fitting_slot(context, dest))
    opposite = core.mirror_lateral_node_id(part)
    if opposite != part and opposite in candidates:
        return "authored", f"Fit the authored opposite seat {opposite}.", opposite
    meshes = core.part_mesh_names_for_context(context, part)
    twins = sorted(candidate for candidate in candidates - {part}
                   if meshes and core.part_mesh_names_for_context(context, candidate) == meshes)
    if len(twins) == 1 and _opposite_fitment(core, context, config, selected, instance, dest, twins[0]):
        return "authored", f"Fit {twins[0]}, which uses the same seat meshes.", twins[0]
    if twins:
        return "review", "The shared seat meshes do not identify a unique opposite placement.", ""
    if part in candidates and _opposite_fitment(core, context, config, selected, instance, dest, part):
        return "shared", f"Fit {part} using the opposite slot's placement.", part
    if not core.part_fits_slot((dest.slot_type,), dest):
        return "review", "The opposite slot does not accept the generated seat type.", ""
    document = _document(core.part_body_for_context(context, part), part)
    if not document:
        return "review", "The fitted seat definition could not be read.", ""
    if not isinstance(document.get("slotType"), str):
        return "review", "The seat declares multiple slot types and needs a dedicated opposite definition.", ""
    problem = _mount_problem(core, context, selected, config, part, document)
    if problem:
        return "review", problem, ""
    return "generate", "Generate the opposite seat using its verified chassis mounts.", ""


def moves_for_config(core, context, config):
    selected = core.selected_parts_for_config(context, config)
    cache = getattr(context, "_single_seat_moves", None)
    sources = (context.part_body_index, context.objects, context.node_positions)
    sizes = tuple(map(len, sources))
    if cache is None or any(old is not new for old, new in zip(cache[0], sources)) or cache[1] != sizes:
        cache = context._single_seat_moves = (sources, sizes, {})
    records = cache[2]
    cached = records.get(config)
    if cached is not None and cached[0] is selected:
        return cached[1]
    instances = core.selected_part_instances(selected)
    parents = {i["instance_id"]: i for i in instances}
    moves = []
    for instance in instances:
        slot = instance["slot_id"]
        if not _front_seat_slot(core, context, slot, instance["part_id"]):
            continue
        if any(m.action != "review" and instance["slot_path"].startswith(m.path) for m in moves):
            continue
        target = core.mirror_lateral_node_id(slot)
        parent = parents.get(instance.get("parent_instance_id"))
        if not parent or target == slot:
            continue
        path = parent["slot_path"] + target + "/"
        if selected["selected_by_path"].get(path):
            continue
        # 2026-11-30: slotSystem.lua/fillSlots_rec resolves only a child slot
        # declared by this exact fitted parent, including an empty child.
        slots = {s.slot_type: s for s in core.part_slot_defs_for_context(context, parent["part_id"])}
        if slot not in slots:
            continue
        if target not in slots:
            action, reason, choice = "review", "The fitted parent has no opposite seat slot.", ""
        elif path in selected.get("missing_by_path", {}):
            action, reason, choice = "review", "The opposite slot refers to a missing part.", ""
        elif sum(1 for i in instances for s in core.part_slot_defs_for_context(context, i["part_id"])
                 if s.slot_type == target) > 1:
            action, reason, choice = "review", "Several fitted parents declare this opposite seat slot.", ""
        else:
            action, reason, choice = _seat_choice(core, context, selected, config, instance, slots[target])
        moves.append(SeatMove(instance["part_id"], instance["slot_path"], slot, target, action, reason, choice))
    if len(records) >= 256:
        records.pop(next(iter(records)))
    result = tuple(moves)
    records[config] = selected, result
    return result


def recommendation_rows(core, context, configs, existing):
    if not context.part_body_index:
        return []
    pairs = [{"left": r["object_id"], "right": r["source_id"], "kind": "seat"} for r in existing
             if r.get("equivalent") and r.get("pair_kind") == "seat" and r.get("source_id")]
    grouped = defaultdict(list)
    for config in configs:
        cancel_check(context)()
        moves = moves_for_config(core, context, config)
        covered = set()
        if moves and pairs:
            plan = core.resolve_side_pair_plan(context, config, pairs) or {}
            covered = {r["sourceSlotPath"] for key in ("selections", "relocations")
                       for r in plan.get(key, ())}
        for move in moves:
            if not any(move.path.startswith(path) for path in covered):
                grouped[move].append(config)
    return [
        {"kind": "seat_review" if move.action == "review" else "seat_slot",
         "object_id": move.part, "source_id": move.target, "seat_ref": move.ref, "action": move.action,
         "mode": core.MODE_SKIP, "reason": f"{move.reason} ({', '.join(names)})"}
        for move, names in grouped.items()
    ]
