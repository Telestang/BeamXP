"""2026-11-07: Source parsing for part editors belongs to the table worker."""

from beamxp import hand_drive_core as core


def replacement_options(context, config, rows):
    """Return row slot definitions and fitting mesh pools without any Tk state."""
    if (config is None or config not in context.variants
            or not any(row.get("slot_path") and row.get("slot_id") not in {None, "", "main"} for row in rows)):
        return {}, {}
    selected = core.selected_parts_for_config(context, config)
    selected_by_path = selected.get("selected_by_path", {})
    if not isinstance(selected_by_path, dict):
        return {}, {}
    # 2026-11-07: Parse each candidate once, rather than the whole inventory
    # on every mode-dropdown click. Exact source bodies invalidate this cache.
    bodies = tuple(context.part_body_index.items())
    cached = getattr(context, "_table_replacement_inventory", None)
    if cached is None or cached[0] != bodies:
        inventory = tuple(
            (part, core.transform_helpers.extract_part_slot_types(body),
             tuple(mesh for mesh in core.transform_helpers.extract_part_mesh_names(body)
                   if mesh in context.objects and context.objects[mesh].dae_path))
            for part, (body, _filename) in bodies
        )
        context._table_replacement_inventory = bodies, inventory
    else:
        inventory = cached[1]
    definitions, candidates, parent_slots, fitting = {}, {}, {}, {}
    for row in rows:
        row_id = str(row.get("row_id") or "")
        slot_id, slot_path = str(row.get("slot_id") or ""), str(row.get("slot_path") or "")
        if not slot_id or slot_id == "main" or not slot_path:
            continue
        stripped = slot_path.strip("/")
        parent_path = "/" if "/" not in stripped else "/" + stripped.rsplit("/", 1)[0] + "/"
        parent = str(selected_by_path.get(parent_path) or "")
        if parent not in parent_slots:
            found = core.part_body_for_context(context, parent) if parent else None
            parent_slots[parent] = core.extract_slot_defs(found[0]) if found is not None else ()
        slot = next((slot for slot in parent_slots[parent] if slot.slot_type == slot_id), None)
        if slot is None:
            slot = core.SlotDef(slot_id, str(row.get("part_id") or ""), allow_types=(slot_id,))
        definitions[row_id] = slot
        identity = (slot, str(row.get("part_id") or ""))
        if identity not in fitting:
            fitting[identity] = frozenset(
                mesh for part, types, meshes in inventory
                if part != identity[1] and core.part_fits_slot(types, slot)
                for mesh in meshes
            )
        candidates[row_id] = fitting[identity] - {str(row.get("mesh_id") or "")}
    return definitions, candidates
