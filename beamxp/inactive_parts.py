"""2026-11-03: Browse declared geometry absent from every supplied config."""

from __future__ import annotations

from pathlib import Path

INACTIVE_LABEL = "Inactive"


def inventory(core, context, check=lambda: None):
    """Find optional and conditional meshes without changing any slot choices."""
    key = (id(context.part_body_index), len(context.part_body_index), id(context.objects),
           tuple((name, variant.pc_path) for name, variant in sorted(context.variants.items())))
    cached = getattr(context, "_inactive_mesh_inventory", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    active = set()
    selected_parts = set()
    for config in sorted(context.variants):
        check()
        selected_parts.update(core.selected_parts_for_config(context, config)["parts"])
        active.update(core.mesh_roles_for_config(context, config)[2])

    # 2026-11-03: A selector model can share its archive/namespace with other
    # models. Parts exclusive to their supplied configs must not seed this
    # model's optional branches (for example another body under a shared main).
    foreign = set()
    if context.source_zip.is_file():
        for path in core.direct_vehicle_files(context.source_zip, context.source_vehicle_id, ".pc"):
            if Path(path).stem not in context.variants:
                check()
                pc = core.load_context_pc(context, path)
                selected = core.resolve_selected_parts(pc, context.jbeam_texts,
                    vehicle_id=context.source_vehicle_id, part_body_index=context.part_body_index)
                foreign.update(selected["parts"])
    foreign -= selected_parts

    # 2026-11-03: slotSystem.lua/partFitsSlot defines which alternatives the
    # in-game menu can fit. Follow those declarations, including empty slots;
    # looking at every DAE object would also admit unused art and other models.
    reachable = set(selected_parts)
    pending = sorted(selected_parts)
    while pending:
        check()
        part = pending.pop()
        for slot in core.part_slot_defs_for_context(context, part):
            for candidate in core.parts_fitting_slot(context, slot):
                if candidate not in reachable and candidate not in foreign:
                    reachable.add(candidate)
                    pending.append(candidate)
    owners = {}
    for part in sorted(reachable):
        check()
        # 2026-11-03: This declaration lookup retains disable-gated rows and
        # random mesh alternatives. The active set above uses the resolved
        # rows, so controls hidden by $components remain available to inspect.
        for mesh in core.part_mesh_names_for_context(context, part) - active:
            obj = context.objects.get(mesh)
            if obj is not None and obj.dae_path:
                owners.setdefault(mesh, []).append(part)
    result = {"meshes": tuple(sorted(owners)), "owners": owners}
    check()
    context._inactive_mesh_inventory = key, result
    return result


def preview_payload(core, context, conversion, config, run_dir, check=lambda: None):
    data = inventory(core, context, check)
    payload = core.full_vehicle_preview_payload(
        context, conversion, config, run_dir,
        extra_meshes=data["meshes"], cancel_check=check,
    )
    wanted = set(data["meshes"])
    payload["instances"] = [item for item in payload["instances"] if item["mesh"] in wanted]
    payload["trigger_boxes"] = []
    payload["inactive_meshes"] = data["meshes"]
    payload["output_name"] = INACTIVE_LABEL
    return payload
