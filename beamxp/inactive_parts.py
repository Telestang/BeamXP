"""2026-11-03: Browse declared geometry absent from every supplied config."""

from __future__ import annotations

import re
from pathlib import Path

from beamxp.core import sjson

INACTIVE_LABEL = "Inactive"
_REQUIRED_COMPONENT = re.compile(r"\$=\s*\$components\.([A-Za-z_]\w*)\s*~=\s*true\s*\Z")


def _component_keys(core, context, reachable, check):
    # 2026-11-07: variables.lua/processComponents merges selected parts before
    # tableSchema.lua/processJbeamTableRow removes disabled rows. A flag absent
    # from every reachable part cannot enable a `flag ~= true` declaration.
    # Any provider counts, even an expression: this proves absence, not whether
    # compatible selections can actually supply a particular value.
    keys = set()
    for part in sorted(reachable):
        check()
        found = core.part_body_for_context(context, part)
        if found is None:
            return None
        try:
            body = sjson.decode("{" + found[0] + "}")[part]
        except (ValueError, TypeError, KeyError):
            return None
        if not isinstance(body, dict) or any(str(key).startswith("$") for key in body):
            return None
        components = body.get("components", {})
        if not isinstance(components, dict) or any(str(key).startswith("$") for key in components):
            return None
        keys.update(components)
    return keys


def _always_disabled(row, components):
    # 2026-11-07: Only prove literal disable or the missing-component guard
    # above. Other expressions and dynamic option keys remain inspectable.
    if any(str(key).startswith("$") for key in row):
        return False
    variables = row.get("variables")
    if isinstance(variables, dict) and variables.get("disable") is True:
        return True
    gate = row.get("disable")
    if gate is True:
        return True
    match = _REQUIRED_COMPONENT.fullmatch(gate) if isinstance(gate, str) else None
    return components is not None and match is not None and match[1] not in components


def _available_declarations(core, context, part, declared, components):
    seen, available = set(), set()
    for section in ("flexbodies", "props"):
        array = core.part_named_array_for_context(context, part, section) or "[]"
        for row in core.iter_jbeam_table_rows(array):
            mesh = row.get("mesh")
            if not isinstance(mesh, str):
                continue
            names = {mesh} & declared
            if mesh.startswith("$"):
                # 2026-11-07: Use the declaration index's enumeration for
                # variable-free alternatives (e.g. random trim decorations).
                # Unresolved expressions may reuse any of this part's meshes.
                alternatives = core.expression_alternatives(mesh, {}) if "$" not in mesh[1:] else []
                names = declared & {value for value in alternatives if isinstance(value, str)} if alternatives else declared
            seen.update(names)
            if not _always_disabled(row, components):
                available.update(names)
    return available | (declared - seen)


def inventory(core, context, check=lambda: None):
    """Find optional and conditional meshes without changing any slot choices."""
    key = (2, id(context.part_body_index), len(context.part_body_index), id(context.objects),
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
    components = _component_keys(core, context, reachable, check)
    owners, declared_meshes = {}, set()
    for part in sorted(reachable):
        check()
        declared = {mesh for mesh in core.part_mesh_names_for_context(context, part) - active
                    if mesh in context.objects and context.objects[mesh].dae_path}
        declared_meshes.update(declared)
        for mesh in _available_declarations(core, context, part, declared, components):
            owners.setdefault(mesh, []).append(part)
    result = {"meshes": tuple(sorted(owners)), "owners": owners,
              "unavailable": tuple(sorted(declared_meshes - owners.keys()))}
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
