"""2026-11-03: Browse declared geometry absent from every supplied config."""

from __future__ import annotations

import copy
import re
import zipfile
from pathlib import Path

from beamxp.core import sjson
from beamxp.optional_preview_cache import (
    INVENTORY_VERSION,
    OptionalPlacements,
    project_cache,
    record_key,
    source_key,
)

INACTIVE_LABEL = "Optional"
_REQUIRED_COMPONENT = re.compile(r"\$=\s*\$components\.([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*~=\s*true\s*\Z")


def _component_keys(core, context, reachable, check):
    # 2026-11-07: variables.lua/processComponents merges selected parts before
    # tableSchema.lua/processJbeamTableRow removes disabled rows. A flag absent
    # from every reachable part cannot enable a `flag ~= true` declaration.
    # Any provider counts, even an expression: this proves absence, not whether
    # compatible selections can actually supply a particular value.
    keys, dynamic_prefixes = set(), set()

    def collect(table, prefix):
        for key, value in table.items():
            if str(key).startswith("$"):
                dynamic_prefixes.add(prefix)
                continue
            path = prefix + str(key)
            keys.add(path)
            if isinstance(value, dict):
                collect(value, path + ".")
            elif isinstance(value, list) or isinstance(value, str) and value.startswith("$"):
                # 2026-11-25: variables.lua/unifyComponents applies slot variables
                # before merging nested tables. An indirect table can supply children.
                dynamic_prefixes.add(path + ".")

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
        if not isinstance(components, dict):
            return None
        collect(components, "")
    return keys, tuple(dynamic_prefixes)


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
    if components is None or match is None:
        return False
    keys, dynamic_prefixes = components
    return match[1] not in keys and not match[1].startswith(dynamic_prefixes)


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


def inventory_key(context):
    return (INVENTORY_VERSION, id(context.part_body_index), len(context.part_body_index), id(context.objects),
            tuple((name, variant.pc_path) for name, variant in sorted(context.variants.items())))


def cached_inventory(context, key):
    cached = getattr(context, "_inactive_mesh_inventory", None)
    if cached is not None and cached[0] == key:
        return cached[1]


def _source_record(core, context, key, check):
    saved = getattr(context, "_optional_preview_source", None)
    if saved is None or saved[0] != key:
        try:
            digest = source_key(core, context, check)
        except (OSError, ValueError, TypeError, RuntimeError, KeyError, zipfile.BadZipFile):
            # 2026-11-25: Optional cache lookup runs during normal startup.
            # A missing or malformed accessory PC must not block that vehicle.
            return None
        saved = key, digest
        context._optional_preview_source = saved
    return saved[1]


def restore_inventory(core, context, check):
    cache = project_cache(context)
    if cache is None or not cache.directory.is_dir():
        return
    key = inventory_key(context)
    digest = _source_record(core, context, key, check)
    if digest is None:
        return
    cached = cache.load(record_key("inventory", key[0], digest))
    if cached is not None:
        check()
        context._inactive_mesh_inventory = key, cached
    return cached


def inventory(core, context, check=lambda: None):
    """Find optional and conditional meshes without changing any slot choices."""
    key = inventory_key(context)
    if (cached := cached_inventory(context, key)) is not None:
        return cached
    check()
    if (cached := restore_inventory(core, context, check)) is not None:
        return cached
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
    if (cache := project_cache(context)) is not None:
        digest = _source_record(core, context, key, check)
        check()
        if digest is not None:
            cache.store(record_key("inventory", key[0], digest), result)
    context._inactive_mesh_inventory = key, result
    return result


def preview_payload(core, context, conversion, config, run_dir, check=lambda: None, *, source_only=False, provisional=None):
    data = inventory(core, context, check)
    cache = project_cache(context)
    digest = _source_record(core, context, inventory_key(context), check) if cache is not None else None
    fitments = OptionalPlacements(core, context, data["meshes"], cache, digest, check)
    payload = core.full_vehicle_preview_payload(
        context, copy.deepcopy(conversion), config, run_dir,
        extra_meshes=data["meshes"], optional_placements=fitments, cancel_check=check,
        source_only=source_only, **({'provisional': provisional} if provisional is not None else {}),
    )
    wanted = set(data["meshes"])
    payload["instances"] = [item for item in payload["instances"] if item.get("island_parent", item["mesh"]) in wanted]
    payload["trigger_boxes"] = []
    payload["inactive_meshes"] = data["meshes"]
    positioned = {item.get("island_parent", item["mesh"]) for item in payload["instances"]}
    payload["inactive_unpositioned"] = {
        mesh: fitments.unresolved.get(mesh, payload["skipped_meshes"].get(mesh, "No equipped placement was resolved."))
        for mesh in sorted(wanted - positioned)
    }
    payload["output_name"] = INACTIVE_LABEL
    return payload
