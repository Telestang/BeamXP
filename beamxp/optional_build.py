"""2026-11-19: Export configured accessories from compatible optional slots."""

from collections import OrderedDict

from beamxp.optional_fitments import (
    _canonical_pc,
    _nearest_routes,
    _patched_pc,
    _resolve,
    _source_index,
    _source_selection,
)


def converted_parts(core, context, conversion, slot_pair_plans=None):
    # 2026-11-19: A part equipped by another output must be generated against
    # that actual trim, not claimed first as an optional copy from this one.
    # 2026-11-21: Relocation consumes a source selection but generates a
    # different slot/pose. It does not cover the original-slot optional part.
    handled = set()
    for name, setting in conversion.get('variants', {}).items():
        if (name not in context.variants or not isinstance(setting, dict)
                or core.variant_build_mode(setting) not in {core.BUILD_CONVERTED, core.BUILD_BOTH}):
            continue
        excluded = core.authored_group_source_parts((slot_pair_plans or {}).get(name))
        handled.update(set(core.selected_parts_for_config(context, name)['parts']) - excluded)
    return handled


def candidates(core, context, selected, modes, authored_parts=(), check=lambda: None, *, handled_parts=(),
               relocated_parts=(), owners=None):
    """Find unselected owners of configured meshes below this source assembly."""
    if not modes:
        return set()
    owners = ({owner for mesh in modes for owner in core.mesh_owner_parts(context, mesh)}
              if owners is None else set(owners))
    relocated = set(relocated_parts) - set(handled_parts)
    owners.difference_update(set(selected["parts"]) - relocated)
    owners.difference_update(set(authored_parts) - relocated)
    owners.difference_update(handled_parts)
    if not owners:
        return set()
    # 2026-11-19: Reuse Inactive's model-scoped compatibility graph. Its edges
    # follow slotSystem.lua/partFitsSlot, including empty slots and deny types;
    # it also excludes branches belonging exclusively to other selector models.
    index = _source_index(core, context)
    blocked = frozenset(authored_parts) - relocated
    seeds = frozenset(selected["parts"]) - blocked
    key = (seeds, blocked)
    saved = getattr(context, "_optional_build_reachability", None)
    if saved is None or saved[0] is not index:
        saved = context._optional_build_reachability = index, OrderedDict()
    cache = saved[1]
    reachable = cache.get(key)
    if reachable is None:
        reachable, pending = set(seeds), sorted(seeds)
        while pending:
            check()
            for _slot, child in index["graph"].get(pending.pop(), ()):
                if child not in reachable and child not in blocked:
                    reachable.add(child)
                    pending.append(child)
        cache[key] = reachable
        while len(cache) > 32:
            cache.popitem(last=False)
    cache.move_to_end(key)
    return reachable & owners


def equipped_part(core, context, config, part, check=lambda: None, *, include_selection=False, include_instance=False):
    """Resolve one real source installation without altering the saved config."""
    source, selected = _source_selection(core, context, config)
    def fit(trial):
        instances = [instance for instance in core.selected_part_instances(trial)
                     if instance.get("part_id") == part]
        if not instances:
            return None
        instance = min(instances, key=lambda item: str(item.get("slot_path") or "/"))
        nodes = core.selected_node_positions_for_parts(trial, context.jbeam_texts, context.part_body_index)
        variables = core.part_instance_variable_scope(trial, instance)
        options = tuple(core.resolve_jbeam_row_strings(option, variables)
                        for option in core.part_instance_options(instance))
        if include_instance:
            return options, nodes, trial, instance
        return (options, nodes, trial) if include_selection else (options, nodes)

    check()
    if part in selected['parts']:
        return fit(selected)
    index = _source_index(core, context)
    base = _canonical_pc(core, context, source, selected)
    # 2026-11-19: Generation calls this only for a new optional clone. Shared
    # clones skip it on subsequent trims; no whole-vehicle fitment sweep runs.
    for route in _nearest_routes(core, index, selected, part, 256, check):
        check()
        trial = _resolve(core, context, _patched_pc(base, dict(route)))
        fitted = fit(trial)
        if fitted is not None:
            return fitted
    raise ValueError(f"Cannot resolve an equipped source placement for optional part {part!r} in {config!r}")


def mesh_roles(core, context, parts):
    """Keep declarations authoritative even when a component disables a row."""
    roles = []
    for section in ("flexbodies", "props"):
        names = set()
        for part in sorted(parts):
            declared = core.part_mesh_names_for_context(context, part)
            for row in core.iter_jbeam_table_rows(core.part_named_array_for_context(context, part, section) or "[]"):
                mesh = row.get("mesh")
                if isinstance(mesh, str):
                    names.update(declared if mesh.startswith("$") else {mesh})
        if section == "props":
            names.difference_update(core.transform_helpers.LIGHT_PROP_TYPES)
        roles.append(names)
    return roles
