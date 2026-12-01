"""2026-11-07: Resolve the same conversion inputs for preparation and export."""

import hashlib
import pickle
from types import SimpleNamespace


class IncompleteBuildInputs(RuntimeError):
    """2026-11-14: Editable settings do not yet define a buildable transform."""


def prepared_node_mirror_map(core, context):
    # 2026-11-09: Preserve source iteration order: equally scored candidates
    # are resolved by that order. Return an isolated map to every consumer.
    key = tuple(context.node_positions.items())
    cached = getattr(context, "_prepared_node_mirror_map", None)
    if cached is None or cached[0] != key:
        cached = key, pickle.dumps(core.build_node_mirror_map(context.node_positions), protocol=5)
        context._prepared_node_mirror_map = cached
    return pickle.loads(cached[1])


def prepared_authored_groups(core, context, conversion, variant_targets, source_hands=None, check=lambda: None,
                             *, selected_by_config=None):
    """2026-11-07: Reuse source-only counterpart searches across mesh edits."""
    if not variant_targets:
        return {}
    # 2026-11-07: Every alternative part may be a candidate, so hashing only
    # fitted bodies would miss a newly authored opposite-hand counterpart.
    inventory = hashlib.sha256(pickle.dumps(
        (context.vehicle_id, context.vehicle_path, sorted(context.part_body_index.items()),
         sorted(context.jbeam_texts.items())), protocol=5,
    )).digest()
    cache = getattr(context, "_prepared_authored_groups", {})
    counterpart = core.hand_authored_counterpart_lookup(context)
    groups = {}
    source_hands = source_hands or {}
    for config, target_hand in sorted(variant_targets.items()):
        check()
        source_hand = source_hands.get(config)
        if source_hand is None:
            source_hand = core.effective_source_hand(context, conversion, config)
        selected = (selected_by_config or {}).get(config)
        if selected is None:
            selected = core.selected_parts_for_config(context, config)
        # 2026-12-01: Counterpart fitting reads the selected instance tree
        # and its child choices. Numeric and component scopes for geometry
        # do not participate and can dwarf the tree in each selected trim.
        tree = hashlib.sha256(pickle.dumps((core.selected_part_instances(selected),
            selected.get("selected_by_slot", {}), selected.get("selected_by_path", {})), protocol=5)).digest()
        key = inventory, tree, source_hand, target_hand
        result = cache.get(key)
        if result is None:
            group = core.find_hand_authored_opposite_group(
                context, config, source_hand, target_hand, counterpart_lookup=counterpart, selected=selected)
            result = pickle.dumps(group, protocol=5)
            cache[key] = result
        group = pickle.loads(result)
        if group is not None:
            groups[config] = group
    while len(cache) > 256:
        cache.pop(next(iter(cache)))
    context._prepared_authored_groups = cache
    return groups


def set_texture_scope(core, conversion, inputs):
    # 2026-12-01: Atlas membership follows the final effective modes, including
    # swaps, per-instance sources and any accepted physical fallback.
    modes, sources = inputs.object_modes, inputs.structural_sources
    marked = core.active_texture_correction_mesh_ids(conversion, object_modes=modes) if modes else set()
    targets = {}
    for mesh in sorted(marked):
        targets.setdefault(sources.get(mesh, mesh), set()).add(mesh)
    dependencies, forced = core.texture_correction_atlas_dependencies(modes, sources, marked) if targets else ({}, set())
    inputs.texture_correction_ids = marked
    inputs.texture_correction_targets = targets
    inputs.texture_correction_source_ids = set(targets)
    inputs.shared_atlas_dependency_targets = dependencies
    inputs.force_mirrored_dependency_ids = forced
    inputs.whole_mesh_mirror_ids = core.whole_mesh_mirror_correction_ids(
        modes, sources, inputs.prop_meshes, inputs.flexbody_meshes) if targets else set()


def prepare_build_inputs(core, context, conversion, *, variant_targets=None,
                         generated_variant_targets=None, authored_groups=None, slot_pair_plans=None,
                         cancel_check=lambda: None, resolve_fallback=True, before_fallback=None):
    """Resolve build scope without creating or replacing output files."""
    from beamxp.instance_transforms import project
    context, conversion = project(core, context, conversion, cancel_check)
    if variant_targets is None:
        variant_targets, _, source_hands = core.selected_variant_targets_and_source_hands(context, conversion)
        generated_variant_targets, authored_groups = core.split_authored_hand_drive_targets(
            context, conversion, variant_targets, source_hands, check=cancel_check)
    if slot_pair_plans is None:
        slot_pair_plans = core.slot_pair_plans_for_variants(context, conversion, sorted(variant_targets), check=cancel_check)
    object_modes: dict[str, str] = {}
    structural_sources: dict[str, str] = {}
    node_mirror_map: dict[str, str] = {}
    translated_prop_meshes: set[str] = set()
    mirrored_prop_meshes: set[str] = set()
    structural_prop_meshes: set[str] = set()
    mirror_position_prop_meshes: set[str] = set()
    mirror_position_flexbody_meshes: set[str] = set()
    translated_flexbody_meshes: set[str] = set()
    translate_magnitudes: dict[str, float] = {}
    texture_flip_ids: set[str] = set()
    flexbody_meshes: set[str] = set()
    prop_meshes: set[str] = set()
    origin_repairs: dict[str, tuple[float, float, float]] = {}
    if generated_variant_targets:
        object_modes = core.active_part_modes(conversion)
        sources = getattr(context, "_instance_mesh_sources", {})
        for alias in sources:
            object_modes.setdefault(alias, core.MODE_SKIP)
        from beamxp.prop_origin_repair import preview_shifts, repairs
        origin_repairs = repairs(core, context, conversion)
        # 2026-11-04: Origin repair is independent of movement. A skipped prop
        # still needs a generated mesh and owning part to carry the repair.
        for mesh in origin_repairs:
            object_modes.setdefault(mesh, core.MODE_SKIP)
        # 2026-11-01: A splice replaces the selected mesh's whole-object
        # transform; its mixed retained/mirrored faces cannot use a whole
        # mirrored-atlas correction either. Saved choices remain intact.
        from beamxp.exhaust.settings import normalized as normalized_exhaust_reroute
        from beamxp.exhaust.settings import selected_meshes
        exhaust_setting = normalized_exhaust_reroute(conversion.get("exhaustReroute"))
        for pipe_mesh in selected_meshes(exhaust_setting):
            object_modes.pop(pipe_mesh, None)
        # A vehicle whose every converted trim is fully covered by an authored
        # swap needs no transformed parts at all, so an empty mode set is only
        # an error when nothing authored is carrying the conversion.
        swap_driven = bool(authored_groups or slot_pair_plans or exhaust_setting["enabled"])
        if not object_modes and not swap_driven:
            raise IncompleteBuildInputs(
                "Converted outputs require at least one mesh or slot change"
            )
        selected_configs = sorted(generated_variant_targets)
        if len(selected_configs) > 1:
            from beamxp.source_analysis_inputs import source_analysis_inputs

            source_analysis_inputs(context)
            # 2026-12-01: A build/preview worker starts with empty derived
            # caches. The parts table already persisted roles for source
            # trims; projected per-instance aliases have different roles.
            if not hasattr(context, "_instance_mesh_sources") and any(
                    name not in context.mesh_roles_cache for name in selected_configs):
                for name, roles in core.load_cached_mesh_roles(context).items():
                    context.mesh_roles_cache.setdefault(name, roles)
        flexbody_meshes, prop_meshes, _all_meshes = core.selected_mesh_roles(context, selected_configs)
        mesh_scope = core.generated_mesh_scope(
            context, selected_configs, authored_groups, slot_pair_plans
        )
        # Empty means unfiltered, so decide that before anything is added to it.
        filter_by_scope = bool(mesh_scope)
        from beamxp.optional_build import candidates, mesh_roles

        handled_parts = {part for name in selected_configs
                         for part in core.selected_parts_for_config(context, name)["parts"]}
        # 2026-11-19: Explicit transforms also apply to compatible accessories
        # in empty/non-default slots. Use declarations for roles and the same
        # source graph as the clone planner, without equipping saved configs.
        remaining = {owner for mesh in object_modes for owner in core.mesh_owner_parts(context, mesh)} - handled_parts
        optional = set()
        for config_name in selected_configs:
            if not remaining:
                break
            cancel_check()
            covered = core.authored_group_source_parts(authored_groups.get(config_name))
            covered |= core.authored_group_source_parts(slot_pair_plans.get(config_name))
            reachable = candidates(core, context, core.selected_parts_for_config(context, config_name),
                                   object_modes, covered, cancel_check, owners=remaining)
            optional.update(reachable)
            remaining.difference_update(reachable)
        optional_flex, optional_props = mesh_roles(core, context, optional)
        mesh_scope.update(optional_flex | optional_props)
        flexbody_meshes.update(optional_flex)
        prop_meshes.update(optional_props)
        filter_by_scope = filter_by_scope or bool(mesh_scope)
        # 2026-10-21: a part an Equivalent Parts plan fits keeps its Swap Mesh
        # (see core.slot_plan_placed_parts), so its swapped meshes stay in scope even
        # where the plan covers the parts that used to render them.
        placed_modes = core.placed_swap_mesh_modes(object_modes)
        for config_name in selected_configs:
            for part_id in core.slot_plan_placed_parts(
                context, config_name, slot_pair_plans.get(config_name)
            ):
                mesh_scope.update(
                    core.part_mesh_names_for_context(context, part_id) & placed_modes.keys()
                )
        # 2026-10-22: a relocated flexbody whose twin is swapped from it renders
        # the twin's output (see _relocation_clone_body), so the twin is baked
        # and the mesh keeps its own mode -- forcing Mirror on it would replace
        # its Swap Mesh output with its own reflection under the same name.
        swap_reflections = core.swap_mesh_reflections(
            object_modes, core.structural_mirror_sources(context, conversion, object_modes)
        )
        relocated = core.relocation_meshes(context, slot_pair_plans)
        reflected_by_twin = {
            mesh for mesh in relocated if mesh in swap_reflections and mesh not in prop_meshes
        }
        mesh_scope.update(swap_reflections[mesh] for mesh in reflected_by_twin)
        if filter_by_scope:
            object_modes = {mesh: mode for mesh, mode in object_modes.items() if mesh in mesh_scope}
        origin_repairs = {mesh: pivot for mesh, pivot in origin_repairs.items() if mesh in object_modes}
        # 2026-11-04: Validate DAE origin/geometry support before build output is
        # replaced, using the same normalization that supplies the preview.
        preview_shifts(core, context, origin_repairs)
        prop_meshes.update(origin_repairs)
        for mesh in relocated - reflected_by_twin:
            object_modes[mesh] = core.MODE_MIRROR
        if not object_modes and not swap_driven:
            raise IncompleteBuildInputs(
                "No mesh or slot changes apply to the converted trims"
            )
        texture_flip_ids = core.texture_flip_mesh_ids(context, object_modes)
        object_modes = core.fallback_structural_part_modes(
            context,
            conversion,
            object_modes,
            selected_configs=selected_configs,
        )
        if exhaust_setting["enabled"]:
            for mesh in selected_meshes(exhaust_setting):
                object_modes.pop(mesh, None)
                texture_flip_ids.discard(mesh)
        structural_sources = core.structural_mirror_sources(context, conversion, object_modes)
        structural_sources = {**{m: src for m, src in sources.items() if m in object_modes}, **structural_sources}
        node_mirror_map = prepared_node_mirror_map(core, context)
        translated_prop_meshes = {
            mesh for mesh, mode in object_modes.items() if mode == core.MODE_TRANSLATE and mesh in prop_meshes
        }
        mirrored_prop_meshes = {
            mesh for mesh, mode in object_modes.items() if mode == core.MODE_MIRROR and mesh in prop_meshes
        }
        mirror_position_prop_meshes = {
            mesh for mesh, mode in object_modes.items() if mode == core.MODE_MIRROR_POSITION and mesh in prop_meshes
        }
        structural_prop_meshes = {
            mesh
            for mesh, mode in object_modes.items()
            if mode in {core.MODE_MIRROR_STRUCTURAL, core.MODE_REPLACE_SOURCE} and mesh in prop_meshes
        }
        translated_flexbody_meshes = {
            mesh
            for mesh, mode in object_modes.items()
            if mode == core.MODE_TRANSLATE and mesh in flexbody_meshes and mesh not in translated_prop_meshes
        }
        mirror_position_flexbody_meshes = {
            mesh
            for mesh, mode in object_modes.items()
            if mode == core.MODE_MIRROR_POSITION and mesh in flexbody_meshes and mesh not in mirror_position_prop_meshes
        }
        translate_magnitudes = core.part_translate_magnitudes(context, conversion, object_modes)
        # Zero only -- a negative offset is a deliberate "move it the other
        # way" override, not a missing delta.
        zero_translate = sorted(
            object_id
            for object_id, mode in object_modes.items()
            if mode == core.MODE_TRANSLATE and translate_magnitudes.get(object_id, 0.0) == 0
        )
        if zero_translate:
            raise IncompleteBuildInputs(
                "Delta X magnitude is zero for translated part(s): "
                + ", ".join(zero_translate[:8])
                + ("..." if len(zero_translate) > 8 else "")
                + ". Select a steering reference, enter a global manual delta, or set per-part offsets."
            )

    inputs = SimpleNamespace(
        variant_targets=variant_targets,
        generated_variant_targets=generated_variant_targets,
        authored_groups=authored_groups,
        slot_pair_plans=slot_pair_plans,
        object_modes=object_modes,
        structural_sources=structural_sources,
        node_mirror_map=node_mirror_map,
        translated_prop_meshes=translated_prop_meshes,
        mirrored_prop_meshes=mirrored_prop_meshes,
        structural_prop_meshes=structural_prop_meshes,
        mirror_position_prop_meshes=mirror_position_prop_meshes,
        mirror_position_flexbody_meshes=mirror_position_flexbody_meshes,
        translated_flexbody_meshes=translated_flexbody_meshes,
        translate_magnitudes=translate_magnitudes,
        texture_flip_ids=texture_flip_ids,
        flexbody_meshes=flexbody_meshes,
        prop_meshes=prop_meshes,
        origin_repairs=origin_repairs,
    )
    set_texture_scope(core, conversion, inputs)
    return (resolve_build_fallback(core, context, conversion, inputs, before_fallback, cancel_check)
            if resolve_fallback else inputs)


def resolve_build_fallback(core, context, conversion, inputs, before_fallback, check):
    from beamxp.structural_fallback import resolve

    if before_fallback is not None:
        before_fallback(inputs)
        check()
    return resolve(core, context, conversion, inputs, lambda recipe: prepare_build_inputs(
        core, context, recipe, variant_targets=inputs.variant_targets,
        generated_variant_targets=inputs.generated_variant_targets, authored_groups=inputs.authored_groups,
        cancel_check=check, resolve_fallback=False), check)
