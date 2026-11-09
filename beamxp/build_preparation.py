"""2026-11-07: Resolve the same conversion inputs for preparation and export."""

import hashlib
import pickle
from types import SimpleNamespace


def prepared_authored_groups(core, context, conversion, variant_targets, source_hands=None):
    """2026-11-07: Reuse source-only counterpart searches across mesh edits."""
    if not variant_targets:
        return {}
    selected = {name: core.selected_parts_for_config(context, name) for name in variant_targets}
    # 2026-11-07: Every alternative part may be a candidate, so hashing only
    # fitted bodies would miss a newly authored opposite-hand counterpart.
    inventory = hashlib.sha256(pickle.dumps(
        (context.vehicle_id, context.vehicle_path, sorted(context.part_body_index.items()),
         sorted(context.jbeam_texts.items())), protocol=5,
    )).digest()
    cache = getattr(context, "_prepared_authored_groups", {})
    groups = {}
    source_hands = source_hands or {}
    for config, target_hand in sorted(variant_targets.items()):
        source_hand = source_hands.get(config)
        if source_hand is None:
            source_hand = core.effective_source_hand(context, conversion, config)
        tree = hashlib.sha256(pickle.dumps(selected[config], protocol=5)).digest()
        key = inventory, config, tree, source_hand, target_hand
        result = cache.get(key)
        if result is None:
            group = core.find_hand_authored_opposite_group(context, config, source_hand, target_hand)
            result = pickle.dumps(group, protocol=5)
            cache[key] = result
        group = pickle.loads(result)
        if group is not None:
            groups[config] = group
    while len(cache) > 256:
        cache.pop(next(iter(cache)))
    context._prepared_authored_groups = cache
    return groups


def prepare_build_inputs(core, context, conversion, *, variant_targets=None,
                         generated_variant_targets=None, authored_groups=None, slot_pair_plans=None):
    """Resolve build scope without creating or replacing output files."""
    if variant_targets is None:
        variant_targets, _, source_hands = core.selected_variant_targets_and_source_hands(context, conversion)
        generated_variant_targets, authored_groups = core.split_authored_hand_drive_targets(
            context, conversion, variant_targets, source_hands)
    if slot_pair_plans is None:
        slot_pair_plans = core.slot_pair_plans_for_variants(context, conversion, sorted(variant_targets))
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
    texture_correction_ids: set[str] = set()
    texture_correction_targets: dict[str, set[str]] = {}
    texture_correction_source_ids: set[str] = set()
    shared_atlas_dependency_targets: dict[str, set[str]] = {}
    force_mirrored_dependency_ids: set[str] = set()
    whole_mesh_mirror_ids: set[str] = set()
    flexbody_meshes: set[str] = set()
    prop_meshes: set[str] = set()
    origin_repairs: dict[str, tuple[float, float, float]] = {}
    if generated_variant_targets:
        object_modes = core.active_part_modes(conversion)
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
        exhaust_setting = normalized_exhaust_reroute(conversion.get("exhaustReroute"))
        if exhaust_setting["enabled"]:
            object_modes.pop(exhaust_setting["mesh"], None)
        # A vehicle whose every converted trim is fully covered by an authored
        # swap needs no transformed parts at all, so an empty mode set is only
        # an error when nothing authored is carrying the conversion.
        swap_driven = bool(authored_groups or slot_pair_plans or exhaust_setting["enabled"])
        if not object_modes and not swap_driven:
            raise RuntimeError(
                "Converted outputs require at least one mesh or slot change"
            )
        selected_configs = sorted(generated_variant_targets)
        flexbody_meshes, prop_meshes, _all_meshes = core.selected_mesh_roles(context, selected_configs)
        mesh_scope = core.generated_mesh_scope(
            context, selected_configs, authored_groups, slot_pair_plans
        )
        # Empty means unfiltered, so decide that before anything is added to it.
        filter_by_scope = bool(mesh_scope)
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
            raise RuntimeError(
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
            object_modes.pop(exhaust_setting["mesh"], None)
            texture_flip_ids.discard(exhaust_setting["mesh"])
        # Read once the modes are final: the correction only applies to a mesh
        # some transform reflected, and both the mesh scope and the Replace
        # Source fallback to Mirror have had their say by here.
        texture_correction_ids = core.active_texture_correction_mesh_ids(
            conversion, object_modes=object_modes
        )
        structural_sources = core.structural_mirror_sources(context, conversion, object_modes)
        for mesh in sorted(texture_correction_ids):
            source_mesh = structural_sources.get(mesh, mesh)
            texture_correction_targets.setdefault(source_mesh, set()).add(mesh)
        texture_correction_source_ids = set(texture_correction_targets)
        if texture_correction_source_ids:
            (
                shared_atlas_dependency_targets,
                force_mirrored_dependency_ids,
            ) = core.texture_correction_atlas_dependencies(
                object_modes, structural_sources, texture_correction_ids
            )
            whole_mesh_mirror_ids = core.whole_mesh_mirror_correction_ids(
                object_modes, structural_sources, prop_meshes, flexbody_meshes
            )
        node_mirror_map = core.build_node_mirror_map(context.node_positions)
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
            raise RuntimeError(
                "Delta X magnitude is zero for translated part(s): "
                + ", ".join(zero_translate[:8])
                + ("..." if len(zero_translate) > 8 else "")
                + ". Select a steering reference, enter a global manual delta, or set per-part offsets."
            )

    return SimpleNamespace(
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
        texture_correction_ids=texture_correction_ids,
        texture_correction_targets=texture_correction_targets,
        texture_correction_source_ids=texture_correction_source_ids,
        shared_atlas_dependency_targets=shared_atlas_dependency_targets,
        force_mirrored_dependency_ids=force_mirrored_dependency_ids,
        whole_mesh_mirror_ids=whole_mesh_mirror_ids,
        flexbody_meshes=flexbody_meshes,
        prop_meshes=prop_meshes,
        origin_repairs=origin_repairs,
    )
