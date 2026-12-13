"""Implementation slice extracted from ``beamng_hand_drive_core``.

Original source lines 4885-5809. Import the public orchestration module
``beamng_hand_drive_core`` rather than this implementation module directly.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import textwrap
import zipfile
from pathlib import Path
from collections.abc import Iterable
from xml.etree import ElementTree as ET
from beamxp import transform_helpers
from beamxp.core.dae import dae_unit_scale, ensure_dae_node_matrix
from beamxp.core.dae_scene import node_local_matrix
from beamxp.core.geometry import swapped_mesh_matrix
from beamxp.translation_offsets import additional_translation, additional_translations, offset_vector, add_offset
from beamxp.core.beam_json import (
    add_missing_json_commas,
    display_name_from_localization_key,
    localized_string,
    display_name_for,
    info_path_for_config,
    json_line_needs_comma,
    parse_beamng_json,
    strip_json_comments,
    zip_json_by_name as _zip_json_by_name,
)
from beamxp.core.sjson import encode_beamng_json, repair_invalid_numbers
from beamxp.core.constants import (
    ACTION_OPPOSITE,
    ACTION_SKIP,
    ACTION_TO_LHD,
    ACTION_TO_RHD,
    APP_DIR,
    APP_SETTINGS_PATH,
    BUILD_BOTH,
    BUILD_CHOICES,
    BUILD_CONVERTED,
    BUILD_OFF,
    BUILD_ORIGINAL,
    HAND_AUTO,
    HAND_CHOICES,
    HAND_LHD,
    HAND_RHD,
    HAND_UNKNOWN,
    MODE_CHOICES,
    MODE_FOLLOW,
    MODE_MIRROR,
    MODE_MIRROR_STRUCTURAL,
    MODE_MIRROR_POSITION,
    MODE_REPLACE_SOURCE,
    MODE_SKIP,
    MODE_TRANSLATE,
    NS,
    NUMBER_RE,
    PREVIEW_FAR_LIMIT,
    PROJECTS_DIR,
    SOURCE_ROOT_DIR,
    STEERING_NAME_EXCLUDES,
    THIS_DIR,
    TOOL_VERSION,
    USER_DATA_DIR,
    WORKSPACE_DIR,
    default_beamng_mods_dir,
    default_user_data_dir,
)
from beamxp.core.files import (
    beamng_game_common_zips,
    clean_dir,
    common_zip_candidates,
    direct_vehicle_files,
    fs_path,
    list_vehicle_files,
    load_jbeam_texts,
    make_zip,
    project_dir_for,
    read_json_file,
    safe_id,
    safe_project_segment,
    vehicle_ids_in_zip,
    vehicle_prefix,
    write_bytes_file,
    write_text_file,
    write_xml_tree,
    zip_member_path,
)
from beamxp.core.geometry import (
    PROP_VECTOR_RE,
    brg_rotation_matrix3,
    clamp_value,
    cross_product,
    euler_from_matrix3,
    euler_matrix3,
    euler_yzx_from_matrix3,
    identity_matrix,
    matrix3_from_axes,
    matrix3_from_matrix4,
    matrix4_flat,
    mirror_rotation_matrix_x,
    mirror_x_matrix4,
    multiply_matrix,
    multiply_matrix3,
    normalize_vector,
    prop_base_rotation_matrix3,
    prop_row_vector_objects,
    rotation_transpose_matrix3,
    rotation_transpose_matrix4,
    rotation_x_matrix,
    rotation_y_matrix,
    rotation_z_matrix,
    scale_matrix,
    sign_number,
    translation_matrix,
    vector_subtract,
)
from beamxp.core.models import (
    BakedMeshSpec,
    BuildResult,
    MeshPlacement,
    ResolvedMeshPosition,
    SharedBakeContext,
    SlotDef,
    SlotRelocation,
    VariantInfo,
    VehicleContext,
)
from beamxp.hand_drive_parts.spatial_analysis import display_texture_flip_scope
from beamxp.plates import generator as plate_generator


def meshes_the_generated_jbeam_asks_for(output_vehicle_dir: Path) -> set[str]:
    """Mesh names the freshly written parts actually reference.

    generate_daes runs after write_generated_jbeam_and_configs, so the parts
    that will ship already say which meshes they need. A generated mesh missing
    from this set is one nothing can ever look up -- normally a shared mesh
    whose every use took a per-instance baked copy instead, which is why the
    Ardente shipped steer_01a_xp_rhd alongside the three baked variants that
    superseded it.
    """
    wanted: set[str] = set()
    component_bodies = {}
    for path in sorted(output_vehicle_dir.rglob("*.jbeam")):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        component_bodies[str(path)] = text
        for section, row_mesh in (("flexbodies", flexbody_row_mesh), ("props", prop_row_mesh)):
            for match in re.finditer(rf'"{section}"\s*:\s*\[', text):
                start = text.index("[", match.end() - 1)
                try:
                    end = transform_helpers.find_matching(text, start, "[", "]")
                except ValueError:
                    continue
                for row in iter_top_level_rows(text[start:end]):
                    mesh = row_mesh(row)
                    if mesh and mesh not in {"mesh", "func"}:
                        wanted.add(mesh)
                        # 2026-10-23: Keep all spawn-time choices in the DAE;
                        # the expression itself is not a mesh asset name.
                        if mesh.startswith("$=") and "random" in mesh:
                            wanted.update(value for value in expression_alternatives(mesh, {})
                                          if isinstance(value, str))
    from beamxp.component_meshes import component_mesh_index
    # 2026-10-25: Component values may be defined by a different generated
    # part than the flexbody expression. Index the complete written set.
    component_parts = {}
    for text in component_bodies.values():
        component_parts.update({part: body for part, (body, _) in build_part_body_index({"generated": text}).items()})
    component_names, _ = component_mesh_index(component_parts)
    wanted.update(mesh for names in component_names.values() for mesh in names)
    return wanted


def _export_parent_frames(root):
    frames = {}

    def collect(node, parent):
        children = node.findall("c:node", NS)
        if children:
            world = multiply_matrix(parent, node_local_matrix(node).tolist())
            preserve = world != identity_matrix()
            for child in children:
                if preserve:
                    frames[child] = world
                collect(child, world)

    for node in root.findall(".//c:visual_scene/c:node", NS):
        collect(node, identity_matrix())
    return frames


def _export_node_in_parent(node, parent):
    if parent is None:
        return node
    # 2026-11-30: Native flexbody binding takes scale from the composed scene
    # and the rest pose from the child relative to its unscaled parent. Keep a
    # geometry-free parent on the exported copy to preserve both frames.
    name = safe_id("beamxp_parent_" + node.get("id"))
    wrapper = ET.Element(f"{{{NS['c']}}}node", id=name, name=name, type="NODE")
    ET.SubElement(wrapper, f"{{{NS['c']}}}matrix", sid="transform").text = transform_helpers.format_matrix(parent)
    wrapper.append(node)
    return wrapper


def generate_daes(
    context: VehicleContext,
    output_root: Path,
    output_vehicle_dir: Path,
    object_modes: dict[str, str],
    structural_sources: dict[str, str],
    target_hands: set[str],
    translate_magnitudes: dict[str, float],
    translated_prop_meshes: set[str],
    translated_flexbody_meshes: set[str],
    jbeam_positioned_flexbodies: set[str],
    baked_shared_specs: list[BakedMeshSpec],
    texture_flip_ids: set[str] | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    origin_repairs: dict[str, tuple[float, float, float]] | None = None,
) -> list[Path]:
    texture_flip_ids = texture_flip_ids or set()
    # Per-mesh display material scope: which UV island(s) to reflect. A
    # dedicated screen mesh maps to all its symbols (whole-mesh flip); a shared
    # mesh (nav screen + cluster) maps to only the display islands.
    display_flip_scope = display_texture_flip_scope(context)
    # Don't build what the parts never ask for. Checked here rather than pruned
    # afterwards so the geometry is never created either -- that is where the
    # bytes are, not in the node.
    wanted_meshes = meshes_the_generated_jbeam_asks_for(output_vehicle_dir)
    generated: list[Path] = []
    objects_by_dae: dict[tuple[Path, str], list[tuple[str, str]]] = {}
    for object_id in object_modes:
        source_id = structural_sources.get(object_id, object_id)
        source_obj = context.objects.get(source_id)
        if source_obj is None or not source_obj.dae_path:
            continue
        dae_source_zip = source_obj.dae_source_zip or context.source_zip
        objects_by_dae.setdefault((dae_source_zip, source_obj.dae_path), []).append((object_id, source_id))

    baked_by_dae: dict[tuple[Path, str], list[BakedMeshSpec]] = {}
    for spec in baked_shared_specs:
        source_obj = context.objects.get(spec.source_mesh)
        if source_obj is None or not source_obj.dae_path:
            continue
        dae_source_zip = source_obj.dae_source_zip or context.source_zip
        baked_by_dae.setdefault((dae_source_zip, source_obj.dae_path), []).append(spec)

    dae_keys = sorted(
        set(objects_by_dae) | set(baked_by_dae),
        key=lambda item: (str(item[0]).lower(), item[1].lower()),
    )
    for dae_index, (dae_source_zip, dae_path) in enumerate(dae_keys, start=1):
        if progress is not None:
            progress(dae_index - 1, len(dae_keys), dae_path)
        object_pairs = objects_by_dae.get((dae_source_zip, dae_path), [])
        baked_specs = baked_by_dae.get((dae_source_zip, dae_path), [])
        tree = parse_dae(dae_source_zip, dae_path, portable_images=True)
        root = tree.getroot()
        library_geometries = root.find("c:library_geometries", NS)
        library_visual_scenes = root.find("c:library_visual_scenes", NS)
        if library_geometries is None or library_visual_scenes is None:
            continue
        geometries_by_id = {
            geom.get("id"): geom
            for geom in library_geometries.findall("c:geometry", NS)
            if geom.get("id")
        }
        selected_nodes: list[ET.Element] = []
        generated_geometry: dict[str, ET.Element] = {}
        repaired_sources = {}
        parent_frames = {}

        def parent_frame(source_root, source_node, cache=parent_frames):
            if source_root not in cache:
                cache[source_root] = _export_parent_frames(source_root)
            return cache[source_root].get(source_node)

        def source_view(mesh, source_node_id, source_root=root, source_geometries=geometries_by_id,
                        cache=repaired_sources):
            # 2026-11-04: A DAE id and name can be separate configured aliases.
            # Normalize a private view only for the repaired copy, so another
            # alias still exports its original geometry. Prop texture
            # integration only changes bindings and retains this origin.
            if mesh not in (origin_repairs or {}):
                return source_root, source_geometries
            key = source_node_id, origin_repairs[mesh]
            if key not in cache:
                from beamxp.prop_origin_repair import normalize_tree
                repaired_root = copy.deepcopy(source_root)
                normalize_tree(repaired_root, source_node_id, origin_repairs[mesh])
                cache[key] = repaired_root, {
                    geometry.get("id"): geometry
                    for geometry in repaired_root.findall("c:library_geometries/c:geometry", NS)
                }
            return cache[key]

        for object_id, source_id in sorted(object_pairs):
            mode = object_modes[object_id]
            source_obj = context.objects.get(source_id)
            source_node_id = source_obj.id if source_obj is not None else source_id
            source_root, source_geometries = source_view(object_id, source_node_id)
            source_node = find_dae_node(source_root, source_node_id)
            if source_node is None:
                continue
            parent = parent_frame(source_root, source_node)
            for target_hand in sorted(target_hands):
                suffix = suffix_for_hand(target_hand)
                signed_delta = signed_delta_for_target(
                    target_hand,
                    translate_magnitudes.get(object_id, 0.0),
                )
                new_name = generated_mesh_name(object_id, target_hand)
                if wanted_meshes and new_name not in wanted_meshes:
                    continue
                new_node = copy.deepcopy(source_node)
                new_node.set("id", new_name)
                new_node.set("name", new_name)

                matrix_elem = ensure_dae_node_matrix(new_node)
                parsed_matrix = None
                translate_delta = None
                output_parent = parent
                if matrix_elem is not None and matrix_elem.text:
                    parsed_matrix = transform_helpers.parse_matrix(matrix_elem.text)
                    if mode in {MODE_MIRROR, MODE_MIRROR_STRUCTURAL, MODE_REPLACE_SOURCE}:
                        matrix_elem.text = transform_helpers.format_matrix(transform_helpers.mirror_matrix_x(parsed_matrix))
                        if parent is not None:
                            output_parent = transform_helpers.mirror_matrix_x(parent)
                    elif mode == MODE_TRANSLATE:
                        if object_id in translated_prop_meshes or (
                            object_id in translated_flexbody_meshes
                            and object_id in jbeam_positioned_flexbodies
                        ):
                            pass
                        elif (
                            object_id in translated_flexbody_meshes
                            and object_id not in jbeam_positioned_flexbodies
                        ):
                            unit = dae_unit_scale(source_root)
                            placement = multiply_matrix(parent, parsed_matrix) if parent is not None else parsed_matrix
                            if unit != 1:
                                placement = multiply_matrix(scale_matrix((unit,) * 3), placement)
                            if source_obj.flexbody_bind_frames is not None:
                                placement = multiply_matrix(source_obj.flexbody_bind_frames[0], placement)
                            translate_delta = transform_helpers.local_delta_for_world_translation(placement, (signed_delta, 0.0, 0.0))
                        else:
                            if parent is None:
                                moved = transform_helpers.translate_matrix_x(parsed_matrix, signed_delta)
                            else:
                                world = multiply_matrix(parent, parsed_matrix)
                                moved = transform_helpers.translate_matrix_x(world, signed_delta / dae_unit_scale(source_root))
                                moved = multiply_matrix(inverse_affine_matrix(parent), moved)
                            matrix_elem.text = transform_helpers.format_matrix(moved)

                for inst in new_node.findall(".//c:instance_geometry", NS):
                    url = inst.get("url", "")
                    if not url.startswith("#"):
                        continue
                    old_geom_id = url[1:]
                    old_geom = source_geometries.get(old_geom_id)
                    if old_geom is None:
                        continue
                    new_geom_id = safe_id(f"{old_geom_id}{suffix}_{object_id}")
                    if new_geom_id not in generated_geometry:
                        if mode in {MODE_MIRROR, MODE_MIRROR_STRUCTURAL, MODE_REPLACE_SOURCE}:
                            generated_geometry[new_geom_id] = transform_helpers.mirrored_geometry(
                                old_geom,
                                new_geom_id,
                                flip_texture=object_id in texture_flip_ids,
                                flip_materials=display_flip_scope.get(object_id),
                            )
                        elif (
                            mode == MODE_TRANSLATE
                            and object_id in translated_flexbody_meshes
                            and object_id not in jbeam_positioned_flexbodies
                        ):
                            if translate_delta is None:
                                raise RuntimeError(f"Missing translated geometry delta for {object_id}")
                            generated_geometry[new_geom_id] = transform_helpers.translated_geometry(
                                old_geom,
                                new_geom_id,
                                translate_delta,
                            )
                        else:
                            generated_geometry[new_geom_id] = transform_helpers.copied_geometry(old_geom, new_geom_id)
                    inst.set("url", f"#{new_geom_id}")
                    if inst.get("name"):
                        inst.set("name", new_name)

                selected_nodes.append(_export_node_in_parent(new_node, output_parent))

        for spec in baked_specs:
            source_obj = context.objects.get(spec.source_mesh)
            if source_obj is None:
                continue
            source_root, source_geometries = source_view(spec.configured_mesh, source_obj.id)
            source_node = find_dae_node(source_root, source_obj.id)
            if source_node is None:
                continue
            new_node = copy.deepcopy(source_node)
            new_node.set("id", spec.output_mesh)
            new_node.set("name", spec.output_mesh)

            matrix_elem = ensure_dae_node_matrix(new_node)
            local_move = None
            parent = parent_frame(source_root, source_node)
            output_parent = parent
            if parent is not None and spec.mode in {MODE_MIRROR, MODE_MIRROR_STRUCTURAL, MODE_REPLACE_SOURCE}:
                output_parent = transform_helpers.mirror_matrix_x(parent)
            if matrix_elem is not None and matrix_elem.text:
                source_node_matrix = transform_helpers.parse_matrix(matrix_elem.text)
                if parent is not None:
                    source_node_matrix = multiply_matrix(parent, source_node_matrix)
                # 2026-11-19: Placement is in metres, while a common DAE can
                # use centimetres. Convert into vehicle units for the bake and
                # back before retaining the original COLLADA asset unit.
                unit = dae_unit_scale(source_root)
                if unit != 1:
                    source_node_matrix = multiply_matrix(scale_matrix((unit, unit, unit)), source_node_matrix)
                if spec.flexbody_geometry_frame is not None:
                    delta = signed_delta_for_target(spec.target_hand, translate_magnitudes.get(spec.configured_mesh, 0.0))
                    local_move = transform_helpers.local_delta_for_world_translation(
                        multiply_matrix(spec.flexbody_geometry_frame, source_node_matrix),
                        add_offset((delta, 0.0, 0.0), spec.translation_offset),
                    )
                else:
                    baked = baked_dae_matrix(source_node_matrix, spec, translate_magnitudes)
                    if unit != 1:
                        baked = multiply_matrix(scale_matrix((1 / unit, 1 / unit, 1 / unit)), baked)
                    if output_parent is not None:
                        baked = multiply_matrix(inverse_affine_matrix(output_parent), baked)
                    matrix_elem.text = transform_helpers.format_matrix(baked)

            for inst in new_node.findall(".//c:instance_geometry", NS):
                url = inst.get("url", "")
                if not url.startswith("#"):
                    continue
                old_geom_id = url[1:]
                old_geom = source_geometries.get(old_geom_id)
                if old_geom is None:
                    continue
                new_geom_id = safe_id(f"{old_geom_id}_{spec.output_mesh}")
                if new_geom_id not in generated_geometry:
                    if spec.mode in {MODE_MIRROR, MODE_MIRROR_STRUCTURAL, MODE_REPLACE_SOURCE}:
                        generated_geometry[new_geom_id] = transform_helpers.mirrored_geometry(
                            old_geom,
                            new_geom_id,
                            flip_texture=spec.configured_mesh in texture_flip_ids,
                            flip_materials=display_flip_scope.get(spec.configured_mesh),
                        )
                    elif local_move is not None:
                        generated_geometry[new_geom_id] = transform_helpers.translated_geometry(old_geom, new_geom_id, local_move)
                    else:
                        generated_geometry[new_geom_id] = transform_helpers.copied_geometry(old_geom, new_geom_id)
                inst.set("url", f"#{new_geom_id}")
                if inst.get("name"):
                    inst.set("name", spec.output_mesh)

            selected_nodes.append(_export_node_in_parent(new_node, output_parent))

        if not selected_nodes:
            continue
        for child in list(library_geometries):
            library_geometries.remove(child)
        for geom in generated_geometry.values():
            library_geometries.append(geom)
        for visual_scene in library_visual_scenes.findall("c:visual_scene", NS):
            for child in list(visual_scene):
                visual_scene.remove(child)
            for node in selected_nodes:
                visual_scene.append(node)

        target = generated_dae_output_path(output_root, output_vehicle_dir, context, dae_path)
        write_xml_tree(tree, target)
        generated.append(target)

    return generated


def variant_output_name(config_name: str, target_hand: str) -> str:
    suffix = "_rhd" if target_hand == HAND_RHD else "_lhd"
    if config_name.lower().endswith(suffix):
        return config_name
    return f"{config_name}{suffix}"


def original_plate_output_name(config_name: str) -> str:
    return config_name if config_name.lower().endswith("_plates") else f"{config_name}_plates"


def append_hand_label(name: object, target_hand: str) -> str:
    text = str(name or "").strip()
    if not text:
        return target_hand
    if re.search(rf"(?:\s|\(){re.escape(target_hand)}\)?$", text, re.IGNORECASE):
        return text
    return f"{text} {target_hand}"


def generated_info_display_name(
    info: dict[str, object],
    variant: VariantInfo,
    source_zip: Path | None = None,
) -> str:
    for key in ("Configuration", "Name", "name", "configuration"):
        value = info.get(key)
        if isinstance(value, str) and value.strip():
            return display_name_from_localization_key(value, source_zip) or value.strip()
    return variant.display_name


def generated_info_description(
    info: dict[str, object],
    source_zip: Path | None = None,
) -> str:
    for key in ("Description", "description"):
        value = info.get(key)
        if not isinstance(value, str):
            continue
        text = value.strip()
        if not text:
            return ""
        if text.startswith("vehiclesData."):
            # The build appends its own conversion note, so the key has to
            # become the string it stands for. Nothing is invented for a key no
            # locale table holds: a description is prose, and the name
            # heuristic's prettified filename would be nonsense here.
            return localized_string(text, source_zip) or ""
        return text
    return ""


def _generated_info_subgroup(
    context: VehicleContext,
    info: dict[str, object],
    target_hand: str,
) -> str:
    # 2026-11-18: ui/vehicleSelector/tiles.lua::handleConfigsForBrandSubModelOrModelPath
    # uses the config's vehicleSelectorSubGroup, falling back to model info.
    # Resolve its label before appending; an amended locale key cannot translate.
    group = info.get("vehicleSelectorSubGroup")
    if group is None:
        try:
            model_info = load_context_info(context, f"{context.vehicle_path}/info.json")
            group = model_info.get("vehicleSelectorSubGroup")
        except (OSError, KeyError, ValueError):
            group = None
    label = str(group or "").strip()
    label = localized_string(label, context.source_zip) or label
    if not label or label.startswith("vehiclesData."):
        return target_hand
    suffix = f" - {target_hand}"
    return label if label.lower().endswith(suffix.lower()) else label + suffix


def apply_hand_authored_group(
    pc: dict[str, object],
    group: dict[str, object],
) -> None:
    """Apply explicit Equivalent Parts selections and cleared slots to a configuration."""
    main_part = group.get("mainPart")
    if isinstance(main_part, str) and main_part:
        pc["mainPartName"] = main_part

    parts = dict(pc.get("parts", {}))
    original_parts = dict(parts)
    clears = group.get("clears", ())
    if not isinstance(clears, (list, tuple)):
        clears = ()
    for clear in clears:
        if not isinstance(clear, dict):
            continue
        slot_id = str(clear.get("slotId") or "")
        slot_path = str(clear.get("slotPath") or "")
        if slot_path:
            parts.pop(slot_path, None)
        if slot_id:
            parts.pop(slot_id, None)

    removals: list[str] = []
    writes: list[tuple[str, str]] = []
    selections = group.get("selections", ())
    if isinstance(selections, (list, tuple)):
        for selection in selections:
            if not isinstance(selection, dict):
                continue
            part_id = str(selection.get("partId") or "")
            slot_id = str(selection.get("slotId") or "")
            slot_path = str(selection.get("slotPath") or "")
            source_slot_id = str(selection.get("sourceSlotId") or slot_id)
            source_slot_path = str(selection.get("sourceSlotPath") or slot_path)
            if not part_id or not slot_id:
                continue

            used_path = bool(source_slot_path and source_slot_path in original_parts)
            if source_slot_path and source_slot_path != slot_path:
                removals.append(source_slot_path)
            if source_slot_id and source_slot_id != slot_id:
                removals.append(source_slot_id)
            key = slot_path if used_path and slot_path else slot_id
            writes.append((key, part_id))

    # Every vacated key goes before every write. A two-way swap has each side
    # naming the other as its source, so interleaving would let the second
    # selection's vacate delete what the first selection just placed.
    for key in removals:
        parts.pop(key, None)
    for key, part_id in writes:
        parts[key] = part_id

    # Last, because a selection moving out of a slot pops that slot's key on
    # its way past. Dropping the key would let the engine re-apply the slot's
    # authored default -- for bx_seat_FL, the very seat that just moved across
    # -- so a slot a swap deliberately emptied has to say so explicitly.
    for clear in clears:
        if not isinstance(clear, dict) or not clear.get("setEmpty"):
            continue
        slot_id = str(clear.get("slotId") or "")
        if slot_id and slot_id not in parts:
            parts[slot_id] = ""
    pc["parts"] = parts


def slot_plan_placed_parts(
    context: VehicleContext,
    config_name: str,
    plan: dict[str, object] | None,
    *, resolved=None,
) -> dict[str, tuple[str, ...]]:
    """Parts an Equivalent Parts plan puts into a trim, and the slots they fill.

    2026-10-21: Equivalent Parts decides which part sits in each slot; Swap Mesh
    still decides that part's geometry -- a trim with only a driver's wing
    mirror moves it to the right, and the right mirror is then the left one
    reflected. The generated pass walks the source trim, so a part that only
    arrives through the plan is found here: everything the trim resolves to,
    once the plan is applied, under a slot the plan selected into. That covers
    the defaults a counterpart brings with it, which the plan never names.
    """
    if not plan:
        return {}
    selections = plan.get("selections", ())
    roots = tuple(
        str(entry.get("slotPath") or "")
        for entry in (selections if isinstance(selections, (list, tuple)) else ())
        if isinstance(entry, dict) and entry.get("slotPath")
    )
    if not roots:
        return {}
    if resolved is None:
        resolved = _slot_plan_selection(context, config_name, plan)
    placed: dict[str, set[str]] = {}
    for instance in selected_part_instances(resolved):
        part_id = str(instance.get("part_id") or "")
        slot_id = str(instance.get("slot_id") or "")
        if part_id and slot_id and str(instance.get("slot_path") or "").startswith(roots):
            placed.setdefault(part_id, set()).add(slot_id)
    return {part_id: tuple(sorted(slots)) for part_id, slots in placed.items()}


def slot_plan_node_positions(
    context: VehicleContext,
    config_name: str,
    plan: dict[str, object] | None,
) -> dict[str, tuple[float, float, float]]:
    """Where the trim's nodes sit once an Equivalent Parts plan is applied.

    2026-10-25: a part the plan fits brings its own nodes under the ids the
    trim's part used. The Percheron 8x8 swaps its left basic mirror for the
    left black one, whose ``mi11l`` sits 155 mm lower; measuring that part's
    mirror plane from the trim's ``mi11l`` dropped the glass by as much.
    """
    if not plan:
        return {}
    resolved = _slot_plan_selection(context, config_name, plan)
    return selected_node_positions_for_parts(resolved, context.jbeam_texts, context.part_body_index)


def _slot_plan_selection(context, config_name, plan):
    pc = load_context_pc(context, context.variants[config_name].pc_path)
    apply_hand_authored_group(pc, plan)
    return resolve_selected_parts(
        pc,
        context.jbeam_texts,
        vehicle_id=context.source_vehicle_id,
        part_body_index=context.part_body_index,
    )


def placed_swap_mesh_modes(object_modes: dict[str, str]) -> dict[str, str]:
    """The modes a plan-placed part is converted under: its Swap Mesh alone.

    A counterpart the plan fits is already authored for its side, so Move and
    Mirror would convert it a second time. Swap Mesh is the exception, because
    it is how the side's geometry is made from the other side's.
    """
    return {
        mesh: mode for mesh, mode in object_modes.items() if mode == MODE_MIRROR_STRUCTURAL
    }


def swap_mesh_reflections(
    object_modes: dict[str, str],
    structural_sources: dict[str, str],
) -> dict[str, str]:
    """Each mesh whose reflection a Swap Mesh already bakes, and the twin baking it.

    A Swap Mesh twin renders its source reflected, so ``percheron_mirror_R``
    swapped from ``percheron_mirror_L`` maps the left mesh to the right one.
    """
    return {
        source: mesh
        for mesh, source in sorted(structural_sources.items())
        if object_modes.get(mesh) == MODE_MIRROR_STRUCTURAL and source and source != mesh
    }


def write_converted_config(
    context: VehicleContext,
    output_vehicle_dir: Path,
    variant: VariantInfo,
    config_name: str,
    target_hand: str,
    pc: dict[str, object],
) -> str:
    output_config = variant_output_name(config_name, target_hand)
    pc["licenseName"] = append_hand_label(pc.get("licenseName") or context.vehicle_id, target_hand)
    clear_default_config_flags(pc)
    output_vehicle_dir.mkdir(parents=True, exist_ok=True)
    write_text_file(
        output_vehicle_dir / f"{output_config}.pc",
        encode_beamng_json(pc, indent=2),
        encoding="utf-8",
    )

    info: dict[str, object] = {}
    if variant.info_path:
        try:
            info = load_context_info(context, variant.info_path)
        except Exception:
            info = {}
    existing_name = generated_info_display_name(info, variant, context.source_zip)
    existing_description = generated_info_description(info, context.source_zip)
    converted_name = append_hand_label(existing_name, target_hand)
    info["Configuration"] = converted_name
    info["Name"] = converted_name
    info["Description"] = converted_description(existing_description, target_hand)
    info["Config Type"] = "Custom"
    info["Source"] = conversion_source_name(context)
    info["vehicleSelectorSubGroup"] = _generated_info_subgroup(context, info, target_hand)
    clear_default_config_flags(info)
    write_text_file(
        output_vehicle_dir / f"info_{output_config}.json",
        encode_beamng_json(info, indent=2),
        encoding="utf-8",
    )
    write_mirrored_preview(context, output_vehicle_dir, config_name, output_config)
    return output_config


DEFAULT_CONFIG_FLAG_KEYS = (
    "default",
    "defaultConfig",
    "isDefault",
    "isDefaultConfig",
    "isDefaultForSubCluster",
)


def clear_default_config_flags(data: dict[str, object]) -> None:
    """Generated configs must never become the vehicle selector default."""
    for key in DEFAULT_CONFIG_FLAG_KEYS:
        if key in data:
            data[key] = False
    # This is model-level metadata, but strip it if a mod placed it on an info
    # file we are cloning into a generated config.
    data.pop("default_pc", None)


def _replace_source_part_for_config(
    context: VehicleContext,
    conversion: dict[str, object],
    part_id: str,
) -> str | None:
    parts = conversion.get("parts", {})
    if not isinstance(parts, dict):
        return None
    settings = parts.get(part_id)
    if not isinstance(settings, dict) or settings.get("mode") != MODE_REPLACE_SOURCE:
        return None
    source_id = str(settings.get("mirrorSource") or "")
    if not source_id or source_id == part_id:
        return None
    if part_body_for_context(context, source_id) is None:
        return None
    return source_id


def apply_replace_source_slot_updates(
    context: VehicleContext,
    conversion: dict[str, object],
    selected: dict[str, object],
    pc: dict[str, object],
    target_hand: str,
) -> None:
    """Select authored replacement parts directly in generated configs.

    Mesh-level Replace Source preview/build transforms still cover cases where
    the replacement is only a render source. When the selected JBeam part itself
    has an authored counterpart, the output config should use that counterpart
    instead of a generated mirror clone; otherwise parts like BX wing mirrors
    keep their old physical nodes and attach on the wrong side.
    """
    raw_parts = pc.get("parts", {})
    parts = dict(raw_parts) if isinstance(raw_parts, dict) else {}
    suffix = suffix_for_hand(target_hand)
    for instance in selected.get("part_instances", ()):
        if not isinstance(instance, dict):
            continue
        part_id = str(instance.get("part_id") or "")
        source_id = _replace_source_part_for_config(context, conversion, part_id)
        if source_id is None:
            continue
        slot_id = str(instance.get("slot_id") or "")
        slot_path = str(instance.get("slot_path") or "")
        if slot_id and slot_id != "main":
            parts[slot_id] = source_id
            parts[f"{slot_id}{suffix}"] = source_id
        if slot_path and slot_path != "/":
            parts[slot_path] = source_id
            parts.pop(f"{slot_path.rstrip('/')}{suffix}/", None)
    pc["parts"] = parts


def renamed_child_slots(cloned_bodies: Iterable[str], suffix: str) -> set[str]:
    """Child slot types the generated clones renamed for this hand.

    ``rewrite_child_slot_defaults`` suffixes a child slot whenever it also
    clones the part that slot defaults to, so the clone asks about
    ``etkc_doorpanel_L_xp_rhd`` where the stock door asked about
    ``etkc_doorpanel_L``. The config still answers under the old name, so the
    renamed slot needs finding before its answer can be carried across.
    """
    found: set[str] = set()
    for body in cloned_bodies:
        for slot in extract_slot_defs(body):
            if slot.slot_type.endswith(suffix):
                found.add(slot.slot_type)
    return found


def carry_answers_to_renamed_slots(
    parts: dict[str, object],
    cloned_bodies: Iterable[str],
    suffix: str,
    slot_updates: dict[str, str],
) -> dict[str, object]:
    """Re-answer the child slots the clones renamed, using this config's answer.

    A clone renames the child slots whose default part it also cloned, so the
    answer the config gave under the original slot name no longer reaches the
    renamed slot and the slot falls back to its own default part. That is how a
    drift trim with both door card slots deliberately empty came out of a build
    wearing door cards: the config still said ``etkc_doorpanel_L: ""`` while the
    cloned door asked about ``etkc_doorpanel_L_xp_rhd``, which defaults to the
    cloned card.

    Every answer is carried across, empty ones included -- an explicit "" is the
    config saying "leave this slot empty", and that is precisely the answer a
    default overrules. It is not only about empty slots: a trim that fitted a
    race card lost that choice the same way, and got the base card the renamed
    slot defaults to.

    Slots whose own part was cloned are answered by ``slot_updates``, which the
    caller applies afterwards and which keeps the last word.
    """
    carried = dict(parts)
    for renamed in renamed_child_slots(cloned_bodies, suffix):
        original = renamed[: -len(suffix)]
        if renamed not in slot_updates and original in carried:
            carried.setdefault(renamed, carried[original])
    return carried


# How each conversion verdict moves geometry in world space. Interaction
# triggers carry no transform of their own -- they inherit whichever of these
# applied to the mesh they label -- so this table is the single place the
# mapping lives rather than being restated per section.
#
# Only three verdicts actually move anything. Swap Mesh and Replace Source
# reskin an object where it stands: the mesh handed to the flexbody or prop is
# the opposite side's, or another render source, but the nodes it deforms with
# and the place it occupies are untouched -- which is exactly why those modes
# exist for slot-locked parts like door cards and wing mirrors, where a .pc
# swap is impossible. A box labelling such an object must stay where it is, so
# they map to skip: a positive statement that this geometry did not move,
# rather than no verdict at all, which would let a coarser rung claim the box.
_MESH_ACTION_FOR_MODE = {
    MODE_TRANSLATE: "translate",
    MODE_MIRROR: "mirror",
    MODE_MIRROR_STRUCTURAL: "skip",
    MODE_REPLACE_SOURCE: "skip",
    MODE_MIRROR_POSITION: "mirrorPosition",
    MODE_SKIP: "skip",
}


def _nudged(
    position: tuple[float, float, float] | None,
    delta: float,
) -> tuple[float, float, float] | None:
    """Slide a resolved world position along x by a Move X nudge."""
    if position is None or not delta:
        return position
    return (position[0] + delta, position[1], position[2])


def _mesh_world_transform(
    mesh: str,
    object_modes: dict[str, str],
    translate_magnitudes: dict[str, float],
    target_hand: str,
    translation_offsets: dict[str, tuple[float, float, float]] | None = None,
) -> tuple[str, float] | None:
    action = _MESH_ACTION_FOR_MODE.get(object_modes.get(mesh, ""))
    if action is None:
        return None
    # Every action that moves geometry now carries an x delta: the whole move
    # for a translate, the Move X nudge on top of the reflection for the
    # mirrors. Anything with no entry in the map contributes 0.0.
    delta = (
        signed_delta_for_target(target_hand, translate_magnitudes.get(mesh, 0.0))
        if action in ("translate", "mirror", "mirrorPosition")
        else 0.0
    )
    extra = (translation_offsets or {}).get(mesh)
    if extra and any(extra) and action in ("translate", "mirror", "mirrorPosition"):
        delta = add_offset((delta, 0.0, 0.0), extra)
    return action, delta


def _owner_transform_matrix(
    source_matrix: list[list[float]],
    action: str,
    delta: float,
) -> list[list[float]] | None:
    # The mirrors take the same world-space x slide on top of their reflection
    # that the geometry they own does, so a trigger keeps following its mesh.
    dx, dy, dz = offset_vector(delta)
    if action == "translate":
        target_matrix = multiply_matrix(translation_matrix((dx, dy, dz)), source_matrix)
    elif action == "mirrorPosition":
        target_matrix = multiply_matrix(
            translation_matrix((-2.0 * source_matrix[0][3] + dx, dy, dz)),
            source_matrix,
        )
    elif action == "mirror":
        target_matrix = multiply_matrix(
            multiply_matrix(translation_matrix((dx, dy, dz)), mirror_x_matrix4()),
            source_matrix,
        )
    else:
        return None
    return multiply_matrix(target_matrix, inverse_affine_matrix(source_matrix))


def _node_group_membership(context: VehicleContext) -> dict[str, set[str]]:
    """Which node groups each node belongs to, across the whole vehicle.

    Vehicle-wide because a trigger's anchor node is routinely declared in a
    different part from the one carrying the trigger.
    """
    # 2026-11-07: Trigger ownership changes with transforms; source membership
    # does not. Key this cache on the exact arrays the reader consumes and
    # return independent sets so no caller can alter the next edit's result.
    arrays = tuple(part_named_array_for_context(context, part_id, "nodes") for part_id in context.part_body_index)
    cached = getattr(context, "_trigger_source_node_groups", None)
    if cached is not None and cached[0] == arrays:
        return {node: set(groups) for node, groups in cached[1].items()}
    membership: dict[str, set[str]] = {}
    for nodes_array in arrays:
        if not nodes_array:
            continue
        for row in iter_jbeam_table_rows(nodes_array):
            node_id = row.get("id")
            if not isinstance(node_id, str) or node_id in {"id", "type", "mesh", "func"}:
                continue
            groups = jbeam_group_names(row.get("group"))
            if groups:
                membership.setdefault(node_id, set()).update(groups)
    context._trigger_source_node_groups = arrays, {node: frozenset(groups) for node, groups in membership.items()}
    return membership


def _accumulate_trigger_owner_sources(
    context: VehicleContext,
    part_body: str,
    object_modes: dict[str, str],
    translate_magnitudes: dict[str, float],
    target_hand: str,
    node_positions: dict[str, tuple[float, float, float]],
    inherited_options: Iterable[str],
    prop_anchors: list[tuple[tuple[float, float, float], str, float, list[list[float]] | None]],
    group_transforms: dict[str, set[tuple[str, float]]],
    flexbody_meshes: list[str],
    translation_offsets: dict[str, tuple[float, float, float]] | None = None,
) -> None:
    """Read one part's props and flexbodies into the shared owner channels."""
    props = transform_helpers.extract_named_array(part_body, "props")
    for row in iter_top_level_rows(props or "[]"):
        mesh = prop_row_mesh(row)
        if not mesh:
            continue
        transform = _mesh_world_transform(
            mesh, object_modes, translate_magnitudes, target_hand, translation_offsets
        )
        if transform is None:
            continue
        pivot = context.mesh_pivots.get(mesh)
        rotation_override, _source = prop_rest_rotation_override(row, node_positions)
        source_matrix = prop_row_world_matrix(
            row,
            node_positions,
            pivot,
            inherited_options,
            rotation_override,
        )
        owner_matrix = (
            _owner_transform_matrix(source_matrix, transform[0], transform[1])
            if source_matrix is not None
            else None
        )
        pivot = prop_row_pivot_position(row, node_positions, pivot, inherited_options)
        if pivot is not None:
            prop_anchors.append((pivot, transform[0], transform[1], owner_matrix))

    flexbodies = transform_helpers.extract_named_array(part_body, "flexbodies")
    for row in iter_top_level_rows(flexbodies or "[]"):
        mesh = flexbody_row_mesh(row)
        if not mesh or mesh == "mesh":
            continue
        flexbody_meshes.append(mesh)
        transform = _mesh_world_transform(
            mesh, object_modes, translate_magnitudes, target_hand, translation_offsets
        )
        if transform is None:
            continue
        # The groups live in the row's own "[group]:" column, which is a nested
        # array rather than a named key, so read it positionally the way
        # mirror_flexbody_group_lists does.
        group_start = row.find("[", 1)
        if group_start == -1:
            continue
        try:
            group_end = transform_helpers.find_matching(row, group_start, "[", "]")
        except ValueError:
            continue
        for group in re.findall(r'"([^"]*)"', row[group_start:group_end]):
            if group:
                group_transforms.setdefault(group, set()).add(transform)


def _finalise_trigger_owners(
    context: VehicleContext,
    object_modes: dict[str, str],
    translate_magnitudes: dict[str, float],
    target_hand: str,
    group_transforms: dict[str, set[tuple[str, float]]],
    flexbody_meshes: list[str],
    prop_anchors: list[tuple[tuple[float, float, float], str, float, list[list[float]] | None]],
    translation_offsets: dict[str, tuple[float, float, float]] | None = None,
) -> TriggerOwners:
    node_transforms: dict[str, tuple[str, float]] = {}
    if group_transforms:
        membership = _node_group_membership(context)
        for node_id, groups in membership.items():
            candidates = set()
            for group in groups:
                candidates.update(group_transforms.get(group, ()))
            if len(candidates) == 1:
                node_transforms[node_id] = next(iter(candidates))

    # Node groups cannot separate a dashboard from a steering column -- on the
    # Ardente five flexbodies share "ardente_dash" across two different verdicts
    # -- so fall back to the geometry itself and ask which mesh the box is
    # actually inside. Clouds are cached on the context and each DAE is parsed
    # once, against files the build already opens to mirror them.
    flex_bounds: list[tuple[tuple[float, float, float], tuple[float, float, float], str, float]] = []
    flex_meshes = {
        mesh: transform
        for mesh in flexbody_meshes
        if (transform := _mesh_world_transform(mesh, object_modes, translate_magnitudes, target_hand, translation_offsets))
    }
    if flex_meshes:
        clouds = full_vertex_clouds_for_ids(context, flex_meshes)
        for mesh, (action, delta) in flex_meshes.items():
            cloud = clouds.get(mesh)
            if cloud is None or len(cloud) == 0:
                continue
            low = tuple(float(v) for v in cloud.min(axis=0))
            high = tuple(float(v) for v in cloud.max(axis=0))
            flex_bounds.append((low, high, action, delta))
    return prop_anchors, node_transforms, flex_bounds


def authored_trigger_placements(
    part_body: str,
    node_positions: dict[str, tuple[float, float, float]],
) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Each trigger's anchor point and the middle of the shape it places.

    They differ for a box, whose baseTranslation is a corner: the anchor is
    the raw authored value and makes the stable identity, while the centre is
    where the thing actually is and so is what gets drawn and attributed.
    """
    placements: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
    for trigger_id, row, spans, index_of, source_ids in iter_trigger_rows(part_body):
        if any(node_id not in node_positions for node_id in source_ids):
            continue
        frame = trigger_frame(*(node_positions[node_id] for node_id in source_ids))
        if frame is None:
            continue
        # The identity stays on the squared-up frame so a saved answer is not
        # orphaned by corrections to how the engine is read; the placement
        # uses the raw frame, which is what the engine actually measures along.
        key_anchor = _trigger_row_centre(row, spans, index_of, frame)
        if key_anchor is None:
            continue
        placement = trigger_placement_frame(
            *(node_positions[node_id] for node_id in source_ids)
        ) or frame
        anchor = _trigger_row_centre(row, spans, index_of, placement, placed=True) or key_anchor
        shape = _trigger_row_shape(row, spans, index_of)
        if shape == "sphere":
            placements[trigger_id] = (key_anchor, anchor)
            continue
        axes = trigger_box_axes(
            frame,
            _trigger_row_vector(row, spans, index_of, "baseRotation"),
            _trigger_row_vector(row, spans, index_of, "rotation"),
        )
        centre = trigger_box_centre(
            anchor, axes, _trigger_row_size(row, spans, index_of)
        )
        placements[trigger_id] = (key_anchor, centre)
    return placements


def authored_trigger_positions(
    part_body: str,
    node_positions: dict[str, tuple[float, float, float]],
) -> dict[str, tuple[float, float, float]]:
    """Each trigger's anchor point -- the identity the Triggers table keys on.

    Deliberately the raw authored placement rather than the shape's middle,
    so a saved answer survives any later correction to how a shape is read.
    """
    positions: dict[str, tuple[float, float, float]] = {}
    for trigger_id, row, spans, index_of, source_ids in iter_trigger_rows(part_body):
        if any(node_id not in node_positions for node_id in source_ids):
            continue
        frame = trigger_frame(*(node_positions[node_id] for node_id in source_ids))
        if frame is None:
            continue
        centre = _trigger_row_centre(row, spans, index_of, frame)
        if centre is not None:
            positions[trigger_id] = centre
    return positions


def _trigger_answer_keys(context, part_body, nodes, chosen):
    fitted = authored_trigger_positions(part_body, nodes)
    legacy = authored_trigger_positions(part_body, {**nodes, **getattr(context, "node_positions", {})})
    keys = {}
    for trigger_id in legacy | fitted:
        key = trigger_position_key(trigger_id, fitted.get(trigger_id))
        if key not in chosen:
            key = trigger_position_key(trigger_id, legacy.get(trigger_id))
        if key in chosen:
            keys[trigger_id] = key
    return keys


def trigger_modes_for_part(
    conversion: dict[str, object],
    context: VehicleContext,
    part_body: str,
    node_positions: dict[str, tuple[float, float, float]],
    target_hand: str,
    *, selected: dict[str, object] | None = None, answer_keys=None, swap_cache=None,
) -> dict[str, tuple[str, float, list[list[float]] | None] | None]:
    """The user's answers for one part's triggers, as owner transforms.

    Matched by authored position, so the same switch authored at the same
    place in a road dash and a race dash takes one answer, and two boxes that
    merely share a name do not. Only answered triggers appear here; the rest
    fall through to the attribution ladder.

    2026-11-24: The Triggers table saves the fitted anchor. Older projects
    can also carry a shared vehicle-wide anchor for trims with differing
    ref nodes. An explicit fitted answer takes precedence.
    """
    chosen = trigger_mode_map(conversion)
    if not chosen or not any(f'"{section}"' in part_body for section in TRIGGER_SECTIONS):
        return {}
    records = {trigger_position_key(e['id'], e['at']): e for e in normalized_trigger_modes(conversion.get('triggers'))}
    magnitude = delta_magnitude(context, conversion)
    offsets = trigger_offset_map(conversion)
    offsets_y = trigger_offset_map(conversion, "Y")
    offsets_z = trigger_offset_map(conversion, "Z")
    resolved: dict[str, tuple[str, float, list[list[float]] | None] | None] = {}
    if answer_keys is None:
        answer_keys = _trigger_answer_keys(context, part_body, node_positions, chosen)
    if swap_cache is None:
        swap_cache = {}
    for trigger_id, key in answer_keys.items():
        mode = chosen[key]
        if mode == MODE_FOLLOW:
            from beamxp import hand_drive_core as core
            from beamxp.trigger_follow import resolve

            resolved[trigger_id] = resolve(core, context, conversion, part_body, trigger_id,
                                           node_positions, target_hand, record=records.get(key), selected=selected,
                                           swap_cache=swap_cache) or ('follow-unresolved', 0., None)
            continue
        if mode == MODE_TRANSLATE:
            # The box's own Move X wins over the shared delta, and carries a
            # sign: signed_delta_for_target reads it against this trim's target
            # hand, so one saved number converts correctly either way round.
            resolved[trigger_id] = (
                "translate",
                signed_delta_for_target(target_hand, offsets.get(key, magnitude)),
                None,
            )
        elif mode == MODE_MIRROR:
            # A box's Move X nudges the reflection; blank leaves it exact.
            resolved[trigger_id] = (
                "mirror",
                signed_delta_for_target(target_hand, offsets.get(key, 0.0)),
                None,
            )
        else:
            resolved[trigger_id] = None  # Skip: leave the box where it was
        extra = (0.0, offsets_y.get(key, 0.0), offsets_z.get(key, 0.0))
        if any(extra) and resolved[trigger_id] is not None:
            action, delta, _ = resolved[trigger_id]
            resolved[trigger_id] = (action, add_offset((delta, 0.0, 0.0), extra), None)
    return resolved


def trigger_owners_for_part(
    context: VehicleContext,
    part_body: str,
    object_modes: dict[str, str],
    translate_magnitudes: dict[str, float],
    target_hand: str,
    node_positions: dict[str, tuple[float, float, float]],
    inherited_options: Iterable[str] = (),
    translation_offsets: dict[str, tuple[float, float, float]] | None = None,
) -> TriggerOwners:
    """The exact signals for attributing a trigger to geometry in one part.

    Props give a rest pivot -- an exact world position for a discrete control,
    unlike a mesh's cross-trim representative point, which for a big flexbody
    sits nowhere near its surface. Flexbodies give the node groups they deform
    with, which is the authored link between a trigger's anchor node and the
    panel it is set into. A node whose groups are claimed by flexbodies that
    disagree is left out rather than resolved arbitrarily.
    """
    prop_anchors: list[tuple[tuple[float, float, float], str, float, list[list[float]] | None]] = []
    group_transforms: dict[str, set[tuple[str, float]]] = {}
    flexbody_meshes: list[str] = []
    _accumulate_trigger_owner_sources(
        context,
        part_body,
        object_modes,
        translate_magnitudes,
        target_hand,
        node_positions,
        inherited_options,
        prop_anchors,
        group_transforms,
        flexbody_meshes, translation_offsets,
    )
    return _finalise_trigger_owners(
        context,
        object_modes,
        translate_magnitudes,
        target_hand,
        group_transforms,
        flexbody_meshes,
        prop_anchors, translation_offsets,
    )


def trigger_owners_for_config(
    context: VehicleContext,
    selected: dict[str, object],
    object_modes: dict[str, str],
    translate_magnitudes: dict[str, float],
    target_hand: str,
    node_positions: dict[str, tuple[float, float, float]],
    translation_offsets: dict[str, tuple[float, float, float]] | None = None,
) -> TriggerOwners:
    """The precise owner signals, gathered across the whole trim.

    A trigger names a control, not the part it happens to be filed under. Every
    stock hood release is a box in the driver's footwell declared inside the
    hood part, whose own geometry is a metre away at the front of the car -- so
    a part-local lookup can never attribute it to anything.

    Only the precise signals travel: a prop pivot is an exact world position,
    and a node group is the authored statement that this node deforms with that
    panel. The enclosing-bounds fallback deliberately does not, and the caller
    keeps supplying it per part -- it is a bounding-box containment test, so a
    trim-wide mesh set hands it whole-body boxes that enclose the entire cabin.
    Letting those answer moved the Ardente's rear door handles to the other
    side of the car.
    """
    part_slot_options = selected.get("part_slot_options", {})
    if not isinstance(part_slot_options, dict):
        part_slot_options = {}
    prop_anchors: list[tuple[tuple[float, float, float], str, float, list[list[float]] | None]] = []
    group_transforms: dict[str, set[tuple[str, float]]] = {}
    flexbody_meshes: list[str] = []
    for part_id in sorted({str(part_id) for part_id in selected.get("parts", ())}):
        found = part_body_for_context(context, part_id)
        if found is None:
            continue
        raw_options = part_slot_options.get(part_id, ())
        inherited = (
            tuple(str(item) for item in raw_options if item)
            if isinstance(raw_options, (list, tuple))
            else ()
        )
        _accumulate_trigger_owner_sources(
            context,
            found[0],
            object_modes,
            translate_magnitudes,
            target_hand,
            node_positions,
            inherited,
            prop_anchors,
            group_transforms,
            flexbody_meshes, translation_offsets,
        )
    prop_anchors_out, node_transforms, _bounds = _finalise_trigger_owners(
        context,
        object_modes,
        translate_magnitudes,
        target_hand,
        group_transforms,
        [],
        prop_anchors, translation_offsets,
    )
    return prop_anchors_out, node_transforms, []


def trigger_owners_with_local_bounds(
    config_owners: TriggerOwners,
    part_owners: TriggerOwners,
) -> TriggerOwners:
    """Trim-wide precise signals over the declaring part's own bounds."""
    return config_owners[0], config_owners[1], part_owners[2]


def _relocation_rewrite_context(context: VehicleContext) -> dict[str, object]:
    """2026-11-09: Relocation name maps reuse the shared source node-mirror map."""
    from beamxp import hand_drive_core as core
    from beamxp.build_preparation import prepared_node_mirror_map

    groups = vehicle_node_group_names(context)
    slots = {
        slot_def.slot_type
        for part_id in context.part_body_index
        for slot_def in part_slot_defs_for_context(context, part_id)
    }
    return {
        "node_mirror_map": prepared_node_mirror_map(core, context),
        "known_nodes": set(context.node_positions),
        "group_map": build_lateral_name_map(groups),
        "known_groups": groups,
        "slot_map": build_lateral_name_map(slots),
        "known_slots": slots,
    }


def relocated_part_name(source_part: str, target_hand: str, target_slot: str) -> str:
    """Name a relocation clone after where it is going.

    Unlike an ordinary generated part, one source part can produce two
    differently-slotted clones, so the target slot has to be part of the name.
    """
    return f"{source_part}{suffix_for_hand(target_hand)}__{target_slot}"


def _relocation_node_offset(
    context: VehicleContext,
    config_name: str,
    source_slot: str,
    target_slot: str,
) -> tuple[float, float, float]:
    """How far the target slot's own mounting misses the mirrored original.

    Zero for an ordinary mirrored pair. Non-zero when the two slots are not
    mirror images -- a co-driver seat mounted further back and higher -- in
    which case the difference is cancelled so the part lands where a driver
    sits on the other side rather than where the co-driver sat.
    """
    usage = slot_usage_for_configs(context, [config_name])
    source_usage = usage.get(source_slot)
    target_usage = usage.get(target_slot)
    if source_usage is None or target_usage is None:
        return (0.0, 0.0, 0.0)
    source_offset = slot_node_offset(source_usage, config_name)
    target_offset = slot_node_offset(target_usage, config_name)
    mirrored = (-source_offset[0], source_offset[1], source_offset[2])
    return tuple(mirrored[axis] - target_offset[axis] for axis in range(3))


def _relocation_clone_body(
    context: VehicleContext,
    config_name: str,
    target_hand: str,
    relocation: dict[str, object],
    new_part_id: str,
    object_modes: dict[str, str],
    node_mirror_map: dict[str, str],
    prop_node_positions: dict[str, tuple[float, float, float]],
    inherited_options: tuple[str, ...],
    baked_shared_specs: list[BakedMeshSpec],
    rewrite_context: dict[str, object],
    structural_sources: dict[str, str] | None = None,
    *, flexbody_options: str | None = None,
) -> str | None:
    source_part_id = str(relocation.get("partId") or "")
    target_slot = str(relocation.get("slotId") or "")
    source_slot = str(relocation.get("sourceSlotId") or "")
    found = part_body_for_context(context, source_part_id)
    if found is None or not target_slot:
        return None

    part_body = found[0]
    suffix = suffix_for_hand(target_hand)
    meshes = sorted(part_mesh_names_for_context(context, source_part_id))
    mesh_map = {
        mesh: f"{mesh}{suffix}"
        for mesh in meshes
        if context.objects.get(mesh) is not None and context.objects[mesh].dae_path
    }
    # 2026-10-22: a mesh whose twin is swapped from it already has its
    # reflection baked, as the twin's output -- the right mirror Swap Mesh
    # makes from the left one. Rendering that keeps one geometry per output
    # name: ``mesh_xp_rhd`` is this mesh's own Swap Mesh output, the other
    # side's art, which a part placed beside this one may be rendering.
    # Flexbodies only: a swapped prop is re-rooted to its own pivot frame.
    prop_meshes = {
        match.group(1)
        for match in re.finditer(
            r'\[\s*"[^"]*"\s*,\s*"([^"]+)"',
            transform_helpers.extract_named_array(part_body, "props") or "",
        )
    }
    mesh_map.update({
        mesh: f"{twin}{suffix}"
        for mesh, twin in swap_mesh_reflections(object_modes, structural_sources or {}).items()
        if mesh in mesh_map and mesh not in prop_meshes
    })
    # A relocated part always mirrors: it is moving to the other side of the
    # car, whatever mode its individual meshes were left on.
    row_transforms = {mesh: ("mirror", 0.0) for mesh in meshes}
    relocation_trigger_owners = trigger_owners_for_part(
        context,
        part_body,
        {mesh: MODE_MIRROR for mesh in meshes},
        {},
        target_hand,
        prop_node_positions,
        inherited_options,
    )
    prop_globals = {
        mesh: mirrored_object_position(context, mesh, config_name)
        for mesh in meshes
        if mesh in context.objects
    }

    shared_bake = SharedBakeContext(
        context=context,
        config_name=config_name,
        target_hand=target_hand,
        source_part_id=source_part_id,
        # A relocated part mirrors whatever its meshes' own modes are.
        object_modes={**object_modes, **dict.fromkeys(meshes, MODE_MIRROR)},
        structural_sources={},
        translate_magnitudes={},
        baked_specs=baked_shared_specs,
    )
    body = clone_part_for_target(
        part_body,
        source_part_id,
        target_hand,
        new_part_id,
        mesh_map,
        row_transforms,
        prop_globals,
        {},
        prop_node_positions,
        node_mirror_map,
        inherited_options,
        shared_bake,
        context.mesh_pivots,
        None,
        relocation_trigger_owners,
        # The part is crossing the car, so every mirror plane it carries is the
        # reflection of its own authored one.
        {
            mesh: row
            for mesh, row in mirror_rows_for_parts(context, [source_part_id]).items()
            if mesh in meshes
        },
        light_pattern_slot_types=light_pattern_bulb_slot_types(context),
        mirror_rows_crossing=True,
        flexbody_options=flexbody_options,
    )
    body = relocate_part_for_slot(
        body,
        SlotRelocation(
            source_slot=source_slot,
            target_slot=target_slot,
            node_offset=_relocation_node_offset(
                context, config_name, source_slot, target_slot
            ),
        ),
        rewrite_context["node_mirror_map"],
        rewrite_context["known_nodes"],
        rewrite_context["group_map"],
        rewrite_context["known_groups"],
        rewrite_context["slot_map"],
        rewrite_context["known_slots"],
    )
    from beamxp import hand_drive_core as core
    from beamxp.mirror_controls import reflected_part_side, set_part_side

    body = set_part_side(body, reflected_part_side(
        core, meshes, meshes, mirror_rows_for_parts(context, [source_part_id]), prop_node_positions))
    from beamxp.jbeam_relocation_damage import isolate_relocated_damage_groups

    # 2026-10-25: A basic mirror relocated to R can coexist with a different
    # L mirror carrying the same original breakGroup. Ownership comes from
    # the selected source tree, so unused alternatives do not block isolation.
    source_bodies = rewrite_context.setdefault("damage_source_bodies", {})
    if config_name not in source_bodies:
        source_bodies[config_name] = {
            part: found[0]
            for part in selected_parts_for_config(context, config_name)["parts"]
            if (found := part_body_for_context(context, part)) is not None
        }
    return isolate_relocated_damage_groups(
        body, new_part_id,
        [text for part, text in source_bodies[config_name].items() if part != source_part_id],
    )


def generated_clone_excluded(source_part_id, part_body, node_mirror_map):
    """2026-11-07: Share export's physical exclusion rule with preparation."""
    return _generated_clone_excluded(source_part_id, part_body, node_mirror_map)


def _generated_clone_excluded(
    source_part_id: str,
    part_body: str,
    node_mirror_map: dict[str, str],
) -> bool:
    """Whether a part is handled by moving it rather than by cloning it.

    Seats cross the car by slot occupancy -- the opposite slot takes the same
    part -- so cloning one would bake a second seat instead of moving the one
    that exists.

    A seat that declares the driver's internal camera is the exception, and
    it is not a rare one: etk800 hangs its dash camera off every driver-seat
    variant. Nothing about a slot swap moves that camera, and on a vehicle
    whose two seat slots are already filled the swap does not even run, so
    excluding the part would leave the driver's eye on the original side.
    """
    if part_has_transformable_internal_camera(part_body, node_mirror_map):
        return False
    # 2026-10-19: so is a part that names its driver's seat slot (``$isDriver``,
    # BeamNG 0.40): only a clone can hand that variable to the other seat slot.
    if part_has_handed_driver_slot(part_body):
        return False
    tokens = [source_part_id.lower()]
    tokens.extend(slot_type.lower() for slot_type in transform_helpers.extract_part_slot_types(part_body))
    return any("seat" in token for token in tokens)


def mirror_plane_sources_for_meshes(
    mesh_hits: Iterable[str],
    object_modes: dict[str, str],
    mirror_rows: dict[str, str],
    structural_sources: dict[str, str] | None = None,
    node_positions: dict[str, tuple[float, float, float]] | None = None,
) -> dict[str, str]:
    """Which meshes need their ``mirrors`` plane reflected, and from whose row.

    A mirror's reflection plane belongs to the side of the car the glass is
    bolted to, not to the geometry the part happens to render.

    A plain Mirror carries the glass across the centreline, so its plane travels
    with it and is reflected -- an interior mirror authored to the left of the
    windscreen has to end up the same distance to the right of it.

    2026-09-05: Replace Source keeps its destination plane when the source and
    destination reference triads are mirror images. Asymmetric mounts instead
    carry the reflected source plane with the swapped artwork.

    2026-10-22: Swap Mesh always carries the reflected source plane. The RHD
    right mirror is the LHD left mirror reflected, and its aim is part of that:
    the Percheron aims its left glass at z -15 and its right at +47, with the
    glass art turned to match, so keeping each side's own row left the RHD
    driver's mirror on the LHD passenger's +47. The Covet, cited for keeping the
    row, cannot tell the two rules apart -- its aims are reflections (z -13.4
    against +13.4) and its offsets differ by 5 mm.
    """
    mesh_hits = tuple(mesh_hits)
    sources = {
        mesh: mirror_rows[mesh]
        for mesh in mesh_hits
        if object_modes.get(mesh) == MODE_MIRROR and mesh in mirror_rows
    }
    # 2026-09-05: etkc's wing-mirror triads are asymmetric. Its reflected
    # housing/glass keeps the source shape, but the destination plane cuts
    # through that housing. Preserve the symmetric-mount rule above; an
    # asymmetric mount must carry the source plane along with its artwork.
    # common/jbeam/sections/mirror.lua process() consumes these exact node
    # references, offset and normal, independently of the flexbody geometry.
    if not structural_sources or not node_positions:
        return sources
    for mesh in mesh_hits:
        if mesh not in mirror_rows or object_modes.get(mesh) not in {
            MODE_MIRROR_STRUCTURAL, MODE_REPLACE_SOURCE,
        }:
            continue
        source_row = mirror_rows.get(structural_sources.get(mesh, ""))
        if source_row is None:
            continue
        target_ids = mirror_row_node_ids(mirror_rows[mesh])
        source_ids = mirror_row_node_ids(source_row)
        if len(target_ids) != 3 or len(source_ids) != 3:
            continue
        if any(node not in node_positions for node in target_ids + source_ids):
            continue
        target_points = [node_positions[node] for node in target_ids]
        source_points = [node_positions[node] for node in source_ids]
        if target_points[0][0] * source_points[0][0] >= 0:
            continue
        if object_modes.get(mesh) == MODE_MIRROR_STRUCTURAL or any(
            abs(target[axis] - source[axis] * (-1 if axis == 0 else 1)) > 1e-6
            for target, source in zip(target_points, source_points)
            for axis in range(3)
        ):
            sources[mesh] = source_row
    return sources


_BEAM_ROW_RE = re.compile(
    r'^(?P<head>\s*\[\s*"(?P<a>[^"]+)"\s*,\s*"(?P<b>[^"]+)"\s*)'
    r'(?:,\s*(?P<options>\{[^\n]*\}))?'
    r'(?P<tail>\s*\],?\s*)$'
)


def _beam_row_options(array_text: str) -> dict[tuple[str, str], str]:
    """Each two-node beam row's own inline options, keyed by its node pair."""
    found: dict[tuple[str, str], str] = {}
    for line in array_text.splitlines():
        match = _BEAM_ROW_RE.match(line)
        if match:
            found[(match.group("a"), match.group("b"))] = match.group("options") or ""
    return found


def swapped_beam_options(
    context: VehicleContext,
    part_body: str,
    object_modes: dict[str, str],
    structural_sources: dict[str, str],
) -> dict[tuple[str, str], str]:
    """Beam options this part has to take from its opposite-side twin.

    A mirror's aim is not always in its ``mirrors`` row. The hopper toes its
    wing mirrors with ``beamPrecompression`` on the mount beams -- 0.94 on the
    left against 0.85 on the right -- while ``baseRotationGlobal`` is (-5,0,0)
    on both sides and carries no lateral aim at all. The pre-load pulls each
    mount as the vehicle settles, which is why two mounts that are exact mirror
    images at rest measure 11.3 degrees apart once settled, on the stock car as
    much as on the converted one.

    So a part handed the other side's glass has to be handed the other side's
    pre-load with it, or the driver's mirror keeps the figure tuned for the
    passenger's. A mirror turned through an angle turns what it shows by twice
    that, which left the hopper's wing mirrors about 22 degrees out -- past the
    +/-20 the in-game adjustment can even reach.

    Only rows whose options actually differ between the sides are returned: a
    pair that agrees has nothing handed about it, and rewriting it would be
    churn. The far side is found the same way a swapped lamp finds its lens --
    whoever declares the mesh this part was reskinned from -- and an unresolved
    or contradictory far side is left alone rather than guessed at.
    """
    rendered = {
        match.group(1)
        for match in re.finditer(
            r'\[\s*"([^"]+)"',
            transform_helpers.extract_named_array(part_body, "flexbodies") or "",
        )
        if match.group(1) != "mesh"
    }
    swapped = {
        mesh
        for mesh in rendered
        if object_modes.get(mesh) in {MODE_MIRROR_STRUCTURAL, MODE_REPLACE_SOURCE}
        and mesh in structural_sources
    }
    if not swapped:
        return {}
    mine = _beam_row_options(transform_helpers.extract_named_array(part_body, "beams") or "")
    if not mine:
        return {}
    twin_parts = sorted({
        owner
        for mesh in sorted(swapped)
        for owner in mesh_owner_parts(context, structural_sources[mesh])
    })
    theirs: dict[tuple[str, str], str] = {}
    for part_id in twin_parts:
        found = part_body_for_context(context, part_id)
        if found is None:
            continue
        for (a, b), options in _beam_row_options(
            transform_helpers.extract_named_array(found[0], "beams") or ""
        ).items():
            # named on the far side, so read it back onto this side's nodes
            key = (mirror_lateral_node_id(a), mirror_lateral_node_id(b))
            if key in theirs and theirs[key] != options:
                theirs[key] = ""  # two twins disagree; take neither
            else:
                theirs.setdefault(key, options)
    swapped_options = {}
    for pair, options in mine.items():
        if pair not in theirs or not theirs[pair] or theirs[pair] == options:
            continue
        own = parse_beamng_json(options or "{}", label="local beam options")
        twin = parse_beamng_json(theirs[pair], label="counterpart beam options")
        # 2026-10-25: vehicle/beamstate.lua beamBroken/breakBreakGroup link
        # beams by breakGroup and breakGroupType; breakMaterial uses deformGroup.
        # Swap Mesh keeps this row's nodes, so its damage relationships must
        # stay here too. Copying doorhinge_R_a onto L left three weak beams
        # attached after the L hinge broke. An omitted key keeps inheritance.
        for key in ("breakGroup", "breakGroupType", "deformGroup"):
            twin.pop(key, None)
            if key in own:
                twin[key] = own[key]
        if twin != own:
            swapped_options[pair] = json.dumps(twin, separators=(",", ":"), ensure_ascii=False)
    return swapped_options


def rewrite_beam_options(array_text: str, options_by_pair: dict[tuple[str, str], str]) -> str:
    """Put each named row's options back as its twin authored them."""
    if not options_by_pair:
        return array_text
    out: list[str] = []
    for line in array_text.splitlines(keepends=True):
        content, ending = line, ""
        for suffix in ("\r\n", "\n"):
            if content.endswith(suffix):
                content, ending = content[: -len(suffix)], suffix
                break
        match = _BEAM_ROW_RE.match(content)
        if match:
            replacement = options_by_pair.get((match.group("a"), match.group("b")))
            if replacement:
                content = (
                    match.group("head").rstrip()
                    + ", "
                    + replacement
                    + match.group("tail")
                )
        out.append(content + ending)
    return "".join(out)


def swapped_light_slot_placements(
    context: VehicleContext,
    part_body: str,
    object_modes: dict[str, str],
    structural_sources: dict[str, str],
) -> dict[str, dict[str, object]]:
    """Bulb placements this part has to take from its opposite-side twin.

    A wing-mirror indicator only needs moving when the lens it shines through
    was reskinned from the other side's, and the vehicle answers both halves of
    that itself. Which lamp belongs to which lens is the deform group they
    share -- sunburst2's bulb and its ``sunburst2_mirrorsignal_L`` flexbody are
    both ``mirrorsignal_L_break``, and nothing else in the jbeam says they are
    one lamp. Which part holds the far-side lamp is whoever declares the mesh
    the lens was swapped from, and which of that part's lamps is the same lamp
    is the lateral twin of the circuit name (``signal_L_filament`` ->
    ``signal_R_filament``), so a mirror carrying both an indicator and a
    daytime running light cannot mix them up.

    Only the six placement numbers travel, reflected. The circuit, the deform
    group, the nodes the lamp rides on and the beam cookie all stay this side's
    -- which is what keeps the left indicator flashing with the left signal
    after its glass has come from the right.

    A lens mesh several parts share cannot say which of their lamps is the far
    side of this one, and a wing mirror never poses that question: every signal
    lens in the fleet that more than one part declares belongs to parts with no
    lamp at all. So an unresolved far side is left alone rather than guessed
    at, which keeps this to the case it was written for.
    """
    slots = light_slot_placements(part_body)
    if not slots:
        return {}
    meshes_by_group = deform_group_flexbody_meshes(part_body)
    out: dict[str, dict[str, object]] = {}
    for electric, placement in slots.items():
        group = str(placement.get("deformGroup") or "")
        # Replace Source reskins a row exactly as Swap Mesh does -- both take
        # their geometry from structural_sources and both have the build mirror
        # the flexbody row -- so a lamp behind either has equally moved.
        twin_meshes = {
            structural_sources[mesh]
            for mesh in meshes_by_group.get(group, ())
            if object_modes.get(mesh) in {MODE_MIRROR_STRUCTURAL, MODE_REPLACE_SOURCE}
            and mesh in structural_sources
        }
        if not twin_meshes:
            continue
        twin_electric = mirror_lateral_node_id(electric)
        if twin_electric == electric:
            continue  # a circuit with no side in its name names no far side
        candidates: list[dict[str, object]] = []
        for twin_part in sorted({
            owner for mesh in sorted(twin_meshes) for owner in mesh_owner_parts(context, mesh)
        }):
            found = part_body_for_context(context, twin_part)
            if found is None:
                continue
            twin_slot = light_slot_placements(found[0]).get(twin_electric)
            if twin_slot is not None and twin_slot not in candidates:
                candidates.append(twin_slot)
        if len(candidates) != 1:
            continue
        out[electric] = mirrored_light_placement(candidates[0])
    return out


_LIGHT_PATTERN_SLOT_ATTR = "_light_pattern_bulb_slot_types"


def light_pattern_bulb_slot_types(context: VehicleContext) -> frozenset[str]:
    """Bulb parts whose beam pattern is handed, plus the slot types they fill.

    ``$lightPattern`` is not read by the part that mounts a lamp. It is read by
    the bulb the slot pulls in -- vehicles/common/lightEmitters -- whose one
    prop row chooses its cookie from it:

        "cookieName":"$= ... $lightPattern == 'LHD' and '...reflector_lhd_eu...'
                          or $lightPattern == 'RHD' and '...reflector_rhd...' ..."

    So the question "is this lamp handed" is answered by the bulb, and only by
    the bulb. Checking the props array rather than the whole body is what keeps
    a headlight part -- which mentions ``$lightPattern`` in its own slots2 rows
    -- out of the set: it sets the variable, it does not read it.

    Bulbs that ignore it are absent, and they are the majority: every fog lamp,
    and every separate high-beam bulb, which share one symmetric
    ``BNG_light_cookie_high``. A conversion therefore never clones a part for a
    lamp that would shine identically either way.

    Cached as a plain attribute for the same reasons as ``_slot_type_part_index``.
    """
    part_index = context.part_body_index
    cached = getattr(context, _LIGHT_PATTERN_SLOT_ATTR, None)
    if cached is not None and cached[0] is part_index and cached[1] == len(part_index):
        return cached[2]

    names: set[str] = set()
    for part_id, (part_body, _filename) in part_index.items():
        props = transform_helpers.extract_named_array(part_body, "props")
        if not props or "$lightPattern" not in props:
            continue
        names.add(part_id)
        names.update(transform_helpers.extract_part_slot_types(part_body))
    slot_types = frozenset(names)
    setattr(context, _LIGHT_PATTERN_SLOT_ATTR, (part_index, len(part_index), slot_types))
    return slot_types


def _part_has_handed_light_slots(
    part_body: str,
    pattern_slot_types: frozenset[str] = frozenset(),
) -> bool:
    """Whether a part mounts a lamp whose beam pattern has to change hands.

    A bulb slot that resolves to a pattern-reading bulb is handed whether or not
    the vehicle bothered to set the variable, because BeamNG's cookie expression
    falls through to the US pattern when ``$lightPattern`` is nil -- an unset row
    is a US row. etki, pessima and wl40 ship their headlights with the variable
    set nowhere; wendover sets it on the low beams and not on the bullbar
    driving lamps, which is how a conversion came to change the dipped beam and
    leave the full beam alone.

    The older reading -- a beam ``$electric`` beside an authored
    ``$lightPattern`` -- stays as the fallback for when the bulbs cannot be
    resolved at all, which is what happens when the game's vehicles/common is
    not on disk.
    """
    if part_needs_light_pattern(part_body, pattern_slot_types):
        return True
    has_beam_electric = re.search(
        r'"\$electric"\s*:\s*"(?:lowbeam|highbeam|lowhighbeam)',
        part_body,
    ) is not None
    has_light_pattern = re.search(
        r'"\$lightPattern"\s*:\s*"(?:LHD|RHD|US)"',
        part_body,
    ) is not None
    return has_beam_electric and has_light_pattern


def _part_needs_generated_clone(
    context: VehicleContext,
    source_part_id: str,
    part_body: str,
    object_modes: dict[str, str],
    node_mirror_map: dict[str, str],
    part_meshes: set[str] | None = None,
    node_positions: dict[str, tuple[float, float, float]] | None = None,
    owners: TriggerOwners | None = None,
    trigger_follows: TriggerFollowMap | None = None,
    pattern_slot_types: frozenset[str] = frozenset(),
) -> bool:
    part_meshes = part_meshes if part_meshes is not None else part_mesh_names_for_context(context, source_part_id)
    return (
        any(mesh in object_modes for mesh in part_meshes)
        or part_has_transformable_internal_camera(part_body, node_mirror_map)
        or _part_has_handed_light_slots(part_body, pattern_slot_types)
        or part_has_handed_driver_slot(part_body)
        or part_has_relocatable_trigger(
            part_body, node_positions or {}, owners, trigger_follows
        )
    )


def _part_needs_generated_ancestors(
    part_body: str,
    node_mirror_map: dict[str, str],
    pattern_slot_types: frozenset[str] = frozenset(),
) -> bool:
    return (
        part_has_transformable_internal_camera(part_body, node_mirror_map)
        or _part_has_handed_light_slots(part_body, pattern_slot_types)
        or part_has_handed_driver_slot(part_body)
    )


def _generated_clone_plan(
    context: VehicleContext,
    selected: dict[str, object],
    target_hand: str,
    config_name: str,
    object_modes: dict[str, str],
    node_mirror_map: dict[str, str],
    authored_parts: set[str],
    node_positions: dict[str, tuple[float, float, float]] | None = None,
    owners: TriggerOwners | None = None,
    conversion: dict[str, object] | None = None,
    required_structure_parts: set[str] | None = None,
    swapped_seat_parts: Iterable[str] = (),
    carried_seat_parts: Iterable[str] = (),
    *, optional_parts: set[str] | None = None, swap_cache=None, display_layout_meshes=(), optional_display_meshes=(),
) -> dict[str, str]:
    """Generated source part -> output part id for one config.

    Seed the plan from parts with actual handed content: mesh transforms,
    internal cameras, semantic rewrites such as ``$lightPattern``, or a trigger
    box that has to move. Then add bridge ancestors from the resolved slot tree
    so selecting a generated root carries its handed child-slot namespace down
    to those leaves.

    ``conversion`` is here for the Triggers table alone: a box the user answered
    can be the only handed thing in a part, so the answer has to reach the
    clone decision or it never reaches the output.
    """
    pattern_slot_types = light_pattern_bulb_slot_types(context)
    required_structure_parts = required_structure_parts or set()
    generated_parts: dict[str, str] = {}
    bridge_required_parts: set[str] = set()
    follow_required_parts: set[str] = set()
    display_parts: set[str] = set()
    parts_with_child_slots: set[str] = set()
    part_children: dict[str, set[str]] = {}
    selected_part_ids = {str(part_id) for part_id in selected["parts"]}
    selected_instances = [
        instance
        for instance in selected.get("part_instances", ())
        if isinstance(instance, dict)
    ]
    part_by_instance = {
        str(instance.get("instance_id") or ""): str(instance.get("part_id") or "")
        for instance in selected_instances
        if instance.get("instance_id")
    }
    for instance in selected_instances:
        parent_id = str(instance.get("parent_instance_id") or "")
        parent_part = part_by_instance.get(parent_id)
        part_id = str(instance.get("part_id") or "")
        if parent_part and part_id:
            part_children.setdefault(parent_part, set()).add(part_id)

    from beamxp import hand_drive_core as core
    from beamxp.optional_build import candidates, converted_parts

    if optional_parts is None:
        optional_parts = candidates(core, context, selected, object_modes, authored_parts,
                                    handled_parts=converted_parts(core, context, conversion or {}))
    pending_part_ids = selected_part_ids | optional_parts
    if swap_cache is None:
        swap_cache = {}
    inspected_part_ids: set[str] = set()
    while pending_part_ids:
        source_part_id = pending_part_ids.pop()
        if source_part_id in inspected_part_ids:
            continue
        inspected_part_ids.add(source_part_id)
        if source_part_id in authored_parts and source_part_id not in optional_parts:
            continue
        found = part_body_for_context(context, source_part_id)
        if found is None:
            continue
        part_body, _filename = found
        # 2026-12-11: A seat handled by a slot move keeps its source body.
        # A verified seat mechanism or independent visual mirror needs a clone.
        if (source_part_id not in swapped_seat_parts and source_part_id not in carried_seat_parts
                and _generated_clone_excluded(source_part_id, part_body, node_mirror_map)):
            continue
        slot_defs = part_slot_defs_for_context(context, source_part_id)
        if slot_defs:
            parts_with_child_slots.add(source_part_id)
            for slot_def in slot_defs:
                default_part = slot_def.default_part
                if not default_part:
                    continue
                part_children.setdefault(source_part_id, set()).add(default_part)
                if default_part not in inspected_part_ids:
                    pending_part_ids.add(default_part)
        # A box can only be attributed against the trim it actually ships in.
        # The walk above also reaches slot defaults this config never selects --
        # the Ardente pulls in vivace_dash that way -- and resolving their
        # triggers against the selected trim's geometry moves them to match a
        # dashboard that is not installed alongside them.
        in_trim = source_part_id in selected_part_ids and source_part_id not in optional_parts
        # An answered box, unlike an attributed one, says nothing about the trim
        # it is read against -- the table keys on authored position precisely so
        # it does not -- but it is gated the same way regardless: a part this
        # config never selects contributes nothing to this config's output.
        trigger_follows = (
            trigger_modes_for_part(
                conversion,
                context,
                part_body,
                node_positions or {},
                target_hand, selected=selected, swap_cache=swap_cache,
            )
            if conversion is not None and in_trim
            else None
        )
        if trigger_follows:
            from beamxp.trigger_follow import needs_rewrite

            if any(owner is not None and (
                    owner[0] == 'follow' and needs_rewrite(owner.data)
                    or owner[0] == 'mirror' and 'triggerEventLinks' in part_body)
                   for owner in trigger_follows.values()):
                follow_required_parts.add(source_part_id)
        meshes = part_mesh_names_for_context(context, source_part_id)
        potential_layout = optional_display_meshes if source_part_id in optional_parts else display_layout_meshes
        if potential_layout and not meshes.isdisjoint(potential_layout):
            display_parts.add(source_part_id)
        if source_part_id in required_structure_parts or _part_needs_generated_clone(
            context,
            source_part_id,
            part_body,
            object_modes,
            node_mirror_map,
            meshes,
            node_positions if in_trim else None,
            owners if in_trim else None,
            trigger_follows,
            pattern_slot_types,
        ):
            generated_parts[source_part_id] = generated_variant_part_name(
                source_part_id, target_hand, config_name
            )
            if source_part_id in required_structure_parts or _part_needs_generated_ancestors(
                part_body, node_mirror_map, pattern_slot_types
            ):
                bridge_required_parts.add(source_part_id)

    changed = True
    while changed:
        changed = False
        for source_part_id in sorted(parts_with_child_slots):
            if source_part_id in generated_parts:
                continue
            if source_part_id == selected.get("main_part"):
                continue
            if any(
                child_part_id in bridge_required_parts
                for child_part_id in part_children.get(source_part_id, ())
            ):
                generated_parts[source_part_id] = generated_variant_part_name(
                    source_part_id, target_hand, config_name
                )
                bridge_required_parts.add(source_part_id)
                changed = True
    # 2026-12-03: The same inherited pose can reuse its clone across trims.
    # Final sharing normalizes child defaults before comparing parent bodies.
    poses = {instance["part_id"]: instance["flexbody_options"] for instance in selected_instances
             if instance.get("flexbody_options")}
    for part in poses.keys() & generated_parts.keys():
        if not part_mesh_names_for_context(context, part).isdisjoint(object_modes):
            generated_parts[part] += "_pose_" + hashlib.sha256(poses[part].encode()).hexdigest()[:12]
    fitted_optional = optional_parts & generated_parts.keys() if poses else set()
    if required_structure_parts or follow_required_parts or display_parts or fitted_optional:
        # 2026-10-21: Physical plans resolve against a trim's variables and
        # attachments. Scope those clones and their parent defaults to that
        # trim; otherwise the shared visual clone cache reuses the first
        # trim's physical edits for every later trim selecting the same part.
        # 2026-11-21: Follow also resolves against this trim's fitted geometry.
        # Sharing later merges equivalent bodies or gates genuinely different
        # rows; the early cache must not publish the first trim's pose to all.
        # 2026-12-02: A shared screen part can have a different display host
        # in another trim. The final sharing pass specializes its fitted rows.
        scoped = set(required_structure_parts) | follow_required_parts | display_parts | fitted_optional
        changed = True
        while changed:
            parents = {part for part in generated_parts if part_children.get(part, set()) & scoped}
            changed = not parents <= scoped
            scoped.update(parents)
        suffix = hashlib.sha256(config_name.encode("utf-8")).hexdigest()[:12]
        for part in scoped & generated_parts.keys():
            generated_parts[part] += f"_physics_{suffix}"
    return generated_parts


_CLONE_BODY_PART_ID_RE = re.compile(r'"((?:[^"\\]|\\.)*)"\s*:[\s,]*\{')


def clone_body_part_id(body: str) -> str:
    """Name the part a generated clone body declares, for diagnostics.

    Bodies come from ``build_part_body_index``, which slices from the part id's
    opening quote, so the id is always the first token.
    """
    match = _CLONE_BODY_PART_ID_RE.match(body.lstrip())
    return match.group(1) if match else "<unknown part>"


def write_generated_jbeam_and_configs(
    context: VehicleContext,
    output_vehicle_dir: Path,
    conversion: dict[str, object],
    object_modes: dict[str, str],
    structural_sources: dict[str, str],
    node_mirror_map: dict[str, str],
    variant_targets: dict[str, str],
    translate_magnitudes: dict[str, float],
    translated_prop_meshes: set[str],
    translated_flexbody_meshes: set[str],
    mirrored_prop_meshes: set[str],
    mirror_position_prop_meshes: set[str],
    mirror_position_flexbody_meshes: set[str],
    structural_prop_meshes: set[str],
    baked_shared_specs: list[BakedMeshSpec],
    slot_pair_plans: dict[str, dict[str, object]] | None = None,
    exhaust_generated_daes: list | None = None,
    *,
    generation_cache=None,
    check=lambda: None,
) -> list[str]:
    check()
    from beamxp import hand_drive_core as core
    from beamxp.display_layout import overlay_offsets, possible_webview_meshes
    from beamxp.dipped_beams import direct_dipped_beam_plan
    from beamxp.instance_transforms import project
    from beamxp.trigger_action_outputs import GeneratedPartIndex
    context, conversion = project(core, context, conversion, check)
    slot_pair_plans = slot_pair_plans or {}
    from types import SimpleNamespace
    structure_inputs = SimpleNamespace(
        variant_targets=variant_targets, slot_pair_plans=slot_pair_plans,
        object_modes=object_modes, structural_sources=structural_sources,
        node_mirror_map=node_mirror_map, translate_magnitudes=translate_magnitudes,
    )
    cloned_bodies: list[str] = []
    control_part_index = GeneratedPartIndex(core, context, cloned_bodies)
    cloned_part_ids: set[str] = set()
    clone_identities: dict[str, tuple[str, str]] = {}
    selected_clone_ids: set[str] = set()
    selected_clone_uses: dict[str, set[str]] = {}
    pending_configs: list[tuple[VariantInfo, str, str, dict]] = []
    generated_configs: list[str] = []
    structure_reports: dict[str, object] = {}
    relocation_context = (
        _relocation_rewrite_context(context) if slot_pair_plans else None
    )
    from beamxp.jbeam_structure_seats import managed_slot_parts, mirrored_seat_parts
    from beamxp.optional_build import candidates, converted_parts, equipped_part

    handled_parts = converted_parts(core, context, conversion, slot_pair_plans)
    mirrored = {mesh for mesh, mode in object_modes.items() if mode == MODE_MIRROR}
    optional_display_meshes = None
    direct_lamp_tables = {}

    configurations = sorted(variant_targets.items())
    if generation_cache is not None:
        # 2026-11-09: Checkpoints retain the accumulated sharing state. A later
        # trim cannot adopt work computed against a different earlier prefix.
        configurations = generation_cache.configurations(variant_targets, {
            "cloned_bodies": cloned_bodies, "cloned_part_ids": cloned_part_ids,
            "clone_identities": clone_identities, "selected_clone_ids": selected_clone_ids,
            "selected_clone_uses": selected_clone_uses, "pending_configs": pending_configs,
            "structure_reports": structure_reports, "baked_shared_specs": baked_shared_specs,
            "exhaust_generated_daes": exhaust_generated_daes,
        })
    for config_name, target_hand in configurations:
        check()
        variant = context.variants[config_name]
        pc = load_context_pc(context, variant.pc_path)
        slot_plan = slot_pair_plans.get(config_name)
        selected = selected_parts_for_config(context, config_name)
        instances_by_part = {}
        for instance in selected_part_instances(selected):
            instances_by_part.setdefault(instance["part_id"], instance)
        layout = overlay_offsets(core, context, selected, object_modes) if len(mirrored) >= 2 else {}
        from beamxp.h_pattern import axes_for_selection
        h_pattern_axes = axes_for_selection(core, context, selected)
        selected_node_positions = selected_node_positions_for_config(context, config_name)
        prop_node_positions = dict(context.node_positions)
        prop_node_positions.update(selected_node_positions)
        selected_by_slot = selected.get("selected_by_slot", {})
        slot_updates: dict[str, str] = {}
        main_update: str | None = None
        suffix = suffix_for_hand(target_hand)
        selected_part_ids = {str(part_id) for part_id in selected["parts"]}
        from beamxp import hand_drive_core as core
        from beamxp.exhaust.service import write_report as write_exhaust_report
        from beamxp.prepared_support import prepare_support

        authored_parts, exhaust_plan, seat_bodies = prepare_support(
            core, context, conversion, config_name, inputs=structure_inputs, selected=selected,
        )
        exhaust_parts = exhaust_plan.structure.required_parts if exhaust_plan else set()
        if exhaust_parts & authored_parts:
            raise ValueError("Exhaust rerouting overlaps a part handled by Equivalent Parts")
        if exhaust_plan:
            exhaust_dae = exhaust_plan.export(output_vehicle_dir)
            if exhaust_generated_daes is not None:
                exhaust_generated_daes.extend(exhaust_dae if isinstance(exhaust_dae, list) else [exhaust_dae])
            write_exhaust_report(exhaust_plan, output_vehicle_dir, config_name)
        structure_plan = None
        prepared_structure = None
        # 2026-11-03: Occupant-bearing Swap Mesh pairs carry the complete seat
        # mechanism, independently of the optional physical-structure pass.
        if jbeam_fixes_enabled(conversion):
            # 2026-11-07: Finalize the same source graph and completed physical
            # edits prepared in the background for this exact conversion.
            from beamxp.jbeam_preparation import prepare_config_structure
            from beamxp.jbeam_tolerance_search import report_minimums
            prepared_structure = prepare_config_structure(
                core, context, conversion, config_name, inputs=structure_inputs, selected=selected,
                authored_parts=authored_parts, exhaust_plan=exhaust_plan, seat_bodies=seat_bodies,
            )
            structure_plan = prepared_structure.plan
            structure_reports[config_name] = structure_plan.report()
            minimums = report_minimums(core, context, config_name, selected, prepared_structure, check)
            if minimums:
                structure_reports[config_name]["minimumTolerancePercent"] = minimums
            # 2026-10-25: the concerns report groups visual-only meshes by the
            # transform the user chose, so an unintended one stands out.
            structure_reports[config_name]["meshModes"] = {
                mesh: object_modes[mesh]
                for decision in structure_plan.decisions for mesh in decision.get("meshes", [])
                if mesh in object_modes
            }
        # Built once for the whole trim: a trigger names a control, not the part
        # it happens to be filed under, so attribution has to see every mesh the
        # config selected rather than only the declaring part's.
        config_trigger_owners = trigger_owners_for_config(
            context,
            selected,
            object_modes,
            translate_magnitudes,
            target_hand,
            prop_node_positions,
            translation_offsets=additional_translations(conversion, object_modes),
        )
        optional_parts = candidates(
            core, context, selected, object_modes, authored_parts, check, handled_parts=handled_parts,
            relocated_parts={str(row.get('partId') or '') for row in slot_pair_plan_relocations(slot_plan)})
        if optional_parts and optional_display_meshes is None and len(mirrored) >= 2:
            optional_display_meshes = mirrored.intersection(possible_webview_meshes(core, context))
        swap_cache = {}
        control_features = {}
        control_clones = []
        mesh_edited_seats = set(structure_plan.carried_seats) if structure_plan is not None else set()
        if mirrored:
            managed = authored_parts | exhaust_parts | seat_bodies.keys() | managed_slot_parts(core, selected, (slot_plan,))
            mesh_edited_seats.update(mirrored_seat_parts(core, context, selected, mirrored, managed))
        dipped_beams = direct_dipped_beam_plan(
            core, context, selected, selected_node_positions, authored_parts, direct_lamp_tables)
        generated_parts_for_source = _generated_clone_plan(
            context,
            selected,
            target_hand,
            config_name,
            object_modes,
            node_mirror_map,
            authored_parts,
            prop_node_positions,
            config_trigger_owners,
            conversion,
            (structure_plan.required_parts if structure_plan is not None else set())
            | exhaust_parts | seat_bodies.keys() | dipped_beams.keys(),
            swapped_seat_parts=seat_bodies,
            carried_seat_parts=mesh_edited_seats,
            optional_parts=optional_parts, swap_cache=swap_cache,
            display_layout_meshes=layout.keys(), optional_display_meshes=optional_display_meshes or (),
        )
        if structure_plan is not None:
            structure_reports[config_name]["generatedParts"] = generated_parts_for_source

        # 2026-10-21: Equivalent Parts never cancels a Swap Mesh. A part the
        # plan fits is authored for its side, so it skips the generated pass --
        # but its Swap Mesh is how that side's geometry is made, so a placed
        # part carrying one is cloned under its Swap Mesh alone.
        placed_selection = (_slot_plan_selection(context, config_name, slot_plan)
                            if slot_plan and slot_plan.get("selections") else None)
        placed_slots = slot_plan_placed_parts(context, config_name, slot_plan, resolved=placed_selection)
        placed_instances = {}
        for instance in (selected_part_instances(placed_selection) if placed_slots else ()):
            if instance["slot_id"] in placed_slots.get(instance["part_id"], ()):
                placed_instances.setdefault(instance["part_id"], instance)
        placed_modes = placed_swap_mesh_modes(object_modes)
        placed_clones: dict[str, str] = {}
        for part_id in sorted(placed_slots):
            part_meshes = part_mesh_names_for_context(context, part_id)
            if not part_meshes & placed_modes.keys():
                continue
            placed_id = generated_variant_part_name(part_id, target_hand, config_name)
            # Generated ids are shared by every trim cloning the part, so a part
            # some other transform also touches would be a different body.
            if any(object_modes.get(mesh, MODE_MIRROR_STRUCTURAL) != MODE_MIRROR_STRUCTURAL for mesh in part_meshes):
                placed_id = f"{placed_id}__swap"
            if pose := placed_instances.get(part_id, {}).get("flexbody_options"):
                placed_id += "_pose_" + hashlib.sha256(pose.encode()).hexdigest()[:12]
            placed_clones[part_id] = placed_id

        trim_mirror_rows = mirror_rows_for_parts(context, selected_part_ids)
        plan_node_positions = (
            {**prop_node_positions, **selected_node_positions_for_parts(
                placed_selection, context.jbeam_texts, context.part_body_index)}
            if placed_clones else prop_node_positions
        )

        # A part the trim already selects, and the plan left alone, converts as
        # it always has; anything else the plan brings in converts as placed.
        placed_tasks = {
            part_id
            for part_id in placed_clones
            if part_id in authored_parts or part_id not in selected_part_ids
        }
        # 2026-10-25: placed parts first. The generated pass also walks slot
        # defaults the trim does not select, and the Percheron's left door
        # defaults to the very mirror Equivalent Parts places there; cloned
        # first under the same id, that copy measured its planes from the
        # trim's left basic mirror nodes and the placed clone was skipped.
        clone_tasks = [(part_id, True) for part_id in sorted(placed_tasks)] + [
            (part_id, False)
            for part_id in sorted(selected_part_ids | set(generated_parts_for_source))
            if part_id not in authored_parts or part_id in optional_parts
        ]
        for source_part_id, placed in clone_tasks:
            check()
            active_part = source_part_id in selected_part_ids and source_part_id not in optional_parts
            found = part_body_for_context(context, str(source_part_id))
            if found is None:
                continue
            part_body, _filename = found
            if (str(source_part_id) not in seat_bodies
                    and str(source_part_id) not in mesh_edited_seats
                    and _generated_clone_excluded(str(source_part_id), part_body, node_mirror_map)):
                continue
            part_modes = placed_modes if placed else object_modes
            bench = (structure_plan.bench_slots_by_mesh.get(source_part_id)
                     if structure_plan is not None and active_part and not placed else None)
            if bench:
                # 2026-12-10: A bench sharing the new doorway can be just
                # one row of a passenger interior. Only clone its verified art.
                part_modes = {mesh: part_modes[mesh] for mesh in bench if mesh in part_modes}
            part_exhaust = exhaust_plan if exhaust_plan and not placed and str(source_part_id) in exhaust_parts else None
            if part_exhaust:
                from beamxp.exhaust.pipes import plans as pipe_plans
                pipe_meshes = {p.mesh for p in pipe_plans(part_exhaust)}
                part_modes = {mesh: mode for mesh, mode in part_modes.items() if mesh not in pipe_meshes}
            # A placed part sits on its own nodes, not the trim part's it replaced.
            part_node_positions = plan_node_positions if placed else prop_node_positions
            # 2026-10-29: The physical plan covers this trim's selected parts.
            # Optional clones can share node names with an inactive sibling;
            # applying the plan there compensates frames that do not exist.
            part_structure = structure_plan if not placed and active_part else None
            part_meshes = part_mesh_names_for_context(context, str(source_part_id))
            mesh_hits = sorted(mesh for mesh in part_meshes if mesh in part_modes)
            new_part_id = (
                placed_clones[str(source_part_id)]
                if placed
                else generated_parts_for_source.get(str(source_part_id))
            )
            if not new_part_id:
                continue

            if str(source_part_id) in placed_clones and (
                placed or str(source_part_id) not in placed_tasks
            ):
                for slot_type in placed_slots[str(source_part_id)]:
                    slot_updates[slot_type] = new_part_id
                    slot_updates[f"{slot_type}{suffix}"] = new_part_id
            if not placed and active_part and str(source_part_id) == selected["main_part"]:
                main_update = new_part_id
            if not placed and active_part:
                selected_slot_types = []
                if isinstance(selected_by_slot, dict):
                    selected_slot_types = [
                        str(slot_type)
                        for slot_type, part_id in selected_by_slot.items()
                        if slot_type != "main" and str(part_id) == str(source_part_id)
                    ]
                slot_types = selected_slot_types or transform_helpers.extract_part_slot_types(part_body)
                for slot_type in slot_types:
                    slot_updates[slot_type] = new_part_id
                    slot_updates[f"{slot_type}{suffix}"] = new_part_id

            if placed or active_part:
                selected_clone_ids.add(new_part_id)
                selected_clone_uses.setdefault(new_part_id, set()).add(config_name)
            if new_part_id in cloned_part_ids:
                continue
            cloned_part_ids.add(new_part_id)
            clone_identities[new_part_id] = (str(source_part_id), target_hand)

            # 2026-11-19: Empty optional slots supply nodeMove/nodeRotate and
            # reference frames only when equipped. Resolve that installation
            # before computing any placement for this new shared clone.
            optional_fit = not placed and str(source_part_id) in optional_parts and bool(mesh_hits)
            part_selection = placed_selection if placed else selected
            part_instance = (placed_instances if placed else instances_by_part).get(source_part_id, {})
            inherited_options = part_instance_options(part_instance)
            part_h_pattern_axes = h_pattern_axes
            part_layout = layout if active_part and not placed else {}
            if optional_fit:
                inherited_options, fitted_nodes, part_selection, part_instance = equipped_part(
                    core, context, config_name, str(source_part_id), check, include_instance=True)
                part_node_positions = {**context.node_positions, **fitted_nodes}
                part_h_pattern_axes = axes_for_selection(core, context, part_selection)
                if optional_display_meshes and not optional_display_meshes.isdisjoint(mesh_hits):
                    part_layout = overlay_offsets(core, context, part_selection, part_modes)

            mesh_map = {}
            for mesh in mesh_hits:
                source_mesh = structural_sources.get(mesh, mesh)
                source_obj = context.objects.get(source_mesh)
                original = getattr(context, "_instance_mesh_sources", {}).get(mesh)
                if original and part_modes[mesh] == MODE_SKIP:
                    mesh_map[mesh] = original
                else:
                    mesh_map[mesh] = f"{mesh}{suffix}" if source_obj is not None and source_obj.dae_path else mesh
            if part_exhaust:
                for pipe in pipe_plans(part_exhaust):
                    if pipe.mesh in part_meshes:
                        mesh_map[pipe.mesh] = pipe.node
            def mesh_nudge(mesh: str) -> float:
                """The Move X a reflecting mesh carries, as a world-space x delta.

                Zero for anything the user left blank, and for Swap Mesh and
                Replace Source, which are not in the map at all.
                """
                return signed_delta_for_target(target_hand, translate_magnitudes.get(mesh, 0.0))

            flexbody_row_transforms: dict[str, tuple[str, float]] = {}
            # 2026-11-04: The Inactive view exposes disable-gated rows. Their
            # section is authoritative even when no supplied trim renders them.
            declared_props = {prop_row_mesh(row) for row in iter_active_top_level_rows(
                part_named_array_for_context(context, str(source_part_id), "props") or "[]")}
            declared_flex = {flexbody_row_mesh(row) for row in iter_active_top_level_rows(
                part_named_array_for_context(context, str(source_part_id), "flexbodies") or "[]")}
            for mesh in mesh_hits:
                if part_modes.get(mesh) == MODE_TRANSLATE and mesh in translated_flexbody_meshes | declared_flex:
                    flexbody_row_transforms[mesh] = ("translate", mesh_nudge(mesh))
                elif part_modes.get(mesh) == MODE_MIRROR_POSITION and mesh in mirror_position_flexbody_meshes:
                    flexbody_row_transforms[mesh] = ("mirrorPosition", mesh_nudge(mesh))
                # Mirrored flexbodies must carry the mirror in the jbeam
                # pos/rot: the engine drops the DAE node translation, so a
                # side-swap baked into the copy's node matrix never reaches
                # the screen.
                elif part_modes.get(mesh) == MODE_MIRROR:
                    flexbody_row_transforms[mesh] = ("mirror", mesh_nudge(mesh))
                elif part_modes.get(mesh) in {MODE_MIRROR_STRUCTURAL, MODE_REPLACE_SOURCE}:
                    flexbody_row_transforms[mesh] = ("mirror", 0.0)
            mirror_plane_sources = mirror_plane_sources_for_meshes(
                mesh_hits, part_modes, trim_mirror_rows, structural_sources,
                part_node_positions,
            )
            # An indicator repeater is a lamp inside a lens. Swap the lens for
            # the other side's and the lamp has to travel with it, or it goes
            # on shining out of a casing that is no longer there.
            part_light_placements = swapped_light_slot_placements(
                context,
                part_body,
                part_modes,
                structural_sources,
            )
            # A swapped mirror's toe-in can live in its mount's beam pre-load
            # rather than its mirrors row, and that has to travel with the glass.
            part_beam_options = swapped_beam_options(
                context,
                part_body,
                part_modes,
                structural_sources,
            )
            prop_row_transforms: dict[str, tuple[str, float]] = {}
            for mesh in mesh_hits:
                if part_modes.get(mesh) == MODE_TRANSLATE and mesh in translated_prop_meshes | declared_props:
                    prop_row_transforms[mesh] = ("translate", mesh_nudge(mesh))
                elif part_modes.get(mesh) == MODE_MIRROR_POSITION and mesh in mirror_position_prop_meshes:
                    prop_row_transforms[mesh] = ("mirrorPosition", mesh_nudge(mesh))
                elif part_modes.get(mesh) == MODE_MIRROR and mesh in mirrored_prop_meshes | declared_props:
                    prop_row_transforms[mesh] = ("mirror", mesh_nudge(mesh))
            # config_name: these positions are written into ONE trim's jbeam,
            # so they must be that trim's, not the cross-trim representative.
            prop_globals = {
                mesh: target_object_position(context, mesh, mesh_nudge(mesh), config_name)
                for mesh in mesh_hits
                if mesh in translated_prop_meshes and part_modes.get(mesh) == MODE_TRANSLATE
            }
            prop_globals.update(
                {
                    mesh: _nudged(mirrored_object_position(context, mesh, config_name), mesh_nudge(mesh))
                    for mesh in mesh_hits
                    if mesh in mirrored_prop_meshes and part_modes.get(mesh) == MODE_MIRROR
                }
            )
            prop_globals.update(
                {
                    mesh: mirrored_object_position(
                        context, structural_sources[mesh], config_name
                    )
                    for mesh in mesh_hits
                    if mesh in structural_prop_meshes
                    and part_modes.get(mesh) in {MODE_MIRROR_STRUCTURAL, MODE_REPLACE_SOURCE}
                    and mesh in structural_sources
                }
            )
            if optional_fit:
                # 2026-11-19: Cross-config prop centres omit this accessory.
                # The fitted row/frame above is the authoritative placement.
                prop_globals = {}
            shared_bake = SharedBakeContext(
                context=context,
                config_name=config_name,
                target_hand=target_hand,
                source_part_id=str(source_part_id),
                object_modes=part_modes,
                structural_sources=structural_sources,
                translate_magnitudes=translate_magnitudes,
                baked_specs=baked_shared_specs,
                translation_offsets=additional_translations(conversion, part_modes),
                display_offsets={mesh: part_layout[mesh][1] for mesh in mesh_hits if mesh in part_layout},
            )
            # Interaction triggers follow the geometry they label -- a
            # translated indicator stalk slides its trigger across rather than
            # reflecting it. The precise signals come from the whole trim,
            # because that geometry is routinely in another part; the enclosing
            # bounds stay this part's own.
            part_trigger_owners = trigger_owners_for_part(
                context,
                part_body,
                part_modes,
                translate_magnitudes,
                target_hand,
                part_node_positions,
                inherited_options,
                translation_offsets=additional_translations(conversion, part_modes),
            )
            trigger_owners = (
                trigger_owners_with_local_bounds(config_trigger_owners, part_trigger_owners)
                if active_part
                else part_trigger_owners
            )
            # The Triggers table overrides all of the above for the rows the
            # user has answered.
            # 2026-11-26: Follow resolves host meshes and variables in the
            # same fitted slot tree that supplied the trigger's node frame.
            part_trigger_follows = trigger_modes_for_part(
                conversion,
                context,
                part_body,
                part_node_positions,
                target_hand, selected=part_selection,
                swap_cache=swap_cache if part_selection is selected and part_node_positions is prop_node_positions else None,
            )
            part_variables = {}
            if part_trigger_follows or shared_bake.display_offsets:
                part_variables = part_instance_variable_scope(part_selection, part_instance)

            # 2026-10-20: Physical edits address authored table rows. Apply
            # before cloning can insert synthetic trigger-frame rows; visual
            # decisions above still use the original geometry and references.
            physical_body = (
                prepared_structure.rewrite(str(source_part_id), part_body)
                if part_structure is not None else part_body
            )
            if str(source_part_id) in seat_bodies:
                physical_body = seat_bodies[str(source_part_id)]
                # 2026-11-03: The replacement already contains the source's
                # complete force laws; the mirror-only preload patch must not
                # rewrite it using the former destination's beam endpoints.
                part_beam_options = {}
            if part_exhaust:
                physical_body = part_exhaust.structure.rewrite(str(source_part_id), physical_body)
                if getattr(part_exhaust, 'prepared_structure', None) is not None:
                    # 2026-11-15: Nonrigid pipe nodes retain the authored force
                    # laws; mirror-only preload compensation is inapplicable.
                    part_beam_options = {}
            from beamxp.component_meshes import rewrite_component_meshes
            physical_body = rewrite_component_meshes(context, str(source_part_id), physical_body, mesh_map)
            cloned_body = clone_part_for_target(
                    physical_body,
                    str(source_part_id),
                    target_hand,
                    new_part_id,
                    mesh_map,
                    flexbody_row_transforms,
                    prop_globals,
                    prop_row_transforms,
                    part_node_positions,
                    node_mirror_map,
                    inherited_options,
                    shared_bake,
                    context.mesh_pivots,
                    generated_parts_for_source,
                    trigger_owners,
                    mirror_plane_sources,
                    part_trigger_follows,
                    part_light_placements,
                    light_pattern_bulb_slot_types(context),
                    part_beam_options,
                    set(part_structure.positions if part_structure is not None else ()) |
                    set(part_exhaust.structure.positions if part_exhaust else ()),
                    trigger_variables=part_variables,
                    h_pattern_axes=part_h_pattern_axes,
                    flexbody_options=part_instance.get("flexbody_options"),
                    lamp_selection=part_selection if optional_fit or placed else None,
                    dipped_beam_aim=dipped_beams.get(source_part_id) if active_part and not placed else None,
                )
            from beamxp.mirror_controls import follow_reflected_glass, reflected_part_side, set_part_side
            reflected_meshes = {mesh for mesh in mesh_hits if part_modes.get(mesh) == MODE_MIRROR}
            cloned_body = follow_reflected_glass(
                core, cloned_body, part_body, mesh_map,
                reflected_meshes, part_node_positions)
            cloned_body = set_part_side(cloned_body, reflected_part_side(
                core, part_meshes, reflected_meshes, trim_mirror_rows, part_node_positions,
                {mesh: mesh_nudge(mesh) for mesh in reflected_meshes}))
            if part_structure is not None and part_structure.positions:
                from beamxp.jbeam_structure_cameras import preserve_cameras
                cloned_body = preserve_cameras(cloned_body, [
                    camera for decision in part_structure.decisions if decision['status'] == 'fixed'
                    for camera in decision.get('attachments', {}).get('onboardCameras', [])
                    if camera['part'] == str(source_part_id)])
                if part_structure.carried_seats:
                    from beamxp.jbeam_structure_seats import preserve_driver_roles
                    cloned_body = preserve_driver_roles(
                        core, cloned_body, part_body, str(source_part_id), selected,
                        part_structure.carried_seats - part_structure.bench_slots_by_mesh.keys(), target_hand)
                if part_structure.carried_occupants or source_part_id in part_structure.carried_seats:
                    from beamxp.jbeam_structure_occupants import finalize_slots
                    cloned_body = finalize_slots(
                        cloned_body, str(source_part_id), part_structure.carried_occupants, mesh_map, part_body, target_hand,
                        bench_slots={slot for slots in (bench or {}).values() for slot in slots},
                        seat_edits=part_structure.edits if source_part_id in part_structure.carried_seats else ())
                from beamxp.jbeam_structure_visuals import preserve_structure_visuals
                cloned_body = preserve_structure_visuals(
                    core, cloned_body, prop_node_positions,
                    {**prop_node_positions, **part_structure.positions}, inherited_options,
                    next((part_instance_variable_scope(selected, instance)
                          for instance in selected_part_instances(selected)
                          if str(instance.get("part_id")) == str(source_part_id)), {}),
                    source_body=part_body,
                    frame_mappings=[item for decision in part_structure.decisions if decision["status"] == "fixed"
                                    for item in decision.get("attachments", {}).get("triggerFrames", [])],
                    frame_part=str(source_part_id),
                    slider_frames={tuple(item["frame"]): item["axisWeight"] for decision in part_structure.decisions
                                   if decision["status"] == "fixed"
                                   and (item := decision.get("attachments", {}).get("sliderTravel"))
                                   and item["part"] == str(source_part_id)},
                )
            if not placed and (active_part or optional_fit) and part_trigger_follows and 'triggerEventLinks' in cloned_body:
                from beamxp.trigger_action_poses import collect

                features = control_features if part_selection is selected else {}
                if collect(core, context, part_selection, conversion, str(source_part_id), cloned_body,
                           part_trigger_follows, part_node_positions, part_structure.positions if part_structure else {},
                           target_hand, features, swap_cache=swap_cache if part_selection is selected else None):
                    control_clones.append((len(cloned_bodies), str(source_part_id), part_selection, features))
            cloned_bodies.append(cloned_body)

        relocated_origins = {}
        for relocation in slot_pair_plan_relocations(slot_plan):
            check()
            source_part_id = str(relocation.get("partId") or "")
            target_slot = str(relocation.get("slotId") or "")
            new_part_id = relocated_part_name(source_part_id, target_hand, target_slot)
            source_instance = instances_by_part.get(source_part_id, {})
            pose = source_instance.get("flexbody_options")
            if pose:
                new_part_id += "_pose_" + hashlib.sha256(pose.encode()).hexdigest()[:12]
            relocated_origins[new_part_id] = source_part_id
            slot_updates[target_slot] = new_part_id
            if new_part_id in cloned_part_ids or relocation_context is None:
                continue
            body = _relocation_clone_body(
                context,
                config_name,
                target_hand,
                relocation,
                new_part_id,
                object_modes,
                node_mirror_map,
                prop_node_positions,
                part_instance_options(source_instance),
                baked_shared_specs,
                relocation_context,
                structural_sources,
                flexbody_options=pose,
            )
            if body is not None:
                cloned_part_ids.add(new_part_id)
                cloned_bodies.append(body)

        if slot_plan is not None:
            apply_hand_authored_group(pc, slot_plan)
        if main_update:
            pc["mainPartName"] = main_update
        parts = dict(pc.get("parts", {}))
        parts = carry_answers_to_renamed_slots(
            parts, cloned_bodies, suffix, slot_updates
        )
        parts.update(slot_updates)
        pc["parts"] = parts
        apply_replace_source_slot_updates(context, conversion, selected, pc, target_hand)
        # 2026-12-02: A reflected panel's buttons may be declared by different
        # fitted parts. Finish the slot choices and poses before binding actions.
        if control_clones:
            from beamxp.trigger_action_outputs import FittedMirrorMeshes, write_definitions
            from beamxp.trigger_action_remap import retarget_part_links

            definitions = {}
            for index, part, selection, features in control_clones:
                check()
                if 'mirror_meshes' not in features:
                    features['mirror_meshes'] = FittedMirrorMeshes(
                        core, context, selection, pc, control_part_index, clone_identities, relocated_origins)
                    features['action_definitions'] = definitions
                cloned_bodies[index] = retarget_part_links(
                    core, context, selection, conversion, cloned_bodies[index], features, source_part=part)
            write_definitions(output_vehicle_dir, definitions)
        pending_configs.append((variant, config_name, target_hand, pc))

    # 2026-10-23: Plan per trim, but publish one counterpart per source part.
    # Actually selected uses determine its physics; inactive default branches
    # refer to that same part instead of manufacturing extra picker options.
    from beamxp.generated_part_sharing import replace_references, share_equivalent_parts
    check()
    counterpart_names = {identity: generated_part_name(*identity)
                         for identity in set(clone_identities.values())}
    for index, body in enumerate(cloned_bodies):
        identity = clone_identities.get(clone_body_part_id(body))
        if identity is None:
            continue
        target_hand = identity[1]
        child_map = {source: name for (source, hand), name in counterpart_names.items()
                     if hand == target_hand}
        # 2026-10-23: A child converted in another trim still has one shared
        # counterpart. Normalize stock defaults as well as scoped clone IDs.
        for section, column, child_suffix in (("slots", 1, None),
                                               ("slots2", 3, suffix_for_hand(target_hand))):
            body = transform_helpers.replace_array_region(
                body, section,
                lambda text, column=column, child_suffix=child_suffix, child_map=child_map:
                    rewrite_child_slot_defaults(text, child_map, column, child_suffix),
            )
        cloned_bodies[index] = body
    configuration_variables: dict[str, dict] = {}
    from beamxp.trigger_highlights import retarget_swapped_highlights
    linked_bakes = retarget_swapped_highlights(core, cloned_bodies, clone_identities, selected_clone_uses, baked_shared_specs)
    cloned_bodies, part_aliases = share_equivalent_parts(
        cloned_bodies, clone_identities, baked_shared_specs,
        selected_ids=selected_clone_ids,
        counterpart_names=counterpart_names,
        selected_uses=selected_clone_uses,
        configuration_variables=configuration_variables,
        linked_bakes=linked_bakes,
    )
    for report in structure_reports.values():
        report["generatedParts"] = replace_references(report["generatedParts"], part_aliases)
    family_configs = []
    if getattr(context, "_instance_part_sources", None):
        from beamxp.instance_transforms import retain_mount_choices
        mount_index = {**context.part_body_index,
                       **{clone_body_part_id(body): (body, "generated.jbeam") for body in cloned_bodies}}
    for variant, config_name, target_hand, pc in pending_configs:
        check()
        if config_name in configuration_variables:
            pc["vars"] = {**pc.get("vars", {}), **configuration_variables[config_name]}
        # 2026-10-23: Preserve explicit choices (including empty and relocated
        # parts) when another trim's conversion caused a shared slot to rename.
        pc["parts"] = carry_answers_to_renamed_slots(
            pc.get("parts", {}), cloned_bodies, suffix_for_hand(target_hand), {},
        )
        pc = replace_references(pc, part_aliases)
        if getattr(context, "_instance_part_sources", None):
            pc = retain_mount_choices(core, context, config_name, target_hand, pc, mount_index, counterpart_names)
        family_configs.append((config_name, target_hand, pc))
    # 2026-11-21: Native slot compatibility binds dependent choices to one
    # conversion parent, including mechanical branches outside the interior.
    from beamxp import hand_drive_core as core
    from beamxp.conversion_family import publish as publish_conversion_family
    cloned_bodies, family_pcs, family_report = publish_conversion_family(
        core, context, cloned_bodies,
        {part_aliases.get(part, part): identity for part, identity in clone_identities.items()},
        family_configs, check=check,
    )
    for (variant, config_name, target_hand, _pc), (_name, _hand, pc) in zip(pending_configs, family_configs):
        check()
        generated_configs.append(write_converted_config(
            context, output_vehicle_dir, variant, config_name, target_hand,
            family_pcs.get(config_name, pc),
        ))
    if family_report:
        write_text_file(output_vehicle_dir / "jbeam" / "conversion_family.report.json",
                        json.dumps(family_report, indent=2), encoding="utf-8")

    if cloned_bodies:
        jbeam_dir = output_vehicle_dir / "jbeam"
        jbeam_dir.mkdir(parents=True, exist_ok=True)
        # Cloning is textual, so a malformed number in the source part comes
        # along for the ride -- and every generated part shares this one file,
        # which BeamNG discards whole on a decode error (io.lua
        # `_parseFileIntoCache`). Repairing per body keeps the note pinned to
        # the part it came from. See `repair_invalid_numbers` for why 0.
        repaired_bodies: list[str] = []
        repair_notes: list[str] = []
        for body in cloned_bodies:
            body, notes = repair_invalid_numbers(body)
            repaired_bodies.append(body)
            repair_notes.extend(f"{clone_body_part_id(body)} {note}" for note in notes)
        header = [
            "{",
            "// Generated visual hand-drive conversion parts.",
            f"// Source: {context.source_zip.name}",
            *(f"// Repaired malformed number in source: {note}" for note in repair_notes),
        ]
        contents = "\n".join(header) + "\n" + ",".join(repaired_bodies) + "\n}\n"
        from beamxp.jbeam_slot_schema import validate_slot_tables
        validate_slot_tables(contents)
        write_text_file(jbeam_dir / "handdrive_visual_conversion.jbeam", contents, encoding="utf-8")
        if part_aliases:
            # 2026-10-23: Removed equivalent parts no longer need their private
            # DAE copies or texture-correction jobs.
            wanted_meshes = meshes_the_generated_jbeam_asks_for(output_vehicle_dir)
            baked_shared_specs[:] = [spec for spec in baked_shared_specs
                                     if spec.output_mesh in wanted_meshes]
    if structure_reports:
        write_text_file(
            output_vehicle_dir / "jbeam" / "structure_fixes.report.json",
            json.dumps({"experimental": True, "tolerancePercent": normalized_symmetry_tolerance_percent(
                conversion.get("structureSymmetryTolerancePercent")), "configs": structure_reports}, indent=2),
            encoding="utf-8",
        )
    check()
    return generated_configs


def write_original_plate_configs(
    context: VehicleContext,
    output_vehicle_dir: Path,
    conversion: dict[str, object],
    config_names: Iterable[str],
) -> list[str]:
    """Copy stock trims as new configs for the plates-only build path."""
    generated: list[str] = []
    output_vehicle_dir.mkdir(parents=True, exist_ok=True)
    for config_name in sorted(set(config_names)):
        variant = context.variants[config_name]
        pc = load_context_pc(context, variant.pc_path)
        output_config = original_plate_output_name(config_name)
        write_text_file(output_vehicle_dir / f"{output_config}.pc", encode_beamng_json(pc, indent=2), encoding="utf-8")

        info: dict[str, object] = {}
        if variant.info_path:
            try:
                info = load_context_info(context, variant.info_path)
            except Exception:
                info = {}
        existing_name = generated_info_display_name(info, variant, context.source_zip)
        plates_name = existing_name if existing_name.lower().endswith(" plates") else f"{existing_name} Plates"
        info["Configuration"] = plates_name
        info["Name"] = plates_name
        description = generated_info_description(info, context.source_zip)
        info["Description"] = f"{description} - BeamXP plate configuration" if description else "BeamXP plate configuration"
        info["Config Type"] = "Custom"
        info["Source"] = conversion_source_name(context)
        write_text_file(output_vehicle_dir / f"info_{output_config}.json", encode_beamng_json(info, indent=2), encoding="utf-8")
        write_stock_preview(context, output_vehicle_dir, config_name, output_config)
        generated.append(output_config)
    return generated


def variant_target_hand(
    context: VehicleContext,
    conversion: dict[str, object],
    config_name: str,
) -> str | None:
    variants = conversion.get("variants", {})
    settings = variants.get(config_name) if isinstance(variants, dict) else None
    if variant_build_mode(settings) not in {BUILD_CONVERTED, BUILD_BOTH}:
        return None
    return target_hand_for(effective_source_hand(context, conversion, config_name), ACTION_OPPOSITE)


def output_config_sources(
    context: VehicleContext,
    conversion: dict[str, object],
) -> dict[str, str]:
    plans, _skipped = selected_output_plans(context, conversion)
    return {str(plan["output"]): str(plan["source"]) for plan in plans}


def load_beamng_json_file(path: Path) -> dict[str, object]:
    return parse_beamng_json(path.read_text(encoding="utf-8", errors="replace"), label=str(path))


def prop_row_world_matrix(
    row: str,
    node_positions: dict[str, tuple[float, float, float]],
    pivot: tuple[float, float, float] | None,
    inherited_options: Iterable[str] = (),
    rotation_override: list[list[float]] | None = None,
    variables: dict[str, float] | None = None,
) -> list[list[float]] | None:
    """Affine map from DAE-world coordinates to vehicle space for a prop row
    at rest: W = T(anchor) * R * T(-pivot), per the engine model verified
    against in-game dumps.

    rotation_override supplies the resolved engine rest rotation (authored
    baseRotationGlobal or analytic engine model)."""
    anchor = prop_row_pivot_position(row, node_positions, pivot, inherited_options, variables)
    if anchor is None:
        return None
    anchor = prop_display_anchor(row, node_positions, anchor, variables)
    rotation = rotation_override
    if rotation is None:
        rotation = prop_row_global_rotation_matrix(row, node_positions)
    matrix = matrix4_with_rotation_translation(rotation, anchor)
    t = pivot or (0.0, 0.0, 0.0)
    return multiply_matrix(matrix, translation_matrix((-t[0], -t[1], -t[2])))


def preview_node_names(obj: DaeObject) -> list[str]:
    node_names = [obj.id]
    for alias in (obj.name, obj.id.strip("_ ")):
        if alias and alias not in node_names:
            node_names.append(alias)
    return node_names


def extract_preview_dae(zip_path: Path, dae_path: str, cache_dir: Path, *, cancel_check=None) -> Path:
    from beamxp.core.archive_extraction import extract_member
    from beamxp.core.files import dts_workspace_name

    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{Path(zip_path).stem}__{dae_path}")
    if not stem.lower().endswith(".dae"):
        stem += ".dae"
    if dae_path.lower().endswith(".dts"):
        stem = dts_workspace_name(zip_path, dae_path) + ".dae"
    target = cache_dir / stem
    return extract_member(zip_path, dae_path, target, cache_dir, check=cancel_check or (lambda: None))


def _skipped_preview_meshes(skipped, instances):
    # 2026-11-24: Alternative mountings share a mesh. Report an inactive
    # mounting as a skipped mesh only when no fitted instance displays it.
    displayed = {row['mesh'] for row in instances}
    return {mesh: reason for mesh, reason in skipped.items()
            if mesh not in displayed or not reason.startswith('inactive row (')}


def output_vehicle_preview_payload(
    context: VehicleContext,
    conversion: dict[str, object],
    output_name: str,
    output_root: Path,
    generated_daes: Iterable[Path],
    run_dir: Path,
) -> dict[str, object]:
    """Blender preview payload for one generated output config.

    This follows the validated build artifacts instead of re-simulating the
    conversion directly from the source vehicle: it reads the selected output
    ``.pc``, resolves that part tree against source + generated JBeam, and
    instances the exact mesh names referenced by those final rows.
    """
    output_sources = output_config_sources(context, conversion)
    config_name = output_sources.get(output_name)
    if config_name is None:
        raise RuntimeError(f"Unknown generated output config {output_name!r}")

    output_vehicle_dir = output_root / context.vehicle_path
    pc_path = output_vehicle_dir / f"{output_name}.pc"
    if not pc_path.exists():
        raise RuntimeError(f"Generated output config does not exist: {pc_path}")

    output_jbeam_texts: dict[str, str] = {}
    if output_vehicle_dir.exists():
        for path in sorted(output_vehicle_dir.rglob("*.jbeam")):
            output_jbeam_texts[str(path.relative_to(output_vehicle_dir)).replace("\\", "/")] = path.read_text(
                encoding="utf-8",
                errors="replace",
            )

    combined_jbeam_texts = dict(context.jbeam_texts)
    combined_jbeam_texts.update({f"generated/{name}": text for name, text in output_jbeam_texts.items()})
    combined_part_index = dict(context.part_body_index)
    combined_part_index.update(build_part_body_index(output_jbeam_texts))

    output_objects: dict[str, DaeObject] = {}
    output_pivots: dict[str, tuple[float, float, float]] = {}
    for dae_path in sorted((Path(path) for path in generated_daes), key=lambda item: str(item).lower()):
        if not dae_path.exists():
            continue
        for alias, obj in list_dae_objects_for_path(dae_path).items():
            output_objects.setdefault(alias, obj)
            output_pivots.setdefault(alias, (obj.x, obj.y, obj.z))

    dae_index: dict[tuple[str, str, str], int] = {}
    dae_entries: list[dict[str, object]] = []
    instances: list[dict[str, object]] = []
    skipped: dict[str, str] = {}
    used_output_paths = {str(Path(path)) for path in generated_daes}
    cache_dir = context.project_dir / "blender_preview" / "dae_cache"

    def dae_ref(obj: DaeObject) -> int:
        if obj.dae_source_zip is None:
            path = Path(obj.dae_path)
            key = ("file", str(path), "")
            entry = {"path": str(path), "dae_path": str(path)}
        else:
            zip_path = obj.dae_source_zip or context.source_zip
            key = ("zip", str(zip_path), obj.dae_path)
            entry = {
                "zip": str(zip_path),
                "dae_path": obj.dae_path,
                "path": str(extract_preview_dae(zip_path, obj.dae_path, cache_dir)),
            }
        index = dae_index.get(key)
        if index is None:
            index = len(dae_entries)
            dae_index[key] = index
            dae_entries.append(entry)
        return index

    selected = resolve_selected_parts(
        load_beamng_json_file(pc_path),
        combined_jbeam_texts,
        vehicle_id=context.source_vehicle_id,
        part_body_index=combined_part_index,
    )
    selected_nodes = selected_node_positions_for_parts(
        selected,
        combined_jbeam_texts,
        combined_part_index,
    )
    node_positions = build_node_position_index(combined_jbeam_texts)
    node_positions.update(selected_nodes)
    output_populated_groups = node_groups_for_selection(
        selected,
        lambda part_id, section: (
            lambda found: transform_helpers.extract_named_array(found[0], section)
            if found is not None
            else None
        )(find_part_body(part_id, combined_jbeam_texts, combined_part_index)),
    )
    rotation_counts: dict[str, int] = {}

    for part_instance in selected_part_instances(selected):
        part_id = str(part_instance.get("part_id") or "")
        instance_id = str(part_instance.get("instance_id") or "")
        slot_path = str(part_instance.get("slot_path") or "/")
        found = find_part_body(part_id, combined_jbeam_texts, combined_part_index)
        if found is None:
            skipped.setdefault(instance_id or part_id, "part body not found")
            continue
        part_body, _filename = found
        variables = part_instance_variable_scope(selected, part_instance)
        for kind, array_key in (("flex", "flexbodies"), ("prop", "props")):
            opts = part_instance_options(part_instance, array_key)
            array_text = transform_helpers.extract_named_array(part_body, array_key)
            if not array_text:
                continue
            for row in iter_resolved_rows(array_text, variables):
                mesh = flexbody_row_mesh(row) if kind == "flex" else prop_row_mesh(row)
                if not mesh or mesh in ("SPOTLIGHT", "POINTLIGHT"):
                    continue
                obj = output_objects.get(mesh) or context.objects.get(mesh)
                if obj is None or not obj.dae_path:
                    skipped.setdefault(mesh, "no DAE geometry indexed")
                    continue
                if kind == "prop" and not prop_row_nodes_present(row, selected_nodes):
                    skipped.setdefault(mesh, "inactive row (prop nodes not in this config)")
                    continue
                if kind == "flex" and not flexbody_row_is_bound(row, output_populated_groups):
                    skipped.setdefault(mesh, "inactive row (node group empty in this config)")
                    continue
                rotation_source = None
                if kind == "flex":
                    world = flexbody_row_source_matrix(row, opts, variables, source_object=obj)
                else:
                    pivot = output_pivots.get(mesh) or context.mesh_pivots.get(mesh)
                    rotation_override, rotation_source = prop_rest_rotation_override(row, node_positions)
                    rotation_counts[rotation_source] = rotation_counts.get(rotation_source, 0) + 1
                    world = prop_row_world_matrix(
                        row, node_positions, pivot, opts, rotation_override, variables
                    )
                if world is None:
                    skipped.setdefault(mesh, "placement unresolved (inactive row?)")
                    continue
                is_generated = obj.dae_source_zip is None and str(Path(obj.dae_path)) in used_output_paths
                instances.append(
                    {
                        "dae": dae_ref(obj),
                        "node": obj.id,
                        "node_names": preview_node_names(obj),
                        "mesh": mesh,
                        "part": part_id,
                        "part_instance": instance_id,
                        "slot_path": slot_path,
                        "kind": kind,
                        "mode": "output" if is_generated else MODE_SKIP,
                        "matrix": matrix4_flat(world),
                        "keep_node_translation": is_generated or obj.flexbody_bind_frames is not None
                        or (kind == "flex" and flexbody_row_needs_node_translation(context, mesh)),
                        **({"rotation_source": rotation_source} if rotation_source else {}),
                    }
                )

    return {
        "preview_kind": "generated_output",
        "vehicle_id": context.vehicle_id,
        "config_name": config_name,
        "output_name": output_name,
        "target_hand": None
        if output_name == original_plate_output_name(config_name)
        else variant_target_hand(context, conversion, config_name),
        "output_root": str(output_root),
        "dae_files": dae_entries,
        "instances": instances,
        "skipped_meshes": _skipped_preview_meshes(skipped, instances),
        "rotation_calibration": rotation_counts,
        "show_unchanged": True,
    }


def _changed_selected_slot_paths(
    source_selected: dict[str, object],
    target_selected: dict[str, object],
) -> set[str]:
    def selected_paths(selected_tree: dict[str, object]) -> dict[str, str]:
        selected_by_path = selected_tree.get("selected_by_path", {})
        if not isinstance(selected_by_path, dict):
            return {}
        return {
            str(path): str(part_id)
            for path, part_id in selected_by_path.items()
            if str(path) and str(part_id)
        }

    source_paths = selected_paths(source_selected)
    target_paths = selected_paths(target_selected)
    return {
        path
        for path, part_id in target_paths.items()
        if path != "/" and source_paths.get(path, "") != part_id
    }


def full_vehicle_preview_payload(
    context: VehicleContext,
    conversion: dict[str, object],
    config_name: str,
    run_dir: Path,
    extra_meshes: Iterable[str] = (),
    trigger_actions: dict[tuple, str] | None = None,
    cancel_check=None,
    provisional=None,
    extra_fitments=None,
    source_only=False,
    optional_placements=None,
    include_steering_columns=True,
) -> dict[str, object]:
    """Full-vehicle Blender preview of one config after conversion.

    Every flexbody/prop row of the resolved part tree gets a final world
    matrix computed with the same engine-verified functions the build uses;
    geometry is referenced from the ORIGINAL DAE files by node name, so the
    preview needs no build output and no generated meshes. Mirrored rows use
    negative-determinant matrices (fine for preview rendering).

    extra_meshes are object ids NOT used by this config that should still be
    included (the GUI passes selected-but-inactive parts so they can be shown
    temporarily); their instances carry \"extra\": True."""
    if config_name not in context.variants:
        raise RuntimeError(f"Unknown config {config_name!r}")
    from beamxp import hand_drive_core as core
    from beamxp.instance_transforms import display_instances, project
    context, conversion = project(core, context, conversion, cancel_check or (lambda: None))
    from beamxp.island_transforms import extra_names
    extra_meshes = extra_names(context, extra_meshes)
    from beamxp.structural_fallback import preview_recipe
    # 2026-11-19: First paint uses authored placement and the requested modes;
    # physical fallbacks, pipe reroutes and texture surgery refine it afterward.
    if source_only:
        provisional = {}
    if provisional is None:
        conversion, structural_fallbacks = preview_recipe(
            core, context, conversion, config_name, cancel_check or (lambda: None))
    else:
        from beamxp.preview_edit import recipe
        conversion, structural_fallbacks = recipe(conversion, provisional)
    target_hand = variant_target_hand(context, conversion, config_name)
    object_modes = active_part_modes(conversion)
    from beamxp import hand_drive_core as core
    from beamxp.prop_origin_repair import repairs, preview_shifts
    origin_shifts = preview_shifts(core, context, repairs(core, context, conversion))
    preview_pc, generated_plate_parts = plate_generator.preview_pc_with_plate_parts(
        context,
        conversion,
        config_name,
    )
    source_preview_pc = copy.deepcopy(preview_pc)
    preview_part_index = dict(context.part_body_index)
    preview_part_index.update(
        {
            part_id: (body, "bhdc_preview_licenseplates.jbeam")
            for part_id, body in generated_plate_parts.items()
        }
    )
    from beamxp.preview_source_cache import PreviewSourceAssembly
    source_assembly = PreviewSourceAssembly(core, context, preview_part_index)
    source_selected, source_selected_nodes = source_assembly.resolve(source_preview_pc)
    slot_plan = slot_pair_plans_for_variants(context, conversion, [config_name]).get(config_name)
    if slot_plan is not None:
        apply_hand_authored_group(preview_pc, slot_plan)
    selected, selected_nodes = (source_assembly.resolve(preview_pc) if preview_pc != source_preview_pc
                                else (source_selected, source_selected_nodes))
    node_positions = dict(context.node_positions)
    node_positions.update(selected_nodes)
    source_node_positions = dict(context.node_positions)
    source_node_positions.update(source_selected_nodes)
    mirror = mirror_x_matrix4()
    convertible = {
        MODE_TRANSLATE,
        MODE_MIRROR_POSITION,
        MODE_MIRROR,
        MODE_MIRROR_STRUCTURAL,
        MODE_REPLACE_SOURCE,
    }
    source_meshes = structural_mirror_sources(context, conversion, object_modes)
    reflected_swap_rows = swap_mesh_reflections(object_modes, source_meshes)
    rotation_counts: dict[str, int] = {}

    dae_index: dict[tuple[str, str], int] = {}
    dae_entries: list[dict[str, object]] = []
    instances: list[dict[str, object]] = []
    skipped: dict[str, str] = {}

    def dae_ref(obj: DaeObject) -> int:
        zip_path = obj.dae_source_zip or context.source_zip
        key = (str(zip_path), obj.dae_path)
        index = dae_index.get(key)
        if index is None:
            index = len(dae_entries)
            dae_index[key] = index
            dae_entries.append({"zip": str(zip_path), "dae_path": obj.dae_path})
        return index

    def source_matrix(mesh: str, world: list[list[float]], kind: str) -> list[list[float]]:
        # 2026-11-04: An origin repair corrects the source placement in both
        # views. Original layout keeps the source handedness, while the
        # converted view then applies the chosen Move/Mirror transform.
        if kind == "prop" and mesh in origin_shifts:
            return multiply_matrix(world, translation_matrix(origin_shifts[mesh]))
        return world

    def final_matrix(
        mesh: str,
        mode: str,
        world: list[list[float]],
        kind: str = "flex",
    ) -> list[list[float]]:
        world = source_matrix(mesh, world, kind)
        if target_hand is None or mode not in convertible:
            return world
        if mode == MODE_MIRROR_STRUCTURAL:
            return swapped_mesh_matrix(world, kind)
        # Signed against this trim's target hand, exactly as the build does it.
        # Zero for the modes that take no nudge, which leaves their matrices
        # identical to what they were before Move X reached them.
        delta = signed_delta_for_target(
            target_hand,
            part_translate_magnitude(context, conversion, mesh, mode),
        )
        correction = additional_translation(conversion, mesh, mode)
        if mode == MODE_TRANSLATE:
            return multiply_matrix(translation_matrix(add_offset((delta, 0.0, 0.0), correction)), world)
        if mode == MODE_MIRROR_POSITION:
            return multiply_matrix(translation_matrix(add_offset((-2.0 * world[0][3] + delta, 0.0, 0.0), correction)), world)
        if mode == MODE_REPLACE_SOURCE:
            # Replace Source renders another mesh where this row stands, and
            # the child-preview pass forces this mode onto rows that keep their
            # OWN geometry -- so there is nothing here to reflect.
            return world
        # 2026-12-02: Mirror reflects both the row pose and baked geometry.
        # P'*(S*M*S)*(S*g) = S*(P*M*g) in mesh_placement.baked_dae_matrix.
        return multiply_matrix(
            multiply_matrix(translation_matrix(add_offset((delta, 0.0, 0.0), correction)), mirror), world
        )

    def preview_part_array(part_id: str, array_key: str) -> str | None:
        body = generated_plate_parts.get(part_id)
        if body is not None:
            return transform_helpers.extract_named_array(body, array_key)
        return part_named_array_for_context(context, part_id, array_key)

    # A flexbody bound only to groups this trim leaves empty is ignored by the
    # engine, so it must not appear in the preview scene either -- the parts
    # table reads Active straight off the built scene.
    populated_groups = node_groups_for_selection(selected, preview_part_array)
    source_populated_groups = node_groups_for_selection(source_selected, preview_part_array)
    equivalent_changed_paths = _changed_selected_slot_paths(source_selected, selected)

    def equivalent_path_changed(slot_path: str) -> bool:
        if not slot_path:
            return False
        return any(
            slot_path == path or slot_path.startswith(path)
            for path in equivalent_changed_paths
        )

    def part_meshes(part_id: str) -> set[str]:
        found = part_body_for_context(context, part_id)
        if found is None:
            return set()
        return set(transform_helpers.extract_part_mesh_names(found[0]))

    def replacement_root_part(slot_id: str, source_mesh: str) -> str:
        slot_def = SlotDef(slot_id, "", allow_types=(slot_id,))
        for candidate_part, (candidate_body, _filename) in context.part_body_index.items():
            if source_mesh not in transform_helpers.extract_part_mesh_names(candidate_body):
                continue
            if part_fits_slot(transform_helpers.extract_part_slot_types(candidate_body), slot_def):
                return candidate_part
        return ""

    hand_token_re = re.compile(
        r"(?<![a-z0-9])(?:rhd|lhd|right[-_ ]*hand(?:[-_ ]*drive)?|"
        r"left[-_ ]*hand(?:[-_ ]*drive)?|jdm|ukdm|uk)(?![a-z0-9])",
        re.IGNORECASE,
    )

    def handless_identity(value: str) -> str:
        stripped = hand_token_re.sub(" ", value.lower())
        return re.sub(r"[^a-z0-9]+", "", stripped)

    def part_info_name(part_body: str) -> str:
        info = transform_helpers.extract_keyed_object(part_body, "information")
        if not info:
            return ""
        match = re.search(r'"name"\s*:\s*"((?:[^"\\]|\\.)*)"', info)
        return match.group(1) if match is not None else ""

    def part_hand_neutral(part_id: str, part_body: str) -> bool:
        label = f"{part_id} {part_info_name(part_body)}"
        return handless_identity(label) == re.sub(r"[^a-z0-9]+", "", label.lower())

    def paired_target_slot(source_slot: SlotDef, target_slots: list[SlotDef]) -> SlotDef | None:
        ranked: list[tuple[tuple[int, int, int], SlotDef]] = []
        source_identity = handless_identity(source_slot.slot_type)
        source_default = handless_identity(source_slot.default_part)
        for target_slot in target_slots:
            exact = source_slot.slot_type == target_slot.slot_type
            identity_match = bool(source_identity and source_identity == handless_identity(target_slot.slot_type))
            default_match = bool(source_default and source_default == handless_identity(target_slot.default_part))
            if exact or identity_match or default_match:
                ranked.append(((int(exact), int(identity_match), int(default_match)), target_slot))
        if not ranked:
            return None
        ranked.sort(key=lambda item: tuple(-score for score in item[0]) + (item[1].slot_type,))
        best = ranked[0][0]
        return ranked[0][1] if sum(score == best for score, _slot in ranked) == 1 else None

    def selected_child_part(slot_type: str, slot_path: str) -> str:
        selected_by_path = selected.get("selected_by_path", {})
        if isinstance(selected_by_path, dict) and selected_by_path.get(slot_path):
            return str(selected_by_path[slot_path])
        selected_by_slot = selected.get("selected_by_slot", {})
        if isinstance(selected_by_slot, dict) and selected_by_slot.get(slot_type):
            return str(selected_by_slot[slot_type])
        return ""

    def child_counterpart_part(source_part: str, target_slot: SlotDef) -> str:
        source_found = part_body_for_context(context, source_part)
        if source_found is None:
            return ""
        source_body = source_found[0]
        source_part_identity = handless_identity(source_part)
        source_name_identity = handless_identity(part_info_name(source_body))
        ranked: list[tuple[tuple[int, int], str]] = []
        for candidate_part, (candidate_body, _filename) in context.part_body_index.items():
            if candidate_part == source_part:
                continue
            if not part_fits_slot(transform_helpers.extract_part_slot_types(candidate_body), target_slot):
                continue
            part_match = bool(source_part_identity and source_part_identity == handless_identity(candidate_part))
            name_match = bool(source_name_identity and source_name_identity == handless_identity(part_info_name(candidate_body)))
            if part_match or name_match:
                ranked.append(((int(part_match), int(name_match)), candidate_part))
        if not ranked:
            return ""
        ranked.sort(key=lambda item: tuple(-score for score in item[0]) + (item[1],))
        best = ranked[0][0]
        return ranked[0][1] if sum(score == best for score, _part in ranked) == 1 else ""

    def mesh_map_for_parts(source_part: str, target_part: str) -> dict[str, str]:
        source_found = part_body_for_context(context, source_part)
        target_found = part_body_for_context(context, target_part)
        if source_found is None or target_found is None:
            return {}
        source_meshes = sorted(transform_helpers.extract_part_mesh_names(source_found[0]))
        target_meshes = sorted(transform_helpers.extract_part_mesh_names(target_found[0]))
        fallback_source = source_meshes[0] if source_meshes else ""
        target_by_identity: dict[str, list[str]] = {}
        for target_mesh in target_meshes:
            target_by_identity.setdefault(handless_identity(target_mesh), []).append(target_mesh)
        out: dict[str, str] = {}
        for source_mesh in source_meshes:
            matches = target_by_identity.get(handless_identity(source_mesh), [])
            if len(matches) == 1:
                out[matches[0]] = source_mesh
        if fallback_source:
            for target_mesh in target_meshes:
                out.setdefault(target_mesh, fallback_source)
        return out

    def apply_replacement_child_choices(
        child_parts: dict[object, object],
        replacement_row_meshes: dict[str, str],
        source_part: str,
        target_part: str,
        source_path: str,
        target_path: str,
        visited: set[tuple[str, str, str, str]],
    ) -> None:
        visit = (source_part, target_part, source_path, target_path)
        if visit in visited:
            return
        visited.add(visit)
        source_found = part_body_for_context(context, source_part)
        target_found = part_body_for_context(context, target_part)
        if source_found is None or target_found is None:
            return
        replacement_row_meshes.update(mesh_map_for_parts(source_part, target_part))
        source_slots = extract_slot_defs(source_found[0])
        target_slots = extract_slot_defs(target_found[0])
        for source_slot in source_slots:
            source_child_path = f"{source_path}{source_slot.slot_type}/"
            source_choice = selected_child_part(source_slot.slot_type, source_child_path)
            child_parts.pop(source_slot.slot_type, None)
            child_parts.pop(source_child_path, None)
            if not source_choice:
                continue
            target_slot = paired_target_slot(source_slot, target_slots)
            if target_slot is None:
                continue
            target_child_path = f"{target_path}{target_slot.slot_type}/"
            target_choice = ""
            source_choice_found = part_body_for_context(context, source_choice)
            if source_choice_found is not None:
                source_choice_body = source_choice_found[0]
                if (
                    part_fits_slot(transform_helpers.extract_part_slot_types(source_choice_body), target_slot)
                    and part_hand_neutral(source_choice, source_choice_body)
                ):
                    target_choice = source_choice
            if not target_choice:
                target_choice = child_counterpart_part(source_choice, target_slot)
            if not target_choice:
                target_choice = target_slot.default_part
            if not target_choice:
                continue
            child_parts[target_slot.slot_type] = target_choice
            child_parts[target_child_path] = target_choice
            apply_replacement_child_choices(
                child_parts,
                replacement_row_meshes,
                source_choice,
                target_choice,
                source_child_path,
                target_child_path,
                visited,
            )

    def selected_instance_for_mesh(mesh: str) -> dict[str, object] | None:
        for instance in selected_part_instances(selected):
            part_id = str(instance.get("part_id") or "")
            if mesh in part_meshes(part_id):
                return dict(instance)
        return None

    child_skip_paths: set[str] = set()
    child_preview_groups: list[
        tuple[
            dict[str, object],
            dict[str, tuple[float, float, float]],
            dict[str, tuple[float, float, float]],
            set[str],
            str,
            str,
            dict[str, str],
        ]
    ] = []
    child_preview_roots: set[str] = set()
    parts_config = conversion.get("parts", {})
    if isinstance(parts_config, dict):
        for mesh, mode in object_modes.items():
            settings = parts_config.get(mesh)
            if mode != MODE_REPLACE_SOURCE or not isinstance(settings, dict) or not settings.get("includeChildren"):
                continue
            source_mesh = str(settings.get("mirrorSource") or "")
            root = selected_instance_for_mesh(mesh)
            if root is None:
                continue
            root_path = str(root.get("slot_path") or "")
            root_slot = str(root.get("slot_id") or "")
            target_part = replacement_root_part(root_slot, source_mesh)
            if not root_path or not root_slot or not target_part:
                continue
            if root_path in child_preview_roots:
                continue
            child_preview_roots.add(root_path)
            child_skip_paths.add(root_path)
            child_pc = copy.deepcopy(preview_pc)
            child_parts = child_pc.setdefault("parts", {})
            if not isinstance(child_parts, dict):
                child_parts = {}
                child_pc["parts"] = child_parts
            root_found = part_body_for_context(context, str(root.get("part_id") or ""))
            if root_found is not None:
                for slot_def in extract_slot_defs(root_found[0]):
                    child_parts.pop(slot_def.slot_type, None)
            for key in list(child_parts):
                if str(key) != root_path and str(key).startswith(root_path):
                    child_parts.pop(key, None)
            child_parts[root_slot] = target_part
            child_parts[root_path] = target_part
            replacement_row_meshes: dict[str, str] = {}
            apply_replacement_child_choices(
                child_parts,
                replacement_row_meshes,
                str(root.get("part_id") or ""),
                target_part,
                root_path,
                root_path,
                set(),
            )
            child_selected, child_nodes = source_assembly.resolve(child_pc)
            child_node_positions = dict(context.node_positions)
            child_node_positions.update(child_nodes)
            child_populated_groups = node_groups_for_selection(child_selected, preview_part_array)
            child_preview_groups.append(
                (
                    child_selected,
                    child_nodes,
                    child_node_positions,
                    child_populated_groups,
                    root_path,
                    mesh,
                    replacement_row_meshes,
                )
            )

    def append_selected_instances(
        selected_tree: dict[str, object],
        selected_nodes_for_tree: dict[str, tuple[float, float, float]],
        node_positions_for_tree: dict[str, tuple[float, float, float]],
        populated_groups_for_tree: set[str],
        *,
        skip_child_roots: set[str] | None = None,
        only_child_root: str = "",
        force_mode: str | None = None,
        row_meshes: dict[str, str] | None = None,
        row_parent_mesh: str = "",
        relocated: bool = False,
        view: str = "",
        extra_targets: set[str] | None = None,
        fitment_config: str = "",
    ) -> None:
        from beamxp.display_layout import overlay_candidates
        from beamxp.preview_bindings import resolved_material_rows
        from beamxp.preview_plates import plate_side
        from beamxp.source_analysis_inputs import source_analysis_inputs

        skip_child_roots = skip_child_roots or set()
        row_meshes = row_meshes or {}
        positioned_extras = set()
        row_inputs = source_analysis_inputs(context)
        display_pairs = (overlay_candidates(core, context, selected_tree)
                         if target_hand and view != "stock" and not force_mode and not relocated else {})
        for part_instance in selected_part_instances(selected_tree):
            if cancel_check is not None:
                cancel_check()
            part_id = str(part_instance.get("part_id") or "")
            body = preview_part_index.get(part_id, ("", ""))[0]
            side = plate_side(part_id, body) if body else ""
            instance_id = str(part_instance.get("instance_id") or "")
            slot_path = str(part_instance.get("slot_path") or "/")
            if only_child_root:
                if not slot_path.startswith(only_child_root):
                    continue
            elif any(slot_path.startswith(root_path) for root_path in skip_child_roots):
                continue
            variables = part_instance_variable_scope(selected_tree, part_instance)
            for kind, array_key in (("flex", "flexbodies"), ("prop", "props")):
                opts = part_instance_options(part_instance, array_key)
                array_text = preview_part_array(part_id, array_key)
                if not array_text:
                    continue
                # 2026-11-18: Optional installations and successive previews
                # share declarations. Reuse their parsed rows only when the
                # source and consumed variables match; placement stays below.
                resolved_rows = row_inputs.get(
                    core, "indexed_preview_material_rows", (array_text,), variables,
                    lambda array_text=array_text, variables=variables:
                        resolved_material_rows(array_text, variables, indexed=True),
                )
                for row_index, row, material_overrides in resolved_rows:
                    mesh = flexbody_row_mesh(row) if kind == "flex" else prop_row_mesh(row)
                    if not mesh or mesh in ("SPOTLIGHT", "POINTLIGHT"):
                        continue
                    if extra_targets is not None and (mesh not in extra_targets or mesh in positioned_extras):
                        continue
                    mode = force_mode or object_modes.get(mesh, MODE_SKIP)
                    if extra_targets is None and force_mode is None and mode == MODE_SKIP and equivalent_path_changed(slot_path):
                        mode = "equivalent"
                    # 2026-10-25: a forced Mirror is a relocated part, which the
                    # build clones with its own meshes reflected
                    # (_relocation_clone_body). Its rows' Swap Mesh sources are
                    # not its geometry: reading them drew the Percheron's
                    # relocated left mirror as the right art reflected, back on
                    # the left over the Equivalent Parts mirror.
                    geometry_mesh = (mesh if force_mode in (MODE_REPLACE_SOURCE, MODE_MIRROR)
                                     else source_meshes.get(mesh, mesh))
                    resolved_view = (
                        ("converted" if (slot_path, part_id) not in source_slot_parts else "")
                        if view == "auto" else view
                    )
                    # 2026-10-25: Original layout is the stock part tree, so a
                    # row there shows its own mesh. A row that renders another
                    # mesh once converted (Swap Mesh's twin, Replace Source's
                    # source) is therefore two instances, one per view; the
                    # views share one triangle index and cannot swap geometry.
                    if resolved_view == "stock":
                        variants = [(mesh, "stock")]
                    elif resolved_view == "converted" or geometry_mesh == mesh:
                        variants = [(geometry_mesh, resolved_view)]
                    else:
                        variants = [(geometry_mesh, "converted"), (mesh, "stock")]
                    objects = [(context.objects.get(name), name, variant_view) for name, variant_view in variants]
                    objects = [(obj, name, variant_view) for obj, name, variant_view in objects
                               if obj is not None and obj.dae_path]
                    if not objects:
                        skipped.setdefault(mesh, "no DAE geometry indexed")
                        continue
                    if kind == "prop" and not prop_row_nodes_present(row, selected_nodes_for_tree):
                        skipped.setdefault(mesh, "inactive row (prop nodes not in this config)")
                        continue
                    if kind == "flex" and not flexbody_row_is_bound(row, populated_groups_for_tree):
                        skipped.setdefault(mesh, "inactive row (node group empty in this config)")
                        continue
                    rotation_source = None
                    if kind == "flex":
                        world = flexbody_row_source_matrix(row, opts, variables, source_object=objects[0][0])
                    else:
                        pivot = context.mesh_pivots.get(mesh)
                        rotation_override, rotation_source = prop_rest_rotation_override(row, node_positions_for_tree)
                        rotation_counts[rotation_source] = rotation_counts.get(rotation_source, 0) + 1
                        world = prop_row_world_matrix(
                            row, node_positions_for_tree, pivot, opts, rotation_override, variables
                        )
                    if world is None:
                        skipped.setdefault(mesh, "placement unresolved (inactive row?)")
                        continue
                    if math.hypot(world[0][3], world[1][3], world[2][3]) > PREVIEW_FAR_LIMIT:
                        skipped.setdefault(mesh, "placed far outside the vehicle (hidden by its jbeam)")
                        continue
                    for obj, variant_mesh, variant_view in objects:
                        geometry_world = (
                            flexbody_row_source_matrix(row, opts, variables, source_object=obj)
                            if kind == "flex" and obj is not objects[0][0] else world
                        )
                        # 2026-10-25: _relocation_clone_body uses the opposite
                        # Swap Mesh row's output for this reflected flexbody.
                        # Keep that row's UI identity even when its physical
                        # host comes from an Equivalent Parts relocation.
                        swap_row = reflected_swap_rows.get(mesh, "") if relocated and kind == "flex" else ""
                        row_mesh = swap_row or row_meshes.get(mesh, "")
                        # 2026-10-25: a converted-only mesh without a stock
                        # table row answers to the row of the geometry it draws.
                        if extra_targets is None and not row_mesh and variant_view == "converted" and mesh not in source_tree_meshes:
                            row_mesh = variant_mesh if variant_mesh in source_tree_meshes else ""
                        display_mode = MODE_MIRROR_STRUCTURAL if swap_row else "equivalent" if relocated else mode
                        instances.append(
                            {
                                "dae": dae_ref(obj),
                                "node": obj.id,
                                "node_names": preview_node_names(obj),
                                "mesh": mesh,
                                # 2026-10-25: a relocated clone is drawn from its
                                # source slot, which an Equivalent Parts selection
                                # may refill with another part carrying the same
                                # mesh (the Percheron's two mirror_L rows).
                                "instance_ref": (mesh if extra_targets is not None else
                                                 mesh_instance_ref(mesh, ("relocated:" if relocated else "") + slot_path)),
                                **({"extra": True, "fitment_config": fitment_config} if extra_targets is not None else {}),
                                **({"relocated": True} if relocated else {}),
                                **({"view": variant_view} if variant_view else {}),
                                **({"row_mesh": row_mesh} if row_mesh else {}),
                                **({"row_parent_mesh": row_parent_mesh} if row_parent_mesh and mesh in row_meshes else {}),
                                "part": part_id,
                                "part_instance": instance_id,
                                "slot_path": slot_path,
                                "kind": kind,
                                "row_index": row_index,
                                "material_overrides": material_overrides,
                                **({"display_layout": display_pairs[mesh]}
                                   if mesh in display_pairs and kind == "flex" and variant_view != "stock"
                                   and not row_mesh and variant_mesh == mesh else {}),
                                "plate_side": side,
                                # 2026-10-25: colour follows the controlling row;
                                # placement still follows the export's reflection.
                                "mode": display_mode if target_hand is not None else MODE_SKIP,
                                "matrix": matrix4_flat(final_matrix(mesh, mode, geometry_world, kind)),
                                "stock_matrix": matrix4_flat(source_matrix(mesh, geometry_world, kind)),
                                "keep_node_translation": (
                                    kind != "flex" or flexbody_row_needs_node_translation(context, variant_mesh)
                                ),
                                **({"rotation_source": rotation_source} if rotation_source else {}),
                            }
                        )
                    positioned_extras.add(mesh)

    # 2026-10-25: write_generated_jbeam_and_configs points a relocation's
    # target slot at the relocated clone (slot_updates[target_slot]), so
    # whatever the plan tree still holds there is not built. The Percheron 8x8
    # kept drawing its right black mirror under the relocated left basic one.
    relocation_targets = {
        str(relocation.get("slotPath") or "")
        for relocation in slot_pair_plan_relocations(slot_plan)
        if isinstance(relocation, dict) and str(relocation.get("slotPath") or "")
    }
    # 2026-10-25: both preview views draw one instance list, so a part only
    # one of them has is marked for it. The Equivalent Parts plan fits parts
    # the stock tree does not hold in that slot (converted only), and a
    # relocation replaces a stock part the build no longer fits (stock only):
    # "Original layout" is then the tree slotSystem resolves for the stock .pc.
    source_slot_parts = {
        (str(instance.get("slot_path") or "/"), str(instance.get("part_id") or ""))
        for instance in selected_part_instances(source_selected)
    }
    source_tree_meshes = {
        mesh
        for _slot_path, source_part in source_slot_parts
        for mesh in part_mesh_names_for_context(context, source_part)
    }
    append_selected_instances(
        selected,
        selected_nodes,
        node_positions,
        populated_groups,
        skip_child_roots=child_skip_paths | relocation_targets,
        view="auto",
    )
    # 2026-10-25: Restore every displaced stock subtree, including ordinary
    # selections. Relocation sources already supply their own stock geometry.
    planned_slot_parts = {
        (str(instance.get("slot_path") or "/"), str(instance.get("part_id") or ""))
        for instance in selected_part_instances(selected)
    }
    relocation_paths = {
        str(relocation.get("sourceSlotPath") or "")
        for relocation in slot_pair_plan_relocations(slot_plan)
        if isinstance(relocation, dict) and str(relocation.get("sourceSlotPath") or "")
    }
    stock_roots = relocation_targets | {
        path for path, part_id in source_slot_parts - planned_slot_parts
        if not any(path.startswith(root) for root in relocation_paths)
    }
    for target_path in sorted(stock_roots):
        if any(target_path != root and target_path.startswith(root) for root in stock_roots):
            continue
        append_selected_instances(
            source_selected,
            source_selected_nodes,
            source_node_positions,
            source_populated_groups,
            only_child_root=target_path,
            view="stock",
        )
    for child_selected, child_nodes, child_node_positions, child_populated_groups, root_path, root_mesh, row_meshes in child_preview_groups:
        append_selected_instances(
            child_selected,
            child_nodes,
            child_node_positions,
            child_populated_groups,
            only_child_root=root_path,
            force_mode=MODE_REPLACE_SOURCE,
            row_meshes=row_meshes,
            row_parent_mesh=root_mesh,
        )
    for source_path in sorted(relocation_paths):
        append_selected_instances(
            source_selected,
            source_selected_nodes,
            source_node_positions,
            source_populated_groups,
            only_child_root=source_path,
            force_mode=MODE_MIRROR,
            relocated=True,
        )

    # Temporarily-shown parts that are NOT in this config's part tree: find
    # each mesh's flexbody/prop row in any part of the vehicle and place it
    # with the same helpers, falling back to its indexed position when the
    # row cannot be resolved outside its own config.
    extra_wanted = {str(mesh) for mesh in extra_meshes or ()}
    extra_wanted -= {str(inst["mesh"]) for inst in instances}

    def append_fitments(wanted, witnesses):
        from beamxp.source_analysis_inputs import source_analysis_inputs

        fitment_inputs = source_analysis_inputs(context)
        # 2026-11-18: Inactive requests a real equipped position, using the
        # same node frames, inherited slot operations and row transforms as
        # normal previews (meshs.lua/processProps and processFlexbodies).
        # Pick one deterministic fitted row per mesh; retain both layout views.
        for fitment in witnesses:
            targets = wanted & extra_names(context, fitment.targets)
            if not targets:
                continue
            if cancel_check is not None:
                cancel_check()
            # 2026-11-18: Discovery already resolved this exact private PC.
            # Reuse its selection and source-section cache across mesh edits.
            fitted = fitment.selected
            fitted_nodes = fitment_inputs.nodes(core, context, fitted)
            start = len(instances)
            append_selected_instances(
                fitted, fitted_nodes, fitted_nodes, fitment_inputs.groups(core, context, fitted),
                extra_targets=targets, fitment_config=fitment.base_config,
            )
            wanted.difference_update(inst["mesh"] for inst in instances[start:])
        for mesh in wanted:
            skipped.setdefault(mesh, "No equipped placement was resolved.")

    if optional_placements is not None:
        # 2026-11-25: Optional rows are fitted independently of the displayed
        # trim. Keep its normal assembly, live materials and DAE indices local.
        scope = []
        for mesh in sorted(extra_wanted):
            mode = object_modes.get(mesh, MODE_SKIP)
            scope.append((mesh, mode, source_meshes.get(mesh), origin_shifts.get(mesh),
                          part_translate_magnitude(context, conversion, mesh, mode),
                          additional_translation(conversion, mesh, mode), skipped.get(mesh)))
        record = optional_placements.load((scope, target_hand, sorted(generated_plate_parts.items())))
        if record is None:
            start = len(instances)
            initial_rotations = rotation_counts.copy()
            wanted = extra_wanted.copy()
            append_fitments(wanted, optional_placements.witnesses())
            optional_placements.save(
                [{k: v for k, v in row.items() if k != "dae"} for row in instances[start:]],
                {mesh: skipped[mesh] for mesh in extra_wanted if mesh in skipped},
                {k: v - initial_rotations.get(k, 0) for k, v in rotation_counts.items()
                 if v != initial_rotations.get(k, 0)},
            )
        else:
            for row in record["rows"]:
                mesh = row["mesh"]
                geometry = mesh if row.get("view") == "stock" else source_meshes.get(mesh, mesh)
                instances.append(dict(row, dae=dae_ref(context.objects[geometry])))
            for mesh, reason in record["skipped"].items():
                skipped.setdefault(mesh, reason)
            for name, count in record["rotations"].items():
                rotation_counts[name] = rotation_counts.get(name, 0) + count
        extra_wanted.clear()
    elif extra_fitments is not None:
        append_fitments(extra_wanted, extra_fitments)
        # 2026-11-18: An unresolved fitment is not permission to invent a
        # position from a bare row or the DAE origin. Other extra previews
        # keep their existing fallback when no fitment inventory was supplied.
        extra_wanted.clear()
    extra_rows: dict[str, tuple[str, str, str]] = {}
    if extra_wanted:
        for extra_part_id in context.part_body_index:
            if len(extra_rows) == len(extra_wanted):
                break
            for kind, array_key in (("flex", "flexbodies"), ("prop", "props")):
                array_text = part_named_array_for_context(context, extra_part_id, array_key)
                if not array_text:
                    continue
                for row in iter_active_top_level_rows(array_text):
                    mesh = flexbody_row_mesh(row) if kind == "flex" else prop_row_mesh(row)
                    if mesh in extra_wanted and mesh not in extra_rows:
                        extra_rows[mesh] = (extra_part_id, kind, row)
    for mesh in sorted(extra_wanted):
        mode = object_modes.get(mesh, MODE_SKIP)
        geometry_mesh = source_meshes.get(mesh, mesh)
        obj = context.objects.get(geometry_mesh)
        if obj is None or not obj.dae_path:
            skipped.setdefault(mesh, "no DAE geometry indexed")
            continue
        extra_part_id, kind, row = extra_rows.get(mesh, ("", "flex", ""))
        world = None
        if row:
            if kind == "flex":
                world = flexbody_row_source_matrix(row, source_object=obj)
            else:
                rotation_override, _source = prop_rest_rotation_override(row, node_positions)
                world = prop_row_world_matrix(
                    row, node_positions, context.mesh_pivots.get(mesh), (), rotation_override
                )
        if world is None:
            world = translation_matrix(context.mesh_pivots.get(mesh) or (obj.x, obj.y, obj.z))
        if math.hypot(world[0][3], world[1][3], world[2][3]) > PREVIEW_FAR_LIMIT:
            skipped.setdefault(mesh, "placed far outside the vehicle (hidden by its jbeam)")
            continue
        instances.append(
            {
                "dae": dae_ref(obj),
                "node": obj.id,
                "node_names": preview_node_names(obj),
                "mesh": mesh,
                "instance_ref": mesh,
                "part": extra_part_id,
                "kind": kind,
                "mode": mode if target_hand is not None else MODE_SKIP,
                "matrix": matrix4_flat(final_matrix(mesh, mode, world, kind)),
                "stock_matrix": matrix4_flat(source_matrix(mesh, world, kind)),
                "keep_node_translation": (
                    kind != "flex" or flexbody_row_needs_node_translation(context, geometry_mesh)
                ),
                "extra": True,
            }
        )

    # 2026-12-02: Optional placement caches carry the fitted relationship.
    # Apply the current modes after lookup, exactly once, to converted vertices.
    display_layout_meshes = set()
    for row in instances:
        if pair := row.get("display_layout"):
            host, delta = pair
            display_layout_meshes.update((row["mesh"], host))
            if row["mode"] == MODE_MIRROR and object_modes.get(host) == MODE_MIRROR:
                matrix = list(row["matrix"])
                for i, value in enumerate(delta):
                    matrix[4 * i + 3] += value
                row["matrix"] = matrix
    source_ids = getattr(context, "_instance_mesh_sources", {})
    display_layout_meshes.update(source_ids[mesh] for mesh in tuple(display_layout_meshes) if mesh in source_ids)
    cache_dir = context.project_dir / "blender_preview" / "dae_cache"
    for entry in dae_entries:
        entry["path"] = str(extract_preview_dae(Path(str(entry["zip"])), str(entry["dae_path"]),
                                                cache_dir, cancel_check=cancel_check))

    output_name = config_name if target_hand is None else variant_output_name(config_name, target_hand)
    from beamxp.preview_appearance import appearance_inputs
    from beamxp.preview_projectors import cookie_images, fitted_projectors, projector_signals

    appearance = appearance_inputs(context, config_name, selected, source_selected, source_preview_pc, conversion)
    mount_meshes = set()
    stock_electrics = appearance.get("stock_custom_electrics", ())
    signals = projector_signals(stock_electrics)
    original_lamps = fitted_projectors(core, context, source_selected, source_selected_nodes, signals, mount_meshes,
                                       cancel_check=cancel_check)
    converted_lamps = original_lamps
    if target_hand or selected is not source_selected:
        bake = SharedBakeContext(context, config_name, target_hand, "", object_modes, source_meshes,
                                 part_translate_magnitudes(context, conversion, object_modes), [],
                                 additional_translations(conversion, object_modes)) if target_hand else None
        electrics = appearance.get("custom_electrics", ())
        if electrics != stock_electrics:
            signals = projector_signals(electrics)
        placed = slot_plan_placed_parts(context, config_name, slot_plan, resolved=selected)
        excluded = authored_group_source_parts(slot_plan) | placed.keys()
        skip_roots = tuple(child_skip_paths | relocation_targets | relocation_paths)
        converted_lamps = fitted_projectors(core, context, selected, selected_nodes, signals, mount_meshes,
                                            bake=bake, excluded=excluded, skip_roots=skip_roots, cancel_check=cancel_check)
        for child_tree, nodes, _, _, root, _, _ in child_preview_groups:
            converted_lamps.extend(fitted_projectors(core, context, child_tree, nodes, signals, mount_meshes,
                                                     only_roots=(root,), cancel_check=cancel_check))
        if relocation_paths:
            converted_lamps.extend(fitted_projectors(core, context, source_selected, source_selected_nodes, signals,
                                                     mount_meshes, only_roots=tuple(relocation_paths),
                                                     relocated_hand=target_hand, cancel_check=cancel_check))
    cookies = {lamp["cookie"] for lamps in (original_lamps, converted_lamps) for lamp in lamps if lamp["cookie"]}

    payload = {
        "vehicle_id": context.vehicle_id,
        "config_name": config_name,
        "output_name": output_name,
        "appearance": appearance,
        "projector_mount_meshes": sorted(mount_meshes | {source_ids[m] for m in mount_meshes if m in source_ids}),
        "projectors": {"stock": original_lamps, "converted": converted_lamps,
                       "cookies": cookie_images(context, cookies, (Path(d["zip"]) for d in dae_entries)) if cookies else {}},
        "plate_source": {"parts_order": list(source_selected.get("parts_order", sorted(source_selected.get("parts", ())))),
                         "licenseName": source_preview_pc.get("licenseName")},
        "structural_fallbacks": list(structural_fallbacks),
        "target_hand": target_hand,
        # 2026-11-19: Move edits must not scan source JBeam on Tk to recover
        # their default distance. The worker captures the source-only value.
        "pose_auto_delta_magnitude": auto_delta_magnitude(context, conversion),
        "dae_files": dae_entries,
        "instances": instances,
        "display_layout_meshes": sorted(display_layout_meshes),
        "skipped_meshes": _skipped_preview_meshes(skipped, instances),
        "rotation_calibration": rotation_counts,
        "trigger_boxes": [] if source_only else preview_trigger_boxes(
            context, conversion, selected, target_hand or HAND_RHD, trigger_actions,
            node_positions=selected_nodes,
        ),
    }

    if source_only:
        payload["physical_preparation_pending"] = True
        return display_instances(context, payload)

    from beamxp import hand_drive_core as core
    from beamxp.exhaust.service import apply_preview
    if include_steering_columns:
        from beamxp.steering_columns import references_for_config
        payload["steering_columns"] = references_for_config(core, context, conversion, config_name)
    if provisional is not None:
        from beamxp.preview_edit import retain_pipes
        return display_instances(context, retain_pipes(payload, provisional))
    return display_instances(context, apply_preview(core, context, conversion, payload, cancel_check or (lambda: None)))


def trigger_part_views(
    context: VehicleContext,
    selected: dict[str, object],
) -> list[tuple[str, str]]:
    """(part id, its trigger sections as the instance reads them) per selected instance.

    2026-10-19: one row per INSTANCE rather than per part id: a part mounted
    once per seat -- BeamNG 0.40's occupants -- holds a different trigger for
    every seat. Identical views of one part collapse, so a part mounted once,
    or with nothing per-instance about its triggers, reads exactly as before.
    """
    views: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for instance in selected_part_instances(selected):
        part_id = str(instance.get("part_id") or "")
        found = part_body_for_context(context, part_id) if part_id else None
        if found is None or not any(f'"{section}"' in found[0] for section in TRIGGER_SECTIONS):
            continue
        variables = part_instance_variable_scope(selected, instance)
        options = part_instance_options(instance)
        inputs = getattr(context, "_source_analysis_inputs", None)
        if inputs is None:
            view = trigger_sections_as_instance(found[0], variables, options)
        else:
            from beamxp import hand_drive_core as core

            # 2026-11-11: Resolve identical source/slot scopes once per load.
            # Return the original full view; only the trigger reader changes
            # its rows, and positions are still handled by each fitted frame.
            view = inputs.get(core, "trigger-view", (found[0], *options), variables,
                              lambda body=found[0], variables=variables, options=options:
                              trigger_sections_as_instance(body, variables, options))
        if (part_id, view) not in seen:
            seen.add((part_id, view))
            views.append((part_id, view))
    return views


def converted_trigger_corners(
    corners: list[tuple[float, float, float]],
    action: str,
    delta: float,
) -> list[tuple[float, float, float]]:
    """Where a box ends up once its transform is applied.

    Mirroring reflects it across the centreline -- the rewrite repoints the
    ref triple at the mirrored nodes, which lands the box on the reflection of
    its authored point (see the door-pair regression). A move slides it along
    x by the conversion delta. Skip leaves it exactly where it was.

    ``delta`` is the whole move for a translate and the Move X nudge on top of
    the reflection for a mirror, matching ``_owner_transform_point``. A box
    with no Move X of its own passes 0.0 here and reflects exactly.
    """
    if action == "mirror":
        return [add_offset((-x, y, z), delta) for x, y, z in corners]
    if action == "translate":
        return [add_offset((x, y, z), delta) for x, y, z in corners]
    return list(corners)


def preview_trigger_boxes(
    context: VehicleContext,
    conversion: dict[str, object],
    selected: dict[str, object],
    target_hand: str = HAND_RHD,
    trigger_actions: dict[tuple, str] | None = None,
    *,
    node_positions: dict[str, tuple[float, float, float]] | None = None,
) -> list[dict[str, object]]:
    """The trigger boxes this config fits, as drawable corner sets.

    A trigger has no mesh of its own -- it is three node references and an
    offset -- so the preview has to build the geometry rather than load it.
    Every box carries both placements, exactly as a mesh does: where it sits
    once converted, and where it sits in the original layout.

    ``trigger_actions`` maps (trigger id, position) to the action the box will
    receive. The caller supplies it because working it out means running the
    attribution ladder, which the UI has already done and cached.
    """
    # 2026-09-09: events.lua/processTriggers binds refs to the assembled vehicle
    # via links.lua/resolveLinks. The archive-wide map can hold another model's
    # same-named nodes (Vivace/Ardente) or nodes absent from this trim.
    if node_positions is None:
        node_positions = selected_node_positions_for_parts(
            selected, context.jbeam_texts, context.part_body_index
        )
    chosen = trigger_mode_map(conversion)
    actions = trigger_actions or {}
    offsets = trigger_offset_map(conversion)
    offsets_y = trigger_offset_map(conversion, "Y")
    offsets_z = trigger_offset_map(conversion, "Z")
    magnitude = delta_magnitude(context, conversion)
    mode_actions = {
        MODE_SKIP: "skip",
        MODE_TRANSLATE: "translate",
        MODE_MIRROR: "mirror",
        MODE_FOLLOW: "follow",
    }
    modes = active_part_modes(conversion)
    corrections = additional_translations(conversion, modes)
    magnitudes = part_translate_magnitudes(context, conversion, modes) if corrections else {}
    config_owners = trigger_owners_for_config(
        context, selected, modes, magnitudes, target_hand, node_positions, corrections,
    ) if corrections else None
    boxes: list[dict[str, object]] = []
    seen: set[tuple] = set()
    swap_cache = {}
    for part_id, part_body in trigger_part_views(context, selected):
        answer_keys = _trigger_answer_keys(context, part_body, node_positions, chosen) if chosen else {}
        following = trigger_modes_for_part(conversion, context, part_body, node_positions, target_hand,
                                           selected=selected, answer_keys=answer_keys, swap_cache=swap_cache) if any(
                                               chosen[key] == MODE_FOLLOW for key in answer_keys.values()) else {}
        owners = None
        if corrections:
            inherited = selected.get("part_slot_options", {}).get(part_id, ())
            local = trigger_owners_for_part(context, part_body, modes, magnitudes, target_hand,
                                           node_positions, inherited, corrections)
            owners = trigger_owners_with_local_bounds(config_owners, local)
        twinned = twinned_trigger_ids(
            entry[0] for entry in iter_trigger_rows(part_body)
        )
        for trigger_id, row, spans, index_of, source_ids in iter_trigger_rows(part_body):
            if any(node_id not in node_positions for node_id in source_ids):
                continue
            frame = trigger_frame(*(node_positions[node_id] for node_id in source_ids))
            if frame is None:
                continue
            key_anchor = _trigger_row_centre(row, spans, index_of, frame)
            if key_anchor is None:
                continue
            placement = trigger_placement_frame(
                *(node_positions[node_id] for node_id in source_ids)
            ) or frame
            centre = _trigger_row_centre(row, spans, index_of, placement, placed=True) or key_anchor
            key = trigger_position_key(trigger_id, key_anchor)
            if key is None or key in seen:
                continue
            seen.add(key)
            answer_key = answer_keys.get(trigger_id, key)
            mode = chosen.get(answer_key)
            if mode is None:
                mode = MODE_SKIP if trigger_id in twinned else ""
            # What the box will actually do: the user's answer if there is
            # one, otherwise whatever the caller resolved from the ladder.
            action = (
                mode_actions.get(str(mode), "skip")
                if mode
                else str(actions.get(key, ""))
            )
            # Drawn where the build will put it, so a Move X override has to be
            # read per box rather than sharing one delta across the whole trim.
            # A move with none set falls back to the shared delta; a mirror
            # falls back to zero, which is a plain reflection.
            delta = signed_delta_for_target(
                target_hand,
                offsets.get(answer_key, 0.0 if action == "mirror" else magnitude),
            )
            delta = (delta, offsets_y.get(answer_key, 0.0), offsets_z.get(answer_key, 0.0))
            axes = trigger_box_axes(
                frame,
                _trigger_row_vector(row, spans, index_of, "baseRotation"),
                _trigger_row_vector(row, spans, index_of, "rotation"),
            )
            shape = _trigger_row_shape(row, spans, index_of)
            # `centre` here is the row's anchor: for a box that is a corner,
            # and trigger_shape_mesh grows the shape from it.
            authored, faces = trigger_shape_mesh(
                centre, axes, _trigger_row_size(row, spans, index_of), shape
            )
            vertices = converted_trigger_corners(authored, action, delta)
            follow = following.get(trigger_id) if mode == MODE_FOLLOW else None
            if follow is not None and follow[0] == 'follow-unresolved':
                follow = None
                action = 'skip'
            if follow is not None:
                from beamxp.trigger_follow import points

                vertices = points(follow[2], authored).tolist()
            if not mode and owners is not None:
                owner = trigger_owner_for_preview(row, spans, index_of, source_ids, placement, owners)
                if owner is not None:
                    vertices = transformed_trigger_vertices(authored, owner)
                    action = owner[0]
            boxes.append({
                "id": trigger_id,
                "at": list(key[1]),
                "mode": mode,
                "action": action,
                "shape": shape,
                "faces": [list(face) for face in faces],
                "vertices": [
                    list(vertex)
                    for vertex in vertices
                ],
                "vertices_stock": [list(vertex) for vertex in authored],
                **({'follow': follow.data} if follow is not None else {}),
                **({'follow_unresolved': True} if mode == MODE_FOLLOW and follow is None else {}),
            })
    boxes.sort(key=lambda box: (str(box["id"]), tuple(box["at"])))
    return boxes

__all__ = ['generated_clone_excluded', 'slot_plan_placed_parts', 'placed_swap_mesh_modes', 'swap_mesh_reflections', 'trigger_part_views', 'converted_trigger_corners', 'preview_trigger_boxes', 'authored_trigger_placements', 'authored_trigger_positions', 'trigger_modes_for_part', 'trigger_owners_for_config', 'trigger_owners_for_part', 'generate_daes', 'variant_output_name', 'original_plate_output_name', 'append_hand_label', 'generated_info_display_name', 'generated_info_description', 'apply_hand_authored_group', 'relocated_part_name', 'write_converted_config', 'write_generated_jbeam_and_configs', 'write_original_plate_configs', 'variant_target_hand', 'output_config_sources', 'load_beamng_json_file', 'prop_row_world_matrix', 'preview_node_names', 'extract_preview_dae', 'output_vehicle_preview_payload', '_changed_selected_slot_paths', 'full_vehicle_preview_payload', 'mirror_plane_sources_for_meshes', 'swapped_beam_options', 'rewrite_beam_options', 'swapped_light_slot_placements', 'light_pattern_bulb_slot_types']
