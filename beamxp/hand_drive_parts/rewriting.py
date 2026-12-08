"""Implementation slice extracted from ``beamng_hand_drive_core``.

Original source lines 4256-4884. Import the public orchestration module
``beamng_hand_drive_core`` rather than this implementation module directly.
"""

from __future__ import annotations

import hashlib
import json
from beamxp.translation_offsets import add_offset
import re
from pathlib import Path
from collections.abc import Iterable
from beamxp import transform_helpers
from beamxp.core import sjson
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
    MODE_MIRROR,
    MODE_MIRROR_STRUCTURAL,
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
    shape_member_key,
    shape_member_suffix,
    vehicle_ids_in_zip,
    vehicle_prefix,
    write_bytes_file,
    write_text_file,
    write_xml_tree,
    zip_member_path,
)
from beamxp.core.geometry import (
    euler_yxz_from_matrix3,
    identity_matrix,
    matrix3_from_matrix4,
    mirror_rotation_matrix_x,
    mirrored_base_rotation_global,
    multiply_matrix3,
    rotation_transpose_matrix3,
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

def target_hand_for(
    source_hand: str,
    action: str,
) -> str | None:
    if action == ACTION_SKIP:
        return None
    if action == ACTION_OPPOSITE:
        if source_hand == HAND_LHD:
            return HAND_RHD
        if source_hand == HAND_RHD:
            return HAND_LHD
        return None
    if action == ACTION_TO_RHD:
        return None if source_hand == HAND_RHD else HAND_RHD
    if action == ACTION_TO_LHD:
        return None if source_hand == HAND_LHD else HAND_LHD
    return None


def suffix_for_hand(hand: str) -> str:
    return "_xp_rhd" if hand == HAND_RHD else "_xp_lhd"


def signed_delta_for_target(hand: str, magnitude: float) -> float:
    """World-space X delta for a Move of ``magnitude`` toward ``hand``.

    An RHD target sits at negative X and an LHD target at positive X, so the
    target hand alone fixes which way a positive magnitude travels -- and
    because the target hand is resolved per trim, one saved offset converts
    correctly whichever way each config runs. A negative magnitude (a per-part
    override asking for the opposite direction) rides through with its sign
    flipped to match, rather than being flattened by ``abs``.
    """
    return -magnitude if hand == HAND_RHD else magnitude


def generated_mesh_name(source_mesh: str, target_hand: str) -> str:
    return f"{source_mesh}{suffix_for_hand(target_hand)}"


def generated_part_name(source_part: str, target_hand: str) -> str:
    return f"{source_part}{suffix_for_hand(target_hand)}"


def generated_variant_part_name(source_part: str, target_hand: str, config_name: str) -> str:
    """Return the generated part shared by every trim using ``source_part``.

    ``config_name`` remains in the signature for compatibility with callers,
    but trim-specific IDs make BeamNG expose one near-identical picker entry
    per converted configuration.
    """
    return generated_part_name(source_part, target_hand)


def generated_dae_output_path(
    output_root: Path,
    output_vehicle_dir: Path,
    context: VehicleContext,
    dae_path: str,
) -> Path:
    source_rel = zip_member_path(dae_path)
    suffix = shape_member_suffix(source_rel.name)
    is_dts = suffix.endswith(".dts")
    output_suffix = source_rel.suffix
    if suffix == ".cdae":
        output_suffix = ".dae"
    elif is_dts:
        output_suffix = suffix + ".dae"
    source_stem = source_rel.name[:-len(suffix)] if suffix else source_rel.stem
    vehicle_rel = zip_member_path(context.vehicle_path)
    try:
        local_rel = source_rel.relative_to(vehicle_rel)
        target_parent = output_vehicle_dir / local_rel.parent
        return target_parent / f"{source_stem}_handdrive{output_suffix}"
    except ValueError:
        pass

    flattened_source = source_rel.parent / source_stem
    if (
        len(source_rel.parts) >= 2
        and source_rel.parts[0].lower() == "vehicles"
        and source_rel.parts[1].lower() == "common"
    ):
        flattened_source = Path("common", *flattened_source.parts[2:])
    target_stem = safe_id("_".join(flattened_source.parts))
    if is_dts:
        # 2026-11-30: Flattened paths can share a basename with each other and
        # model-local sources. Preserve the member identity in the exported name.
        digest = hashlib.sha256(shape_member_key(dae_path).encode("utf-8")).hexdigest()[:16]
        return output_vehicle_dir / f"{target_stem}_{digest}_handdrive.shared{output_suffix}"
    return output_vehicle_dir / f"{target_stem}_handdrive{output_suffix}"


def source_object_position(
    context: VehicleContext,
    object_id: str,
    config_name: str | None = None,
) -> tuple[float, float, float]:
    """Where a mesh sits, in the given trim when one is known.

    The DaeObject coordinate is only a representative across trims (see
    representative_mesh_positions), so build callers pass their config: a mesh
    declared by mutually exclusive parts sits somewhere different in each, and
    writing the representative into one trim's jbeam would misplace it."""
    if config_name is not None:
        resolved = resolved_mesh_positions_for_config(context, config_name).get(object_id)
        if resolved is not None:
            return resolved.position
    obj = context.objects[object_id]
    return (obj.x, obj.y, obj.z)


def target_object_position(
    context: VehicleContext,
    object_id: str,
    signed_delta: float,
    config_name: str | None = None,
) -> tuple[float, float, float]:
    x, y, z = source_object_position(context, object_id, config_name)
    return (x + signed_delta, y, z)


def mirrored_object_position(
    context: VehicleContext,
    object_id: str,
    config_name: str | None = None,
) -> tuple[float, float, float]:
    x, y, z = source_object_position(context, object_id, config_name)
    return (-x, y, z)


def format_inline_vector(key: str, values: tuple[float, float, float]) -> str:
    x, y, z = values
    return (
        f'"{key}":{{"x":{transform_helpers.format_num(x)},'
        f'"y":{transform_helpers.format_num(y)},"z":{transform_helpers.format_num(z)}}}'
    )


def vector_pattern(key: str) -> re.Pattern[str]:
    return re.compile(
        rf'"{re.escape(key)}"\s*:\s*\{{\s*"x"\s*:\s*(?P<x>{NUMBER_RE})\s*,'
        rf'\s*"y"\s*:\s*(?P<y>{NUMBER_RE})\s*,\s*"z"\s*:\s*(?P<z>{NUMBER_RE})\s*\}}'
    )


def replace_inline_vector(row: str, key: str, values: tuple[float, float, float]) -> str:
    return vector_pattern(key).sub(format_inline_vector(key, values), row, count=1)


def insert_inline_vector_near_key(line: str, preferred_key: str, replacement: str) -> str | None:
    match = re.search(rf'"{re.escape(preferred_key)}"\s*:', line)
    if match is None:
        return None
    object_start = line.rfind("{", 0, match.start())
    if object_start < 0:
        return None
    try:
        object_end = transform_helpers.find_matching(line, object_start, "{", "}")
    except ValueError:
        return None
    object_close = object_end - 1
    return line[:object_close] + f",{replacement}" + line[object_close:]


def replace_or_append_inline_vector(
    line: str,
    key: str,
    values: tuple[float, float, float],
    *,
    preferred_key: str | None = None,
    options_index: int | None = None,
) -> str:
    existing = vector_pattern(key)
    if existing.search(line):
        return existing.sub(format_inline_vector(key, values), line, count=1)

    replacement = format_inline_vector(key, values)
    if options_index is not None:
        spans = _row_element_spans(line)
        if len(spans) > options_index:
            start, _ = spans[options_index]
            if line[start] == "{":
                # 2026-10-22: tableSchema.lua/processJbeamTableRow rejects a
                # second options column. Insert into the header-designated
                # options object, never a positional rotation/translation.
                separator = "," if sjson.decode(line[start:spans[options_index][1]]) else ""
                return line[:start + 1] + replacement + separator + line[start + 1:]
    if preferred_key is not None:
        updated = insert_inline_vector_near_key(line, preferred_key, replacement)
        if updated is not None:
            return updated

    insert_at = line.rfind("]")
    if insert_at < 0:
        raise RuntimeError(f"Could not append {key} to prop row: {line}")
    return line[:insert_at] + f", {{{replacement}}}" + line[insert_at:]


def transform_flexbody_row(
    row: str,
    action: str,
    delta_x: float = 0.0,
    inherited_options: Iterable[str] = (),
) -> str:
    if action == "translate":
        pos = vector_from_row(row, "pos")
        if pos is None:
            return row
        source_pos = pos_after_node_transforms(row, pos, inherited_options)
        target_pos = (source_pos[0] + delta_x, source_pos[1], source_pos[2])
        return replace_inline_vector(row, "pos", pos_before_node_transforms(row, target_pos, inherited_options))

    if action == "mirrorPosition":
        pos = vector_from_row(row, "pos")
        if pos is None:
            return row
        source_pos = pos_after_node_transforms(row, pos, inherited_options)
        # delta_x is the Move X nudge on top of the reflection, zero by default.
        target_pos = (-source_pos[0] + delta_x, source_pos[1], source_pos[2])
        return replace_inline_vector(row, "pos", pos_before_node_transforms(row, target_pos, inherited_options))

    if action == "mirror":
        ops = node_transform_ops(node_transform_source_texts(row, inherited_options))
        if has_node_rotations(ops):
            # 2026-11-19: meshs.lua/process resolves the slot rotation before
            # setInitialTransformation. Reflect that full frame, then solve
            # the row rotation in Ry*Rx*Rz order (R_row * R_node = R_target).
            # Native Percheron GPS capture showed a placement stored in the
            # COLLADA node moved outboard: the engine treats it as a mesh
            # origin. Keep the fitted placement in the JBeam pos/rot instead.
            unit_row = replace_or_append_inline_vector(
                row, "scale", (1.0, 1.0, 1.0), preferred_key="pos" if vector_from_row(row, "pos") is not None else "rot")
            source = flexbody_row_source_matrix(unit_row, inherited_options)
            target_pos = (-source[0][3] + delta_x, source[1][3], source[2][3])
            local_pos = pos_before_node_transforms(row, target_pos, inherited_options)
            node_rotation = matrix3_from_matrix4(node_transform_matrix(ops, local_pos[0]))
            target_rotation = mirror_rotation_matrix_x(matrix3_from_matrix4(source))
            local_rotation = multiply_matrix3(target_rotation, rotation_transpose_matrix3(node_rotation))
            # 2026-11-19: tableSchema.lua accepts only one options column.
            # Add the missing rotation inside the existing position options.
            out = replace_or_append_inline_vector(row, "pos", local_pos, preferred_key="rot")
            return replace_or_append_inline_vector(
                out, "rot", euler_yxz_from_matrix3(local_rotation), preferred_key="pos")
        out = row
        pos = vector_from_row(out, "pos")
        if pos is not None:
            source_pos = pos_after_node_transforms(out, pos, inherited_options)
            target_pos = (-source_pos[0] + delta_x, source_pos[1], source_pos[2])
        else:
            target_pos = None
        rot = vector_from_row(out, "rot")
        if rot is not None:
            target_rot = (rot[0], -rot[1], -rot[2])
            if target_pos is not None:
                jbeam_pos, jbeam_rot = pos_rot_before_node_transforms(
                    out,
                    target_pos,
                    target_rot,
                    inherited_options,
                )
                out = replace_inline_vector(out, "pos", jbeam_pos)
                out = replace_inline_vector(out, "rot", jbeam_rot)
            else:
                out = replace_inline_vector(out, "rot", target_rot)
        elif target_pos is not None:
            out = replace_inline_vector(out, "pos", pos_before_node_transforms(out, target_pos, inherited_options))
        return out

    return row


def flexbody_row_can_carry_transform(row: str, action: str, delta_x: float = 0.0) -> bool:
    if action == "translate":
        return vector_from_row(row, "pos") is not None
    if action == "mirrorPosition":
        return vector_from_row(row, "pos") is not None
    if action == "mirror":
        # A rot-only row can carry a plain reflection, but it has nowhere to put
        # a Move X nudge -- there is no pos to add it to. Bake that case into
        # the DAE copy instead of silently dropping the offset the user typed.
        if delta_x and vector_from_row(row, "pos") is None:
            return False
        return vector_from_row(row, "pos") is not None or vector_from_row(row, "rot") is not None
    return False


def _set_display_position(row, header, position):
    from copy import deepcopy

    from beamxp.jbeam_copy_edit import edit_value
    from beamxp.jbeam_structure_visuals import _set_field

    original = sjson.decode(row)
    values = deepcopy(original)
    _set_field(values, header, "pos", dict(zip("xyz", position, strict=True)))
    return edit_value(row, original, values)


def rewrite_flexbody_meshes_with_transforms(
    array_text: str,
    mesh_map: dict[str, str],
    row_transforms: dict[str, tuple[str, float]],
    inherited_options: Iterable[str] = (),
    shared_bake: SharedBakeContext | None = None,
    variables: dict[str, object] | None = None,
) -> str:
    spans = [(start, end, array_text[start:end])
             for start, end in _active_top_level_spans(array_text, modifiers=True) if array_text[start] == "["]

    if not spans:
        return rewrite_flexbody_meshes(array_text, mesh_map)

    inherited_options = tuple(inherited_options)
    section_rows = _section_node_transform_rows(array_text)
    header = sjson.decode(spans[0][2]) if inherited_options else ()
    display_offsets = shared_bake.display_offsets if shared_bake is not None else {}
    display_rows = set()
    if display_offsets:
        from beamxp import hand_drive_core as core

        enabled = [(start, end) for start, end, active in core.jbeam_syntax._gated_row_spans(array_text, variables)
                   if active]
        if enabled:
            first, last = enabled[0]
            header = sjson.decode(array_text[first:last])
            display_rows = {start for start, _ in enabled[1:]}
    out: list[str] = []
    cursor = 0
    for start, end, row in spans:
        out.append(array_text[cursor:start])
        mesh = flexbody_row_mesh(row)
        new_row = row
        baked_mesh = None
        row_transform: tuple[str, float] | None = row_transforms.get(mesh) if mesh else None
        display_shift = (display_offsets.get(mesh)
                         if start in display_rows and row_transform and row_transform[0] == "mirror" else None)
        if row_transform is not None:
            row = section_rows.get(start, row)
            if display_shift:
                # 2026-12-02: tableSchema.processJbeamTableRow requires all
                # header columns before options, even omitted nonFlexMaterials.
                missing = len(header) - len(sjson.decode(row))
                if missing > 0:
                    row = row[:-1] + ", null" * missing + "]"
            row = _flexbody_slot_pose(row, inherited_options, header_size=len(header))
            if display_shift and vector_from_row(row, "pos") is None:
                # 2026-12-02: The layout planner accepts a bare row only when
                # setting its initial pose keeps the same native bind frame.
                # Its position can then carry both user nudges and the overlay.
                row = _set_display_position(row, header, (0.0, 0.0, 0.0))
            new_row = row
        bake_transform_into_dae = True
        if row_transform is not None:
            bake_transform_into_dae = not flexbody_row_can_carry_transform(
                row, row_transform[0], row_transform[1]
            )
            # 2026-11-19: transform_flexbody_row also resolves inherited
            # rotations into the emitted pos/rot. Positioned shared meshes
            # retain their original COLLADA origin instead of baking a second
            # placement into it, which the engine interprets differently.
        if mesh and mesh in mesh_map and shared_bake is not None:
            geometry_frame = None
            force_copy = False
            if row_transform is not None and row_transform[0] == "translate":
                source = shared_bake.structural_sources.get(mesh, mesh)
                obj = shared_bake.context.objects.get(source)
                # 2026-11-30: A bare mounting keeps the shape's local vertices,
                # even when another mounting gives the same mesh an explicit pos.
                # Put the displacement into this mounting's geometry in its
                # actual vehicle frame. Its original node and row stay paired.
                indexed_pos = mesh in shared_bake.context.jbeam_positioned_flexbodies
                if bake_transform_into_dae and obj:
                    frame = flexbody_row_source_matrix(row, inherited_options, source_object=obj)
                    if (indexed_pos or frame != identity_matrix() or is_shared_dae_object(shared_bake.context, source)
                            or any(shared_bake.translation_offsets.get(mesh, ()))):
                        geometry_frame = frame
                elif not indexed_pos:
                    # 2026-11-30: A section or slot can supply pos only on
                    # this mounting. Its JBeam row carries the entire move.
                    force_copy = True
            baked_mesh = add_baked_shared_mesh(
                shared_bake,
                mesh,
                flexbody_row_source_matrix(row, inherited_options),
                bake_transform_into_dae,
                flexbody_geometry_frame=geometry_frame,
                force_copy=force_copy,
            )
        if row_transform is not None and (baked_mesh is None or not bake_transform_into_dae):
            action, delta_x = row_transform
            new_row = transform_flexbody_row(new_row, action, delta_x, inherited_options)
            correction = shared_bake.translation_offsets.get(mesh) if shared_bake is not None else None
            if correction and any(correction):
                # 2026-11-04: meshs.lua/processFlexbodies applies node transforms
                # to pos. Add the correction in vehicle space, then invert them.
                pos = vector_from_row(new_row, "pos") or (0.0, 0.0, 0.0)
                target = add_offset(pos_after_node_transforms(new_row, pos, inherited_options), correction)
                new_row = replace_or_append_inline_vector(
                    new_row, "pos", pos_before_node_transforms(new_row, target, inherited_options))
            if display_shift:
                pos = vector_from_row(new_row, "pos")
                target = add_offset(pos_after_node_transforms(new_row, pos, inherited_options), display_shift)
                new_row = _set_display_position(
                    new_row, header, pos_before_node_transforms(new_row, target, inherited_options))
        if baked_mesh is not None:
            new_row = re.sub(
                rf'(\[\s*)"{re.escape(mesh)}"(?=\s*(?:,|\[|\{{))',
                rf'\1"{baked_mesh}"',
                new_row,
                count=1,
            )
        elif mesh in mesh_map:
            new_row = re.sub(
                rf'(\[\s*)"{re.escape(mesh)}"(?=\s*(?:,|\[|\{{))',
                rf'\1"{mesh_map[mesh]}"',
                new_row,
                count=1,
            )
        out.append(new_row)
        cursor = end
    out.append(array_text[cursor:])
    return "".join(out)


def replace_or_append_prop_translation_global(
    line: str,
    values: tuple[float, float, float],
    options_index: int | None = None,
) -> str:
    existing_translation_property = vector_pattern("baseTranslationGlobal")
    if existing_translation_property.search(line):
        return existing_translation_property.sub(format_inline_vector("baseTranslationGlobal", values), line, count=1)
    existing_translation_property = vector_pattern("baseTranslation")
    if existing_translation_property.search(line):
        return existing_translation_property.sub(format_inline_vector("baseTranslationGlobal", values), line, count=1)
    return replace_or_append_inline_vector(line, "baseTranslationGlobal", values, options_index=options_index)


def replace_or_append_prop_rotation_global(
    line: str,
    values: tuple[float, float, float],
    options_index: int | None = None,
) -> str:
    return replace_or_append_inline_vector(
        line,
        "baseRotationGlobal",
        values,
        preferred_key="baseTranslationGlobal",
        options_index=options_index,
    )


def rewrite_flexbody_meshes(array_text: str, mesh_map: dict[str, str]) -> str:
    return transform_helpers.rewrite_flexbody_meshes(array_text, mesh_map)


def rewrite_prop_meshes_with_globals(
    array_text: str,
    mesh_map: dict[str, str],
    prop_global_positions: dict[str, tuple[float, float, float]],
    prop_row_transforms: dict[str, tuple[str, float]],
    node_positions: dict[str, tuple[float, float, float]],
    inherited_options: Iterable[str] = (),
    shared_bake: SharedBakeContext | None = None,
    mesh_pivots: dict[str, tuple[float, float, float]] | None = None,
    h_pattern_axes: dict[str, str] | None = None,
) -> str:
    # 2026-10-20: Mod props can span lines; scan complete rows so inline
    # placement options are appended inside the row's closing bracket.
    out_lines: list[str] = []
    cursor = 0
    options_index = None
    header = None
    animation_rows = None
    if h_pattern_axes and any(json.dumps(channel) in array_text for channel in h_pattern_axes):
        from beamxp.jbeam_structures import _table_rows
        animation_rows = iter(_table_rows(sjson.decode(array_text), inherited_options))
    for start, end in _row_spans(array_text):
        out_lines.append(array_text[cursor:start])
        content = array_text[start:end]
        if options_index is None:
            cells = sjson.decode(content)
            if cells and cells[0] == "func":
                options_index = len(cells)
                header = cells
        animation = None
        if animation_rows is not None and sjson.decode(content)[0] != "func":
            animation = next(animation_rows)[3]

        matched_old_mesh: str | None = None
        baked_mesh: str | None = None
        match = transform_helpers.PROP_FUNC_MESH_RE.match(content)
        mesh = match.group(3) if match else None
        if mesh in mesh_map and mesh not in transform_helpers.LIGHT_PROP_TYPES:
            matched_old_mesh = mesh
            if shared_bake is not None:
                rest_rotation, _source = prop_rest_rotation_override(content, node_positions)
                placement_matrix = prop_row_source_matrix(content, node_positions, inherited_options, rest_rotation)
                if placement_matrix is not None:
                    baked_mesh = add_baked_shared_mesh(shared_bake, mesh, placement_matrix, False, is_prop=True)
            content = content[:match.start(3)] + (baked_mesh or mesh_map[mesh]) + content[match.end(3):]

        row_position = None
        if matched_old_mesh in prop_row_transforms:
            pivot = (mesh_pivots or {}).get(matched_old_mesh)
            row_position = prop_row_pivot_position(content, node_positions, pivot, inherited_options)
        if matched_old_mesh in prop_row_transforms and row_position is not None:
            action, delta_x = prop_row_transforms[matched_old_mesh]
            if action == "translate":
                target_position = (row_position[0] + delta_x, row_position[1], row_position[2])
            elif action in ("mirrorPosition", "mirror"):
                # Reflected, then nudged by Move X (zero unless one was typed).
                target_position = (-row_position[0] + delta_x, row_position[1], row_position[2])
            else:
                target_position = None
            if target_position is not None:
                if shared_bake is not None:
                    target_position = add_offset(target_position, shared_bake.translation_offsets.get(matched_old_mesh, 0.0))
                jbeam_position = pos_before_node_transforms(content, target_position, inherited_options)
                content = replace_or_append_prop_translation_global(content, jbeam_position, options_index)
                if action == "mirror":
                    # Mirroring a prop is three things -- the pivot above, the
                    # geometry in the mesh copy, and the rest orientation here.
                    # Only the row can carry the third: the engine discards a
                    # prop mesh's DAE node rotation, so a reflection written
                    # there is thrown away and the mesh is drawn mirrored under
                    # the rest its unmirrored node triad implies. Baked shared
                    # copies used to be left to that route, which is how the
                    # etkc's pedal-box and handbrake rods shipped a full 180
                    # degrees out of their mirror.
                    mirrored_rotation = mirrored_prop_rest_rotation(content, node_positions)
                    if mirrored_rotation is None:
                        mirrored_rotation = mirrored_prop_global_rotation(content, node_positions)
                    if mirrored_rotation is not None:
                        _jbeam_position, jbeam_rotation = pos_rot_before_node_transforms(
                            content,
                            target_position,
                            mirrored_rotation,
                            inherited_options,
                        )
                        content = replace_or_append_prop_rotation_global(content, jbeam_rotation, options_index)
                        if animation is not None and animation.get('func') in h_pattern_axes:
                            from beamxp.h_pattern import reflect_prop_animation
                            content = reflect_prop_animation(
                                animation, content, header, node_positions, h_pattern_axes[animation['func']])
        elif matched_old_mesh in prop_row_transforms:
            pass
        elif matched_old_mesh in prop_global_positions:
            jbeam_position = pos_before_node_transforms(
                content,
                prop_global_positions[matched_old_mesh],
                inherited_options,
            )
            content = replace_or_append_prop_translation_global(
                content,
                jbeam_position,
                options_index,
            )
        out_lines.append(content)
        cursor = end
    out_lines.append(array_text[cursor:])
    return "".join(out_lines)


MIRROR_ROW_MESH_RE = re.compile(r'(\[\s*)"((?:[^"\\]|\\.)*)"')


def mirror_row_mesh(row: str) -> str:
    """The mesh a ``mirrors`` row binds, i.e. its first column."""
    match = MIRROR_ROW_MESH_RE.search(row)
    return match.group(2) if match else ""


MIRROR_ROW_TOKEN_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')


def mirror_row_node_ids(row: str) -> list[str]:
    """The ``idRef``, ``id1`` and ``id2`` a ``mirrors`` row references.

    Read off the columns before the row's options object, so the quoted keys
    inside that object are never mistaken for node ids.
    """
    return MIRROR_ROW_TOKEN_RE.findall(row.split("{", 1)[0])[1:4]


def _reflected_mirror_plane(
    source_row: str,
    reference_position: tuple[float, float, float] | None = None,
    target_reference_position: tuple[float, float, float] | None = None,
) -> tuple[
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
    tuple[float, float, float] | None,
]:
    """A ``mirrors`` row's plane fields, reflected across the centreline.

    ``lua/common/jbeam/sections/mirror.lua`` places the glass at
    ``v.offset + vehicle.nodes[v.idRef].pos``: the offset is measured *from the
    reference node*, and that node stays put when a vehicle changes hands -- the
    Covet keeps ``rf1,rf1r,rf2`` in both. So the offset has to absorb the whole
    reflection on its own, becoming whatever puts the glass at the mirror image
    of where it was, still measured from the same node.

    Where the reference node sits on the centreline that reduces to a sign flip
    on x, which is what the game authored::

        covet_intmirror      ["covet_intmirror",    "rf1","rf1r","rf2",
            {"refBaseTranslation":{"x": 0.108,...},"baseRotationGlobal":{...,"z": 12}}]
        covet_intmirror_rhd  ["covet_intmirror_rhd","rf1","rf1r","rf2",
            {"refBaseTranslation":{"x":-0.108,...},"baseRotationGlobal":{...,"z":-12}}]

    Where it does not, a bare sign flip is not a reflection at all. The hopper
    hangs its interior mirror off ``wi3l``, 0.28 m out on the left, so its glass
    sits 15 mm off the centreline; flipping only the offset drove it to 545 mm
    out, against the door pillar. Without ``reference_position`` the sign flip
    is all that can be done, which is right for every centreline mount.

    The facing reflects either way: as a ``baseRotationGlobal`` euler, through
    the same rotation reflection props already use, or as a legacy ``normal``
    vector negating its x.
    """
    offset = vector_from_row(source_row, "refBaseTranslation")
    if offset is None:
        offset = vector_from_row(source_row, "offset")
    rotation = vector_from_row(source_row, "baseRotationGlobal")
    normal = vector_from_row(source_row, "normal")
    if offset is not None:
        if reference_position is None:
            offset = (-offset[0], offset[1], offset[2])
        else:
            # 2026-09-05: a swapped asymmetric wing mirror uses a different
            # reference node. Reflect the source world point, then measure
            # from the destination node in all three axes (etkc differs in y).
            target_reference = target_reference_position or reference_position
            offset = tuple(
                (reference_position[axis] + offset[axis]) * (-1 if axis == 0 else 1)
                - target_reference[axis]
                for axis in range(3)
            )
    return (
        offset,
        mirrored_base_rotation_global(rotation) if rotation is not None else None,
        (-normal[0], normal[1], normal[2]) if normal is not None else None,
    )


# 2026-10-25: ui-vue/src/modules/vehicleConfig/views/Mirrors.vue shows a
# mirrors row's icon and label as written and places it by UiColumn (falling
# back to the mesh name's _L/_R). The game's icon set and position labels come
# in left/right pairs (mirrorLeftBig/mirrorRightBig, position.topleft/
# position.topright), so a row that crosses the car swaps them.
MIRROR_ROW_SIDE_FIELDS = (("icon", "Left", "Right"), ("label", "left", "right"), ("UiColumn", "left", "right"))


def _swap_mirror_row_side(content: str) -> str:
    for key, left, right in MIRROR_ROW_SIDE_FIELDS:
        content = re.sub(
            rf'("{key}"\s*:\s*")([^"]*)(")',
            lambda match, left=left, right=right: (
                match.group(1) + swap_token_pair(match.group(2), left, right) + match.group(3)
            ),
            content,
        )
    return content


def rewrite_mirror_rows(
    array_text: str,
    mesh_map: dict[str, str],
    mirror_plane_sources: dict[str, str],
    node_positions: dict[str, tuple[float, float, float]] | None = None,
    crossing: bool = False,
) -> str:
    """Carry a part's ``mirrors`` rows onto its converted meshes.

    Three things change. The mesh column is a binding: ``addMirror(mesh, ...)``
    looks the name up among the meshes the part renders, so a row still naming
    the pre-conversion mesh binds nothing and the glass stops reflecting
    altogether. The offset moves the glass to the mirror image of where it sat.
    And the plane's facing is re-aimed at the seat the driver has moved to.

    The node columns are not among them: the Covet keeps ``rf1,rf1r,rf2`` across
    both hands, and the offset is measured from them. ``node_positions`` is what
    lets the offset reflect the glass rather than merely negate; see
    :func:`_reflected_mirror_plane`.

    2026-09-05: ``mirror_plane_sources`` maps a mesh to the authored row it
    reflects. A swapped mount inherits the opposite row, measured from its own
    reference node (2026-10-22: every Swap Mesh; Replace Source only where the
    mounts are asymmetric).

    2026-10-25: ``crossing`` is a part relocated to the opposite slot, whose
    node ids the relocation renames to their mirror twins (links.lua resolves
    the row's ``idRef:``/``id1:``/``id2:`` like any other node link). Its plane
    is measured from that mirrored reference, and its UI side swaps.
    """
    node_positions = node_positions or {}
    out_lines: list[str] = []
    for line in array_text.splitlines(keepends=True):
        content = line
        ending = ""
        if content.endswith("\r\n"):
            content, ending = content[:-2], "\r\n"
        elif content.endswith("\n"):
            content, ending = content[:-1], "\n"

        mesh = mirror_row_mesh(content)
        if mesh and mesh != "mesh":
            source_row = mirror_plane_sources.get(mesh)
            if source_row is not None:
                reference = mirror_row_node_ids(source_row)
                target_reference = mirror_row_node_ids(content)
                target_position = node_positions.get(target_reference[0]) if target_reference else None
                if crossing and target_position is not None:
                    target_position = (-target_position[0], target_position[1], target_position[2])
                offset, rotation, normal = _reflected_mirror_plane(
                    source_row,
                    node_positions.get(reference[0]) if reference else None,
                    target_position,
                )
                if offset is not None:
                    key = (
                        "offset"
                        if vector_pattern("offset").search(content)
                        and not vector_pattern("refBaseTranslation").search(content)
                        else "refBaseTranslation"
                    )
                    content = replace_or_append_inline_vector(content, key, offset)
                if rotation is not None:
                    content = replace_or_append_inline_vector(
                        content, "baseRotationGlobal", rotation
                    )
                if normal is not None:
                    content = replace_or_append_inline_vector(content, "normal", normal)
            if crossing:
                content = _swap_mirror_row_side(content)
            new_mesh = mesh_map.get(mesh)
            if new_mesh and new_mesh != mesh:
                content = MIRROR_ROW_MESH_RE.sub(
                    lambda match: f'{match.group(1)}"{new_mesh}"', content, count=1
                )
        out_lines.append(content + ending)
    return "".join(out_lines)


def swap_token_pair(value: str, left: str, right: str) -> str:
    left_marker = "\0LEFT_SIDE_TOKEN\0"
    right_marker = "\0RIGHT_SIDE_TOKEN\0"
    return value.replace(left, left_marker).replace(right, right_marker).replace(
        left_marker,
        right,
    ).replace(right_marker, left)


def mirror_lateral_node_id(value: str) -> str:
    token_pairs = (
        ("_FL", "_FR"),
        ("_FRONTLEFT", "_FRONTRIGHT"),
        ("_FrontLeft", "_FrontRight"),
        ("_frontLeft", "_frontRight"),
        ("_frontleft", "_frontright"),
        ("_RL", "_RR"),
        ("_REARLEFT", "_REARRIGHT"),
        ("_RearLeft", "_RearRight"),
        ("_rearLeft", "_rearRight"),
        ("_rearleft", "_rearright"),
        ("_LEFT", "_RIGHT"),
        ("_Left", "_Right"),
        ("_left", "_right"),
        ("_L", "_R"),
        ("_l", "_r"),
        ("-FL", "-FR"),
        ("-fl", "-fr"),
        ("-RL", "-RR"),
        ("-rl", "-rr"),
        ("-LEFT", "-RIGHT"),
        ("-Left", "-Right"),
        ("-left", "-right"),
        ("-L", "-R"),
        ("-l", "-r"),
        (".FL", ".FR"),
        (".fl", ".fr"),
        (".RL", ".RR"),
        (".rl", ".rr"),
        (".LEFT", ".RIGHT"),
        (".Left", ".Right"),
        (".left", ".right"),
        (".L", ".R"),
        (".l", ".r"),
    )
    for left, right in token_pairs:
        if left in value or right in value:
            return swap_token_pair(value, left, right)

    if value.endswith("ll"):
        return value[:-2] + "rr"
    if value.endswith("rr"):
        return value[:-2] + "ll"
    if value.endswith("l"):
        return value[:-1] + "r"
    if value.endswith("r"):
        return value[:-1] + "l"
    return value


def build_node_mirror_map(
    node_positions: dict[str, tuple[float, float, float]],
    *, node_ids: Iterable[str] | None = None,
) -> dict[str, str]:
    mirror_map: dict[str, str] = {}
    items = list(node_positions.items())
    sources = items if node_ids is None else ((n, node_positions[n]) for n in node_ids if n in node_positions)
    for node_id, (x, y, z) in sources:
        if abs(x) < 1e-5:
            mirror_map[node_id] = node_id
            continue
        best: tuple[float, str] | None = None
        for candidate_id, (cx, cy, cz) in items:
            if candidate_id == node_id:
                continue
            same_side_penalty = 10.0 if x * cx > 0 and abs(x) > 0.02 and abs(cx) > 0.02 else 0.0
            score = same_side_penalty + abs(cx + x) * 4.0 + abs(cy - y) + abs(cz - z)
            if best is None or score < best[0]:
                best = (score, candidate_id)
        if best is not None and best[0] <= 0.18:
            mirror_map[node_id] = best[1]
    return mirror_map


def mirror_camera_reference(value: str, node_mirror_map: dict[str, str]) -> str:
    mapped = node_mirror_map.get(value)
    if mapped:
        return mapped
    return mirror_lateral_node_id(value)


def rewrite_internal_camera_line(
    content: str,
    node_mirror_map: dict[str, str],
) -> tuple[str, bool]:
    row_re = re.compile(
        rf'^(?P<prefix>\s*\[\s*"(?P<row_type>(?:[^"\\]|\\.)*)"\s*,\s*)'
        rf'(?P<x>{NUMBER_RE})'
        rf'(?P<rest>\s*,\s*{NUMBER_RE}\s*,\s*{NUMBER_RE}.*)$'
    )
    match = row_re.match(content)
    if match is None:
        return content, False

    x_value = -float(match.group("x"))
    if abs(x_value) < 1e-9:
        x_value = 0.0
    rest = match.group("rest")
    option_start = rest.find("{")
    if option_start >= 0:
        id_span = rest[:option_start]
        options = rest[option_start:]
    else:
        id_span = rest
        options = ""
    id_span = re.sub(
        r'"((?:[^"\\]|\\.)*)"',
        lambda item: f'"{mirror_camera_reference(item.group(1), node_mirror_map)}"',
        id_span,
    )
    return f"{match.group('prefix')}{transform_helpers.format_num(x_value)}{id_span}{options}", True


# The engine derives asymmetric first-person behavior (look-back direction,
# which side the head sticks out of the window) from the "driver"/"dash" row's
# rightHandCamera flag (lua/ge/extensions/core/cameraModes/driver.lua), so a
# mirror conversion must flip it alongside the x coordinate and node ids.
# Vanilla LHD/RHD pairs (bx, covet, miramar) differ by exactly these three edits.
CAMERA_HAND_FLAG_RE = re.compile(r'("rightHand(?:Camera|Door)"\s*:\s*)(true|false)')
# indent restricted to [ \t] so the match can't start on a masked comment line
# above the row and swallow its newline into the captured indent
CAMERA_DRIVER_ROW_RE = re.compile(r'^([ \t]*)\[[ \t]*"(?:dash|driver)"', re.MULTILINE)


def rewrite_internal_cameras(
    array_text: str,
    node_mirror_map: dict[str, str],
    target_hand: str = HAND_RHD,
) -> str:
    out_lines: list[str] = []
    for line in array_text.splitlines(keepends=True):
        line_ending = ""
        content = line
        if content.endswith("\r\n"):
            content, line_ending = content[:-2], "\r\n"
        elif content.endswith("\n"):
            content, line_ending = content[:-1], "\n"
        rewritten, _changed = rewrite_internal_camera_line(content, node_mirror_map)
        out_lines.append(rewritten + line_ending)
    out = "".join(out_lines)
    masked = transform_helpers.mask_comments_preserve_offsets(out)
    flag_matches = list(CAMERA_HAND_FLAG_RE.finditer(masked))
    flag_value = "true" if target_hand == HAND_RHD else "false"
    if flag_matches:
        for match in reversed(flag_matches):
            out = out[: match.start(2)] + flag_value + out[match.end(2) :]
    else:
        driver_row = CAMERA_DRIVER_ROW_RE.search(masked)
        if driver_row is not None:
            indent = driver_row.group(1)
            newline = "\r\n" if "\r\n" in out else "\n"
            out = (
                out[: driver_row.start()]
                + f'{indent}{{"rightHandCamera":{flag_value}}},{newline}'
                + out[driver_row.start() :]
            )
    return out


def part_has_transformable_internal_camera(
    part_body: str,
    node_mirror_map: dict[str, str],
) -> bool:
    cameras = transform_helpers.extract_named_array(part_body, "camerasInternal")
    if not cameras:
        return False
    rewritten = rewrite_internal_cameras(cameras, node_mirror_map)
    if rewritten == cameras:
        return False
    # 2026-10-19: a camera on the centreline whose beams go to a left/right
    # symmetric set of nodes comes back with the same set in another order.
    # camera.lua processOnboard adds one beam per id1..id8, so the order is
    # nothing: BeamNG 0.40's occupant_generic camera (x 0, beams to 4l/4r and
    # 2l/2r) was cloned for it alone, and every converted trim then shipped a
    # frozen copy of the game's shared occupant part.
    return _camera_signature(rewritten) != _camera_signature(cameras)


def _camera_signature(array_text: str) -> list[tuple[object, ...]]:
    """Each camera row as its x, its unordered beam ids and its options."""
    signature: list[tuple[object, ...]] = []
    for line in array_text.splitlines():
        match = re.match(
            rf'^\s*\[\s*"(?:[^"\\]|\\.)*"\s*,\s*(?P<x>{NUMBER_RE})(?P<rest>\s*,.*)$', line
        )
        if match is None:
            signature.append((line.strip(),))
            continue
        rest = match.group("rest")
        option_start = rest.find("{")
        ids = rest if option_start < 0 else rest[:option_start]
        options = "" if option_start < 0 else rest[option_start:]
        signature.append((
            round(float(match.group("x")), 9),
            tuple(sorted(re.findall(r'"((?:[^"\\]|\\.)*)"', ids))),
            re.sub(r"\s+", "", options),
        ))
    return signature


# Arrays whose leading columns are node ids. Rewriting them by "any quoted
# value that is a known node id" is safe because the map only ever contains
# ids that really exist in this vehicle -- unlike a textual _L/_R guess, which
# would happily turn the material name bx_floor into bx_flool.
_NODE_REFERENCE_ARRAYS = (
    "beams",
    "triangles",
    "quads",
    "hydros",
    "ropes",
    "rails",
    "slidenodes",
    "torsionbars",
    "refNodes",
)

_QUOTED_STRING_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')


def build_lateral_name_map(names: Iterable[str]) -> dict[str, str]:
    """Pair up names that differ only by a left/right token.

    The pairing must be confirmed from both ends: ``mirror_lateral_node_id``
    falls back to swapping a trailing l/r, which turns the group ``bx_floor``
    into the non-existent ``bx_flool``. Requiring the swapped name to be a real
    name too keeps that guess from ever reaching the output.
    """
    known = set(names)
    return {
        name: swapped
        for name in known
        if (swapped := mirror_lateral_node_id(name)) != name and swapped in known
    }


def relocated_reference(value: str, mirror_map: dict[str, str], known: set[str]) -> str:
    """Mirror one node id or group name, or leave it alone.

    Falls back to the lateral name swap only when the swapped name is itself
    known, so an id with no twin stays put instead of becoming a dangling
    reference.
    """
    mapped = mirror_map.get(value)
    if mapped:
        return mapped
    swapped = mirror_lateral_node_id(value)
    if swapped != value and swapped in known:
        return swapped
    return value


def _is_node_link(key: object) -> bool:
    """Whether a table header cell is a node link, as the game reads one.

    2026-10-25: links.lua/prepareLinksDestructive treats a cell key of the form
    ``name:section`` as a link into that section (``nodes`` when empty), unless
    the name is bracketed like a flexbody's ``[group]:``.
    """
    if not isinstance(key, str):
        return False
    parts = key.split(":")
    return len(parts) == 2 and not re.search(r"\[.*\]", parts[0]) and parts[1] in ("", "nodes")


def _node_link_sections(part_body: str) -> tuple[str, ...]:
    """Every section of a part whose rows link to nodes.

    2026-10-25: links.lua resolves node links in every section, not a fixed
    list. A relocated Percheron mirror kept its ``mirrors`` row on the left
    mirror's ``mi11l`` because that section was not in the list, so its view
    plane hung off the other door.
    """
    sections = set(_NODE_REFERENCE_ARRAYS)
    try:
        decoded = sjson.decode(part_body)
    except (ValueError, TypeError):
        return tuple(sorted(sections))
    bodies = decoded.values() if isinstance(decoded, dict) else ()
    for body in bodies:
        if not isinstance(body, dict):
            continue
        for section, table in body.items():
            if (section != "nodes" and isinstance(table, list) and table and isinstance(table[0], list)
                    and any(_is_node_link(cell) for cell in table[0])):
                sections.add(section)
    return tuple(sorted(sections))


def mirror_quoted_references(
    array_text: str,
    mirror_map: dict[str, str],
    known: set[str],
) -> str:
    return _QUOTED_STRING_RE.sub(
        lambda match: f'"{relocated_reference(match.group(1), mirror_map, known)}"',
        array_text,
    )


def mirror_node_rows(
    array_text: str,
    mirror_map: dict[str, str],
    known_nodes: set[str],
    group_map: dict[str, str],
    known_groups: set[str],
) -> str:
    """Rename node ids, negate posX, and swap group names in a nodes table."""
    out: list[str] = []
    cursor = 0
    idx = 1 if array_text.startswith("[") else 0
    while idx < len(array_text):
        if array_text[idx] != "[":
            idx += 1
            continue
        end = transform_helpers.find_matching(array_text, idx, "[", "]")
        row = array_text[idx:end]
        out.append(array_text[cursor:idx])
        out.append(_mirror_node_row(row, mirror_map, known_nodes, group_map, known_groups))
        cursor = end
        idx = end
    out.append(array_text[cursor:])
    # Group names also appear as bare {"group":...} directives between rows,
    # which carry to every following row and so must be swapped too.
    return _mirror_group_directives("".join(out), group_map, known_groups)


def _mirror_node_row(
    row: str,
    mirror_map: dict[str, str],
    known_nodes: set[str],
    group_map: dict[str, str],
    known_groups: set[str],
) -> str:
    values = split_top_level_values(row.lstrip("[").rstrip("]"))
    if len(values) < 4:
        return _mirror_group_directives(row, group_map, known_groups)
    name = values[0].strip()
    if not (name.startswith('"') and name.endswith('"')):
        return row
    node_id = name[1:-1]
    if node_id in {"id", "id:"}:
        return row

    new_id = relocated_reference(node_id, mirror_map, known_nodes)
    row = transform_helpers.replace_first(row, f'"{node_id}"', f'"{new_id}"')

    match = re.search(rf'"{re.escape(new_id)}"\s*,\s*({NUMBER_RE})', row)
    if match is not None:
        flipped = -float(match.group(1))
        if abs(flipped) < 1e-9:
            flipped = 0.0
        row = row[: match.start(1)] + transform_helpers.format_num(flipped) + row[match.end(1) :]
    return _mirror_group_directives(row, group_map, known_groups)


def _mirror_group_directives(
    text: str,
    group_map: dict[str, str],
    known_groups: set[str],
) -> str:
    def replace(match: re.Match[str]) -> str:
        body = match.group(2)
        swapped = _QUOTED_STRING_RE.sub(
            lambda inner: f'"{relocated_reference(inner.group(1), group_map, known_groups)}"',
            body,
        )
        return f"{match.group(1)}{swapped}"

    return re.sub(
        r'("group"\s*:\s*)((?:\[[^\]]*\])|(?:"(?:[^"\\]|\\.)*"))',
        replace,
        text,
    )


def mirror_flexbody_group_lists(
    array_text: str,
    group_map: dict[str, str],
    known_groups: set[str],
) -> str:
    """Swap the [group]: column of every flexbody row to the other side."""
    out: list[str] = []
    cursor = 0
    idx = 1 if array_text.startswith("[") else 0
    while idx < len(array_text):
        if array_text[idx] != "[":
            idx += 1
            continue
        end = transform_helpers.find_matching(array_text, idx, "[", "]")
        row = array_text[idx:end]
        out.append(array_text[cursor:idx])
        group_start = row.find("[", 1)
        if group_start == -1:
            out.append(row)
        else:
            try:
                group_end = transform_helpers.find_matching(row, group_start, "[", "]")
            except ValueError:
                out.append(row)
            else:
                groups = mirror_quoted_references(
                    row[group_start:group_end], group_map, known_groups
                )
                out.append(row[:group_start] + groups + row[group_end:])
        cursor = end
        idx = end
    out.append(array_text[cursor:])
    return "".join(out)


def relocate_slot_rows(
    array_text: str,
    slot_map: dict[str, str],
    known_slots: set[str],
) -> str:
    """Point a relocated part's child slots at their opposite-side names.

    The nodeMove x on those rows is negated with them: a race seat mounted at
    x=+0.35 by its parent slot has to be mounted at x=-0.35 once the part it
    hangs off has crossed the car.
    """
    text = mirror_quoted_references(array_text, slot_map, known_slots)
    return re.sub(
        r'("node(?:Move|Offset)\d*"\s*:\s*\{[^}]*?"x"\s*:\s*)(' + NUMBER_RE + r")",
        lambda match: f"{match.group(1)}{transform_helpers.format_num(-float(match.group(2)))}",
        text,
    )


def relocate_part_for_slot(
    part_body: str,
    relocation: SlotRelocation,
    node_mirror_map: dict[str, str],
    known_nodes: set[str],
    group_map: dict[str, str],
    known_groups: set[str],
    slot_map: dict[str, str],
    known_slots: set[str],
) -> str:
    """Rebuild a part to live in the paired slot on the other side.

    This is the fallback for a slot pair with no authored counterpart part.
    Unlike ``clone_part_for_target``, which only ever restyles a part's visual
    rows, this rewrites the part's own structure: its slotType, its node ids
    and x coordinates, every reference to those ids, its flexbody group
    bindings and its child slot names.
    """
    out = re.sub(
        r'("slotType"\s*:\s*")([^"]*)(")',
        lambda match: f"{match.group(1)}{relocation.target_slot}{match.group(3)}",
        part_body,
        count=1,
    )
    out = transform_helpers.replace_array_region(
        out,
        "nodes",
        lambda text: mirror_node_rows(
            text, node_mirror_map, known_nodes, group_map, known_groups
        ),
    )
    edits = [(key, lambda text: mirror_quoted_references(text, node_mirror_map, known_nodes))
             for key in _node_link_sections(out)]
    edits.append((
        "flexbodies",
        lambda text: mirror_flexbody_group_lists(text, group_map, known_groups),
    ))
    for key in ("slots", "slots2"):
        edits.append((key, lambda text: relocate_slot_rows(text, slot_map, known_slots)))
    out = transform_helpers.replace_array_regions(out, edits)
    offset = relocation.node_offset
    if any(abs(value) > 1e-9 for value in offset):
        out = _inject_node_move(out, offset)
    return out


def _inject_node_move(part_body: str, offset: tuple[float, float, float]) -> str:
    """Nudge a relocated part back to the mirror of where it started.

    The target slot applies its own nodeMove to whatever lands in it. When the
    two paired slots are not mirror images -- a co-driver seat set further back
    and higher -- that would drag the part to the wrong place, so the
    difference is cancelled out here.

    A part that owns nodes is moved by a nodeMove directive so its physics
    follows. A part that owns none is purely a mesh hung off someone else's
    nodes, so its flexbody rows are offset instead.
    """
    directive = (
        '{"nodeMove":{'
        f'"x":{transform_helpers.format_num(offset[0])},'
        f'"y":{transform_helpers.format_num(offset[1])},'
        f'"z":{transform_helpers.format_num(offset[2])}'
        "}},"
    )

    def insert(text: str) -> str:
        idx = 1 if text.startswith("[") else 0
        while idx < len(text) and text[idx] != "[":
            idx += 1
        if idx >= len(text):
            return text
        # After the header row, so the directive applies to every node row.
        end = transform_helpers.find_matching(text, idx, "[", "]")
        return text[: end + 1] + "\n         " + directive + text[end + 1 :]

    if transform_helpers.extract_named_array(part_body, "nodes"):
        return transform_helpers.replace_array_region(part_body, "nodes", insert)
    return transform_helpers.replace_array_region(
        part_body,
        "flexbodies",
        lambda text: _offset_flexbody_rows(text, offset),
    )


def _offset_flexbody_rows(array_text: str, offset: tuple[float, float, float]) -> str:
    out: list[str] = []
    cursor = 0
    idx = 1 if array_text.startswith("[") else 0
    while idx < len(array_text):
        if array_text[idx] != "[":
            idx += 1
            continue
        end = transform_helpers.find_matching(array_text, idx, "[", "]")
        row = array_text[idx:end]
        out.append(array_text[cursor:idx])
        if flexbody_row_mesh(row):
            current = vector_from_row(row, "pos") or (0.0, 0.0, 0.0)
            moved = tuple(current[axis] + offset[axis] for axis in range(3))
            out.append(replace_or_append_inline_vector(row + "]", "pos", moved)[:-1])
        else:
            out.append(row)
        cursor = end
        idx = end
    out.append(array_text[cursor:])
    return "".join(out)


def rewrite_child_slot_defaults(
    array_text: str,
    child_part_map: dict[str, str],
    default_column: int,
    child_slot_suffix: str | None = None,
) -> str:
    """Point child slot defaults at generated counterparts when they exist.

    For slots2, callers may also suffix the slot id/name. BeamNG config
    selections are keyed by that name, so a handed subtree needs a handed slot
    name to keep stale selections from the opposite-hand tree from overriding
    the generated default.
    """
    if not child_part_map:
        return array_text
    return _rewrite_top_level_rows(
        array_text,
        lambda row: _rewrite_slot_default_row(
            row,
            child_part_map,
            default_column,
            child_slot_suffix,
        ),
    )


def _slot_row_columns(row: str) -> list[tuple[int, int]]:
    """Span of each top-level column in one ``[...]`` row, brackets excluded."""
    columns: list[tuple[int, int]] = []
    start = 1 if row.startswith("[") else 0
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(row)):
        ch = row[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch in "[{":
            depth += 1
            continue
        if ch in "]}":
            if depth == 0 and ch == "]":
                columns.append((start, idx))
                break
            depth -= 1
            continue
        if ch == "," and depth == 0:
            columns.append((start, idx))
            start = idx + 1
    return columns


def _rewrite_slot_default_row(
    row: str,
    child_part_map: dict[str, str],
    default_column: int,
    child_slot_suffix: str | None = None,
) -> str:
    columns = _slot_row_columns(row)
    if default_column >= len(columns):
        return row

    col_start, col_end = columns[default_column]
    value = row[col_start:col_end]
    match = re.match(r'(\s*)"((?:[^"\\]|\\.)*)"(\s*)$', value)
    if match is None:
        return row
    try:
        part_id = json.loads(f'"{match.group(2)}"')
    except Exception:
        part_id = match.group(2)
    replacement = child_part_map.get(part_id)
    if not replacement:
        return row

    replacements = [
        (col_start, col_end, f'{match.group(1)}"{replacement}"{match.group(3)}')
    ]
    if child_slot_suffix and columns:
        slot_start, slot_end = columns[0]
        slot_value = row[slot_start:slot_end]
        slot_match = re.match(r'(\s*)"((?:[^"\\]|\\.)*)"(\s*)$', slot_value)
        if slot_match is not None:
            try:
                slot_id = json.loads(f'"{slot_match.group(2)}"')
            except Exception:
                slot_id = slot_match.group(2)
            if slot_id not in {"type", "name"} and not slot_id.endswith(child_slot_suffix):
                replacements.append(
                    (
                        slot_start,
                        slot_end,
                        f'{slot_match.group(1)}"{slot_id}{child_slot_suffix}"{slot_match.group(3)}',
                    )
                )

    for start, end, value in sorted(replacements, reverse=True):
        row = row[:start] + value + row[end:]
    return row


# ---------------------------------------------------------------------------
# Interaction triggers ("triggers2" / "triggers")
#
# A trigger box is not placed in vehicle space. Its idRef/idX/idY columns name
# three nodes that build a local frame and the translation columns are metres
# along that frame -- the same scheme props use. BeamNG builds the frame as
# (lua/ge/extensions/core/vehicle/triggerLabelPlacement.lua, computeTriggerBasis):
#
#     x = norm(pX - pRef)
#     z = norm((pY - pRef) x (pX - pRef))
#     y = norm(-(z x x))
#
# Reflecting the three nodes across the y-z plane gives x' = Mx, y' = My and
# z' = -Mz: the frame flips in z alone. So a mirrored trigger keeps its x/y
# offsets and negates z. Its euler columns are a separate matter -- see
# _mirror_euler -- because they are applied about world axes, not the frame.
# Vanilla confirms both halves -- etk800's door_FR_int -> door_FL_int is exactly
# baseTranslation.z 0.085 -> -0.085 and baseRotation.x -12 -> 12, and bx's
# interior_lhd -> interior_rhd repoints every ref triple the same way.
#
# Which triggers move is not decided here. A trigger is declared inside a part,
# so it inherits that part's fate: door handles stay put because the door part
# is never cloned, the dash cluster mirrors because the dash part is.
# ---------------------------------------------------------------------------

TRIGGER_SECTIONS = ("triggers2", "triggers")
_TRIGGER_NODE_COLUMNS = ("idRef", "idX", "idY")
_TRIGGER_TRANSLATION_COLUMNS = ("baseTranslation", "translation")
_TRIGGER_ROTATION_COLUMNS = ("baseRotation", "rotation")
# 2026-10-19: BeamNG 0.40 lets a trigger row place its box at a vehicle-space
# point instead, from its trailing options -- events.lua processTriggers passes
# each of these through jbeamUtils.getPosAfterNodeRotateOffsetMove to
# setBaseTranslationGlobal*, overriding the frame-relative baseTranslation. 103
# stock rows across 38 vehicles do (the Ardente and Vivace sunvisors among
# them, whose refs are roof nodes). The row-level nodeOffset/nodeMove the engine
# adds on top is not modelled, exactly as for a prop's baseTranslationGlobal.
_TRIGGER_GLOBAL_TRANSLATION_KEYS = (
    "baseTranslationGlobal",
    "baseTranslationGlobalElastic",
    "baseTranslationGlobalRigid",
)
_BARE_VECTOR_RE = re.compile(
    rf'\{{\s*"x"\s*:\s*(?P<x>{NUMBER_RE})\s*,'
    rf'\s*"y"\s*:\s*(?P<y>{NUMBER_RE})\s*,'
    rf'\s*"z"\s*:\s*(?P<z>{NUMBER_RE})\s*\}}'
)

Vec3 = tuple[float, float, float]
# What a trigger can be attributed to, in order of precision: prop rest
# pivots, anchor node -> transform via flexbody node groups, and flexbody
# world bounds for the panels a box is set into.
TriggerMatrix = list[list[float]]
# 2026-11-04: X-only owners retain their scalar; Y/Z corrections carry XYZ.
TriggerOwnerTransform = tuple[str, float | Vec3, TriggerMatrix | None]
TriggerOwners = tuple[
    list[tuple[Vec3, str, float | Vec3, TriggerMatrix | None]],
    dict[str, tuple[str, float | Vec3]],
    list[tuple[Vec3, Vec3, str, float | Vec3]],
]


def _vec_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_normalized(v: Vec3) -> Vec3 | None:
    length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) ** 0.5
    if length < 1e-9:
        return None
    return (v[0] / length, v[1] / length, v[2] / length)


def trigger_frame(p_ref: Vec3, p_x: Vec3, p_y: Vec3) -> tuple[Vec3, Vec3, Vec3, Vec3] | None:
    """The orthonormal frame BeamNG derives from a trigger's three ref nodes."""
    nx = tuple(p_x[i] - p_ref[i] for i in range(3))
    ny = tuple(p_y[i] - p_ref[i] for i in range(3))
    x_axis = _vec_normalized(nx)
    z_axis = _vec_normalized(_vec_cross(ny, nx))
    if x_axis is None or z_axis is None:
        return None
    y_axis = _vec_normalized(tuple(-c for c in _vec_cross(z_axis, x_axis)))
    if y_axis is None:
        return None
    return (p_ref, x_axis, y_axis, z_axis)


def trigger_placement_frame(
    p_ref: Vec3, p_x: Vec3, p_y: Vec3
) -> tuple[Vec3, Vec3, Vec3, Vec3] | None:
    """The frame an offset is measured along -- y NOT orthogonalised.

    triggerLabelPlacement.lua squares the frame up before using it, but that
    is for orienting a label; the engine's own placement does not. Measured
    against VehicleTrigger:getCenter() (scripts/dump_triggers.lua), taking y
    straight from pY - pRef places all 19 of a vanilla etk800's triggers
    exactly; squaring it up first leaves a 9.7 mm median and 36 mm worst, and
    only 4 of the 19 exact.

    It shows up only where the two ref vectors are not perpendicular, which is
    why dash-mounted boxes were always exact and door-mounted ones were tens
    of millimetres out -- and why one skewed-frame case was exact anyway: its
    offset has no y component to be wrong about.

    Orientation is a separate question and does use the squared-up frame; see
    trigger_box_axes.
    """
    nx = tuple(p_x[i] - p_ref[i] for i in range(3))
    ny = tuple(p_y[i] - p_ref[i] for i in range(3))
    x_axis = _vec_normalized(nx)
    y_axis = _vec_normalized(ny)
    z_axis = _vec_normalized(_vec_cross(ny, nx))
    if x_axis is None or y_axis is None or z_axis is None:
        return None
    return (p_ref, x_axis, y_axis, z_axis)


def mirror_trigger_offset(
    values: Vec3,
    source_frame: tuple[Vec3, Vec3, Vec3, Vec3],
    target_frame: tuple[Vec3, Vec3, Vec3, Vec3],
) -> Vec3:
    """Re-express a ref-frame offset so it lands on the mirrored world point.

    Going through world space rather than just negating z matters when the two
    node triples are not perfect mirrors of each other: the mesh is mirrored
    exactly, so the box has to follow the geometry, not the node asymmetry.
    """
    origin, x_axis, y_axis, z_axis = source_frame
    world = tuple(
        origin[i] + values[0] * x_axis[i] + values[1] * y_axis[i] + values[2] * z_axis[i]
        for i in range(3)
    )
    mirrored = (-world[0], world[1], world[2])
    target_origin, target_x, target_y, target_z = target_frame
    delta = tuple(mirrored[i] - target_origin[i] for i in range(3))
    return tuple(
        sum(delta[i] * axis[i] for i in range(3))
        for axis in (target_x, target_y, target_z)
    )


def local_to_world(frame: tuple[Vec3, Vec3, Vec3, Vec3], values: Vec3) -> Vec3:
    origin, x_axis, y_axis, z_axis = frame
    return tuple(
        origin[i] + values[0] * x_axis[i] + values[1] * y_axis[i] + values[2] * z_axis[i]
        for i in range(3)
    )


def _solve_along_axes(axes: tuple[Vec3, Vec3, Vec3], vector: Vec3) -> Vec3:
    """The three coefficients that rebuild ``vector`` from ``axes``.

    A real solve rather than three dot products, because the frame an offset
    is measured along is not orthonormal -- see trigger_placement_frame. The
    transpose only inverts an orthonormal basis, so dotting silently returns
    the wrong offset the moment the two ref vectors are not perpendicular,
    and badly wrong once a repointed triple spans the whole car.
    """
    rows = [[axes[0][i], axes[1][i], axes[2][i], vector[i]] for i in range(3)]
    for column in range(3):
        pivot = max(range(column, 3), key=lambda r: abs(rows[r][column]))
        rows[column], rows[pivot] = rows[pivot], rows[column]
        lead = rows[column][column]
        if abs(lead) < 1e-12:
            # Collinear axes: no unique answer, so fall back to the projection
            # rather than dividing by nothing.
            return tuple(
                sum(vector[i] * axis[i] for i in range(3)) for axis in axes
            )
        rows[column] = [value / lead for value in rows[column]]
        for other in range(3):
            if other == column or not rows[other][column]:
                continue
            factor = rows[other][column]
            rows[other] = [
                rows[other][k] - factor * rows[column][k] for k in range(4)
            ]
    return (rows[0][3], rows[1][3], rows[2][3])


def world_to_local(frame: tuple[Vec3, Vec3, Vec3, Vec3], point: Vec3) -> Vec3:
    origin, x_axis, y_axis, z_axis = frame
    delta = tuple(point[i] - origin[i] for i in range(3))
    return _solve_along_axes((x_axis, y_axis, z_axis), delta)


def _matrix_transform_vector(matrix: TriggerMatrix, vector: Vec3) -> Vec3:
    x, y, z = vector
    return (
        matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z,
        matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z,
        matrix[2][0] * x + matrix[2][1] * y + matrix[2][2] * z,
    )


def _owner_transform_point(
    point: Vec3,
    action: str,
    delta: float,
    matrix: TriggerMatrix | None = None,
) -> Vec3:
    if matrix is not None:
        return transform_helpers.transform_point(matrix, point)
    if action in _REFLECTING_ACTIONS:
        # The reflection lands the point on the far side; the delta is the
        # Move X nudge laid on top of it, and is zero unless one was typed.
        return add_offset((-point[0], point[1], point[2]), delta)
    if action == "translate":
        return add_offset(point, delta)
    return point


def _owner_transform_vector(
    vector: Vec3,
    action: str,
    matrix: TriggerMatrix | None = None,
) -> Vec3:
    if matrix is not None:
        return _matrix_transform_vector(matrix, vector)
    if action in _REFLECTING_ACTIONS:
        return (-vector[0], vector[1], vector[2])
    return vector


def transform_trigger_position(
    values: Vec3,
    source_frame: tuple[Vec3, Vec3, Vec3, Vec3],
    target_frame: tuple[Vec3, Vec3, Vec3, Vec3],
    action: str,
    delta: float,
    matrix: TriggerMatrix | None = None,
) -> Vec3:
    """Apply a mesh-owner transform to a trigger point.

    The authored numbers are in the trigger ref-node frame, while the mesh
    verdicts are world-space operations. So the same transform used for a prop
    or flexbody has to be applied between frame conversions.
    """
    return world_to_local(
        target_frame,
        _owner_transform_point(local_to_world(source_frame, values), action, delta, matrix),
    )


def transform_trigger_vector(
    values: Vec3,
    source_frame: tuple[Vec3, Vec3, Vec3, Vec3],
    target_frame: tuple[Vec3, Vec3, Vec3, Vec3],
    action: str,
    matrix: TriggerMatrix | None = None,
) -> Vec3:
    """Apply only the linear part of a mesh-owner transform to a free vector."""
    _origin, x_axis, y_axis, z_axis = source_frame
    world = tuple(
        values[0] * x_axis[i] + values[1] * y_axis[i] + values[2] * z_axis[i]
        for i in range(3)
    )
    transformed = _owner_transform_vector(world, action, matrix)
    return _solve_along_axes(
        (target_frame[1], target_frame[2], target_frame[3]), transformed
    )


# Mesh verdicts that reflect the geometry across the y-z plane rather than
# sliding it. These are the only ones that change the frame a trigger's columns
# are expressed in; everything else is a rigid x offset.
_REFLECTING_ACTIONS = frozenset({"mirror", "mirrorPosition"})


# How close a trigger has to sit to a prop's rest pivot to be counted as
# mounted on it. Props are hand-sized controls -- stalks, levers, switches --
# so a box further out than this is on the surrounding panel, not the control.
# On the Ardente the headlight trigger is 0.139 m from the indicator stalk it
# belongs to, while the two dash-mounted boxes are 0.268 m and 0.285 m from the
# nearest prop of any kind.
PROP_MOUNT_REACH = 0.2


def _prop_mounted_transform(
    centre: Vec3,
    prop_anchors: list[tuple[Vec3, str, float, TriggerMatrix | None]],
) -> TriggerOwnerTransform | None:
    """The prop whose rest pivot this box sits on, or None.

    The most precise of the attribution signals: a prop pivot is an exact world
    position for one discrete control, so a hit here names the actual thing the
    box labels rather than the panel it is set into.
    """
    best: tuple[float, str, float, TriggerMatrix | None] | None = None
    for position, action, delta, matrix in prop_anchors:
        distance = sum((centre[i] - position[i]) ** 2 for i in range(3)) ** 0.5
        if distance <= PROP_MOUNT_REACH and (best is None or distance < best[0]):
            best = (distance, action, delta, matrix)
    return None if best is None else (best[1], best[2], best[3])


# What the user said this trigger follows, resolved to a transform. Present
# means authoritative: a value moves the box with that mesh, and None pins it
# where it was authored. A trigger absent from the map has no answer from the
# user and falls through to the attribution ladder below.
TriggerFollowMap = dict[str, TriggerOwnerTransform | None]


def _owning_transform(
    centre: Vec3,
    ref_node: str,
    owners: TriggerOwners,
) -> TriggerOwnerTransform | None:
    """What happened to the geometry this trigger is mounted on.

    Two exact signals, in order: the prop whose rest pivot the box sits on, and
    failing that the flexbody that claims the box's anchor node. Returns None
    when neither resolves -- there is deliberately no default, because guessing
    moves a box onto geometry that never went anywhere.

    This is the fallback, not the authority: a trigger the user has explicitly
    pointed at a mesh never reaches here (see TriggerFollowMap).
    """
    prop_anchors, node_transforms, flex_bounds = owners
    mounted = _prop_mounted_transform(centre, prop_anchors)
    if mounted is not None:
        return mounted

    node_hit = node_transforms.get(ref_node)
    if node_hit is not None:
        return node_hit[0], node_hit[1], None

    # Whose geometry is the box actually inside? Smallest enclosing mesh wins,
    # so a switch panel set into a dashboard beats the dashboard itself.
    enclosing: tuple[float, str, float] | None = None
    for low, high, action, delta in flex_bounds:
        if any(centre[i] < low[i] or centre[i] > high[i] for i in range(3)):
            continue
        volume = 1.0
        for i in range(3):
            volume *= max(high[i] - low[i], 1e-6)
        if enclosing is None or volume < enclosing[0]:
            enclosing = (volume, action, delta)
    if enclosing is not None:
        return enclosing[1], enclosing[2], None
    return None


def _mirror_euler(values: Vec3) -> Vec3:
    """Mirror a trigger's euler triple across a reflected ref frame.

    Derived rather than fitted. BeamNG builds the box orientation by rotating
    the ref frame about its own evolving axes -- z by the .y column, then y by
    -.z, then x by -.x (triggerLabelPlacement.lua, applyTriggerRotationsInPlace,
    which the file states matches the C++ asyncUpdate sequence and signs). So
    the orientation is F * Rz(auto + y) * Ry(-z) * Rx(-x).

    Reflecting the ref triple gives F' = M F diag(1,1,-1), and the automatic
    yaw is invariant under reflection, so F'^T M F is diag(1,1,-1). Conjugating
    the product by that flips the sign of the two angles whose axes involve the
    frame's z, and leaves the third: .x and .z negate, .y is kept.

    Checked against every stock pair that carries a non-zero rotation. covet's
    hood_int is exact (25 -> -25), and bx's hood_int lands on the same
    orientation by another route (45/-15 authored as 45/-165, this rule gives
    -45/15 -- 0.00 degrees apart). The old rule, which kept z, put bx's box 30
    degrees out. etk800's door pair authors -0.2 on both hands where the true
    reflection is +0.2, which is 0.4 degrees and is why keeping z looked right.
    """
    return (-values[0], values[1], -values[2])


def _frames_differ_by_z_flip(
    source_frame: tuple[Vec3, Vec3, Vec3, Vec3],
    target_frame: tuple[Vec3, Vec3, Vec3, Vec3],
) -> bool:
    """True when reflecting the source frame yields the target frame flipped in z.

    Holds whenever the target triple is the source triple mirrored -- including
    ref nodes that sit on the centreline and mirror to themselves -- and is what
    makes negating euler .x/.y the exact answer.
    """
    expected = (1.0, 1.0, -1.0)
    for axis in range(3):
        source_axis = source_frame[axis + 1]
        reflected = (-source_axis[0], source_axis[1], source_axis[2])
        for other in range(3):
            target_axis = target_frame[other + 1]
            dot = sum(reflected[i] * target_axis[i] for i in range(3))
            want = expected[axis] if axis == other else 0.0
            if abs(dot - want) > 1e-6:
                return False
    return True


def mirror_trigger_vector(
    values: Vec3,
    source_frame: tuple[Vec3, Vec3, Vec3, Vec3],
    target_frame: tuple[Vec3, Vec3, Vec3, Vec3],
) -> Vec3:
    """Reflect a free vector between two ref frames, ignoring their origins.

    ``baseTranslation`` positions the box and so carries the frame origin, but
    ``translation`` is an extra offset added on top of it. Passing that through
    the point transform too would reflect the origin twice, which shows up the
    moment the target frame is not the source frame moved -- exactly the case
    when a one-sided node cage forces the anchor to stay put.
    """
    _origin, x_axis, y_axis, z_axis = source_frame
    world = tuple(
        values[0] * x_axis[i] + values[1] * y_axis[i] + values[2] * z_axis[i] for i in range(3)
    )
    mirrored = (-world[0], world[1], world[2])
    return tuple(
        sum(mirrored[i] * axis[i] for i in range(3))
        for axis in (target_frame[1], target_frame[2], target_frame[3])
    )


def _row_element_spans(row_text: str) -> list[tuple[int, int]]:
    """Top-level element spans inside one ``[...]`` jbeam row."""
    masked = transform_helpers.mask_comments_preserve_offsets(row_text)
    spans: list[tuple[int, int]] = []
    depth = 0
    in_string = False
    escape = False
    start: int | None = None
    for idx, ch in enumerate(masked):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            if start is None:
                start = idx
            continue
        if ch in "[{":
            depth += 1
            if depth == 1:
                continue
            if start is None:
                start = idx
            continue
        if ch in "]}":
            depth -= 1
            if depth == 0:
                if start is not None:
                    spans.append((start, idx))
                start = None
                break
            continue
        if depth == 1 and ch == ",":
            if start is not None:
                spans.append((start, idx))
            start = None
            continue
        if depth >= 1 and start is None and not ch.isspace():
            start = idx
    return [(s, e) for s, e in spans if row_text[s:e].strip()]


def _row_spans(array_text: str) -> list[tuple[int, int]]:
    """Spans of each ``[...]`` row inside a section body, outermost bracket included."""
    masked = transform_helpers.mask_comments_preserve_offsets(array_text)
    rows: list[tuple[int, int]] = []
    idx = 1  # array_text[0] is the section's opening bracket
    depth = 0
    in_string = False
    escape = False
    while idx < len(masked):
        ch = masked[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            idx += 1
            continue
        if ch == '"':
            in_string = True
        elif ch == "[":
            if depth == 0:
                end = transform_helpers.find_matching(array_text, idx, "[", "]")
                rows.append((idx, end))
                idx = end
                continue
            depth += 1
        elif ch == "]":
            depth -= 1
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        idx += 1
    return rows


def _row_string_value(text: str) -> str | None:
    match = re.fullmatch(r'\s*"((?:[^"\\]|\\.)*)"\s*', text)
    return match.group(1) if match else None


def trigger_column_names(array_text: str) -> list[str] | None:
    """Column names from a trigger section's header row, ``:`` markers stripped."""
    for start, end in _row_spans(array_text):
        row = array_text[start:end]
        names = [_row_string_value(row[s:e]) for s, e in _row_element_spans(row)]
        if names and names[0] == "id":
            return [name.rstrip(":") if name else "" for name in names]
        return None
    return None


# How far a candidate may sit from the reflected source position before it
# stops being that node's counterpart. Across every stock trigger ref node,
# 96.5% of the mirror map's picks land inside 1 mm and the rest split cleanly:
# authored asymmetries that still carry the lateral name, and picks 8.6 cm or
# further out that are simply the wrong node.
_MIRROR_NODE_TOLERANCE = 0.02


def _mirrored_node_id(
    node_id: str,
    node_mirror_map: dict[str, str],
    node_positions: dict[str, Vec3],
) -> str | None:
    """The node on the other side of the car, or None if there isn't one.

    The authored lateral name wins. bx's dashboard is asymmetric by design, so
    its own RHD interior repoints dsh1l -> dsh1r even though that lands 7.8 cm
    off the reflected position -- position alone cannot tell that apart from a
    mistake. The geometric map is a fuzzy cage pairer with an 0.18 scoring
    threshold, which is right for pairing a body shell but picks a dashboard
    node as the mirror of a steering column (int_strw -> dshr, 12 cm out, on
    eight stock vehicles) and on the sunburst2 spare holder hands the same node
    back for two different refs. So it is only trusted when its pick really is
    the reflected position.

    Checked against the three vehicles that ship authored LHD/RHD trigger pairs
    -- bx, etk800 and covet -- where it changes nothing.
    """
    swapped = mirror_lateral_node_id(node_id)
    if swapped != node_id and swapped in node_positions:
        return swapped
    mapped = node_mirror_map.get(node_id)
    if not mapped or mapped not in node_positions:
        return None
    if mapped == node_id:
        return mapped  # sits on the centreline and mirrors to itself
    source = node_positions[node_id]
    target = node_positions[mapped]
    reflected = (-source[0], source[1], source[2])
    if max(abs(target[i] - reflected[i]) for i in range(3)) <= _MIRROR_NODE_TOLERANCE:
        return mapped
    return None


def _replace_vector_numbers(text: str, values: Vec3) -> str | None:
    """Rewrite an inline ``{"x":..,"y":..,"z":..}`` in place, keeping its layout."""
    match = _BARE_VECTOR_RE.search(text)
    if match is None:
        original = _parse_vector(text)
        if original is None:
            return None
        rounded = tuple(round(v, 6) for v in values)
        return text if original == rounded else json.dumps(dict(zip("xyz", rounded)), separators=(",", ":"))
    out = text
    for name, value in zip(("z", "y", "x"), (values[2], values[1], values[0])):
        rounded = round(value, 6)
        if abs(rounded) < 1e-9:
            rounded = 0.0
        out = out[: match.start(name)] + transform_helpers.format_num(rounded) + out[match.end(name) :]
    return out


def _parse_vector(text: str, *, full_only: bool = False) -> Vec3 | None:
    match = _BARE_VECTOR_RE.search(text)
    if match is not None:
        return (float(match.group("x")), float(match.group("y")), float(match.group("z")))
    literal = text.strip()
    if full_only or not literal.startswith("{"):
        return None
    if literal == "{}":
        return (0., 0., 0.)
    try:
        fields = sjson.decode(literal)
    except ValueError:
        return None
    if isinstance(fields, dict) and fields.keys() <= {"x", "y", "z"} and all(
            type(value) in (int, float) for value in fields.values()):
        return tuple(fields.get(axis, 0.) for axis in "xyz")
    return None


def _mirror_box_size(values: Vec3) -> Vec3:
    # BeamNG box sizes behave like a signed local corner, not just absolute
    # extents. The Ardente dash boxes match the mirrored controls when local y
    # changes sign under the reflected trigger frame.
    #
    # Only correct when the ref triple was repointed at the mirrored nodes, so
    # that the frame itself flips in z; _reflected_box_size derives the right
    # answer either way and falls back here when it cannot.
    return (values[0], -values[1], values[2])


# How far a transformed box edge may tilt off its target axis and still be
# called that axis, as a fraction of the edge's own length. Node pairs are
# rarely exactly symmetric, so an exact test would throw away the answer over
# a couple of degrees of cage asymmetry; a tenth of the edge is about six
# degrees, well short of any edge that has genuinely swung onto another axis.
_BOX_EDGE_AXIS_TOLERANCE = 0.1


def _reflected_box_size(
    values: Vec3,
    source_axes: tuple[Vec3, Vec3, Vec3],
    target_axes: tuple[Vec3, Vec3, Vec3],
    action: str,
    matrix: TriggerMatrix | None = None,
) -> Vec3 | None:
    """The size column that grows the box the way its owner's move needs.

    A box is its corner plus three signed edge vectors, ``axis * extent``.
    Moving the box moves each edge with it, and the row can only say how far
    to grow along the axes the target frame gives it -- so the new extent is
    the transformed edge re-expressed on the matching target axis.

    Derived rather than case-split, and it reproduces the old fixed rule
    wherever that rule was right: on a repointed triple the frame flips in z,
    which is exactly what turns the frame-z extent negative. On an unrepointed
    one -- a lever whose third ref has no counterpart, so the frame stays put
    -- it is the frame-x extent that flips instead, which is what the hopper's
    transfer-case box needed and the old rule got backwards.

    The projection is taken whenever the transformed edge is near enough to
    its target axis to be about that axis, which keeps the answer for a node
    pair that is only roughly symmetric -- most of them are, and the ref
    triples that mirror cleanly are the exception. Returns None once an edge
    has swung far enough that it is no longer the same axis at all: no signed
    extent can express that, so the caller keeps its own answer rather than
    writing a box that is merely differently wrong.
    """
    extents = trigger_box_size_vector(values)
    solved: list[float] = []
    for axis in range(3):
        edge = tuple(source_axes[axis][i] * extents[axis] for i in range(3))
        reflected = _owner_transform_vector(edge, action, matrix)
        length = sum(reflected[i] * target_axes[axis][i] for i in range(3))
        residual = max(
            abs(reflected[i] - length * target_axes[axis][i]) for i in range(3)
        )
        if residual > _BOX_EDGE_AXIS_TOLERANCE * abs(extents[axis]) + 1e-9:
            return None
        solved.append(length)
    # Back through the swap trigger_box_size_vector undoes: size.y is the
    # frame's z extent and size.z its y.
    return (solved[0], solved[2], solved[1])


def _trigger_row_vector(
    row: str,
    spans: list[tuple[int, int]],
    index_of: dict[str, int],
    column: str,
) -> Vec3:
    """One xyz column of a trigger row, or zeroes when it has none."""
    position = index_of.get(column)
    if position is not None and position < len(spans):
        start, end = spans[position]
        return _parse_vector(row[start:end]) or (0.0, 0.0, 0.0)
    for start, end in reversed(spans[max(index_of.values(), default=-1) + 1:]):
        option = row[start:end]
        if f'"{column}"' in option:
            try:
                fields = sjson.decode(option)
            except ValueError:
                continue
            if isinstance(fields, dict) and column in fields:
                value = fields[column]
                if isinstance(value, dict) and all(type(v) in (int, float) for v in value.values()):
                    return tuple(value.get(axis, 0.0) for axis in "xyz")
                break
    return (0.0, 0.0, 0.0)


def _trigger_row_size(
    row: str,
    spans: list[tuple[int, int]],
    index_of: dict[str, int],
) -> object:
    """The size column: an xyz box extent, or a bare sphere radius."""
    position = index_of.get("size")
    if position is None or position >= len(spans):
        return None
    start, end = spans[position]
    text = row[start:end].strip()
    vector = _parse_vector(text)
    if vector is not None:
        return vector
    try:
        return float(text)
    except ValueError:
        return None


def _trigger_row_shape(
    row: str,
    spans: list[tuple[int, int]],
    index_of: dict[str, int],
) -> str:
    """The row's declared shape, defaulting to a box as BeamNG does."""
    position = index_of.get("type")
    if position is None or position >= len(spans):
        return "box"
    value = _row_string_value(row[spans[position][0]:spans[position][1]])
    return (value or "box").strip().lower()


def _trigger_row_global_anchor(row: str) -> tuple[str, Vec3] | None:
    """The vehicle-space anchor a 0.40 trigger row states outright, if any."""
    for key in _TRIGGER_GLOBAL_TRANSLATION_KEYS:
        values = vector_from_row(row, key)
        if values is not None:
            return key, values
    return None


def trigger_sections_as_instance(
    part_body: str,
    variables: dict[str, object] | None,
    inherited_options: Iterable[str] = (),
) -> str:
    """A part's trigger sections as one selected instance of it reads them.

    2026-10-19: BeamNG 0.40's occupant_generic is mounted once per seat and
    names its enter-seat box and its ref nodes from that seat's ``$seatID``
    ("$='enterSeat_'..$seatID"), so read raw it names no node at all. And the
    box's baseTranslationGlobal is occupant-local: events.lua _globalBaseTranslation
    passes it through jbeamUtils.getPosAfterNodeRotateOffsetMove, which applies
    the seat slot's nodeMove/nodeRotate1. Both are resolved here, for the
    preview and the Triggers table only -- the build rewrites the raw text,
    which must not have a variable's value baked into it. A part whose rows
    use neither comes back unchanged.

    2026-10-20: rows the engine disables for this instance are cut out of the
    view (drop_disabled_rows), so a switch the trim does not fit -- the
    Percheron's PTO and diff-lock boxes, the pickup's lockers -- is neither
    drawn nor listed. The build still rewrites every row: one part serves
    every trim that selects it, and another trim may enable the box.
    """
    options = tuple(inherited_options)
    out = part_body
    for section in TRIGGER_SECTIONS:
        array_text = transform_helpers.extract_named_array(out, section)
        if not array_text:
            continue

        def resolve(text: str) -> str:
            text = drop_disabled_rows(text, variables)
            if '"$' in text:
                text = resolve_jbeam_row_strings(text, variables)

            def place(row: str) -> str:
                stated = _trigger_row_global_anchor(row)
                if stated is None:
                    return row
                key, anchor = stated
                placed = pos_after_node_transforms(row, anchor, options, variables)
                if max(abs(a - b) for a, b in zip(placed, anchor)) < 1e-12:
                    return row
                match = vector_pattern(key).search(row)
                if match is None:
                    return row
                return row[:match.start()] + format_inline_vector(key, placed) + row[match.end():]

            return _rewrite_top_level_rows(text, place)

        out = transform_helpers.replace_array_region(out, section, resolve)
    return out


def _trigger_row_centre(
    row: str,
    spans: list[tuple[int, int]],
    index_of: dict[str, int],
    authored_frame: tuple[Vec3, Vec3, Vec3, Vec3],
    *,
    placed: bool = False,
) -> Vec3 | None:
    """Read the saved answer's anchor or the fitted shape's actual anchor."""
    stated = _trigger_row_global_anchor(row)
    if placed:
        # 2026-11-27: events.lua/processTriggers sets the base, then calls
        # update(translation, rotation). Saved answers are keyed on the base.
        anchor = stated[1] if stated is not None else local_to_world(
            authored_frame, _trigger_row_vector(row, spans, index_of, "baseTranslation"))
        offset = _trigger_row_vector(row, spans, index_of, "translation")
        if any(offset):
            end = local_to_world(authored_frame, offset)
            return tuple(anchor[i] + (end[i] - authored_frame[0][i]) for i in range(3))
        return anchor
    if stated is not None:
        return stated[1]
    base_column = index_of.get("baseTranslation")
    if base_column is None or base_column >= len(spans):
        base_column = index_of.get("translation")
    if base_column is None or base_column >= len(spans):
        return None
    start, end = spans[base_column]
    return local_to_world(authored_frame, _parse_vector(row[start:end], full_only=True) or (0.0, 0.0, 0.0))


def _trigger_row_owner(
    row: str,
    spans: list[tuple[int, int]],
    index_of: dict[str, int],
    source_ids: list[str],
    authored_frame: tuple[Vec3, Vec3, Vec3, Vec3],
    owners: TriggerOwners | None,
) -> TriggerOwnerTransform | None:
    """The verdict for the geometry this row's box is mounted on, or None.

    A trigger has no transform of its own: it takes whatever the config applied
    to the mesh it labels. There is no default -- a mesh with no verdict leaves
    the box exactly where it was authored.
    """
    centre = _trigger_row_centre(row, spans, index_of, authored_frame, placed=True)
    if not owners or centre is None:
        return None
    return _owning_transform(centre, source_ids[0], owners)


def _mirror_trigger_row(
    row: str,
    columns: list[str],
    node_positions: dict[str, Vec3],
    node_mirror_map: dict[str, str],
    owners: TriggerOwners | None = None,
    frame_twins: dict[str, str] | None = None,
    follows: TriggerFollowMap | None = None,
    reflected_labels: set[str] | None = None,
    inherited_options: Iterable[str] = (),
    variables: dict[str, object] | None = None,
) -> tuple[str, str | None]:
    """Mirror one trigger row. Returns the row and a reason when left untouched."""
    spans = _row_element_spans(row)
    if len(spans) < len(_TRIGGER_NODE_COLUMNS) + 1:
        return row, None
    index_of = {name: idx for idx, name in enumerate(columns) if name}
    trigger_id = _row_string_value(row[spans[0][0] : spans[0][1]]) if spans else None

    source_ids: list[str] = []
    for column in _TRIGGER_NODE_COLUMNS:
        position = index_of.get(column)
        if position is None or position >= len(spans):
            return row, None
        start, end = spans[position]
        node_id = _row_string_value(row[start:end])
        if node_id is None:
            return row, None
        source_ids.append(node_id)

    if any(node_id not in node_positions for node_id in source_ids):
        return row, "ref node positions unknown"

    authored_frame = trigger_frame(*(node_positions[node_id] for node_id in source_ids))
    if authored_frame is None:
        return row, "ref nodes are collinear"

    if follows is not None and trigger_id in follows:
        # The user answered this one, so the ladder does not get a vote.
        owner = follows[trigger_id]
        if owner is None:
            return row, "pinned in place by the Triggers table"
    else:
        placement = trigger_placement_frame(*(node_positions[n] for n in source_ids)) or authored_frame
        owner = _trigger_row_owner(row, spans, index_of, source_ids, placement, owners)
    if owner is None:
        return row, None
    owner_action, owner_delta, owner_matrix = owner
    if owner_action == 'follow-unresolved':
        return row, 'Follow attachment unresolved; original placement retained'
    if owner_action == 'follow':
        from beamxp import hand_drive_core as core
        from beamxp.trigger_follow import needs_rewrite, rewrite

        if not needs_rewrite(owner.data):
            return row, None
        result = rewrite(core, row, columns, node_positions, owner, inherited_options, variables)
        # 2026-11-18: Follow inherits a reflected host's handed display labels.
        if reflected_labels is not None and owner.data['mode'] in _REFLECTING_ACTIONS and trigger_id:
            reflected_labels.add(trigger_id)
        return result, None

    if frame_twins and any(node_id in frame_twins for node_id in source_ids):
        # A generated frame is available for this row: the ref nodes that carry
        # the animation have transformed twins, so point at those and let the
        # remaining ones mirror if they can. See generate_trigger_frame_twins.
        target_ids = [
            frame_twins.get(node_id)
            or (
                _mirrored_node_id(node_id, node_mirror_map, node_positions)
                if owner_action in _REFLECTING_ACTIONS
                else None
            )
            or node_id
            for node_id in source_ids
        ]
        repointed = target_ids != source_ids
    elif owner_action in _REFLECTING_ACTIONS:
        # Prefer repointing the triple at the mirrored nodes: that is what
        # vanilla does and it keeps the offsets small and readable. When the
        # cage has no mirrored counterpart -- a steering column exists on one
        # side only -- keep the original anchor and move the box through world
        # space instead.
        mirrored_ids = [
            _mirrored_node_id(node_id, node_mirror_map, node_positions)
            for node_id in source_ids
        ]
        repointed = all(node_id is not None for node_id in mirrored_ids)
        target_ids = [str(node_id) for node_id in mirrored_ids] if repointed else list(source_ids)
    else:
        repointed = False
        target_ids = list(source_ids)

    if repointed and len(set(target_ids)) != len(target_ids):
        # Two refs landing on one node collapses the frame into a line, which
        # has no orientation at all. Slide the box on its authored frame
        # instead -- that is exact for position, which is what the box is for.
        repointed = False
        target_ids = list(source_ids)

    # Two frames per triple, and they are not interchangeable. Orientation is
    # read off the squared-up frame, which is what BeamNG turns the box with;
    # the translation columns are measured along the raw one, which is what it
    # places the box on. Squaring the frame up first is exact only while the
    # two ref vectors are perpendicular, and repointing one ref across the car
    # leaves a triple that is nothing of the sort.
    source_frame = trigger_frame(*(node_positions[node_id] for node_id in source_ids))
    target_frame = trigger_frame(*(node_positions[node_id] for node_id in target_ids))
    if source_frame is None or target_frame is None:
        return row, "ref nodes are collinear"
    source_placement = (
        trigger_placement_frame(*(node_positions[node_id] for node_id in source_ids))
        or source_frame
    )
    target_placement = (
        trigger_placement_frame(*(node_positions[node_id] for node_id in target_ids))
        or target_frame
    )

    edits: list[tuple[int, int, str]] = []
    if repointed:
        for column, node_id in zip(_TRIGGER_NODE_COLUMNS, target_ids):
            start, end = spans[index_of[column]]
            edits.append(
                (start, end, re.sub(r'"(?:[^"\\]|\\.)*"', f'"{node_id}"', row[start:end], count=1))
            )

    # Whether the euler columns get mirrored decides the axes the box will be
    # built on, and the size has to be answered against those, so settle it
    # once here rather than twice.
    flips_in_z = _frames_differ_by_z_flip(source_frame, target_frame)

    type_position = index_of.get("type")
    size_position = index_of.get("size")
    if (
        owner_action in _REFLECTING_ACTIONS
        and type_position is not None
        and size_position is not None
        and type_position < len(spans)
        and size_position < len(spans)
        and _row_string_value(row[spans[type_position][0] : spans[type_position][1]]) == "box"
    ):
        start, end = spans[size_position]
        values = _parse_vector(row[start:end])
        if values is not None:
            base_rotation = _trigger_row_vector(row, spans, index_of, "baseRotation")
            rotation = _trigger_row_vector(row, spans, index_of, "rotation")
            mirrored = (
                _reflected_box_size(
                    values,
                    trigger_box_axes(source_frame, base_rotation, rotation),
                    trigger_box_axes(
                        target_frame,
                        _mirror_euler(base_rotation) if flips_in_z else base_rotation,
                        _mirror_euler(rotation) if flips_in_z else rotation,
                    ),
                    owner_action,
                    owner_matrix,
                )
                or _mirror_box_size(values)
            )
            updated = _replace_vector_numbers(row[start:end], mirrored)
            if updated is not None:
                edits.append((start, end, updated))

    # Exactly one column carries the frame origin -- the one that positions the
    # box. Everything stacked on top of it is a free vector. A global anchor
    # takes that role from the columns, and moves through world space alone.
    stated = _trigger_row_global_anchor(row)
    if stated is not None:
        key, anchor = stated
        match = vector_pattern(key).search(row)
        if match is None:
            return row, f"{key} is not a literal vector"
        edits.append((
            match.start(),
            match.end(),
            format_inline_vector(
                key, _owner_transform_point(anchor, owner_action, owner_delta, owner_matrix)
            ),
        ))
    carries_origin = stated is None
    for column in _TRIGGER_TRANSLATION_COLUMNS:
        position = index_of.get(column)
        if position is None or position >= len(spans):
            continue
        start, end = spans[position]
        values = _parse_vector(row[start:end])
        if values is None:
            continue
        replacement_values = (
            transform_trigger_position(
                values,
                source_placement,
                target_placement,
                owner_action,
                owner_delta,
                owner_matrix,
            )
            if carries_origin
            else transform_trigger_vector(
                values, source_placement, target_placement, owner_action, owner_matrix
            )
        )
        carries_origin = False
        updated = _replace_vector_numbers(row[start:end], replacement_values)
        if updated is not None:
            edits.append((start, end, updated))

    # Rotations only change when the frame itself reflects, which is exactly
    # when the triple could be repointed. On a one-sided cage the frame is
    # unchanged and the rotation stays as authored -- not a punt, but what the
    # part does: BeamXP relocates a mirrored prop on those same nodes with
    # baseTranslationGlobal and copies its rotation across untouched (the
    # Ardente steering wheel keeps {"x":90,"y":90,"z":180} into RHD), because
    # the mirroring lives in the DAE rather than in the euler columns.
    if flips_in_z:
        for column in _TRIGGER_ROTATION_COLUMNS:
            position = index_of.get(column)
            if position is None or position >= len(spans):
                continue
            start, end = spans[position]
            values = _parse_vector(row[start:end])
            if values is None:
                continue
            updated = _replace_vector_numbers(row[start:end], _mirror_euler(values))
            if updated is not None:
                edits.append((start, end, updated))

    out = row
    for start, end, replacement in sorted(edits, reverse=True):
        out = out[:start] + replacement + out[end:]
    # 2026-11-15: Only a successfully reflected row opts into the label hook.
    if reflected_labels is not None and owner_action in _REFLECTING_ACTIONS and trigger_id:
        reflected_labels.add(trigger_id)
    return out, None


def _euler_matrix(axis: int, radians: float) -> list[list[float]]:
    """Rotation about one world axis, as a 3x3 row-major matrix."""
    import math

    cos, sin = math.cos(radians), math.sin(radians)
    if axis == 0:
        return [[1.0, 0.0, 0.0], [0.0, cos, -sin], [0.0, sin, cos]]
    if axis == 1:
        return [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]]
    return [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]


def trigger_box_axes(
    frame: tuple[Vec3, Vec3, Vec3, Vec3],
    base_rotation: Vec3 = (0.0, 0.0, 0.0),
    rotation: Vec3 = (0.0, 0.0, 0.0),
) -> tuple[Vec3, Vec3, Vec3]:
    """The box's own axes: the node frame, turned by its euler columns.

    The rotation columns are NOT in frame order: the frame turns about its own
    evolving z by the .y column, then y by -.z, then x by -.x -- the sequence
    applyTriggerRotationsInPlace uses in triggerLabelPlacement.lua, which
    states it matches the C++ asyncUpdate order and signs. The y/z pairing is
    the same swap the size column uses (see trigger_box_size_vector), so the
    two are one convention rather than two quirks. Degrees in jbeam, radians
    here.

    _mirror_euler already derived its rule from this sequence; this function
    did not follow it, and the disagreement was the whole residual. Dumps of a
    vanilla etk800 and a vanilla Ardente (scripts/dump_triggers.lua) settle it
    for the Lua: all 17 etk800 boxes land at 0.000 mm and every Ardente case at
    its rounding floor, hood_int included, which is turned about all three axes
    at once. Of 576 plausible axis/sign/order conventions only this one fits --
    the next best leaves 5.6 mm.
    """
    import math

    axes = [list(frame[1]), list(frame[2]), list(frame[3])]
    for values in (base_rotation, rotation):
        x_deg, y_deg, z_deg = (float(value) for value in values)
        for axis, radians in (
            (2, math.radians(y_deg)),
            (1, math.radians(-z_deg)),
            (0, math.radians(-x_deg)),
        ):
            if abs(radians) < 1e-12:
                continue
            matrix = _euler_matrix(axis, radians)
            # The axes turn as a set -- each new axis is a combination of the
            # old three -- not as three vectors each spun on their own. The
            # difference is a transpose, and it is worth tens of mm on a box
            # with rotation about more than one axis.
            axes = [
                [sum(matrix[b][a] * axes[b][i] for b in range(3)) for i in range(3)]
                for a in range(3)
            ]
    return tuple(tuple(axis_vector) for axis_vector in axes)


def trigger_box_corners(
    centre: Vec3,
    axes: tuple[Vec3, Vec3, Vec3],
    size: object,
) -> list[Vec3]:
    """The box's eight corners in vehicle space.

    ``size`` is a full-extent vector for a box or a radius for a sphere; a
    sphere is drawn as the cube that bounds it, which is enough to see where
    the thing is and whether it moved.
    """
    if isinstance(size, (int, float)) and not isinstance(size, bool):
        half = (abs(float(size)),) * 3  # a sphere's radius is already a half-extent
    else:
        half = tuple(value / 2.0 for value in trigger_box_extents(size))
    corners: list[Vec3] = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                scaled = (sx * half[0], sy * half[1], sz * half[2])
                corners.append(
                    tuple(
                        centre[i] + sum(scaled[a] * axes[a][i] for a in range(3))
                        for i in range(3)
                    )
                )
    return corners


# Corner order above is (sx, sy, sz) with z fastest, so these index the six
# faces as two triangles each.
TRIGGER_BOX_TRIANGLES = (
    (0, 1, 3), (0, 3, 2),  # -x
    (4, 6, 7), (4, 7, 5),  # +x
    (0, 4, 5), (0, 5, 1),  # -y
    (2, 3, 7), (2, 7, 6),  # +y
    (0, 2, 6), (0, 6, 4),  # -z
    (1, 5, 7), (1, 7, 3),  # +z
)


def trigger_sphere_mesh(
    centre: Vec3,
    radius: float,
    rings: int = 6,
    segments: int = 10,
) -> tuple[list[Vec3], tuple[tuple[int, int, int], ...]]:
    """A sphere trigger's surface, as vertices and triangles.

    BeamNG has exactly two trigger shapes -- box and sphere
    (lua/common/jbeam/sections/events.lua sets typeId 0 or 1) -- and a
    sphere's ``size`` is a bare radius rather than an extent vector. Drawing
    one as its bounding cube overstates it by the corners, which on a 15 mm
    dashboard switch is most of what you see.

    Orientation is deliberately ignored: a sphere has none, so the euler
    columns cannot move it.
    """
    import math

    radius = abs(float(radius))
    rings = max(int(rings), 2)
    segments = max(int(segments), 3)
    vertices: list[Vec3] = [(centre[0], centre[1], centre[2] + radius)]
    for ring in range(1, rings):
        polar = math.pi * ring / rings
        z = math.cos(polar) * radius
        ring_radius = math.sin(polar) * radius
        for segment in range(segments):
            azimuth = 2.0 * math.pi * segment / segments
            vertices.append((
                centre[0] + math.cos(azimuth) * ring_radius,
                centre[1] + math.sin(azimuth) * ring_radius,
                centre[2] + z,
            ))
    vertices.append((centre[0], centre[1], centre[2] - radius))

    south = len(vertices) - 1
    faces: list[tuple[int, int, int]] = []

    def ring_vertex(ring: int, segment: int) -> int:
        return 1 + (ring - 1) * segments + (segment % segments)

    for segment in range(segments):  # north cap
        faces.append((0, ring_vertex(1, segment), ring_vertex(1, segment + 1)))
    for ring in range(1, rings - 1):  # bands
        for segment in range(segments):
            a = ring_vertex(ring, segment)
            b = ring_vertex(ring, segment + 1)
            c = ring_vertex(ring + 1, segment + 1)
            d = ring_vertex(ring + 1, segment)
            faces.append((a, d, c))
            faces.append((a, c, b))
    for segment in range(segments):  # south cap
        faces.append((south, ring_vertex(rings - 1, segment + 1), ring_vertex(rings - 1, segment)))
    return vertices, tuple(faces)


def trigger_box_size_vector(size: object) -> Vec3:
    """The size column as a signed vector along the ref frame's axes.

    The components are NOT in frame order: size.y is the extent along the
    frame's z and size.z the extent along its y. That is the engine's own
    doing, read back out of it -- dump a vehicle's triggers with
    scripts/dump_triggers.lua and the swap is exact on every box whose
    rotation is about a single axis (the Ardente's hazard switch at 45 deg
    lands within 0.002 mm, its two unrotated cubes within 0.004 mm).

    Signs are kept, because the vector is a corner offset rather than an
    extent: a negative component means the box grows the other way, which is
    how an author mirrors a pair (ardente door_L_int's +0.03 against
    door_R_int's -0.03).
    """
    if isinstance(size, dict):
        values = tuple(float(size.get(key, 0.1) or 0.0) for key in ("x", "y", "z"))
    elif isinstance(size, (list, tuple)) and len(size) == 3:
        values = tuple(float(value) for value in size)
    elif isinstance(size, (int, float)) and not isinstance(size, bool):
        return (float(size) * 2.0,) * 3
    else:
        return (0.1, 0.1, 0.1)
    return (values[0], values[2], values[1])


def trigger_box_extents(size: object) -> Vec3:
    """The box's extents along the frame axes, unsigned."""
    return tuple(abs(value) for value in trigger_box_size_vector(size))


def trigger_box_centre(
    anchor: Vec3,
    axes: tuple[Vec3, Vec3, Vec3],
    size: object,
) -> Vec3:
    """The centre of a box trigger, given the corner that positions it.

    ``baseTranslation`` places a CORNER of the box, not its middle -- the
    documentation says as much ("the center of rotation being the corner of
    the box that defines position"), and the vehicles prove it. The Ardente
    authors its sunvisor pair with the same offset except for bt.z, which
    differs by exactly the box's z size: the compensation you need when the
    mirrored frame flips z and the box still has to grow the same way. Read
    as a corner, that pair comes out symmetric to four decimals and the
    hazard switch lands dead centre on the middle button; read as a centre,
    they are 39.6 mm and 15 mm out.
    """
    half = tuple(value / 2.0 for value in trigger_box_size_vector(size))
    return tuple(
        anchor[i] + sum(half[a] * axes[a][i] for a in range(3))
        for i in range(3)
    )


def trigger_shape_mesh(
    anchor: Vec3,
    axes: tuple[Vec3, Vec3, Vec3],
    size: object,
    shape: str = "box",
) -> tuple[list[Vec3], tuple[tuple[int, int, int], ...]]:
    """The drawable surface of one trigger, whichever shape it is.

    ``anchor`` is the row's placement point: a sphere sits on it, a box hangs
    one of its corners there.
    """
    if str(shape).strip().lower() == "sphere":
        radius = size if isinstance(size, (int, float)) and not isinstance(size, bool) else 0.05
        return trigger_sphere_mesh(anchor, radius)
    centre = trigger_box_centre(anchor, axes, size)
    return list(trigger_box_corners(centre, axes, size)), TRIGGER_BOX_TRIANGLES


def twinned_trigger_ids(trigger_ids) -> set[str]:
    """Ids that already have their opposite number alongside them.

    A twinned pair covers both sides already, and each half is bolted to its
    own side's nodes, so mirroring them would put two boxes on one door and
    none on the other. The scintilla's four sunvisor triggers are the case in
    point: sunvisor_L_close/_R_close and _L_open/_R_open all live in one part.
    """
    known = {str(trigger_id) for trigger_id in trigger_ids if trigger_id}
    return {
        trigger_id
        for trigger_id in known
        if (swapped := mirror_lateral_node_id(trigger_id)) != trigger_id and swapped in known
    }


_TRIGGER_MESH_OPTION_RE = re.compile(r'("mesh"\s*:\s*)(\[[^\]]*\]|"(?:[^"\\]|\\.)*")')


def rewrite_trigger_meshes(array_text: str, mesh_map: dict[str, str | list[str]]) -> str:
    """Point each trigger's highlight at the mesh the cloned part now draws.

    2026-10-19: BeamNG 0.40 triggers name the meshes they highlight in their
    trailing options -- events.lua processTriggers reads ``mesh`` as a string
    or a list and calls setHighlightMeshes with it. A cloned part draws the
    renamed ``_xp_rhd`` copy, so the stock name would light up nothing.

    2026-10-24: A mesh may map to several names -- one baked copy per row that
    draws it -- and then the highlight lists them all, turning a string option
    into a list.
    """
    if not mesh_map:
        return array_text

    def quoted(name: str) -> list[str]:
        target = mesh_map.get(name, name)
        return [f'"{value}"' for value in ([target] if isinstance(target, str) else target)]

    def rename(match: re.Match[str]) -> str:
        value = match.group(2)
        if value.startswith("["):
            return match.group(1) + re.sub(
                r'"((?:[^"\\]|\\.)*)"', lambda name: ", ".join(quoted(name.group(1))), value
            )
        names = quoted(_row_string_value(value) or "")
        return match.group(1) + (names[0] if len(names) == 1 else f"[{', '.join(names)}]")

    return _TRIGGER_MESH_OPTION_RE.sub(rename, array_text)


def rewrite_triggers(
    array_text: str,
    node_positions: dict[str, Vec3],
    node_mirror_map: dict[str, str],
    owners: TriggerOwners | None = None,
    frame_twins: dict[str, str] | None = None,
    follows: TriggerFollowMap | None = None,
    reflected_labels: set[str] | None = None,
    inherited_options: Iterable[str] = (),
    variables: dict[str, object] | None = None,
) -> str:
    columns = trigger_column_names(array_text)
    if not columns:
        return array_text

    rows = _row_spans(array_text)
    # 2026-11-21: Table modifiers join inherited slot operations when Follow
    # resolves a global anchor; unchanged rows retain their original text.
    inherited_options = tuple(inherited_options)
    transformed_rows = _section_node_transform_rows(array_text) if follows else {}
    ids: list[str | None] = []
    for start, end in rows:
        row = array_text[start:end]
        spans = _row_element_spans(row)
        ids.append(_row_string_value(row[spans[0][0] : spans[0][1]]) if spans else None)
    twinned = twinned_trigger_ids(trigger_id for trigger_id in ids if trigger_id)

    newline = "\r\n" if "\r\n" in array_text else "\n"
    out = array_text
    for (start, end), trigger_id in reversed(list(zip(rows, ids))):
        # 2026-11-15: Paired IDs prevent automatic reflection of an existing
        # left/right pair, but an explicit Triggers-table answer takes priority
        # (as it already does in preview_trigger_boxes). This also covers Move.
        protected_pair = trigger_id in twinned and (follows is None or trigger_id not in follows)
        if trigger_id is None or trigger_id == "id" or protected_pair:
            continue
        row = array_text[start:end]
        mirrored, reason = _mirror_trigger_row(
            row, columns, node_positions, node_mirror_map, owners, frame_twins, follows, reflected_labels,
            (*inherited_options, transformed_rows.get(start, '')), variables,
        )
        out = out[:start] + mirrored + out[end:]
        if reason is not None:
            indent = re.match(r"[ \t]*", array_text[array_text.rfind("\n", 0, start) + 1 : start])
            note = (
                f"//BeamXP: {trigger_id} -- {reason}"
                f"{newline}{indent.group(0) if indent else ''}"
            )
            out = out[:start] + note + out[start:]
    return out


def triggers_needing_manual_review(
    part_body: str,
    node_positions: dict[str, Vec3],
    node_mirror_map: dict[str, str],
    owners: TriggerOwners | None = None,
    target_hand: str = HAND_RHD,
) -> list[tuple[str, str]]:
    """Trigger ids in this part that cannot be mirrored, with the reason why."""
    part_body, frame_twins, twin_positions, findings = generate_trigger_frame_twins(
        part_body, node_positions, node_mirror_map, owners, target_hand
    )
    node_positions = {**node_positions, **twin_positions}
    for section in TRIGGER_SECTIONS:
        array_text = transform_helpers.extract_named_array(part_body, section)
        if not array_text:
            continue
        columns = trigger_column_names(array_text)
        if not columns:
            continue
        for start, end in _row_spans(array_text):
            row = array_text[start:end]
            spans = _row_element_spans(row)
            if not spans:
                continue
            trigger_id = _row_string_value(row[spans[0][0] : spans[0][1]])
            if trigger_id is None or trigger_id == "id":
                continue
            _mirrored, reason = _mirror_trigger_row(
                row, columns, node_positions, node_mirror_map, owners, frame_twins
            )
            if reason is not None:
                findings.append((trigger_id, reason))
    return findings


# ---------------------------------------------------------------------------
# Generated trigger reference frames
#
# A trigger's box is placed at a constant offset in a frame built from three
# nodes, so the only thing that can ever move it at runtime is those nodes
# moving. Vanilla uses that on purpose: every stock indicator-stalk trigger
# points its idX column at a light helper node that a torsionHydro swings from
# the vehicle's own input. Ardente:
#
#     nodes          ["int_strw", 0.355, -0.4397, 0.8037]   // column
#                    ["int_stalk", 0.5656, -0.455, 0.8367]  // stalk tip, 0.2 kg
#     torsionHydros  ["int_stalk","int_strw","dsh2l","dsh2r",
#                     {"inputSource":"turnsignal","factor":-0.12}]
#     triggers2      ["headlights", "int_strw","int_stalk","dshr", "sphere",
#                     0.025, ..., {"x":0.200,"y":0,"z":0}]
#
# bx, covet, sunburst2, pessima, sbr, midsize, etki, hopper, dumptruck and
# wendover all author the same shape. The box sits 0.2 m out along
# norm(int_stalk - int_strw), so it rides the stalk's arc for free.
#
# Relocating such a trigger by rewriting only its offsets keeps the authored
# frame, which means keeping the authored pivot: the box lands correctly at
# rest but now hangs half a metre off a node cage on the other side of the
# cabin, and the stalk swings it through an arc that is both too big and
# centred on the wrong point. No offset can fix that, because the offset is
# constant and the pivot is not.
#
# So the frame itself has to move. These helpers generate a transformed twin of
# the ref nodes that carry the animation -- placed with the same owner
# transform BeamXP already resolved for the box -- and copy the rows that hold
# and drive them. Each copied row is inserted directly after its source so it
# inherits that row's scope: node weight, collision flags, beam spring and
# damping all come from the authored structure rather than being invented.
#
# There is never an existing node to point at instead: across all 17 stock
# animated frames the driven node is int_stalk in idX, and neither it nor the
# column it hangs off has a counterpart on the other side. So the choice is
# always generate-or-slide, never generate-or-repoint. Because generating
# writes physics, it takes the prop-pivot signal specifically and declines on
# the ladder's coarser rungs.
# ---------------------------------------------------------------------------

# The only section vanilla uses to animate a trigger's ref frame. Column 0 is
# the node the row moves; the rest name the axis it turns about.
_FRAME_DRIVER_SECTIONS = ("torsionHydros",)
# Sections whose rows are node references only, and so can be copied onto a
# generated node without dragging authored geometry along with them.
_FRAME_STRUCTURE_SECTIONS = ("beams", "torsionbars", "torsionHydros")
# Verdicts that actually move geometry. "skip" and friends leave the box where
# it was authored, so there is nothing to build a frame for.
_FRAME_TRANSFORMING_ACTIONS = _REFLECTING_ACTIONS | {"translate", "follow", "follow-unresolved"}


def hydro_driven_nodes(part_body: str) -> set[str]:
    """Nodes this part animates -- column 0 of every driver-section row."""
    driven: set[str] = set()
    for section in _FRAME_DRIVER_SECTIONS:
        array_text = transform_helpers.extract_named_array(part_body, section)
        if not array_text:
            continue
        for start, end in _row_spans(array_text):
            row = array_text[start:end]
            spans = _row_element_spans(row)
            if not spans:
                continue
            node_id = _row_string_value(row[spans[0][0] : spans[0][1]])
            if node_id and not node_id.endswith(":"):
                driven.add(node_id)
    return driven


def frame_axis_anchors(part_body: str) -> set[str]:
    """The nodes a driver row turns its frame about -- the id3 column.

    bdebugImpl.lua's drawTorsionBar labels node2 -> node3 "axis" and draws the
    two triangles as (id1,id2,id3) and (id4,id2,id3), so id3 with id2 is the
    hinge, id1 the driven lever and id4 only the reference plane. That makes
    id3 the column that decides how far the driven node actually travels.
    """
    anchors: set[str] = set()
    for section in _FRAME_DRIVER_SECTIONS:
        array_text = transform_helpers.extract_named_array(part_body, section)
        if not array_text:
            continue
        for start, end in _row_spans(array_text):
            ids = _row_node_ids(array_text[start:end])
            if ids and len(ids) >= 3:
                anchors.add(ids[2][2])
    return anchors


def _row_node_ids(row: str) -> list[tuple[int, int, str]] | None:
    """Spans of the bare string elements in a row, or None for a header row.

    Inline option objects and numbers are skipped, so what is left in the
    sections this is used on is node ids.
    """
    ids: list[tuple[int, int, str]] = []
    for start, end in _row_element_spans(row):
        value = _row_string_value(row[start:end])
        if value is None:
            continue
        if value.endswith(":"):
            return None
        ids.append((start, end, value))
    return ids or None


def _replace_row_string(text: str, value: str) -> str:
    return re.sub(r'"(?:[^"\\]|\\.)*"', f'"{value}"', text, count=1)


def _copy_structure_row(
    row: str,
    ids: list[tuple[int, int, str]],
    remap,
) -> str | None:
    """Repoint every node id in a row. None when one of them cannot be mapped."""
    edits: list[tuple[int, int, str]] = []
    for start, end, value in ids:
        target = remap(value)
        if target is None:
            return None
        if target != value:
            edits.append((start, end, _replace_row_string(row[start:end], target)))
    if not edits:
        return None
    out = row
    for start, end, replacement in sorted(edits, reverse=True):
        out = out[:start] + replacement + out[end:]
    return out


def _twin_node_row(row: str, twin_name: str, position: Vec3) -> str | None:
    """A node row rewritten to declare ``twin_name`` at ``position``."""
    spans = _row_element_spans(row)
    if len(spans) < 4:
        return None
    edits: list[tuple[int, int, str]] = [
        (spans[0][0], spans[0][1], _replace_row_string(row[spans[0][0] : spans[0][1]], twin_name))
    ]
    for axis in range(3):
        start, end = spans[axis + 1]
        try:
            float(row[start:end].strip())
        except ValueError:
            return None  # an expression-valued coordinate is not ours to resolve
        value = round(position[axis], 6)
        if abs(value) < 1e-9:
            value = 0.0
        edits.append((start, end, transform_helpers.format_num(value)))
    out = row
    for start, end, replacement in sorted(edits, reverse=True):
        out = out[:start] + replacement + out[end:]
    return out


def _part_node_positions(part_body: str) -> dict[str, Vec3]:
    """Node positions as THIS part declares them.

    The shared map is keyed on name alone, and one vehicle folder can carry
    more than one model: vivace.zip ships the Vivace and the Ardente as separate
    part trees picked by which body fills the vivace_body slot, each with its
    own dash. Both dashes name their nodes int_strw and int_stalk -- the same
    nodes for two different cars, 50 to 75 mm apart -- and only the fitted
    model's are real at once, so the map holds whichever model was built.
    Converting the other one's parts against it builds their frames from the
    wrong car.

    Rows whose coordinates are expressions are left out rather than guessed at
    -- there is nothing to resolve a variable with here, and the shared map is
    a better answer than none.
    """
    positions: dict[str, Vec3] = {}
    nodes_text = transform_helpers.extract_named_array(part_body, "nodes")
    if not nodes_text:
        return positions
    for start, end in _row_spans(nodes_text):
        row = nodes_text[start:end]
        spans = _row_element_spans(row)
        if len(spans) < 4:
            continue
        node_id = _row_string_value(row[spans[0][0] : spans[0][1]])
        if node_id is None or node_id.endswith(":"):
            continue
        try:
            positions[node_id] = tuple(
                float(row[start:end].strip()) for start, end in spans[1:4]
            )
        except ValueError:
            continue
    return positions


def _row_indent(array_text: str, start: int) -> str:
    match = re.match(r"[ \t]*", array_text[array_text.rfind("\n", 0, start) + 1 : start])
    return match.group(0) if match else ""


def _generated_row_insert(array_text: str, start: int, row: str, note: str) -> str:
    newline = "\r\n" if "\r\n" in array_text else "\n"
    indent = _row_indent(array_text, start)
    return f",{newline}{indent}//BeamXP: {note}{newline}{indent}{row}"


def _requested_frame_twins(
    part_body: str,
    node_positions: dict[str, Vec3],
    owners: TriggerOwners | None,
    driven: set[str],
) -> tuple[dict[str, TriggerOwnerTransform], list[tuple[str, str]]]:
    """Ref nodes whose frame is animated and needs a twin, and why not."""
    requests: dict[str, TriggerOwnerTransform] = {}
    notes: list[tuple[str, str]] = []
    for section in TRIGGER_SECTIONS:
        array_text = transform_helpers.extract_named_array(part_body, section)
        if not array_text:
            continue
        columns = trigger_column_names(array_text)
        if not columns:
            continue
        index_of = {name: idx for idx, name in enumerate(columns) if name}
        for start, end in _row_spans(array_text):
            row = array_text[start:end]
            spans = _row_element_spans(row)
            if len(spans) < len(_TRIGGER_NODE_COLUMNS) + 1:
                continue
            trigger_id = _row_string_value(row[spans[0][0] : spans[0][1]])
            if trigger_id is None or trigger_id == "id":
                continue
            source_ids: list[str] = []
            for column in _TRIGGER_NODE_COLUMNS:
                position = index_of.get(column)
                if position is None or position >= len(spans):
                    break
                node_id = _row_string_value(row[spans[position][0] : spans[position][1]])
                if node_id is None:
                    break
                source_ids.append(node_id)
            if len(source_ids) != len(_TRIGGER_NODE_COLUMNS):
                continue
            # Only the origin and the x node place the box; idY sets the roll
            # about an axis the authored offsets sit on, so it is left alone.
            animated = [node_id for node_id in source_ids[:2] if node_id in driven]
            if not animated:
                continue
            if any(node_id not in node_positions for node_id in source_ids):
                continue
            authored_frame = trigger_frame(
                *(node_positions[node_id] for node_id in source_ids)
            )
            if authored_frame is None:
                continue
            placement = trigger_placement_frame(*(node_positions[n] for n in source_ids)) or authored_frame
            centre = _trigger_row_centre(row, spans, index_of, placement, placed=True)
            if centre is None or not owners:
                continue
            if _owning_transform(centre, source_ids[0], owners) is None:
                continue
            # Generating nodes writes physics into the vehicle, so it takes the
            # exact signal rather than the ladder's coarser rungs: the prop
            # whose pivot the box sits on. Every stock animated frame is a
            # stalk, and a stalk is always a prop -- it has to be, because a
            # prop is what an electrics value can rotate.
            owner = _prop_mounted_transform(centre, owners[0])
            if owner is None:
                notes.append(
                    (
                        trigger_id,
                        "its frame is animated but no prop claims the box, "
                        "so the box was slid rather than given a frame",
                    )
                )
                continue
            if owner[0] not in _FRAME_TRANSFORMING_ACTIONS:
                continue
            conflict = next(
                (
                    node_id
                    for node_id in source_ids[:2]
                    if requests.get(node_id, owner) != owner
                ),
                None,
            )
            if conflict is not None:
                notes.append(
                    (
                        trigger_id,
                        f"ref node {conflict} is claimed by two different mesh verdicts",
                    )
                )
                continue
            for node_id in source_ids[:2]:
                requests[node_id] = owner
    return requests, notes


def generate_trigger_frame_twins(
    part_body: str,
    node_positions: dict[str, Vec3],
    node_mirror_map: dict[str, str],
    owners: TriggerOwners | None,
    target_hand: str,
    physical_nodes: Iterable[str] = (),
) -> tuple[str, dict[str, str], dict[str, Vec3], list[tuple[str, str]]]:
    """Rebuild animated trigger ref frames on the converted side.

    Returns the part body, the source node -> twin node map for the trigger
    rewrite, the twin positions to fold into the node index, and any triggers
    left alone with the reason. Generates nothing at all unless every row that
    holds or drives the nodes it needs can be repointed: half a frame is worse
    than none, and there is no guess available to fill the gap.
    """
    # 2026-10-21: A physically converted actuator already supplies its live
    # trigger frame; only visual-only mechanisms still need synthetic twins.
    driven = hydro_driven_nodes(part_body) - set(physical_nodes)
    if not driven or not owners:
        return part_body, {}, {}, []
    # The frame is the one place the conversion INVENTS a position rather than
    # rewriting one already written down, so it is the one place a name-keyed
    # lookup can plant a node on another part's geometry. Read this part's own
    # rows over the shared map; merging keeps every other name, so the generated
    # names still avoid colliding with anything in the vehicle.
    node_positions = {**node_positions, **_part_node_positions(part_body)}
    requests, notes = _requested_frame_twins(part_body, node_positions, owners, driven)
    if not requests:
        return part_body, {}, {}, notes

    owner = next(iter(requests.values()))
    if any(other != owner for other in requests.values()):
        return part_body, {}, {}, notes
    action, delta, matrix = owner
    reflecting = action in _REFLECTING_ACTIONS

    suffix = suffix_for_hand(target_hand)
    taken = set(node_positions)
    twin_names: dict[str, str] = {}
    twin_positions: dict[str, Vec3] = {}
    for node_id in sorted(requests):
        name = f"{node_id}{suffix}"
        counter = 2
        while name in taken:
            name = f"{node_id}{suffix}_{counter}"
            counter += 1
        taken.add(name)
        twin_names[node_id] = name
        twin_positions[name] = _owner_transform_point(
            node_positions[node_id], action, delta, matrix
        )

    # Whether the anchors have to come from the other half of the cage. A
    # reflected frame always does, the way bx's authored RHD interior hangs its
    # column off the right-hand dash nodes. A slid one does too whenever the
    # slide carries the frame across the car, which the LHD/RHD offset always
    # does: leaving the authored anchor behind swings the driven node about an
    # axis that no longer resembles the authored one. On the Ardente's
    # indicator stalk that shortened the lever from 214 mm to 50 mm, so the
    # headlights trigger followed the stalk at a quarter of the travel.
    #
    # Decided from the axis column alone, and then applied to every anchor in
    # the frame. Per-column choice cannot work: the far arm has no counterpart
    # to land on (it wants x = -1.065 on the Ardente, off the car), so scoring
    # it on its own keeps the authored node and collides with the axis pick,
    # and id3 == id4 is the degenerate torsionbar the game rejects outright.
    def _anchor_crosses_over() -> bool:
        for anchor in frame_axis_anchors(part_body):
            authored = node_positions.get(anchor)
            if authored is None or anchor in twin_names:
                continue
            twin_side = _mirrored_node_id(anchor, node_mirror_map, node_positions)
            if twin_side is None or twin_side == anchor:
                continue
            target = _owner_transform_point(authored, action, delta, matrix)
            here = max(abs(authored[i] - target[i]) for i in range(3))
            there = max(abs(node_positions[twin_side][i] - target[i]) for i in range(3))
            if there < here:
                return True
        return False

    mirror_anchors = reflecting or _anchor_crosses_over()

    def remap(value: str) -> str | None:
        twin = twin_names.get(value)
        if twin is not None:
            return twin
        if mirror_anchors:
            return _mirrored_node_id(value, node_mirror_map, node_positions)
        return value

    frame_label = "/".join(sorted(twin_names))

    def abandon(reason: str) -> tuple[str, dict[str, str], dict[str, Vec3], list[tuple[str, str]]]:
        return part_body, {}, {}, notes + [(frame_label, reason)]

    edits: dict[str, list[tuple[int, str]]] = {}

    nodes_text = transform_helpers.extract_named_array(part_body, "nodes")
    if nodes_text is None:
        return abandon("this part declares no nodes")
    declared: set[str] = set()
    for start, end in _row_spans(nodes_text):
        row = nodes_text[start:end]
        spans = _row_element_spans(row)
        if not spans:
            continue
        node_id = _row_string_value(row[spans[0][0] : spans[0][1]])
        if node_id is None or node_id not in twin_names:
            continue
        twin_name = twin_names[node_id]
        twin_row = _twin_node_row(row, twin_name, twin_positions[twin_name])
        if twin_row is None:
            return abandon(f"node row for {node_id} cannot be restated")
        declared.add(node_id)
        edits.setdefault("nodes", []).append(
            (end, _generated_row_insert(nodes_text, start, twin_row, f"{node_id} frame twin"))
        )
    missing = sorted(set(twin_names) - declared)
    if missing:
        return abandon(f"ref node {missing[0]} is declared outside this part")

    beamed: set[str] = set()
    for section in _FRAME_STRUCTURE_SECTIONS:
        array_text = transform_helpers.extract_named_array(part_body, section)
        if not array_text:
            continue
        for start, end in _row_spans(array_text):
            row = array_text[start:end]
            ids = _row_node_ids(row)
            if ids is None or not any(value in twin_names for _s, _e, value in ids):
                continue
            copied = _copy_structure_row(row, ids, remap)
            if copied is None:
                return abandon(f"a {section} row on the frame cannot be repointed")
            if section == "beams":
                beamed.update(value for _s, _e, value in ids if value in twin_names)
            edits.setdefault(section, []).append(
                (end, _generated_row_insert(array_text, start, copied, f"{section} for the frame twin"))
            )
    unheld = sorted(set(twin_names) - beamed)
    if unheld:
        # A node with no beam is a free particle, so this is not a frame we can
        # build -- vanilla holds every stalk node with at least two beams.
        return abandon(f"ref node {unheld[0]} has no beams to copy")

    transforms = []
    for section, insertions in edits.items():
        def apply(text: str, insertions=insertions) -> str:
            for offset, addition in sorted(insertions, reverse=True):
                text = text[:offset] + addition + text[offset:]
            return text

        transforms.append((section, apply))
    out = transform_helpers.replace_array_regions(part_body, transforms)
    return out, twin_names, twin_positions, notes


def note_trigger_frames_in_part(part_body: str, notes: list[tuple[str, str]]) -> str:
    """Record an abandoned frame rebuild in the part it belongs to.

    A trigger left on its authored frame still sits in the right place at rest,
    so nothing looks wrong in the output until the control moves. The note is
    the only signal that it will not follow.
    """
    if not notes:
        return part_body

    def annotate(array_text: str) -> str:
        rows = _row_spans(array_text)
        if not rows:
            return array_text
        newline = "\r\n" if "\r\n" in array_text else "\n"
        indent = _row_indent(array_text, rows[0][0])
        lines = "".join(
            f"{newline}{indent}//BeamXP: trigger frame {label} -- {reason}"
            for label, reason in notes
        )
        return array_text[:1] + lines + array_text[1:]

    for section in TRIGGER_SECTIONS:
        if transform_helpers.extract_named_array(part_body, section):
            return transform_helpers.replace_array_region(part_body, section, annotate)
    return part_body


def _iter_trigger_rows(part_body: str):
    """The named rows that survive schema processing in this fitted part."""
    # 2026-11-27: tableSchema.processJbeamTableRow replaces earlier IDs in
    # a table. sectionMerger.mergeNamedSections then overlays triggers2.
    winners = {}
    for section in reversed(TRIGGER_SECTIONS):
        array_text = transform_helpers.extract_named_array(part_body, section)
        if not array_text:
            continue
        columns = trigger_column_names(array_text)
        if not columns:
            continue
        index_of = {name: idx for idx, name in enumerate(columns) if name}
        for start, end in _row_spans(array_text):
            row = array_text[start:end]
            spans = _row_element_spans(row)
            if len(spans) < len(_TRIGGER_NODE_COLUMNS) + 1:
                continue
            trigger_id = _row_string_value(row[spans[0][0] : spans[0][1]])
            if trigger_id is None or trigger_id == "id":
                continue
            source_ids: list[str] = []
            for column in _TRIGGER_NODE_COLUMNS:
                position = index_of.get(column)
                if position is None or position >= len(spans):
                    break
                node_id = _row_string_value(row[spans[position][0] : spans[position][1]])
                if node_id is None:
                    break
                source_ids.append(node_id)
            if len(source_ids) != len(_TRIGGER_NODE_COLUMNS):
                continue
            winners[trigger_id] = (trigger_id, row, spans, index_of, source_ids)
    yield from winners.values()


def iter_trigger_rows(part_body: str):
    """Public view of one part's trigger rows, for the Triggers table.

    Yields (trigger id, row text, element spans, column index, ref node ids).
    """
    yield from _iter_trigger_rows(part_body)


def part_has_relocatable_trigger(
    part_body: str,
    node_positions: dict[str, Vec3],
    owners: TriggerOwners | None,
    follows: TriggerFollowMap | None = None,
) -> bool:
    """True when a box in this part has to move for the target hand.

    A trigger is filed inside whichever part its author found convenient, and
    for every stock hood release that is the hood -- a panel a hand conversion
    never touches, whose own geometry sits a metre away at the front of the
    car. So "does this part hold a box that has to move" is a separate question
    from "does this part hold geometry that moves", and a part can need cloning
    for the first reason alone.

    Decided exactly as ``_mirror_trigger_row`` decides, so the decision to clone
    and the decision to move cannot disagree: the Triggers table's answer where
    the user gave one, the attribution ladder otherwise. Reading only the ladder
    left the part uncloned whenever the answer was the sole reason to move a box
    -- which is precisely the unattributed case the table exists for, so a
    Mirror set on the scintilla's hood release reached no output at all.
    """
    for trigger_id, row, spans, index_of, source_ids in _iter_trigger_rows(part_body):
        if any(node_id not in node_positions for node_id in source_ids):
            continue
        frame = trigger_frame(*(node_positions[node_id] for node_id in source_ids))
        if frame is None:
            continue
        if follows is not None and trigger_id in follows:
            # The user answered this one, so the ladder does not get a vote --
            # including when the answer is Skip, which must not be overruled
            # into a clone by an owner the box was told to ignore.
            owner = follows[trigger_id]
        elif owners:
            placement = trigger_placement_frame(*(node_positions[n] for n in source_ids)) or frame
            owner = _trigger_row_owner(row, spans, index_of, source_ids, placement, owners)
        else:
            continue
        if owner is not None and owner[0] == 'follow':
            from beamxp.trigger_follow import needs_rewrite

            if not needs_rewrite(owner.data):
                continue
        if owner is not None and owner[0] in _FRAME_TRANSFORMING_ACTIONS:
            return True
    return False


def rewrite_light_pattern_for_target(part_body: str, target_hand: str) -> str:
    """Point every authored ``$lightPattern`` at the target hand.

    The blunt half of the beam-pattern conversion, and the only half that works
    without the game's ``vehicles/common`` on disk: it can retarget a value the
    vehicle wrote but it cannot know which rows should have one. See
    :func:`apply_light_pattern_to_bulb_slots` for the half that can.
    """
    pattern = "RHD" if target_hand == HAND_RHD else "LHD"
    return re.sub(
        r'("\$lightPattern"\s*:\s*")(?:LHD|RHD|US)(")',
        rf"\g<1>{pattern}\2",
        part_body,
    )


# A slots2 row names the parts that may fill it in two places -- the allowTypes
# list and the default -- and either is enough to say which bulb a lamp slot
# will end up holding.
_SLOT2_ALLOW_TYPES_COLUMN = 1
_SLOT2_DEFAULT_COLUMN = 3


def slot_row_part_candidates(row: str) -> set[str]:
    """The part ids and slot types one slots2 row can be filled by."""
    columns = _slot_row_columns(row)
    names: set[str] = set()
    for column in (_SLOT2_ALLOW_TYPES_COLUMN, _SLOT2_DEFAULT_COLUMN):
        if column < len(columns):
            start, end = columns[column]
            names.update(re.findall(r'"((?:[^"\\]|\\.)*)"', row[start:end]))
    return names


def part_needs_light_pattern(part_body: str, pattern_slot_types: frozenset[str]) -> bool:
    """Whether this part mounts a bulb whose beam pattern is handed."""
    if not pattern_slot_types:
        return False
    array_text = transform_helpers.extract_named_array(part_body, "slots2")
    if not array_text:
        return False
    return any(
        slot_row_part_candidates(row) & pattern_slot_types
        for row in _top_level_bracket_spans(array_text)
    )


def apply_light_pattern_to_bulb_slots(
    array_text: str,
    target_hand: str,
    pattern_slot_types: frozenset[str],
) -> str:
    """Give every pattern-reading bulb slot the target hand's ``$lightPattern``.

    An unset ``$lightPattern`` is not a lamp that opts out of the question. The
    bulb picks its cookie with

        "$= ... $lightPattern == 'LHD' and '...reflector_lhd_eu...'
             or $lightPattern == 'RHD' and '...reflector_rhd...'
             or $lightPattern == 'US'  and '...sealed_beam_low...'
             or '...sealed_beam_low...'"

    so nil falls through to the US pattern: an unset row is a US row. Rewriting
    only what the vehicle happened to author therefore left whole headlights
    behind -- etki, pessima and wl40 set the variable nowhere -- and, where a
    vehicle set it on some lamps and not others, converted only those. Wendover
    is exactly that: ``$lightPattern`` on the low beams, nothing on the bullbar
    driving lamps, which is how a conversion came to change the dipped beam and
    leave the full beam shining the American way.

    Which rows this touches comes from the bulbs themselves rather than from the
    circuit name, because the circuit does not decide it: wendover's driving
    lamps run a reflector low-beam bulb off ``"$electric":"highbeam"``, while the
    separate high-beam bulbs every modern car uses hard-code one symmetric
    ``BNG_light_cookie_high`` and would gain nothing from being touched.
    """
    if not pattern_slot_types:
        return array_text
    pattern = "RHD" if target_hand == HAND_RHD else "LHD"

    def rewrite_row(row: str) -> str:
        if not (slot_row_part_candidates(row) & pattern_slot_types):
            return row
        if '"$lightPattern"' in row:
            return re.sub(
                r'("\$lightPattern"\s*:\s*)"(?:[^"\\]|\\.)*"',
                rf'\g<1>"{pattern}"',
                row,
            )
        opening = re.search(r'"variables"\s*:\s*\{', row)
        if opening is None:
            # No variables map means no $electric either, so this row mounts no
            # working lamp and there is nothing for a pattern to describe.
            return row
        return f'{row[:opening.end()]}"$lightPattern":"{pattern}", {row[opening.end():]}'

    return _rewrite_top_level_rows(array_text, rewrite_row)


# 2026-10-19: BeamNG 0.40 seats a driver by a slot variable. Every seat slot
# fills a shared vehicles/common/passengers/occupant_generic part, whose
# occupantSlots row reads ``$isDriver`` ("LHD"/"RHD") for its permission mode,
# its driverSide and the occupant camera's rightHandCamera; with none set,
# seatOccupants.lua getDriverSeatId falls back to the "FL" seat. Stock declares
# it three ways, and a hand conversion moves it to the other side in each:
#
# - on the slot that MOUNTS a seat, in a parent part (106 of the 118 stock
#   declarations; the Ardente's dashboards hand ardente_seat_FL
#   {"variables":{"$isDriver":"LHD"}}) -- moved to that slot's lateral twin;
# - on an occupant slot of a front-seat or bench part holding both occupants
#   (atv, bluebuck, burnside, md_series) -- moved to the twin occupant slot in
#   the same part, which is every case stock has;
# - as a per-side variable a parent hands down, which the seats read by name
#   (miramar's interiors pass {"$isDriver_FL":"LHD"} to its front seats, whose
#   slots read "$= $isDriver_FL or nil") -- renamed to the other side.
_DRIVER_VARIABLE_RE = re.compile(r'"\$isDriver"\s*:\s*"(LHD|RHD)"')
_DRIVER_VARIABLE_ENTRY_RE = re.compile(r'"\$isDriver"\s*:\s*"(?:LHD|RHD)"\s*,?\s*')
_SIDED_DRIVER_VARIABLE_RE = re.compile(r'"(\$isDriver_[A-Za-z]+)"\s*:\s*"(LHD|RHD)"')


def _is_occupant_slot_row(row: str) -> bool:
    spans = _row_element_spans(row)
    return len(spans) > 1 and '"seat_occupant"' in row[spans[1][0]:spans[1][1]]


def part_has_handed_driver_slot(part_body: str) -> bool:
    """Whether a conversion to either hand would move this part's driver seat."""
    for section in ("slots2", "slots"):
        array_text = transform_helpers.extract_named_array(part_body, section)
        if not array_text or "$isDriver" not in array_text:
            continue
        for hand in (HAND_RHD, HAND_LHD):
            if rewrite_driver_seat_slots(array_text, hand) != array_text:
                return True
    return False


def _slot_row_name(row: str) -> str | None:
    spans = _row_element_spans(row)
    return _row_string_value(row[spans[0][0]:spans[0][1]]) if spans else None


def rewrite_driver_seat_slots(array_text: str, target_hand: str) -> str:
    """Hand the driver's seat to the target side of the car.

    A slot named the driver's for the other hand gives its ``$isDriver`` to its
    lateral twin in the same section (ardente_seat_FL -> ardente_seat_FR,
    seat_occupant_FL -> seat_occupant_FR). A mount slot with no twin keeps the
    seat and just takes the new hand; an occupant slot with no twin is left
    alone, since handing the right hand to a left occupant would put the
    driver's camera on the wrong side of his own head. Descriptions swap only
    where they name the role ("Driver Seat"/"Passenger Seat"): 31 stock pairs
    label the slots by side instead, and those must keep their labels. A
    per-side variable is renamed to the other side where it stands. Expressions
    are left alone: only a literal hand is a claim about a side.
    """
    hand = "RHD" if target_hand == HAND_RHD else "LHD"
    rows = _row_spans(array_text)
    if not rows:
        return array_text
    header_row = array_text[rows[0][0]:rows[0][1]]
    header = [_row_string_value(header_row[s:e]) for s, e in _row_element_spans(header_row)]
    description_index = header.index("description") if "description" in header else None
    names: dict[str, str] = {}
    for start, end in rows[1:]:
        row = array_text[start:end]
        name = _slot_row_name(row)
        if name:
            names[name] = row
    moves: dict[str, str | None] = {}
    for name, row in names.items():
        match = _DRIVER_VARIABLE_RE.search(row)
        if match is None or match.group(1) == hand:
            continue
        twin = mirror_lateral_node_id(name)
        twin = twin if twin != name and twin in names else None
        if twin is None and _is_occupant_slot_row(row):
            continue
        moves[name] = twin
    receivers = {twin: name for name, twin in moves.items() if twin is not None}

    def description(row: str) -> str | None:
        spans = _row_element_spans(row)
        if description_index is None or description_index >= len(spans):
            return None
        start, end = spans[description_index]
        return _row_string_value(row[start:end])

    def with_description(row: str, text: str | None) -> str:
        spans = _row_element_spans(row)
        if text is None or description_index is None or description_index >= len(spans):
            return row
        start, end = spans[description_index]
        return f'{row[:start]}"{text}"{row[end:]}'

    def swaps_labels(driver_row: str) -> bool:
        return "driver" in (description(driver_row) or "").lower()

    def side_swapped(row: str) -> str:
        def rename(match: re.Match[str]) -> str:
            if match.group(2) == hand:
                return match.group(0)
            return f'"{mirror_lateral_node_id(match.group(1))}":"{hand}"'

        return _SIDED_DRIVER_VARIABLE_RE.sub(rename, row)

    def rewrite_row(row: str) -> str:
        name = _slot_row_name(row)
        if name in moves:
            twin = moves[name]
            if twin is None:
                return side_swapped(_DRIVER_VARIABLE_RE.sub(f'"$isDriver":"{hand}"', row, count=1))
            source = row
            row = _DRIVER_VARIABLE_ENTRY_RE.sub("", row, count=1)
            row = re.sub(r",(\s*\})", r"\1", row)
            if swaps_labels(source):
                row = with_description(row, description(names[twin]))
            return side_swapped(row)
        if name in receivers:
            source = names[receivers[name]]
            if swaps_labels(source):
                row = with_description(row, description(source))
            entry = f'"$isDriver":"{hand}"'
            opening = re.search(r'"variables"\s*:\s*\{', row)
            if opening is not None:
                closes = row[opening.end():].lstrip().startswith("}")
                return side_swapped(f"{row[:opening.end()]}{entry}{'' if closes else ', '}{row[opening.end():]}")
            spans = _row_element_spans(row)
            last = spans[-1] if spans else None
            if last is not None and row[last[0]:last[1]].lstrip().startswith("{"):
                brace = row.index("{", last[0])
                empty = row[brace + 1:last[1]].strip() == "}"
                variables = '"variables":{' + entry + '}'
                return side_swapped(f"{row[:brace + 1]}{variables}{'' if empty else ', '}{row[brace + 1:]}")
            close = row.rfind("]")
            return side_swapped(f'{row[:close].rstrip()}, {{"variables":{{{entry}}}}}{row[close:]}')
        return side_swapped(row)

    return _rewrite_top_level_rows(array_text, rewrite_row)


# A turn-signal repeater is not authored in the part that carries it. The lamp
# is a shared bulb part -- vehicles/common/lightEmitters/incandescentBulbs.jbeam
# -- holding one SPOTLIGHT prop whose every field is a jbeam variable, and the
# part that mounts it fills those in from its own slots2 row:
#
#   ["sunburst2_mirror_L_signal_bulb", ["incandescent_amber_5W"], [],
#    "incandescent_amber_5W", "Left Mirror Turn Signal Bulb",
#    {"coreSlot":true, "variables":{
#        "$electric":"signal_L_filament",
#        "$nodeRef":"mi4l", "$nodeX":"mi3l", "$nodeY":"mi2l",
#        "$deformGroup":"mirrorsignal_L_break",
#        "$posX":0.979, "$posY":-0.55, "$posZ":0.96,
#        "$rotX":0, "$rotY":0, "$rotZ":140}}]
#
# The bulb reads $pos* as baseTranslationGlobal and $rot* as
# baseRotationGlobal, so those six numbers alone say where the lamp sits inside
# the lens and which way it shines -- in vehicle space, like any other global
# placement the build reflects. Everything else says WHICH indicator this is:
# $electric is the circuit that flashes it, $deformGroup the damage that kills
# it, $nodeRef/$nodeX/$nodeY the nodes it rides on. Those must never cross
# sides, or the left mirror starts blinking with the right stalk.
LIGHT_PLACEMENT_KEYS = ("$posX", "$posY", "$posZ", "$rotX", "$rotY", "$rotZ")

_SLOT_VARIABLE_RE = re.compile(
    r'"(\$[A-Za-z0-9_]+)"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|"(?:[^"\\]|\\.)*")'
)


def _top_level_bracket_spans(array_text: str) -> list[str]:
    """Each ``[...]`` row of a jbeam array, brackets included."""
    spans: list[str] = []
    idx = 1 if array_text.startswith("[") else 0
    while idx < len(array_text):
        if array_text[idx] != "[":
            idx += 1
            continue
        try:
            end = transform_helpers.find_matching(array_text, idx, "[", "]")
        except ValueError:
            idx += 1
            continue
        spans.append(array_text[idx : end + 1])
        idx = end + 1
    return spans


def _rewrite_top_level_rows(array_text: str, rewrite_row) -> str:
    """Rebuild a jbeam array with ``rewrite_row`` applied to each ``[...]`` row.

    Everything between rows -- the standing ``{...}`` modifiers, the comments,
    the whitespace -- is copied through byte for byte, which is what keeps a
    rewritten part diffable against the one it came from.
    """
    out: list[str] = []
    cursor = 0
    idx = 1 if array_text.startswith("[") else 0
    while idx < len(array_text):
        if array_text[idx] != "[":
            idx += 1
            continue
        try:
            end = transform_helpers.find_matching(array_text, idx, "[", "]")
        except ValueError:
            idx += 1
            continue
        out.append(array_text[cursor:idx])
        out.append(rewrite_row(array_text[idx : end + 1]))
        cursor = end + 1
        idx = end + 1
    out.append(array_text[cursor:])
    return "".join(out)


def _slot_row_variables(row: str) -> dict[str, str]:
    """The ``$name`` values a slots2 row sets, as raw jbeam literals."""
    return {name: value for name, value in _SLOT_VARIABLE_RE.findall(row)}


def _placement_number(value: str | None) -> float | None:
    if value is None or value.startswith('"'):
        return None  # an expression or a string is not a placement we can move
    try:
        return float(value)
    except ValueError:
        return None


def light_slot_placements(part_body: str) -> dict[str, dict[str, object]]:
    """Each light slot this part mounts, keyed by the circuit that drives it.

    Keyed on ``$electric`` because that is the one field naming the lamp's
    identity rather than its position: a part may mount two (sbr's B mirror
    carries a daytime running light beside the indicator), and the circuit is
    what tells them apart on both sides of the car.
    """
    array_text = transform_helpers.extract_named_array(part_body, "slots2")
    if not array_text:
        return {}
    out: dict[str, dict[str, object]] = {}
    for row in _top_level_bracket_spans(array_text):
        variables = _slot_row_variables(row)
        electric = variables.get("$electric", "")
        if not electric.startswith('"'):
            continue
        pos = tuple(_placement_number(variables.get(key)) for key in LIGHT_PLACEMENT_KEYS[:3])
        rot = tuple(_placement_number(variables.get(key)) for key in LIGHT_PLACEMENT_KEYS[3:])
        if any(value is None for value in pos) or any(value is None for value in rot):
            continue
        deform_group = variables.get("$deformGroup", '""')
        out[electric.strip('"')] = {
            "pos": pos,
            "rot": rot,
            "deformGroup": deform_group.strip('"'),
        }
    return out


def mirrored_light_placement(placement: dict[str, object]) -> dict[str, object]:
    """A bulb's placement reflected across the centreline.

    The same reflection every other global placement gets: x negates, and the
    euler goes through mirrored_base_rotation_global. Checked against the
    vanilla wing-mirror pairs -- reflecting the left bulb of bastion, etkc,
    roamer, sbr, scintilla, sunburst2 and the ardente reproduces the authored
    right-hand rotation matrix exactly, though the euler triple it comes back
    as need not be the one the author typed (110 and -70/180/140 are the same
    rotation). The vivace's two sides differ by 3.1 degrees, which is the whole
    reason this exists: on such a mirror the bulb cannot stay where it was.
    """
    pos = placement["pos"]
    rot = placement["rot"]
    return {
        "pos": (-pos[0], pos[1], pos[2]),
        "rot": mirrored_base_rotation_global(rot),
        "deformGroup": placement.get("deformGroup", ""),
    }


def deform_group_flexbody_meshes(part_body: str) -> dict[str, set[str]]:
    """Which flexbody meshes each ``deformGroup`` covers.

    A bulb and the lens it shines through are joined by nothing but a shared
    deform group: sunburst2's mirror bulb declares
    ``"$deformGroup":"mirrorsignal_L_break"`` and its lens flexbody sits under
    ``{"deformGroup":"mirrorsignal_L_break", ...}``. That is the only authored
    statement that the two are one lamp, so it is what decides whether swapping
    the lens has to take the bulb with it.
    """
    array_text = transform_helpers.extract_named_array(part_body, "flexbodies")
    if not array_text:
        return {}
    groups: dict[str, set[str]] = {}
    standing = ""
    header_seen = False
    idx = 1 if array_text.startswith("[") else 0
    while idx < len(array_text):
        char = array_text[idx]
        if char not in "[{":
            idx += 1
            continue
        try:
            end = transform_helpers.find_matching(
                array_text, idx, char, "]" if char == "[" else "}"
            )
        except ValueError:
            idx += 1
            continue
        span = array_text[idx : end + 1]
        if char == "{":
            match = re.search(r'"deformGroup"\s*:\s*"((?:[^"\\]|\\.)*)"', span)
            if match is not None:
                standing = match.group(1)
        elif not header_seen:
            header_seen = True  # ["mesh", "[group]:", ...] names no mesh
        else:
            mesh = flexbody_row_mesh(span)
            # A row may override the standing group in its own trailing object.
            own = re.search(r'"deformGroup"\s*:\s*"((?:[^"\\]|\\.)*)"', span)
            group = own.group(1) if own is not None else standing
            if mesh and group:
                groups.setdefault(group, set()).add(mesh)
        idx = end + 1
    return groups


def rewrite_light_slot_placements(
    array_text: str,
    placements: dict[str, dict[str, object]],
) -> str:
    """Move each named light slot's bulb to the placement given.

    Keyed by the slot's own ``$electric``, so a row is only touched when the
    caller has decided that this exact lamp's geometry moved. The circuit,
    deform group, node refs and cookie are left exactly as authored.
    """
    if not placements:
        return array_text

    def rewrite_row(row: str) -> str:
        variables = _slot_row_variables(row)
        electric = variables.get("$electric", "").strip('"')
        placement = placements.get(electric)
        if placement is None:
            return row
        values = tuple(placement["pos"]) + tuple(placement["rot"])
        out = row
        for key, value in zip(LIGHT_PLACEMENT_KEYS, values):
            out = re.sub(
                rf'("{re.escape(key)}"\s*:\s*)'
                r'-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?',
                lambda match, value=value: (
                    f"{match.group(1)}{transform_helpers.format_num(value)}"
                ),
                out,
                count=1,
            )
        return out

    return _rewrite_top_level_rows(array_text, rewrite_row)


def rewrite_random_mesh_expressions(array_text: str, mesh_map: dict[str, str]) -> str:
    """Keep a random mesh choice random, but among the converted meshes.

    2026-10-19: BeamNG 0.40 picks some meshes at spawn -- the Percheron's
    "$=round(random()) == 0 and 'percheron_pto_panel_fill' or
    'percheron_dash_storage'". The mesh renames match literal names only, so a
    cloned part would go on picking the stock meshes. When every outcome the
    expression can give is converted with the same suffix, the expression is
    wrapped to append it, so each spawn still chooses but draws a converted
    mesh. An expression whose outcomes are only partly converted, or converted
    to different names, is left as authored.
    """
    if "random" not in array_text or not mesh_map:
        return array_text

    def rewrite_row(row: str) -> str:
        if "random" not in row:
            return row
        out = row
        for match in reversed(list(re.finditer(r'"(?:[^"\\]|\\.)*"', row))):
            try:
                decoded = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
            if not (isinstance(decoded, str) and decoded.startswith("$=") and "random" in decoded):
                continue
            names = [v for v in expression_alternatives(decoded, {}) if isinstance(v, str)]
            if not names or not any(name in mesh_map for name in names):
                continue
            suffixes = {
                mesh_map[name][len(name):] if name in mesh_map and mesh_map[name].startswith(name) else None
                for name in names
            }
            if len(suffixes) != 1 or None in suffixes:
                continue
            suffix = suffixes.pop()
            wrapped = f"$=({decoded[2:].strip()})..'{suffix}'"
            assert all(isinstance(v, str) for v in expression_alternatives(wrapped, {}))
            out = out[:match.start()] + json.dumps(wrapped, ensure_ascii=False) + out[match.end():]
        return out

    return _rewrite_top_level_rows(array_text, rewrite_row)


def clone_part_for_target(
    part_body: str,
    source_part_id: str,
    target_hand: str,
    new_part_id: str | None,
    mesh_map: dict[str, str],
    flexbody_row_transforms: dict[str, tuple[str, float]],
    prop_global_positions: dict[str, tuple[float, float, float]],
    prop_row_transforms: dict[str, tuple[str, float]],
    node_positions: dict[str, tuple[float, float, float]],
    node_mirror_map: dict[str, str],
    inherited_options: Iterable[str] = (),
    shared_bake: SharedBakeContext | None = None,
    mesh_pivots: dict[str, tuple[float, float, float]] | None = None,
    child_part_map: dict[str, str] | None = None,
    owners: TriggerOwners | None = None,
    mirror_plane_sources: dict[str, str] | None = None,
    trigger_follows: TriggerFollowMap | None = None,
    light_slot_placements_map: dict[str, dict[str, object]] | None = None,
    light_pattern_slot_types: frozenset[str] = frozenset(),
    beam_options: dict[tuple[str, str], str] | None = None,
    physical_nodes: Iterable[str] = (),
    mirror_rows_crossing: bool = False,
    trigger_variables: dict[str, object] | None = None,
    h_pattern_axes: dict[str, str] | None = None,
    flexbody_options: str | None = None,
    lamp_selection: dict[str, object] | None = None,
    dipped_beam_aim: dict | None = None,
) -> str:
    new_part_id = new_part_id or generated_part_name(source_part_id, target_hand)
    out = transform_helpers.replace_first(part_body, f'"{source_part_id}"', f'"{new_part_id}"')
    edits = []
    if shared_bake and flexbody_row_transforms and any(kind in part_body for kind in transform_helpers.LIGHT_PROP_TYPES):
        from beamxp import hand_drive_core as core
        from beamxp.lamp_placement import follow_lamp_meshes

        edits.append(("props", lambda text: follow_lamp_meshes(
            core, text, part_body, flexbody_row_transforms, shared_bake, node_positions, inherited_options,
            (*inherited_options, flexbody_options) if flexbody_options else inherited_options, lamp_selection,
        )))
    if dipped_beam_aim:
        from beamxp import hand_drive_core as core
        from beamxp.dipped_beams import apply_dipped_beam_aim

        edits.append(("props", lambda text: apply_dipped_beam_aim(
            core, text, dipped_beam_aim, node_positions, inherited_options)))
    prop_mesh_map = mesh_map
    if not transform_helpers.LIGHT_PROP_TYPES.isdisjoint(mesh_map):
        prop_mesh_map = {mesh: name for mesh, name in mesh_map.items() if mesh not in transform_helpers.LIGHT_PROP_TYPES}
    edits.append(("flexbodies", lambda text: rewrite_random_mesh_expressions(text, mesh_map)))
    edits.append(("props", lambda text: rewrite_random_mesh_expressions(text, prop_mesh_map)))
    baked_before = len(shared_bake.baked_specs) if shared_bake is not None else 0
    edits.append((
        "flexbodies",
        lambda text: rewrite_flexbody_meshes_with_transforms(
            text,
            mesh_map,
            flexbody_row_transforms,
            (*inherited_options, flexbody_options) if flexbody_options else inherited_options,
            shared_bake,
            trigger_variables,
        ),
    ))
    edits.append((
        "props",
        lambda text: rewrite_prop_meshes_with_globals(
            text,
            prop_mesh_map,
            prop_global_positions,
            prop_row_transforms,
            node_positions,
            inherited_options,
            shared_bake,
            mesh_pivots,
            h_pattern_axes,
        ),
    ))
    edits.append((
        "mirrors",
        lambda text: rewrite_mirror_rows(
            text, mesh_map, mirror_plane_sources or {}, node_positions, mirror_rows_crossing
        ),
    ))
    if beam_options:
        # The far side's beam pre-load, which is where some vehicles keep a
        # wing mirror's toe-in; see ``swapped_beam_options``.
        edits.append((
            "beams",
            lambda text: rewrite_beam_options(text, beam_options),
        ))
    edits.append((
        "camerasInternal",
        lambda text: rewrite_internal_cameras(text, node_mirror_map, target_hand),
    ))
    # 2026-11-09: Commit visual edits before frame generation reads the part;
    # callback order also preserves the order of per-row baked mesh copies.
    out = transform_helpers.replace_array_regions(out, edits)
    # Only cloned parts reach here, which is the whole of the "which triggers
    # move" decision: a trigger lives inside a part, so an untouched part keeps
    # its triggers exactly where they were.
    out, frame_twins, twin_positions, frame_notes = generate_trigger_frame_twins(
        out, node_positions, node_mirror_map, owners, target_hand, physical_nodes
    )
    out = note_trigger_frames_in_part(out, frame_notes)
    trigger_node_positions = {**node_positions, **twin_positions}
    # 2026-10-24: A shared (common/) mesh or a mirrored prop is drawn from a
    # per-row baked copy, not the plain ``_xp_rhd`` name, so the highlight has
    # to name the copies this part's rows just made. The Percheron mixer's ten
    # control triggers all highlighted a mesh nothing drew.
    highlight_map: dict[str, str | list[str]] = dict(mesh_map)
    baked_copies: dict[str, list[str]] = {}
    for spec in (shared_bake.baked_specs[baked_before:] if shared_bake is not None else ()):
        baked_copies.setdefault(spec.configured_mesh, []).append(spec.output_mesh)
    highlight_map.update(baked_copies)
    reflected_labels: set[str] = set()
    edits = []
    for trigger_section in TRIGGER_SECTIONS:
        edits.append((
            trigger_section,
            lambda text: rewrite_trigger_meshes(
                rewrite_triggers(
                    text,
                    trigger_node_positions,
                    node_mirror_map,
                    owners,
                    frame_twins,
                    trigger_follows,
                    reflected_labels,
                    inherited_options,
                    trigger_variables,
                ),
                highlight_map,
            ),
        ))
    edits.append((
        "slots",
        lambda text: rewrite_driver_seat_slots(
            rewrite_child_slot_defaults(text, child_part_map or {}, 1), target_hand
        ),
    ))
    edits.append((
        "slots2",
        lambda text: rewrite_driver_seat_slots(apply_light_pattern_to_bulb_slots(
            rewrite_light_slot_placements(
                rewrite_child_slot_defaults(
                    text,
                    child_part_map or {},
                    3,
                    suffix_for_hand(target_hand),
                ),
                light_slot_placements_map or {},
            ),
            target_hand,
            light_pattern_slot_types,
        ), target_hand),
    ))
    out = transform_helpers.replace_array_regions(out, edits)
    from beamxp.trigger_labels import mark_reflected_triggers
    out = mark_reflected_triggers(out, reflected_labels)
    out = rewrite_light_pattern_for_target(out, target_hand)
    # 2026-11-26: io.lua reads information.name for the picker. controller.lua
    # uses controller row names as section keys, including hoodLatchCoupler.
    info = transform_helpers.extract_keyed_object(out, "information")
    if info:
        pattern = r'("name"\s*:\s*)("(?:[^"\\]|\\.)*")'
        updated = re.sub(pattern, lambda m: m[1] + json.dumps(append_hand_label(json.loads(m[2]), target_hand)),
                         info, count=1)
        out = out.replace(info, updated, 1)
    return out

__all__ = ['twinned_trigger_ids', 'trigger_placement_frame', 'trigger_sphere_mesh', 'trigger_shape_mesh', 'trigger_box_centre', 'trigger_box_extents', 'trigger_box_size_vector', '_trigger_row_shape', '_trigger_row_vector', '_trigger_row_size', 'trigger_box_axes', 'trigger_box_corners', 'TRIGGER_BOX_TRIANGLES', '_trigger_row_centre', 'trigger_sections_as_instance', 'iter_trigger_rows', 'target_hand_for', 'suffix_for_hand', 'signed_delta_for_target', 'generated_mesh_name', 'generated_part_name', 'generated_variant_part_name', 'generated_dae_output_path', 'source_object_position', 'target_object_position', 'mirrored_object_position', 'format_inline_vector', 'vector_pattern', 'replace_inline_vector', 'insert_inline_vector_near_key', 'replace_or_append_inline_vector', 'transform_flexbody_row', 'flexbody_row_can_carry_transform', 'rewrite_flexbody_meshes_with_transforms', 'replace_or_append_prop_translation_global', 'replace_or_append_prop_rotation_global', 'rewrite_flexbody_meshes', 'rewrite_prop_meshes_with_globals', 'mirror_row_mesh', 'mirror_row_node_ids', 'rewrite_mirror_rows', 'swap_token_pair', 'mirror_lateral_node_id', 'build_node_mirror_map', 'mirror_camera_reference', 'rewrite_internal_camera_line', 'CAMERA_HAND_FLAG_RE', 'CAMERA_DRIVER_ROW_RE', 'rewrite_internal_cameras', 'part_has_transformable_internal_camera', 'rewrite_child_slot_defaults', 'rewrite_light_pattern_for_target', 'slot_row_part_candidates', 'part_needs_light_pattern', 'apply_light_pattern_to_bulb_slots', '_is_occupant_slot_row', 'part_has_handed_driver_slot', 'rewrite_driver_seat_slots', 'LIGHT_PLACEMENT_KEYS', 'light_slot_placements', 'mirrored_light_placement', 'deform_group_flexbody_meshes', 'rewrite_light_slot_placements', 'rewrite_random_mesh_expressions', 'clone_part_for_target', 'TRIGGER_SECTIONS', 'trigger_frame', 'mirror_trigger_offset', 'mirror_trigger_vector', 'local_to_world', 'world_to_local', 'trigger_column_names', 'rewrite_triggers', 'rewrite_trigger_meshes', 'triggers_needing_manual_review', 'part_has_relocatable_trigger', 'hydro_driven_nodes', 'frame_axis_anchors', 'generate_trigger_frame_twins', 'note_trigger_frames_in_part', 'build_lateral_name_map', 'relocated_reference', 'mirror_quoted_references', 'mirror_node_rows', 'mirror_flexbody_group_lists', 'relocate_slot_rows', 'relocate_part_for_slot']


def trigger_owner_for_preview(row, spans, index_of, source_ids, frame, owners):
    """2026-11-04: Share export attribution for previews of XYZ-corrected controls."""
    return _trigger_row_owner(row, spans, index_of, source_ids, frame, owners)


def transformed_trigger_vertices(vertices, owner):
    return [_owner_transform_point(point, *owner) for point in vertices]


__all__ += ["trigger_owner_for_preview", "transformed_trigger_vertices"]
