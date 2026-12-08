"""2026-12-08: Carry directly mounted JBeam emitters with their fitted lamp geometry."""

from collections import defaultdict

from beamxp.core import sjson
from beamxp.jbeam_structure_visuals import (
    _set_field,
    effective_row_text,
    supported_structure_visual_frame,
)
from beamxp.jbeam_structures import _table_rows


def lamp_pose_text(header, row):
    # 2026-12-08: The rest-rotation reader expects the local base rotation
    # first. Keep the actual lamp type for its metre/proportional axes.
    pose = dict(row)
    for key in ("baseRotation", "baseTranslation", "baseTranslationGlobal", "baseRotationGlobal"):
        if key in row or key == "baseRotation":
            pose[key] = {axis: row.get(key, {}).get(axis, 0.) for axis in "xyz"}
    return effective_row_text([*header[:5], "baseRotation"], pose)


def replace_lamp_rows(core, array, table, edits):
    if edits:
        spans = core._active_top_level_spans(array, modifiers=True)
        if len(spans) == len(table):
            for index in sorted(edits, reverse=True):
                start, end = spans[index]
                array = array[:start] + edits[index] + array[end:]
    return array


def _mounts(core, body, transforms, bake, flex_options, populated):
    lenses = defaultdict(set)
    supports = set()
    assembly = set()
    flex = core.transform_helpers.extract_named_array(body, "flexbodies")
    for _, header, _, row in _table_rows(sjson.decode(flex or "[]"), flex_options):
        mesh = row.get("mesh")
        groups = core.jbeam_group_names(row.get("[group]:"))
        group = row.get("deformGroup")
        lens = lenses[group] if isinstance(group, str) and group and not group.startswith("$") else None
        if not isinstance(mesh, str) or row.get("disable") is True or populated.isdisjoint(groups):
            continue
        motion = None
        obj = bake.context.objects.get(mesh)
        if (obj and obj.dae_path and mesh in transforms and not row.get("disable")
                and bake.object_modes.get(mesh) in (core.MODE_TRANSLATE, core.MODE_MIRROR, core.MODE_MIRROR_POSITION)):
            action, dx = transforms[mesh]
            offset = core.add_offset((dx, 0., 0.), bake.translation_offsets.get(mesh, 0.))
            if action == "mirrorPosition":
                # 2026-12-08: Mirror Move slides the housing by its fitted X
                # displacement. Its bulbs keep their spacing within the housing.
                # Only an explicit pos can carry this transform in the export.
                source = effective_row_text(header, row)
                pos = core.vector_from_row(source, "pos")
                if pos is not None:
                    placed = core.pos_after_node_transforms(source, pos, flex_options)
                    motion = False, core.add_offset(offset, -2 * placed[0])
            else:
                motion = action == "mirror", offset
        assembly.add(motion)
        if lens is not None:
            lens.add(motion)
        supports.update(groups)
    return lenses, supports, assembly


def follow_lamp_meshes(core, array, body, transforms, bake, nodes, inherited, flex_options, selection=None):
    """Move a light only when its authored mounting identifies one motion."""
    kinds = core.transform_helpers.LIGHT_PROP_TYPES
    if selection is None:
        populated = core.populated_node_groups(bake.context, bake.config_name)
    else:
        from beamxp.source_analysis_inputs import source_analysis_inputs
        populated = source_analysis_inputs(bake.context).groups(core, bake.context, selection)
    try:
        lenses, supports, assembly = _mounts(core, body, transforms, bake, flex_options, populated)
        table = sjson.decode(array)
    except sjson.SJSONError:
        return array
    if not assembly - {None}:
        return array
    for _, _, _, row in _table_rows(table, inherited):
        if row.get("mesh") not in kinds and row.get("disable") is not True:
            # 2026-12-08: A separate prop can carry the visible lamp itself.
            # A moving flexbody alone cannot establish that prop's motion.
            assembly.add(None)
            group = row.get("deformGroup")
            if isinstance(group, str) and group in lenses:
                lenses[group].add(None)
    node_groups = None
    edits = {}
    for index, header, values, row in _table_rows(table, inherited):
        if row.get("mesh") not in kinds or row.get("disable"):
            continue
        # 2026-12-08: meshs.lua/processProps uses idRef/idX/idY for each
        # emitter. Some Golf bulbs name the opposite damage group. If this
        # part declares no matching lens, require all three mounting nodes to
        # bind to flexbodies with a single common transformation.
        group = row.get("deformGroup")
        motions = lenses.get(group) if isinstance(group, str) else None
        if motions is None and len(assembly) == 1 and None not in assembly:
            if node_groups is None:
                node_table = core.transform_helpers.extract_named_array(body, "nodes") or "[]"
                node_groups = {n.get("id"): set(core.jbeam_group_names(n.get("group")))
                               for n in core.iter_jbeam_table_rows(node_table) if not n.get("disable")}
            refs = [node_groups.get(row.get(key), set()) for key in ("idRef:", "idX:", "idY:")]
            if supports.intersection(*refs):
                motions = assembly
        if not motions or len(motions) != 1 or None in motions:
            continue
        reflect, offset = next(iter(motions))
        if not reflect and not any(offset):
            continue
        if not supported_structure_visual_frame(core, "props", header, row, nodes):
            continue
        if reflect and any(any(row[key].values()) for key in ("rotation", "translation")):
            continue
        source = lamp_pose_text(header, row)
        position = core.prop_row_pivot_position(source, nodes, None, inherited)
        if position is None:
            continue
        if reflect:
            rotation = core.mirrored_prop_rest_rotation(source, nodes)
            if rotation is None:
                continue
            position = (-position[0], position[1], position[2])
        target = core.pos_before_node_transforms(source, core.add_offset(position, offset), inherited)
        values.extend(row.get(key) for key in header[len(values):])
        if reflect:
            _set_field(values, header, "baseRotationGlobal", dict(zip("xyz", rotation)))
        _set_field(values, header, "baseTranslationGlobal", dict(zip("xyz", target)))
        edits[index] = sjson.encode_beamng_json(values)
    return replace_lamp_rows(core, array, table, edits)
