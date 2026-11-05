"""2026-11-02: Engine-defined steering references for embedded column correction."""

import numpy as np


def references_for_config(core, context, conversion, config_name):
    from beamxp.jbeam_structure_visuals import effective_row_text
    from beamxp.jbeam_structures import _read_graph

    modes = core.active_part_modes(conversion)
    correct = set(core.active_texture_correction_mesh_ids(conversion))
    if not correct:
        return ()
    selected = core.selected_parts_for_config(context, config_name)
    positions = core.selected_node_positions_for_config(context, config_name)
    _, rows, _, _, errors = _read_graph(core, context, selected, positions)
    if errors:
        return ()
    wheels = [r for r in rows if r.section == "props" and r.effective.get("func") == "steering"
              and modes.get(r.effective.get("mesh")) == core.MODE_TRANSLATE]
    if len(wheels) != 1:
        return ()
    row = wheels[0]
    mesh = row.effective["mesh"]
    pivot = context.mesh_pivots.get(mesh)
    if pivot is None:
        return ()
    if abs(core.part_translate_magnitude(context, conversion, mesh) - abs(2 * pivot[0])) > .005:
        return ()
    text = effective_row_text(row.header, row.effective)
    rotation, _ = core.prop_rest_rotation_override(text, positions)
    direction = row.effective.get("rotation")
    if rotation is None or not isinstance(direction, dict):
        return ()
    # 2026-11-02: common/jbeam/sections/meshs.lua processProps passes rotation
    # to setRotation in the prop frame. Raw DAE wheel normals are not that frame.
    try:
        axis = np.asarray(rotation) @ np.array([float(direction.get(a, 0)) for a in "xyz"])
    except (TypeError, ValueError):
        return ()
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length < 1e-8:
        return ()
    anchor = core.prop_row_pivot_position(text, positions, pivot)
    if anchor is None or np.linalg.norm(np.asarray(anchor) - pivot) > .005:
        return ()
    cloud = core.full_vertex_clouds_for_ids(context, [mesh]).get(mesh)
    if cloud is None or len(cloud) < 3:
        return ()
    radius = float(np.ptp(cloud, axis=0).max() / 2)
    if not .05 < radius < .5:
        return ()
    reference = (tuple(float(v) for v in pivot), tuple(float(v) for v in axis / length), radius)
    targets = set()
    for row in rows:
        target = row.effective.get("mesh")
        if row.section != "flexbodies" or target not in correct or modes.get(target) != core.MODE_MIRROR:
            continue
        if abs(core.part_translate_magnitude(context, conversion, target, core.MODE_MIRROR)) > 1e-9:
            continue
        # 2026-11-02: The atlas exporter operates in authored DAE coordinates.
        # Non-identity flexbody placement needs an inverse frame, not a guessed
        # node-group centroid; leave those meshes on the existing pipeline.
        matrix = core.flexbody_row_source_matrix(effective_row_text(row.header, row.effective), (), {})
        if np.allclose(matrix, np.eye(4), atol=1e-9, rtol=0):
            targets.add(target)
    active = []
    hand = core.variant_target_hand(context, conversion, config_name)
    if hand is None:
        return ()
    for row in rows:
        mesh = row.effective.get("mesh")
        if row.section not in {"flexbodies", "props"} or mesh not in context.objects:
            continue
        mode = modes.get(mesh, core.MODE_SKIP)
        unsupported = mode not in {core.MODE_SKIP, core.MODE_TRANSLATE, core.MODE_MIRROR}
        text = effective_row_text(row.header, row.effective)
        if row.section == "props":
            rotation, _ = core.prop_rest_rotation_override(text, positions)
            world = core.prop_row_world_matrix(text, positions, context.mesh_pivots.get(mesh), rotation_override=rotation)
            kind = "prop"
        else:
            world = core.flexbody_row_source_matrix(text, (), {})
            kind = "flex" if core.flexbody_row_needs_node_translation(context, mesh) else "flex_local"
        if world is None:
            continue
        if unsupported:
            kind = "unsupported_" + kind
        delta = core.signed_delta_for_target(hand, core.part_translate_magnitude(context, conversion, mesh, mode))
        active.append((mesh, kind, tuple(float(v) for v in np.asarray(world).flat),
                       -1. if mode == core.MODE_MIRROR else 1., float(delta)))
    active = tuple(sorted(set(active)))
    return tuple((mesh, *reference, active) for mesh in sorted(targets))


def references_for_configs(core, context, conversion, configs):
    """2026-11-02: Shared DAE output requires the same reference in every trim."""
    by_mesh = {}
    unsupported = set()
    modes = core.active_part_modes(conversion)
    corrected = {mesh for mesh in core.active_texture_correction_mesh_ids(conversion)
                 if modes.get(mesh) == core.MODE_MIRROR}
    for name in configs:
        references = references_for_config(core, context, conversion, name)
        flex, _, _ = core.selected_mesh_roles(context, [name])
        unsupported.update((set(flex) & corrected) - {r[0] for r in references})
        for mesh, centre, axis, radius, active in references:
            frames, surrounding = by_mesh.setdefault(mesh, (set(), set()))
            frames.add((centre, axis, radius))
            surrounding.update(active)
    result = []
    for mesh, (refs, active) in sorted(by_mesh.items()):
        if mesh in unsupported:
            continue
        centre, axis, _ = next(iter(refs))
        if not all(np.allclose(c, centre, atol=1e-8, rtol=0)
                   and np.allclose(a, axis, atol=1e-8, rtol=0) for c, a, _ in refs):
            continue
        # 2026-11-02: Wheel trim variants may have a different rim diameter
        # around the identical mounting frame. Use their common smaller search
        # envelope; do not disable a shared dashboard because of rim styling.
        result.append((mesh, centre, axis, min(r for _, _, r in refs), tuple(sorted(active))))
    return tuple(result)
