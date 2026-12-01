"""2026-11-02: Engine-defined steering references for embedded column correction."""

import numpy as np

from beamxp.translation_offsets import additional_translation


def _wheel_reference(core, context, conversion, row, positions, centre=None):
    from beamxp.jbeam_structure_visuals import effective_row_text

    mesh = row.effective["mesh"]
    if any(additional_translation(conversion, mesh, core.MODE_TRANSLATE)):
        return None
    pivot = context.mesh_pivots.get(mesh)
    centre = pivot if centre is None else centre
    if pivot is None or centre is None:
        return None
    if abs(core.part_translate_magnitude(context, conversion, mesh) - abs(2 * centre[0])) > .005:
        return None
    text = effective_row_text(row.header, row.effective)
    rotation, _ = core.prop_rest_rotation_override(text, positions)
    direction = row.effective.get("rotation")
    if rotation is None or not isinstance(direction, dict):
        return None
    # 2026-11-02: common/jbeam/sections/meshs.lua processProps passes rotation
    # to setRotation in the prop frame. Raw DAE wheel normals are not that frame.
    try:
        axis = np.asarray(rotation) @ np.array([float(direction.get(a, 0)) for a in "xyz"])
    except (TypeError, ValueError):
        return None
    length = np.linalg.norm(axis)
    if not np.isfinite(length) or length < 1e-8:
        return None
    anchor = core.prop_row_pivot_position(text, positions, pivot)
    if anchor is None or np.linalg.norm(np.asarray(anchor) - centre) > .005:
        return None
    cloud = core.full_vertex_clouds_for_ids(context, [mesh]).get(mesh)
    if cloud is None or len(cloud) < 3:
        return None
    radius = float(np.ptp(cloud, axis=0).max() / 2)
    if not .05 < radius < .5:
        return None
    return (tuple(float(v) for v in centre), tuple(float(v) for v in axis / length), radius, tuple(anchor))


def _steering_reference(core, context, conversion, wheels, positions):
    selected = set(core.selected_steering_refs(conversion))
    preferred = [r for r in wheels if r.effective.get("mesh") in selected]
    # 2026-11-12: meshs.lua/processProps drives shafts and wheel accessories
    # with the same func. Prefer the selected reference, retaining validation
    # of its actual engine steering row, pivot, axis and movement.
    if preferred:
        return _wheel_reference(core, context, conversion, preferred[0], positions) if len(preferred) == 1 else None
    if len(wheels) == 1:
        reference = _wheel_reference(core, context, conversion, wheels[0], positions)
        if reference is not None:
            return reference
    if len(selected) != 1:
        return None
    centre = context.mesh_pivots.get(next(iter(selected)))
    if centre is None:
        return None
    # 2026-11-12: A common-library replacement wheel can be authored at zero.
    # meshs.lua/processProps places it via setRefNodes/baseTranslation. Resolve
    # that active mounting frame and require the selected reference's existing
    # 5 mm anchor/delta agreement. Co-mounted hubs/buttons may share the input;
    # their anchors and axes must agree before the rim supplies the envelope.
    references = [ref for row in wheels
                  if (ref := _wheel_reference(core, context, conversion, row, positions, centre)) is not None]
    if not references or not all(np.allclose(ref[1], references[0][1], atol=1e-8, rtol=0)
                                 and np.allclose(ref[3], references[0][3], atol=1e-8, rtol=0)
                                 for ref in references):
        return None
    return max(references, key=lambda ref: ref[2])


def references_for_config(core, context, conversion, config_name):
    from beamxp.source_structure_cache import source_visual_rows_for_config

    modes = core.active_part_modes(conversion)
    corrected = {mesh for mesh in core.active_texture_correction_mesh_ids(conversion)
                 if modes.get(mesh) == core.MODE_MIRROR}
    if not corrected:
        return ()
    positions, (rows, errors) = source_visual_rows_for_config(core, context, config_name)
    if errors:
        return ()
    return _references_for_rows(core, context, conversion, config_name, modes, corrected, positions, rows)


def _references_for_rows(core, context, conversion, config_name, modes, corrected, positions, rows):
    from beamxp.jbeam_structure_visuals import effective_row_text

    wheels = [r for r in rows if r.section == "props" and r.effective.get("func") == "steering"
              and modes.get(r.effective.get("mesh")) == core.MODE_TRANSLATE]
    selected = set(core.selected_steering_refs(conversion))
    if (selected.intersection(r.effective.get("mesh") for r in rows)
            and not selected.intersection(r.effective.get("mesh") for r in wheels)):
        return ()
    targets = set()
    for row in rows:
        target = row.effective.get("mesh")
        if row.section != "flexbodies" or target not in corrected:
            continue
        if abs(core.part_translate_magnitude(context, conversion, target, core.MODE_MIRROR)) > 1e-9:
            continue
        if any(additional_translation(conversion, target, core.MODE_MIRROR)):
            continue
        # 2026-11-02: The atlas exporter operates in authored DAE coordinates.
        # Non-identity flexbody placement needs an inverse frame, not a guessed
        # node-group centroid; leave those meshes on the existing pipeline.
        matrix = core.flexbody_row_source_matrix(effective_row_text(row.header, row.effective),
                                                (), {}, context.objects.get(target))
        if np.allclose(matrix, np.eye(4), atol=1e-9, rtol=0):
            targets.add(target)
    if not targets:
        return ()
    reference = _steering_reference(core, context, conversion, wheels, positions)
    if reference is None:
        return ()
    reference = reference[:3]
    active = []
    hand = core.variant_target_hand(context, conversion, config_name)
    if hand is None:
        return ()
    sources = core.structural_mirror_sources(context, conversion, modes)
    mirror = np.diag([-1., 1., 1., 1.])
    for row in rows:
        mesh = row.effective.get("mesh")
        if row.section not in {"flexbodies", "props"} or mesh not in context.objects:
            continue
        mode = modes.get(mesh, core.MODE_SKIP)
        unsupported = mode not in {core.MODE_SKIP, core.MODE_TRANSLATE, core.MODE_MIRROR,
                                   core.MODE_MIRROR_STRUCTURAL}
        text = effective_row_text(row.header, row.effective)
        if row.section == "props":
            rotation, _ = core.prop_rest_rotation_override(text, positions)
            world = core.prop_row_world_matrix(text, positions, context.mesh_pivots.get(mesh), rotation_override=rotation)
            kind = "prop"
        else:
            world = core.flexbody_row_source_matrix(text, (), {}, context.objects[mesh])
            kind = "flex" if core.flexbody_row_needs_node_translation(context, mesh) else "flex_local"
        if world is None:
            continue
        delta = core.signed_delta_for_target(hand, core.part_translate_magnitude(context, conversion, mesh, mode))
        world = np.asarray(world, float)
        flat = tuple(float(v) for v in world.flat)
        target = mesh
        target_kind = kind
        converted = world.copy()
        if mode == core.MODE_MIRROR_STRUCTURAL:
            target = sources.get(mesh)
            unsupported = target not in context.objects
            if not unsupported:
                target_kind = ("prop" if kind == "prop" else
                               "flex" if core.flexbody_row_needs_node_translation(context, target) else "flex_local")
                # 2026-11-12: Match full_vehicle_preview_payload.final_matrix:
                # a swapped prop reflects in its local frame; flexbodies use
                # the twin geometry under the reflected row placement.
                converted = world @ mirror if kind == "prop" else mirror @ world
                if kind != "prop" and target != mesh:
                    converted = mirror @ core.flexbody_row_source_matrix(text, (), {}, context.objects[target])
        elif mode in {core.MODE_MIRROR, core.MODE_TRANSLATE}:
            if mode == core.MODE_MIRROR:
                converted = mirror @ world
            converted[:3, 3] += np.asarray(additional_translation(conversion, mesh, mode)) + (delta, 0., 0.)
        if unsupported:
            active.append((mesh, "unsupported_" + kind, flat, 1., 0.))
        else:
            # 2026-11-12: Carry both actual poses, including the replacement
            # geometry. Five-field legacy records remain readable by the sweep.
            active.append((mesh, kind, flat, target, target_kind, tuple(float(v) for v in converted.flat)))
    active = tuple(sorted(set(active)))
    return tuple((mesh, *reference, active) for mesh in sorted(targets))


def references_for_configs(core, context, conversion, configs):
    """2026-11-02: Shared DAE output requires the same reference in every trim."""
    modes = core.active_part_modes(conversion)
    if not any(modes.get(mesh) == core.MODE_MIRROR for mesh in core.active_texture_correction_mesh_ids(conversion)):
        return ()
    return column_plan(core, context, conversion, configs)[0]


def column_plan(core, context, conversion, configs, check=lambda: None):
    import hashlib
    import pickle

    from beamxp.jbeam_preparation import _atomic_write
    from beamxp.prepared_build import _build_keys, prune_records

    configs = tuple(configs)
    modes = core.active_part_modes(conversion)
    marked = core.active_texture_correction_mesh_ids(conversion)
    candidates = {mesh for mesh, mode in modes.items() if mode == core.MODE_MIRROR}
    if len(configs) < 2 or not getattr(context, "project_dir", None):
        return _collect_columns(core, context, conversion, configs, modes, candidates & marked, check)
    # 2026-12-01: The checkbox selects column hosts. Every fitted wheel,
    # surrounding mesh, effective transform and config still comes from the
    # same source/build topology. Persist one complete plan across workers.
    topology = _build_keys(context, conversion)[1]
    key = hashlib.sha256(pickle.dumps((1, topology, configs), protocol=5)).hexdigest()
    saved = getattr(context, "_column_plan", None)
    if saved is None or saved[0] != key:
        directory = context.project_dir / "prepared" / "steering_columns"
        path = directory / f"{key}.pickle"
        try:
            stored, columns, steering = pickle.loads(path.read_bytes())
            if stored != key or not isinstance(columns, tuple) or not isinstance(steering, (frozenset, type(None))):
                raise ValueError("Different column plan")
        except (OSError, EOFError, TypeError, ValueError, pickle.UnpicklingError):
            columns, steering = _collect_columns(core, context, conversion, configs, modes, candidates, check)
            check()
            if topology != _build_keys(context, conversion)[1]:
                raise RuntimeError("Vehicle source changed during column planning; reload the vehicle")
            _atomic_write(path, pickle.dumps((key, columns, steering), protocol=5))
            prune_records(directory, key, 4)
        saved = context._column_plan = key, columns, steering
    check()
    return tuple(ref for ref in saved[1] if ref[0] in marked), saved[2]


def _collect_columns(core, context, conversion, configs, modes, candidates, check):
    from beamxp.source_structure_cache import source_visual_rows_for_config

    by_mesh = {}
    unsupported = set()
    steering = set()
    for name in configs:
        check()
        positions, (rows, errors) = source_visual_rows_for_config(core, context, name)
        if errors:
            steering = None
        elif steering is not None:
            steering.update(row.effective.get('mesh') for row in rows if row.section == 'props'
                            and (row.effective.get('func') == 'steering'
                                 or str(row.effective.get('func', '')).startswith('$')))
        if not candidates:
            continue
        references = (() if errors else _references_for_rows(
            core, context, conversion, name, modes, candidates - unsupported, positions, rows))
        flex, _, _ = core.selected_mesh_roles(context, [name])
        unsupported.update((set(flex) & candidates) - {r[0] for r in references})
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
    return tuple(result), None if steering is None else frozenset(steering)
