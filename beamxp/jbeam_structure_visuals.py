"""Keep converted visual rest placement when its physical reference nodes move."""

from __future__ import annotations

import json
import math

import numpy as np

from beamxp import transform_helpers
from beamxp.core import sjson


def _vector(value, default=None):
    if value is None:
        value = default
    if not isinstance(value, dict) or any(
        type(number) not in (int, float) or not math.isfinite(number)
        for number in value.values()
    ):
        raise ValueError("Unresolved visual vector")
    return np.array([float(value.get(axis, 0)) for axis in ("x", "y", "z")])


def supported_structure_prop(row):
    # 2026-10-21: meshs.lua/processProps has separate elastic/rigid setters;
    # their deformation semantics cannot be reduced to the ordinary anchor.
    special = {"baseTranslationGlobalElastic", "baseTranslationGlobalRigid", "translationOffset", "translationGlobal"}
    if special.intersection(row):
        return False
    if "translationUseMeters" in row and type(row["translationUseMeters"]) is not bool:
        return False
    try:
        for key in ("rotation", "translation"):
            _vector(row.get(key))
    except ValueError:
        return False
    return True


def _frame_ids(effective):
    links = {key.split(":", 1)[0]: value for key, value in effective.items()
             if ":" in key and key.split(":", 1)[1] in ("", "nodes")}
    refs = tuple(links.get(key) for key in ("idRef", "idX", "idY"))
    if not all(isinstance(name, str) for name in refs):
        raise ValueError("Unresolved visual reference nodes")
    return refs


def _points(effective, positions):
    try:
        points = np.array([positions[name] for name in _frame_ids(effective)], dtype=float)
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing visual reference node") from exc
    if points.shape != (3, 3) or not np.isfinite(points).all():
        raise ValueError("Invalid visual reference positions")
    if np.linalg.norm(np.cross(points[1] - points[0], points[2] - points[0])) < 1e-10:
        raise ValueError("Degenerate visual reference frame")
    return points


def _frame_transform_supported(effective, before, after):
    points = _points(effective, before)
    moved = _points(effective, after)
    # 2026-10-21: Physical candidates currently apply vehicle-X translation
    # or reflection. A partially moved, stretched frame is not an equivalent.
    for scale in (1, -1):
        expected = points.copy()
        expected[:, 0] *= scale
        expected[:, 0] += moved[0, 0] - expected[0, 0]
        if np.allclose(expected, moved, atol=1e-8, rtol=0):
            return True
    return False


def _translation_basis(effective, positions, meters):
    points = _points(effective, positions)
    x, y = points[1] - points[0], points[2] - points[0]
    z = np.cross(y, x)
    z /= np.linalg.norm(z)
    if meters:
        x, y = x / np.linalg.norm(x), y / np.linalg.norm(y)
    # 2026-10-21: meshs.lua/translationWorldToPropAxis keeps skew X/Y axes;
    # it normalizes both only for metre offsets, and always normalizes Z.
    return np.column_stack((x, y, z))


def _xyz(values):
    return {axis: float(values[index]) for index, axis in enumerate(("x", "y", "z"))}


def _set_field(values, header, key, value):
    if key in header:
        index = header.index(key)
        if index < len(values):
            values[index] = value
            return
        raise ValueError(f"Missing positional column {key}")
    for entry in reversed(values[len(header):]):
        if isinstance(entry, dict):
            entry[key] = value
            return
    values.append({key: value})


def effective_row_text(header, effective):
    # 2026-10-21: Prop pose helpers need scoped vector options as well as
    # inline ones; the table's raw data row alone does not carry modifiers.
    return sjson.encode_beamng_json([
        *(effective.get(key) for key in header),
        {key: value for key, value in effective.items() if key not in header},
    ])


def supported_structure_visual_frame(core, section, header, effective, positions, after_positions=None):
    """Reject unresolved visual compensation before accepting a physical plan."""
    if section == "props":
        if not supported_structure_prop(effective):
            return False
        if [key.split(":", 1)[0] for key in header[:5]] != ["func", "mesh", "idRef", "idX", "idY"]:
            return False
        point_keys = ("baseTranslation", "baseTranslationGlobal")
        vector_keys = (*point_keys, "baseRotation", "baseRotationGlobal")
    elif section in {"triggers", "triggers2"}:
        special = {"baseTranslationGlobalElastic", "baseTranslationGlobalRigid", "translationOffset", "baseRotationGlobal"}
        if special.intersection(effective):
            return False
        vector_keys = ("baseTranslation", "baseTranslationGlobal", "translation", "baseRotation", "rotation")
    elif section == "mirrors":
        vector_keys = ("refBaseTranslation", "offset", "baseRotationGlobal", "normal")
        if not any(key in effective for key in ("baseRotationGlobal", "normal")):
            return False
    else:
        return False
    for key in vector_keys:
        if key not in effective:
            continue
        value = effective[key]
        if not isinstance(value, dict) or any(type(v) not in (int, float) or not math.isfinite(v) for v in value.values()):
            return False
    if section in {"props", "triggers", "triggers2"}:
        try:
            _points(effective, positions)
            if after_positions is not None:
                _points(effective, after_positions)
                # 2026-10-21: Prop rotation uses mesh axes and translation
                # has an invertible node basis, even for a remounted/skew
                # triad. Triggers require a rigid complete moving frame.
                if section != "props" and not _frame_transform_supported(effective, positions, after_positions):
                    return False
            if section == "props":
                text = effective_row_text(header, effective)
                rotation, _ = core.prop_rest_rotation_override(text, positions)
                return rotation is not None
        except (ValueError, TypeError, np.linalg.LinAlgError):
            return False
    return True


def supported_global_light(core, row, document, positions, after_positions):
    # 2026-11-15: meshs.lua/processProps sets global rest position/rotation
    # per SPOTLIGHT/POINTLIGHT instance after setRefNodes. A static emitter
    # needs no shared bulb-row edit when its valid reference frame moves;
    # ordinary light placement still comes from the parent slots2 variables.
    if row.section != 'props' or row.effective.get('mesh') not in ('SPOTLIGHT', 'POINTLIGHT'):
        return False
    # 2026-11-15: Only a light-only source can be passed through unchanged.
    # An opaque named section may consume a slot variable without declaring
    # a table row or a colon-qualified node link.
    if not isinstance(document, dict) or document.keys() - {'information', 'slotType', 'props'}:
        return False
    try:
        for key in ('baseTranslationGlobal', 'baseRotationGlobal'):
            value = row.effective.get(key)
            if not isinstance(value, dict) or not {'x', 'y', 'z'} <= value.keys():
                return False
            _vector(value)
        if any(np.any(_vector(row.effective.get(key))) for key in ('rotation', 'translation')):
            return False
    except ValueError:
        return False
    return supported_structure_visual_frame(core, 'props', row.header, row.effective, positions, after_positions)


def _preserve_prop(core, header, values, resolved, before_positions, after_positions, variables, slider_weight=None):
    if not supported_structure_visual_frame(core, "props", header, resolved, before_positions, after_positions):
        raise ValueError("Unsupported prop reached physical conversion")
    row = effective_row_text(header, resolved)
    point = core.prop_row_pivot_position(row, before_positions, None, (), variables)
    rotation, _ = core.prop_rest_rotation_override(row, before_positions)
    if slider_weight is not None:
        # 2026-11-29: meshs.lua/processProps sets the rigid global anchor and
        # live frame offset separately. Their sum places the lever at the
        # converted pivot and restores its stock fraction of slider travel.
        if point is None:
            raise ValueError("Converted slider prop is missing its requested rest pivot")
        ref, slider, _ = _frame_ids(resolved)
        span = np.subtract(after_positions[slider], after_positions[ref])
        point = np.asarray(point) - slider_weight * span
        _set_field(values, header, "translationOffset", _xyz((slider_weight, 0, 0)))
    if point is not None:
        local = core.pos_before_node_transforms(json.dumps(resolved), point, (), variables)
        _set_field(values, header, "baseTranslationGlobal", _xyz(local))
    # 2026-10-21: meshs.lua/processProps passes BRG directly; node transforms
    # apply to global position only. The official Props/Prop axis reference
    # says animated rotation uses mesh axes, so preserving BRG preserves every
    # rotation input, including multi-axis Euler motion and nonzero offsets.
    # https://documentation.beamng.com/modding/vehicle/sections/props/
    angles = core.euler_yzx_from_matrix3(core.rotation_transpose_matrix3(rotation))
    _set_field(values, header, "baseRotationGlobal", _xyz(angles))
    translation = _vector(resolved["translation"])
    if np.any(translation):
        meters = resolved.get("translationUseMeters") is True
        before_basis = _translation_basis(resolved, before_positions, meters)
        after_basis = _translation_basis(resolved, after_positions, meters)
        compensated = np.linalg.solve(after_basis, before_basis @ translation)
        if not np.allclose(compensated, translation, atol=1e-12, rtol=0):
            _set_field(values, header, "translation", _xyz(compensated))


def _preserve_trigger(core, header, values, resolved, target, before_positions, after_positions, variables):
    old_points = _points(resolved, before_positions)
    new_points = _points(target, after_positions)
    before_basis = _translation_basis(resolved, before_positions, True)
    after_basis = _translation_basis(target, after_positions, True)
    if "baseTranslationGlobal" not in resolved:
        anchor = old_points[0] + before_basis @ _vector(resolved.get("baseTranslation"), {})
        _set_field(values, header, "baseTranslation", _xyz(np.linalg.solve(after_basis, anchor - new_points[0])))
    # 2026-10-21: events.lua/processTriggers sets an explicit global anchor
    # once during load; it remains attached to the supplied live node frame.
    # Its authored coordinate and inherited transforms need no change here.
    translation = _vector(resolved.get("translation"), {})
    if np.any(translation):
        compensated = np.linalg.solve(after_basis, before_basis @ translation)
        _set_field(values, header, "translation", _xyz(compensated))
    old_frame = np.array(core.trigger_frame(*map(tuple, old_points))[1:]).T
    new_frame = np.array(core.trigger_frame(*map(tuple, new_points))[1:]).T
    base = _vector(resolved.get("baseRotation"), {})
    # 2026-10-21: triggerLabelPlacement.lua/applyTriggerRotationsInPlace:
    # base orientation is F*Rz(base.y)*Ry(-base.z)*Rx(-base.x); the action
    # rotation follows it. Preserve that complete base, leaving action values
    # untouched so every action and subsequent rigid frame motion agrees.
    base_matrix = np.array(core.euler_matrix3((-base[0], -base[2], base[1])))
    target_base = new_frame.T @ old_frame @ base_matrix
    angles = core.euler_from_matrix3(target_base.tolist())
    _set_field(values, header, "baseRotation", _xyz((-angles[0], angles[2], -angles[1])))
    # 2026-11-18: Final visual correction is applied after physical planning.
    # Its attached trigger must express orientation in the final live frame.
    if isinstance(resolved.get('beamxpFollow'), dict):
        attachment = {**resolved['beamxpFollow'], 'frame': new_frame.T.tolist()}
        if attachment.get('swap_frame'):
            attachment['swap_frame'] = _frame_ids(target)
        _set_field(values, header, 'beamxpFollow', attachment)
    for key in resolved:
        if key.split(":", 1)[0] in {"idRef", "idX", "idY"} and ":" in key:
            matching = next((value for source_key, value in target.items()
                             if source_key.split(":", 1)[0] == key.split(":", 1)[0]), None)
            if matching is not None:
                _set_field(values, header, key, matching)


def _resolved_rows(core, table, inherited_options, variables):
    from beamxp.jbeam_structures import _table_rows

    occurrences = {}
    for index, header, values, raw in _table_rows(table, inherited_options):
        resolved = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(raw), variables))
        name = resolved.get("id", ("row", index))
        occurrence = occurrences.get(name, 0)
        occurrences[name] = occurrence + 1
        if resolved.get("disable") is True or (
            isinstance(resolved.get("variables"), dict)
            and resolved["variables"].get("disable") is True
        ):
            continue
        yield (name, occurrence), header, values, resolved


def _physical_trigger_frame(row, before, after, mappings, section, part):
    source_ids = _frame_ids(row)
    targets = {tuple(item['targetNodes']) for item in mappings if (part is None or item['part'] == part)
               and item['section'] == section and tuple(item['sourceNodes']) == source_ids}
    if len(targets) > 1:
        raise ValueError("Conflicting physical trigger mappings")
    target_ids = next(iter(targets), source_ids)
    mapped_after = {n: after[t] for n, t in zip(source_ids, target_ids)}
    if not _frame_transform_supported(row, before, mapped_after):
        raise ValueError("Original trigger frame is only partially transformed")
    return target_ids


def preserve_structure_visuals(core, body, before_positions, after_positions, inherited_options=(), variables=None,
                               source_body=None, frame_mappings=(), slider_frames=None, frame_part=None):
    from beamxp.jbeam_structures import _node_links

    changed_nodes = {name for name, point in after_positions.items() if before_positions.get(name) != point}
    for section in ("props", "mirrors", "triggers", "triggers2"):
        source_rows = {}
        if source_body is not None and section in {"triggers", "triggers2"}:
            source_array = transform_helpers.extract_named_array(source_body, section)
            if source_array is not None:
                source_rows = {identity: resolved for identity, _, _, resolved in
                               _resolved_rows(core, sjson.decode(source_array), inherited_options, variables)}

        def rewrite_array(text, section=section, source_rows=source_rows):
            table = sjson.decode(text)
            changed = False
            for identity, header, values, resolved in _resolved_rows(core, table, inherited_options, variables):
                refs = {name for names in _node_links(resolved).values() for name in names}
                target = resolved
                source = source_rows.get(identity)
                # 2026-12-02: A switch transplanted onto a second door belongs
                # to that door's live frame. Physical planning may remap that
                # frame in another part, including when the old door also moves.
                follow = resolved.get('beamxpFollow')
                swapped = isinstance(follow, dict) and bool(follow.get('swap_frame'))
                target_ids = None
                if swapped and set(_frame_ids(resolved)) & changed_nodes:
                    try:
                        target_ids = _physical_trigger_frame(resolved, before_positions, after_positions,
                                                             frame_mappings, section, None)
                    except (KeyError, ValueError):
                        # 2026-12-02: A new receiving triad is absent from the
                        # original physical plan. If its nodes separate or
                        # collapse, retain the world pose on the verified source
                        # frame instead of attaching to a deformed cage.
                        if source is None:
                            raise
                        target_ids = _physical_trigger_frame(source, before_positions, after_positions,
                                                             frame_mappings, section, frame_part)
                elif not swapped and source is not None and set(_frame_ids(source)) & changed_nodes:
                    target_ids = _physical_trigger_frame(source, before_positions, after_positions,
                                                         frame_mappings, section, frame_part)
                if target_ids is not None:
                    # 2026-10-21: Visual-only conversion may have borrowed a
                    # far-side frame or twins. Reattach to the physical source
                    # nodes while preserving the converted trigger's world pose.
                    target = {**resolved}
                    for key in resolved:
                        if ":" in key and key.split(":", 1)[0] in {"idRef", "idX", "idY"}:
                            target[key] = dict(zip(("idRef", "idX", "idY"), target_ids))[key.split(":", 1)[0]]
                if not refs & changed_nodes and target is resolved:
                    continue
                if section == "mirrors":
                    reference = next((value for key, value in resolved.items()
                                      if key in _node_links(resolved) and key.split(":", 1)[0] == "idRef"), None)
                    if reference not in before_positions or reference not in after_positions:
                        raise ValueError("Unresolved mirror reference during physical conversion")
                    offset = resolved.get("refBaseTranslation", resolved.get("offset", {}))
                    offset = {axis: float(offset.get(axis, 0)) + before_positions[reference][i] - after_positions[reference][i] for i, axis in enumerate(("x", "y", "z"))}
                    # 2026-10-20: mirror.lua process uses this vehicle-space
                    # offset from idRef; its global normal stays unchanged.
                    _set_field(values, header, "refBaseTranslation", offset)
                elif section == "props":
                    weight = slider_frames.get(_frame_ids(resolved)) if slider_frames else None
                    _preserve_prop(core, header, values, resolved, before_positions, after_positions, variables, weight)
                else:
                    if not supported_structure_visual_frame(core, section, header, resolved, before_positions):
                        raise ValueError("Unsupported trigger reached physical conversion")
                    if target is resolved and not _frame_transform_supported(resolved, before_positions, after_positions):
                        raise ValueError("Trigger frame is only partially transformed")
                    _preserve_trigger(core, header, values, resolved, target, before_positions, after_positions, variables)
                changed = True
            return sjson.encode_beamng_json(table, indent=2) if changed else text
        body = transform_helpers.replace_array_region(body, section, rewrite_array)
    return body
