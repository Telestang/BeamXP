"""Collect fitted, reflected switch positions before comparing their actions."""

from collections import ChainMap

import numpy as np

from beamxp.core import sjson
from beamxp.jbeam_structure_occupants import _trigger_shape
from beamxp.jbeam_structures import _table_rows
from beamxp.trigger_follow import points, resolve


def _rows(core, body, variables, inherited):
    found = {}
    for section in core.TRIGGER_SECTIONS:
        array = core.transform_helpers.extract_named_array(body, section)
        if not array:
            continue
        if '"$' in array or '"disable"' in array:
            array = core.resolve_jbeam_row_strings(core.drop_disabled_rows(array, variables), variables)
        for _, _, _, row in _table_rows(sjson.decode(array), inherited):
            if row.get('disable') or (isinstance(row.get('variables'), dict) and row['variables'].get('disable')):
                continue
            key = section, row.get('id')
            found[key] = row if key not in found else None
    return found


def _frame(row):
    return tuple(row.get(key + ':', row.get(key)) for key in ('idRef', 'idX', 'idY'))


def _centre(core, row, positions, variables):
    # 2026-12-02: A box's baseTranslation is its corner. Use both extents to
    # compare physical switches with different sizes or reflected signed axes.
    if any(key in row for key in ('translationOffset', 'baseTranslationGlobalElastic', 'baseTranslationGlobalRigid')):
        return None
    try:
        shape = _trigger_shape(core, row, positions, variables)
        result = (shape.min(axis=0) + shape.max(axis=0)) * .5
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return result if np.isfinite(result).all() else None


def collect(core, context, selected, conversion, source_part, body, choices, positions,
            moved_nodes, target_hand, features, *, swap_cache=None):
    """Return whether this clone has a control eligible for the fitted action pass."""
    if not choices or not ('"beamxpFollow"' in body or '"beamxpMirrorLabel"' in body):
        return False
    if 'part_instances' not in features:
        instances = {}
        for instance in core.selected_part_instances(selected):
            part = instance['part_id']
            instances[part] = instance if part not in instances else None
        features['part_instances'] = instances
    instance = features['part_instances'].get(source_part)
    if not instance:
        return False
    source = core.part_body_for_context(context, source_part)
    if not source:
        return False
    variables = core.part_instance_variable_scope(selected, instance)
    options = core.part_instance_options(instance)
    old_rows = _rows(core, source[0], variables, options)
    emitted_rows = _rows(core, body, variables, options)
    poses = features.setdefault('poses', {})
    added = False
    fitted_source = None
    for (section, trigger), row in emitted_rows.items():
        old = old_rows.get((section, trigger))
        if not old or not row or not (choice := choices.get(trigger)):
            continue
        follow = row.get('beamxpFollow')
        if (choice[0] == 'follow' and isinstance(follow, dict)
                and (follow.get('mode') == core.MODE_MIRROR or follow.get('swap_receiver_part'))):
            centre = _centre(core, old, positions, variables)
            if centre is None:
                continue
            pose = {**follow, 'anchor_world': centre.tolist()}
        elif choice[0] == 'mirror' and row.get('beamxpMirrorLabel'):
            # 2026-12-02: Explicit Mirror overrides the mesh pose. Only attribute
            # the switch when its fitted host underwent the same measured motion.
            if fitted_source is None:
                fitted_source = core.trigger_sections_as_instance(source[0], variables, options)
            owner = resolve(core, context, conversion, fitted_source, trigger, positions, target_hand,
                            selected=selected, swap_cache=swap_cache)
            if owner is None or owner.data['mode'] != core.MODE_MIRROR:
                continue
            before = _centre(core, old, positions, variables)
            after = _centre(core, row, ChainMap(moved_nodes, positions), variables)
            if before is None or after is None or not np.allclose(
                    points(owner.data['transform'], before), after, rtol=0, atol=.0001):
                continue
            pose = {**owner.data, 'anchor_world': before.tolist()}
        else:
            continue
        poses[source_part, section, trigger] = {**pose, 'source_frame': _frame(old), 'target_frame': _frame(row)}
        added = True
    return added
