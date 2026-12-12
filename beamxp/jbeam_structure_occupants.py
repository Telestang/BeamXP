"""2026-11-14: Carry each native occupant through its mirrored seat's slot contract."""

import copy
import json
import math
import re
from dataclasses import dataclass, field

import numpy as np

from beamxp.jbeam_structure_motion import option_replacements

ATTACHMENTS = ('FL', 'FR', 'RL', 'RR', 'TL', 'TR')
OPPOSITE = dict(zip(ATTACHMENTS, ('FR', 'FL', 'RR', 'RL', 'TR', 'TL')))
CAMERA = ('$occupant_camNodeRef', '$occupant_camNodeLeft', '$occupant_camNodeBack')
SECTIONS = {'information', 'slotType', 'nodes', 'beams', 'triangles', 'flexbodies', 'props',
            'camerasInternal', 'cargoStorage', 'occupantSlots', 'triggers2', 'triggerEventLinks2'}


def _negative(value):
    if type(value) in (int, float) and math.isfinite(value):
        return -value
    if isinstance(value, str) and value.startswith('$'):
        return '$= -(' + value.removeprefix('$=') + ')'
    raise ValueError('Occupant placement has an unresolved transform.')


def mirrored_options(core, effective):
    # 2026-11-14: utils.lua/getNodeRotOffsetMoves composes rotation, signed
    # offset and move at each index. S*R*S keeps the person's local anatomy
    # upright; signed offsets retain x, moves/pivots reflect x, rotations y/z.
    result = {}
    for key, value in effective.items():
        kind = core.node_transform_kind(key)
        if not kind or value in ('', None):
            continue
        if not isinstance(value, dict):
            raise ValueError('Occupant placement has an unsupported transform.')  # noqa: TRY004
        vector = copy.deepcopy(value)
        if 'Rotate' in key:
            for axis in ('y', 'z', 'px'):
                if axis in vector:
                    vector[axis] = _negative(vector[axis])
        elif 'Move' in key and 'x' in vector:
            vector['x'] = _negative(vector['x'])
        result[key] = vector
    return result


def mirrored_slot_edits(core, rows, names):
    from beamxp.jbeam_structures import _strings

    result = {}
    for index, header, values, row in rows:
        variables = row.get("variables", {})
        if not names.intersection(_strings(variables)):
            continue
        # 2026-12-10: Empty slots can be populated in the parts selector.
        # Carry their authored placement and paired attachment IDs too.
        allowed = {"$occupant_attachnode" + role for role in (*ATTACHMENTS, "Rigifier")}
        if (any(k in variables for k in (*CAMERA, "$isDriver"))
                or names.intersection(_strings({k: v for k, v in variables.items() if k not in allowed}))
                or names.intersection(_strings({k: v for k, v in row.items() if k != "variables"}))):
            return None
        updated = dict(variables)
        for role in ATTACHMENTS:
            key = "$occupant_attachnode" + role
            other = variables.get("$occupant_attachnode" + OPPOSITE[role])
            if not isinstance(other, str) or other not in names:
                return None
            updated[key] = other
        rigifier = variables.get("$occupant_attachnodeRigifier")
        if rigifier is not None and (not isinstance(rigifier, str) or rigifier not in names):
            return None
        options = {**mirrored_options(core, row), "variables": updated}
        result[index] = option_replacements(header, values, options)
    return result


def _signature(row):
    return row.part, row.section, row.index, json.dumps(row.effective, sort_keys=True)


def _camera_references(core, rows, variables):
    # 2026-11-14: The general evaluator does not yet parse concatenation in
    # a parenthesized fallback. Handle this explicit native camera contract
    # without baking a seat ID into the shared occupant definition.
    from beamxp.jbeam_structures import _node_links
    result = copy.deepcopy(rows)
    for row in result:
        if row.section != 'camerasInternal':
            continue
        for key, value in row.effective.items():
            if key not in _node_links(row.effective) or not isinstance(value, str):
                continue
            match = re.fullmatch(r'\$=\s*(\$\w+)\s+or\s+\((.+)\)', value)
            if match:
                chosen = variables.get(match[1])
                if chosen is None or chosen is False:
                    chosen = core.resolve_jbeam_value('$=' + match[2], variables)
                if isinstance(chosen, str):
                    row.effective[key] = chosen
        row.refs = tuple(n for refs in _node_links(row.effective).values() for n in refs)
    return result


def _basis(row, positions, keys):
    ref, left, back = (np.asarray(positions[row[key]], dtype=float) for key in keys)
    x, y = left - ref, back - ref
    z = np.cross(x, y)
    if min(np.linalg.norm(axis) for axis in (x, y, z)) < 1e-8:
        raise ValueError('Occupant camera has a degenerate reference frame.')
    z /= np.linalg.norm(z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    return np.column_stack((x, y, z))


def _trigger_shape(core, row, positions, variables):
    def vector(key):
        return tuple(row.get(key, {}).get(axis, 0) for axis in ('x', 'y', 'z'))
    points = [positions[row[key]] for key in ('idRef:', 'idX:', 'idY:')]
    frame = core.trigger_frame(*points)
    placement = core.trigger_placement_frame(*points)
    if frame is None or placement is None:
        raise ValueError('Occupant entry trigger has an invalid frame.')
    anchor = (core.pos_after_node_transforms(json.dumps(row), vector('baseTranslationGlobal'), (), variables)
              if 'baseTranslationGlobal' in row else core.local_to_world(placement, vector('baseTranslation')))
    extra = core.local_to_world(placement, vector('translation'))
    anchor = tuple(anchor[i] + extra[i] - placement[0][i] for i in range(3))
    axes = core.trigger_box_axes(frame, vector('baseRotation'), vector('rotation'))
    points, _ = core.trigger_shape_mesh(anchor, axes, row.get('size', {}), row.get('type', 'box'))
    return np.asarray(points)


@dataclass
class Followers:
    edits: dict = field(default_factory=dict)
    targets: dict = field(default_factory=dict)
    signatures: set = field(default_factory=set)
    details: list = field(default_factory=list)
    anchors: dict = field(default_factory=dict)

    def remaining_rows(self, rows):
        parts = {entry['part'] for entry in self.details}
        return [row for row in rows if row.part not in parts or _signature(row) not in self.signatures]


def prepare(core, context, selected, nodes, rows, documents, seats, names, transform, *, selected_slots=None):
    from beamxp.jbeam_structure_seats import occupant_slots
    from beamxp.jbeam_structures import _node_links, _read_part_rows, _strings

    result = Followers()
    instances = core.selected_part_instances(selected)
    parents = {i.get('instance_id'): i for i in instances}
    for child in instances:
        parent = parents.get(child.get('parent_instance_id'), {})
        seat = parent.get('part_id')
        if seat not in seats:
            continue
        if selected_slots is not None:
            slot = selected_slots.get((seat, child.get('slot_id')))
            if slot is None:
                continue
        else:
            slot = next((r for r in occupant_slots(documents[seat]) if r[3].get('name') == child.get('slot_id')), None)
        if slot is None:
            raise ValueError('Carried seat has an unsupported selected child.')
        if transform != (-1, 0):
            raise ValueError('Occupant following requires a centreline seat reflection.')
        index, header, values, seat_row = slot
        part = child['part_id']
        found = core.part_body_for_context(context, part)
        if found is None:
            raise ValueError('Carried occupant source is missing.')
        variables = core.part_instance_variable_scope(selected, child)
        inherited = core.part_instance_options(child)
        flexbody_options = child.get('flexbody_options', '')
        document, source_rows, errors = _read_part_rows(core, part, found[0], inherited, variables,
                                                       flexbody_options=flexbody_options)
        if (errors or document is None or document.get('slotType') != 'seat_occupant'
                or set(document) - SECTIONS or not document.get('occupantSlots')):
            raise ValueError('Carried occupant has an unsupported native seat contract.')
        own = {r.effective['id'] for r in source_rows if r.section == 'nodes'}
        if not own or not own <= nodes.keys() or any(nodes[n].part != part for n in own):
            raise ValueError('Carried occupant nodes are missing or overwritten.')
        if any(nodes[r.effective['id']].effective != r.effective for r in source_rows if r.section == 'nodes'):
            raise ValueError('Carried occupant instance has ambiguous node ownership.')
        signatures = {_signature(row) for row in source_rows}
        matched = [key for r in rows if r.part == part and (key := _signature(r)) in signatures]
        active = set(matched)
        if len(active) != len(matched):
            raise ValueError('Carried occupant instances share an ambiguous node namespace.')
        actual = _camera_references(core, [r for r in source_rows if _signature(r) in active], variables)
        source_rows = _camera_references(core, source_rows, variables)
        if any(set(r.refs) & own for r in rows if r.part != part or _signature(r) not in signatures):
            raise ValueError('Another part consumes the carried occupant nodes.')
        external = {n for row in actual for n in row.refs} - own
        attachments = {variables.get('$occupant_attachnode' + role) for role in (*ATTACHMENTS, 'Rigifier')}
        attachments.discard(None)
        camera = {variables.get(key) for key in CAMERA} - {None, False}
        if not attachments or not external <= attachments | camera or not external <= names:
            raise ValueError('Carried occupant has attachments outside its mirrored assembly.')
        preloaded = {}
        for row in actual:
            if set(row.refs) - own and row.section not in {'beams', 'camerasInternal'}:
                raise ValueError('Carried occupant has an unsupported external dependency.')
            # 2026-11-14: Native occupant attachment beams intentionally
            # accept arbitrary seat geometry. Preserve their authored
            # force laws; preloaded/custom-length mounts also need unchanged
            # length, checked against the resolved destination below.
            if (row.section == 'beams' and set(row.refs) - own
                    and (row.effective.get('beamPrecompression') not in (None, '', 1, 1.0)
                         or any(row.effective.get(k) not in (None, '')
                                for k in ('beamPrecompressionTime', 'beamLength')))):
                preloaded[row.index] = row
        scope = dict(variables)
        updates = dict(seat_row.get('variables', {}))
        for role in ATTACHMENTS:
            key = '$occupant_attachnode' + role
            counterpart = variables.get('$occupant_attachnode' + OPPOSITE[role])
            if key in variables or counterpart is not None:
                if not isinstance(counterpart, str) or counterpart not in names:
                    raise ValueError('Carried occupant has an incomplete left/right attachment pair.')
                updates[key] = scope[key] = counterpart
        # 2026-11-14: occupant_generic's fallback bref/ref frames stay upright
        # after placement. camera.lua/processOccupantCameras and cameraModes/
        # occupant.lua/update consume left/back handed frames; a reflected
        # seat's old left reference would otherwise turn the camera upside down.
        parent_scope = core.part_instance_variable_scope(selected, parent)
        for key in CAMERA:
            if parent_scope.get(key) is not None:
                raise ValueError('Occupant camera override is inherited above its seat slot.')
            updates.pop(key, None)
            scope.pop(key, None)
        effective = source_rows[0].raw if source_rows else {}
        placement = mirrored_options(core, effective)
        slot_updates = {**placement, 'variables': updates}
        target_inherited = (*inherited, json.dumps(slot_updates))
        _, target_rows, errors = _read_part_rows(core, part, found[0], target_inherited, scope,
                                                flexbody_options=flexbody_options)
        target_rows = _camera_references(core, target_rows, scope)
        if errors:
            raise ValueError('Mirrored occupant could not be resolved.')
        targets = {}
        for row in target_rows:
            if row.section != 'nodes':
                continue
            point = tuple(row.effective[k] for k in ('posX', 'posY', 'posZ'))
            targets[row.effective['id']] = core.pos_after_node_transforms(json.dumps(row.raw), point, (), scope)
        target_own = set(targets)
        if not own <= target_own or (target_own - own) & nodes.keys() or target_own & result.targets.keys():
            raise ValueError('Native occupant fallback changes existing node ownership.')
        for row in source_rows:
            if row.section == 'nodes':
                local = tuple(row.effective[k] for k in ('posX', 'posY', 'posZ'))
                opposite = core.pos_after_node_transforms(json.dumps(row.raw), (-local[0], *local[1:]), (), variables)
                expected = (-opposite[0], *opposite[1:])
                if not np.allclose(targets[row.effective['id']], expected, atol=1e-7, rtol=0):
                    raise ValueError('Native occupant placement does not follow the mirrored seat pose.')
        old = np.array([nodes[n].position for n in sorted(own)])
        new = np.array([targets[n] for n in sorted(own)])
        if not np.isfinite(new).all() or not np.allclose(
                np.linalg.norm(old[:, None] - old, axis=2), np.linalg.norm(new[:, None] - new, axis=2), atol=1e-7, rtol=0):
            raise ValueError('Occupant placement changes its internal rest geometry.')
        before = {n: node.position for n, node in nodes.items()}
        reflection = np.diag((-1, 1, 1))
        after = {**{n: (-nodes[n].position[0], *nodes[n].position[1:]) for n in names}, **targets}
        source_cameras = {r.index: r for r in source_rows if r.section == 'camerasInternal'}
        source_triggers = {r.index: r for r in source_rows if r.section == 'triggers2'}
        for row in target_rows:
            if row.section == 'beams' and row.index in preloaded:
                old_row = preloaded[row.index]
                if (len(row.refs) != 2 or len(old_row.refs) != 2
                        or any(n not in after for n in row.refs)
                        or abs(math.dist(*(before[n] for n in old_row.refs))
                               - math.dist(*(after[n] for n in row.refs))) > 1e-7):
                    raise ValueError('Mirrored occupant changes a preloaded attachment.')
            if row.section == 'camerasInternal':
                original = source_cameras[row.index].effective
                if all(k in original for k in ('x', 'y', 'z')):
                    old_eye = core.pos_after_node_transforms(json.dumps(original),
                        tuple(original[k] for k in ('x', 'y', 'z')), (), variables)
                    new_eye = core.pos_after_node_transforms(json.dumps(row.effective),
                        tuple(row.effective[k] for k in ('x', 'y', 'z')), (), scope)
                    if not np.allclose(new_eye, reflection @ old_eye, atol=1e-7, rtol=0):
                        raise ValueError('Native occupant eye position does not follow its mirrored seat.')
                for keys in (('idRef:', 'idLeft:', 'idBack:'),
                             ('idRefOccupant:', 'idLeftOccupant:', 'idBackOccupant:')):
                    if not all(row.effective.get(k) in target_own for k in keys):
                        raise ValueError('Occupant has no complete native camera fallback.')
                    expected = reflection @ _basis(original, before, keys) @ reflection
                    if not np.allclose(_basis(row.effective, targets, keys), expected, atol=1e-7, rtol=0):
                        raise ValueError('Native occupant camera fallback does not match the mirrored seat frame.')
            if row.section == 'triggers2':
                original = _trigger_shape(core, source_triggers[row.index].effective, before, variables) @ reflection
                proposed = _trigger_shape(core, row.effective, after, scope)
                if (original.shape != proposed.shape or not len(proposed)
                        or np.linalg.norm(original[:, None] - proposed, axis=2).min(axis=1).max() > 1e-7):
                    raise ValueError('Native occupant entry trigger does not follow its mirrored seat.')
            if (row.section not in {'nodes', 'beams', 'triangles', 'props', 'flexbodies', 'camerasInternal', 'triggers2'}
                    and set(_strings({k: v for k, v in row.effective.items() if k != 'variables'})) & nodes.keys()):
                raise ValueError('Occupant has an unsupported node consumer.')
            if any(n not in target_own | names for refs in _node_links(row.effective).values() for n in refs
                   if n != 'disabled'):
                raise ValueError('Mirrored occupant has an unresolved node reference.')
        result.edits[(seat, 'slots2', index)] = option_replacements(header, values, slot_updates)
        result.targets.update(targets)
        result.anchors.update({n: after[n] for n in external})
        result.signatures.update(signatures)
        result.details.append({'seat': seat, 'slot': child['slot_id'], 'part': part,
                               'nodes': sorted(target_own), 'camera': 'native upright fallback'})
    return result


def finalize_slots(body, part, followers, mesh_map, source, hand, *, bench_slots=(), seat_edits=()):
    from beamxp import transform_helpers
    from beamxp.core import sjson
    from beamxp.jbeam_structures import _table_rows

    slots = {entry['slot'] for entry in followers if entry['seat'] == part} | set(bench_slots)
    if not slots and not seat_edits:
        return body
    original = {}
    for index, _, _, row in _table_rows(sjson.decode(source)[part].get('slots2')):
        name = row.get('name')
        original[name] = row
        if (part, 'slots2', index) in seat_edits and 'seat_occupant' in row.get('allowTypes', ()):
            slots.add(name)
    if not slots:
        return body
    def rewrite(text):
        table = sjson.decode(text)
        for _, header, values, row in _table_rows(table):
            if row.get('name') not in slots:
                continue
            variables = dict(row.get('variables', {}))
            # 2026-11-14: Bench seats can declare driver roles directly on
            # occupant slots. Those occupants travel with their mirrored seat;
            # the ordinary twin-slot role swap must not exchange them again.
            variables.pop('$isDriver', None)
            role = original[row['name']].get('variables', {}).get('$isDriver')
            if role is not None:
                variables['$isDriver'] = hand if role in ('LHD', 'RHD') else role
            for key in ('$TriggerHighlightMesh', '$TriggerHighlightMesh2'):
                if variables.get(key) in mesh_map:
                    variables[key] = mesh_map[variables[key]]
            updates = {'variables': variables}
            if 'description' in header:
                updates['description'] = original[row['name']].get('description', row.get('description'))
            for column, value in option_replacements(header, values, updates).items():
                if column == len(values):
                    values.append(value)
                else:
                    values[column] = value
        return sjson.encode_beamng_json(table, indent=2)
    return transform_helpers.replace_array_region(body, 'slots2', rewrite)
