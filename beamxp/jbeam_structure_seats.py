"""2026-11-14: Complete seats may join an otherwise blocked mirrored carrier."""

from collections import Counter


def occupant_slots(document):
    from beamxp.jbeam_structures import _table_rows

    # 2026-11-14: The engine-authored common/passengers occupant contract uses
    # a seat_occupant slot. Do not infer physical ownership from a part name.
    slots = list(_table_rows(document.get('slots2')))
    return slots if slots and not document.get('slots') and all(
        'seat_occupant' in row.get('allowTypes', []) for _, _, _, row in slots) else []


def eligible_parts(core, context, selected, excluded, managed):
    from beamxp.core import sjson

    repeated = Counter(i.get('part_id') for i in core.selected_part_instances(selected))
    candidates = set()
    for part in set(excluded) - set(managed):
        if repeated[part] != 1:
            continue
        found = core.part_body_for_context(context, part)
        if found is not None:
            document = sjson.decode(found[0])[part]
            if occupant_slots(document) or bench_slots(document):
                candidates.add(part)
    return candidates


def bench_slots(document):
    from beamxp.jbeam_structures import _table_rows

    slots = [item for item in _table_rows(document.get('slots2'))
             if item[3].get('allowTypes') == ['seat_occupant']]
    return slots if len(slots) > 1 and not document.get('slots') else []


def managed_slot_parts(core, selected, plans):
    # 2026-11-14: A slot plan can move a whole base with a seat beneath it.
    # The selected tree, not just the explicitly named replacement, owns
    # that path (slotSystem.lua/fillSlots_rec).
    roots = tuple(entry['slotPath'] for plan in plans if plan
                  for entry in plan.get('selections', ()) if entry.get('slotPath'))
    return {i.get('part_id') for i in core.selected_part_instances(selected)
            if roots and str(i.get('slot_path', '')).startswith(roots)}


def expand(nodes, rows, documents, names, transform, transform_for, candidates, settled):
    from beamxp.jbeam_structures import PHYSICAL_SECTIONS, _strings

    names = set(names)
    admitted, meshes, slots = set(), set(), set()
    if not any(nodes[n].part not in candidates for n in names):
        return names, admitted, meshes, slots
    while True:
        connected = {n for row in rows if row.section in PHYSICAL_SECTIONS
                     and names.intersection(row.refs) for n in row.refs} | names
        added = set()
        for part in sorted(set(candidates) - admitted):
            own = {n for n, node in nodes.items() if node.part == part}
            visuals = {r.effective.get('mesh') for r in rows if r.part == part and r.section in {'flexbodies', 'props'}}
            if (not own or not own.intersection(connected) or own.intersection(settled)
                    or not names - own or any(not nodes[n].editable for n in own)
                    or not visuals or any(transform_for(mesh) != transform for mesh in visuals)):
                continue
            declared = occupant_slots(documents[part])
            # 2026-11-14: Slot variables forward node IDs through
            # slotSystem.lua/unifyParts. They are not new geometry. Their
            # active child consumers still undergo the normal checks below.
            if not declared or any((set(_strings(row)) & nodes.keys()) - own
                                   for _, _, _, row in declared):
                continue
            admitted.add(part)
            added.update(own)
            meshes.update(visuals)
            slots.update((part, 'slots2', index) for index, _, _, _ in declared)
        if not added:
            return names, admitted, meshes, slots
        names.update(added)


def preserve_driver_roles(core, body, source, part, selected, carried, hand):
    from beamxp import transform_helpers
    from beamxp.core import sjson
    from beamxp.jbeam_structure_motion import option_replacements
    from beamxp.jbeam_structures import _table_rows

    instances = core.selected_part_instances(selected)
    owners = {i.get('instance_id'): i.get('part_id') for i in instances}
    slots = {i.get('slot_id') for i in instances if i.get('part_id') in carried
             and owners.get(i.get('parent_instance_id')) == part}
    if not slots:
        return body
    original = sjson.decode(source)[part].get('slots2', [])
    wanted = {index: row for index, _, _, row in _table_rows(original) if row.get('name') in slots}
    if not wanted:
        return body

    def rewrite(text):
        table = sjson.decode(text)
        for index, header, values, row in _table_rows(table):
            if index not in wanted:
                continue
            # 2026-11-14: The physical seat and its driver travel together.
            # A normal side-slot swap would incorrectly give the controls to
            # the other seat inside the reflected cab. Preserve other variables.
            variables = dict(row.get('variables', {}))
            variables.pop('$isDriver', None)
            role = wanted[index].get('variables', {}).get('$isDriver')
            if role is not None:
                variables['$isDriver'] = hand if role in ('LHD', 'RHD') else role
            if 'description' in header:
                values[header.index('description')] = wanted[index]['description']
            # 2026-11-15: tableSchema.lua/processJbeamTableRow rejects rows
            # with more than one extra options cell. Update the existing cell
            # (or header column), retaining its other slot settings.
            for column, value in option_replacements(header, values, {'variables': variables}).items():
                if column == len(values):
                    values.append(value)
                else:
                    values[column] = value
        return sjson.encode_beamng_json(table, indent=2)

    return transform_helpers.replace_array_region(body, 'slots2', rewrite)
