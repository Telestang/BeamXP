"""2026-11-17: Describe fitted JBeam bindings without changing conversion plans."""

import math
from collections import defaultdict

from beamxp.jbeam_structure_bindings import groups_for
from beamxp.jbeam_structure_visuals import _frame_ids, supported_structure_visual_frame


def mesh_names(core, value):
    if not isinstance(value, str) or not value:
        return ()
    if not value.startswith('$='):
        return (value,) if not value.startswith('$') else ()
    # 2026-11-17: Reuse the preview's bounded Lua-expression enumeration;
    # conditional mesh names keep their declared binding on every branch.
    return tuple(name for name in core.expression_alternatives(value)
                 if isinstance(name, str) and name and not name.startswith('$'))


def effective_row(row, edits):
    result = dict(row.effective)
    for column, value in edits.get(row.key, {}).items():
        if column < len(row.header):
            result[row.header[column]] = value
        elif isinstance(value, dict):
            result.update(value)
    return result


def _group_option(values, key):
    value = values.get(key)
    return values.get('group') if value is None or value is False else value


def wheel_groups(core, rows, positions, edits):
    # 2026-11-17: sections/wheels.lua::processWheel dispatches these sections.
    # wheelTypes/pressureWheels.lua::addPressureWheel creates tyre nodes only
    # when enabled, always creates hub nodes, and gates hubcaps on even rays.
    sections = {'wheels', 'monoHubWheels', 'hubWheelsTSV', 'hubWheelsTSI', 'hubWheels', 'pressureWheels'}
    generated, unresolved = set(), set()
    for row in rows:
        if row.section not in sections:
            continue
        values = effective_row(row, edits)
        keys = ('group', 'hubGroup', 'hubcapGroup') if row.section == 'pressureWheels' else (
            ('group', 'hubcapGroup') if row.section == 'hubWheels' else ('group',))
        declared = {g for key in keys for g in core.jbeam_group_names(values.get(key))}
        rays = values.get('numRays', 10)
        if type(rays) in (int, float) and math.isfinite(rays) and rays <= 0:
            continue
        refs = {key.split(':')[0]: value for key, value in values.items() if key.split(':')[0] in {'node1', 'node2'}}
        axis = [positions.get(refs[key]) if isinstance(refs.get(key), str) else None for key in ('node1', 'node2')]
        if (type(rays) not in (int, float) or not math.isfinite(rays)
                or any(p is None or not all(math.isfinite(v) for v in p) for p in axis)
                or math.dist(*axis) < 1e-10
                or any(value is not None and (type(value) not in (int, float) or not math.isfinite(value))
                       for value in (values.get(key) for key in ('radius', 'hubRadius', 'pressurePSI')))):
            unresolved.update(declared)
            continue
        group = values.get('group')
        if row.section == 'pressureWheels':
            generated.update(core.jbeam_group_names(_group_option(values, 'hubGroup')))
            if values.get('radius') is not None and values.get('pressurePSI') is not None and values.get('hasTire') is not False:
                generated.update(core.jbeam_group_names(group))
        else:
            generated.update(core.jbeam_group_names(group))
        if row.section in {'pressureWheels', 'hubWheels'} and values.get('enableHubcaps') is True and rays % 2 == 0:
            generated.update(core.jbeam_group_names(_group_option(values, 'hubcapGroup')))
    return generated, unresolved - generated


def describe(core, nodes, rows, plan, *, converted_bindings=None):
    """Supplement missing results; a binding alone never overrides a rejection."""
    if plan.graph_errors:
        return {}, {}
    original_groups = groups_for(nodes)
    groups = {group: set(names) for group, names in original_groups.items()}
    for row in rows:
        if row.section == 'nodes' and row.key in plan.edits:
            effective = effective_row(row, plan.edits)
            name = effective.get('id')
            if name not in nodes:
                continue
            for members in groups.values():
                members.discard(name)
            for group in core.jbeam_group_names(effective.get('group')):
                groups.setdefault(group, set()).add(name)
    positions = {**{n: node.position for n, node in nodes.items()}, **plan.positions}
    procedural, uncertain = wheel_groups(core, rows, positions, plan.edits)
    entries, bindings = defaultdict(list), defaultdict(set)
    for row in rows:
        if row.section not in {'flexbodies', 'props'}:
            continue
        names = mesh_names(core, row.effective.get('mesh'))
        effective = effective_row(row, plan.edits)
        if row.section == 'props':
            bound = set(row.refs) & nodes.keys()
            # 2026-12-02: meshs.lua/processProps sets the exported frame from
            # the three fitted node links. A rebind can change all three IDs
            # without moving any node in the vehicle.
            try:
                refs = _frame_ids(effective)
            except ValueError:
                refs = ()
            final = set(refs) if all(ref in nodes for ref in refs) else set()
            valid = supported_structure_visual_frame(core, 'props', row.header, effective, positions)
            status = 'jbeam-bound' if valid else 'jbeam-unresolved'
            reason = ('This animated prop has a valid three-node JBeam reference frame.' if valid else
                      'The prop reference frame could not be verified in this configuration.')
            # 2026-11-24: links.lua::prepareLinksDestructive drops an optional
            # row with a missing named link. A second mounting on the same
            # Ardente handbrake mesh can still have a fully fitted frame.
            if (not valid and effective.get('optional') is True
                    and any(name and not name.startswith('$') and name not in positions for name in refs)):
                bound = set()
                status = 'jbeam-inactive'
                reason = 'BeamNG skips this optional prop mounting because a reference node is absent in this configuration.'
        else:
            source_groups = core.jbeam_group_names(row.effective.get('[group]:'))
            bound = {n for g in source_groups for n in original_groups.get(g, ())}
            target = core.jbeam_group_names(effective.get('[group]:'))
            final = {n for g in target for n in groups.get(g, ())}
            if not target or any(g.startswith('$') for g in target) or set(target) & uncertain:
                status, reason = 'jbeam-unresolved', 'The declared JBeam binding could not be fully resolved.'
            elif set(target) & procedural:
                status = 'jbeam-generated'
                reason = 'Uses wheel or tyre nodes generated by BeamNG. Generated nodes are not included in this overlay.'
            elif final:
                status, reason = 'jbeam-bound', f'This flexbody binds to {len(final)} JBeam node(s) in this configuration.'
            else:
                # 2026-11-17: meshs.lua::processFlexbodies ignores an empty
                # _group_nodes set. A row in a shared part is not proof that
                # its supporting axle/variant is fitted in this config.
                status = 'jbeam-inactive'
                reason = 'None of its declared node groups are populated in this configuration, so BeamNG does not create this flexbody.'
        for name in names:
            entries[name].append((status, reason))
            bindings[name].update(bound)
            if converted_bindings is not None:
                converted_bindings.setdefault(name, set()).update(final)
    outcomes = {}
    for mesh, instances in entries.items():
        for status in ('jbeam-unresolved', 'jbeam-generated', 'jbeam-bound', 'jbeam-inactive'):
            reasons = list(dict.fromkeys(reason for found, reason in instances if found == status))
            if reasons:
                outcomes[mesh] = {'status': status, 'reason': ' '.join(reasons), 'dependencies': []}
                break
    return outcomes, dict(bindings)
