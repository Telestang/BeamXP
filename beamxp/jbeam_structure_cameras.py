"""2026-11-14: Carry ordinary onboard camera springs with a reflected structure."""

import math

from beamxp import transform_helpers
from beamxp.core import sjson


def reflected_camera(nodes, rows, row, targets, mapping, transform):
    # 2026-11-14: common/jbeam/sections/camera.lua::processOnboard creates a
    # node at x/y/z and NORMAL beams to id1..id8. Preserve every attachment's
    # reflected geometry. Occupant/idRef cameras use their existing handler.
    from beamxp.jbeam_structures import _node_links

    values = row.effective
    kind = values.get('type')
    links = _node_links(values)
    if (transform != (-1, 0) or not isinstance(kind, str) or not links
            or any(key.split(':')[0] not in {f'id{i}' for i in range(1, 9)} for key in links)
            or any(key.startswith(('nodeRotate', 'nodeOffset', 'nodeMove')) for key in values)
            or sum(other.part == row.part and other.section == 'camerasInternal'
                   and other.effective.get('type') == kind for other in rows) != 1
            or any(type(values.get(axis)) not in (int, float) or not math.isfinite(values[axis])
                   or type(row.raw.get(axis)) not in (int, float) for axis in ('x', 'y', 'z'))):
        return None
    updates = {axis: values[axis] * (-1 if axis == 'x' else 1) for axis in ('x', 'y', 'z')}
    for key, refs in links.items():
        if len(refs) != 1 or not isinstance(row.raw.get(key), str) or row.raw[key] != refs[0]:
            return None
        name = refs[0]
        target = mapping.get(name, name)
        if name not in nodes or target not in nodes:
            return None
        before = nodes[name].position
        after = targets.get(target, nodes[target].position)
        expected = (-before[0], *before[1:])
        if (not all(math.isfinite(v) for v in (*before, *after))
                or math.dist(after, expected) > 1e-7
                or math.dist(before, tuple(values[a] for a in ('x', 'y', 'z'))) < 1e-8):
            return None
        updates[key] = target
    return {'part': row.part, 'type': kind, 'updates': updates}


def preserve_cameras(body, cameras):
    # 2026-11-14: Cloning applies the legacy opposite-node map. Physical
    # carriers retain moving node IDs, so restore the validated camera links
    # afterwards; otherwise that second mapping can attach it to the wrong side.
    from beamxp.jbeam_structure_visuals import _set_field
    from beamxp.jbeam_structures import _table_rows

    if not cameras:
        return body
    by_type = {camera['type']: camera['updates'] for camera in cameras}

    def rewrite(text):
        table = sjson.decode(text)
        for _, header, values, row in _table_rows(table):
            for key, value in by_type.get(row.get('type'), {}).items():
                _set_field(values, header, key, value)
        return sjson.encode_beamng_json(table, indent=2)

    return transform_helpers.replace_array_region(body, 'camerasInternal', rewrite)
