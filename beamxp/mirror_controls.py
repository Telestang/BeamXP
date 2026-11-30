"""2026-11-14: Keep in-game mirror controls on the side occupied by their glass."""

import re

from beamxp import transform_helpers
from beamxp.core import sjson
from beamxp.jbeam_copy_edit import edit_value
from beamxp.jbeam_structure_visuals import _set_field
from beamxp.jbeam_structures import _table_rows


def label_for_side(label, side):
    """2026-11-21: Retarget a directional label using proven placement."""
    if not isinstance(label, str) or side not in {'left', 'right'}:
        return label
    words = re.findall(r'\b(left|right)\b', label, re.IGNORECASE)
    if len({word.lower() for word in words}) != 1:
        return label

    def replace(match):
        word = match.group()
        return side.upper() if word.isupper() else side.capitalize() if word[0].isupper() else side

    return re.sub(r'\b(left|right)\b', replace, label, flags=re.IGNORECASE)


def reflected_part_side(core, meshes, mirrored, mirror_rows, positions, nudges=None):
    # 2026-11-21: mirror.lua/process binds glass through the mirrors section.
    # Use that contract for static variants sharing the same glass mesh too.
    # A complete reflected assembly can carry a directional part/slot label;
    # a panel containing only one transformed mirror cannot.
    if not meshes or not set(meshes) <= set(mirrored):
        return None
    sides = set()
    for mesh in set(meshes) & mirror_rows.keys():
        row = mirror_rows[mesh]
        refs = core.mirror_row_node_ids(row)
        offset = core.vector_from_row(row, 'refBaseTranslation') or core.vector_from_row(row, 'offset') or (0, 0, 0)
        if not refs or refs[0] not in positions:
            return None
        old = positions[refs[0]][0] + offset[0]
        new = -old + (nudges or {}).get(mesh, 0)
        if old * new >= -1e-12:
            return None
        sides.add('left' if new > 0 else 'right')
    return next(iter(sides)) if len(sides) == 1 else None


def set_part_side(body, side):
    if side is None:
        return body
    section = transform_helpers.extract_keyed_object(body, 'information')
    if not section:
        return body
    before = sjson.decode('{' + section + '}')
    info = dict(before['information'])
    if 'name' in info:
        info['name'] = label_for_side(info['name'], side)
    # 2026-11-21: io.lua/getSlotInfoDataForUi separately publishes the parent's
    # slot description. Family publication uses this evidence for that label.
    info['beamxpMirrorSide'] = side
    replacement = edit_value('{' + section + '}', before, {'information': info})[1:-1]
    return body.replace(section, replacement, 1)


def _side(row):
    # 2026-11-14: ui-vue/.../vehicleConfig/views/Mirrors.vue::getVehicleMirrors
    # uses UiColumn first, then precisely these mesh-name patterns. An explicit
    # middle column stays middle even if an interior mirror crosses x=0.
    column = row.get('UiColumn')
    if column:
        return column if column in {'left', 'right', 'mid-left', 'mid-right'} else None
    mesh = row.get('mesh', '')
    if re.search(r'_L$|_L_', mesh):
        return 'left'
    if re.search(r'_R$|_R_', mesh):
        return 'right'
    return None


def follow_reflected_glass(core, body, source_body, mesh_map, mirrored, positions):
    source_array = transform_helpers.extract_named_array(source_body, 'mirrors')
    if source_array is None or not mirrored:
        return body
    sources = {mesh_map.get(row.get('mesh'), row.get('mesh')): row
               for _, _, _, row in _table_rows(sjson.decode(source_array))
               if row.get('mesh') in mirrored}
    if not sources:
        return body

    def point(row):
        reference = next((value for key, value in row.items() if key.split(':')[0] == 'idRef'), None)
        if reference not in positions:
            return None
        offset = row.get('refBaseTranslation', row.get('offset', {}))
        try:
            return float(positions[reference][0]) + float(offset.get('x', 0))
        except (TypeError, ValueError, AttributeError):
            return None

    def rewrite(text):
        table = sjson.decode(text)
        changed = False
        for _, header, values, row in _table_rows(table):
            source = sources.get(row.get('mesh'))
            side = _side(source) if source else None
            if source is None:
                continue
            old, new = point(source), point(row)
            if old is None or new is None or old * new >= -1e-12:
                continue
            # 2026-11-14: ge/extensions/core/vehicle/mirror.lua::getAnglesOffset
            # exposes these fields with the actual generated mesh name/id. Keep
            # that binding; explicit UiColumn overrides its original L/R suffix.
            if side is not None:
                _set_field(values, header, 'UiColumn', core.swap_token_pair(side, 'left', 'right'))
            for key, left, right in (('icon', 'Left', 'Right'), ('label', 'left', 'right')):
                if isinstance(source.get(key), str):
                    _set_field(values, header, key, core.swap_token_pair(source[key], left, right))
            changed = True
        return sjson.encode_beamng_json(table, indent=2) if changed else text

    return transform_helpers.replace_array_region(body, 'mirrors', rewrite)
