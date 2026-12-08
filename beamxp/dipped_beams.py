"""Reflect the fitted pattern of paired, directly aimed dipped-beam spotlights."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import dist

from beamxp.core import sjson
from beamxp.jbeam_structure_visuals import _set_field, supported_structure_visual_frame
from beamxp.jbeam_structures import _table_rows
from beamxp.lamp_placement import lamp_pose_text, replace_lamp_rows

_DIPPED = ("lowbeam", "lowhighbeam", "lowbeam_filament", "lowhighbeam_filament")
# 2026-12-08: The Golf uses the stock unhanded projection. A custom cookie
# can carry its own cutoff, and shared bulb expressions select a handed cookie.
_ROUND_COOKIES = ("", "art/special/bng_light_cookie_headlight.dds")


@dataclass
class _Lamp:
    part: str
    index: int
    mount: tuple
    position: tuple[float, float, float]
    rest: list
    reflected: list
    optics: tuple


@dataclass
class DippedBeamAim:
    mount: tuple
    source_x: float
    across_car: tuple[float, float, float]
    in_place: tuple[float, float, float]


def _prop_table(core, context, part):
    found = core.part_body_for_context(context, part)
    if found and '"SPOTLIGHT"' in found[0] and any(f'"{channel}"' in found[0] for channel in _DIPPED):
        array = core.transform_helpers.extract_named_array(found[0], "props")
        if array:
            try:
                return sjson.decode(array)
            except sjson.SJSONError:
                pass
    return ()


def _fitted_lamp(core, part, index, header, row, nodes, inherited):
    if row.get("mesh") != "SPOTLIGHT" or row.get("func") not in _DIPPED or row.get("disable"):
        return None
    cookie = row.get("cookieName", "")
    if not isinstance(cookie, str) or cookie.lower().lstrip("/") not in _ROUND_COOKIES:
        return None
    if not supported_structure_visual_frame(core, "props", header, row, nodes):
        return None
    if any(any(row[key].values()) for key in ("rotation", "translation")):
        return None
    source = lamp_pose_text(header, row)
    position = core.prop_row_pivot_position(source, nodes, None, inherited)
    rest, _ = core.prop_rest_rotation_override(source, nodes)
    # 2026-12-08: meshs.lua/processProps applies the fitted prop rotation
    # to the spotlight (+Y). electrics.lua also powers rear lamps on
    # lowhighbeam, so require its direction to be forward (vehicle -Y).
    if position is None or rest is None or -rest[1][1] <= max(abs(rest[0][1]), abs(rest[2][1])):
        return None
    optics = (row["func"], cookie.lower().lstrip("/"), {k: v for k, v in row.items() if k.startswith("light")})
    return _Lamp(part, index, tuple(row[key] for key in header[:5]), position, rest,
                 core.mirror_rotation_matrix_x(rest), optics)


def direct_dipped_beam_plan(core, context, selected, nodes, excluded, tables):
    instances = core.selected_part_instances(selected)
    counts = Counter(instance["part_id"] for instance in instances)
    lamps = []
    for instance in instances:
        part = instance["part_id"]
        if part in excluded or counts[part] != 1:
            continue
        if part not in tables:
            tables[part] = _prop_table(core, context, part)
        if tables[part]:
            inherited = core.part_instance_options(instance)
            for index, header, _, row in _table_rows(tables[part], inherited):
                lamp = _fitted_lamp(core, part, index, header, row, nodes, inherited)
                if lamp is not None:
                    lamps.append(lamp)

    # 2026-12-08: The two Golf lights sit in independently selectable parts.
    # Require a unique reciprocal mount within 3 cm of the reflected position.
    matches = defaultdict(list)
    for i, left in enumerate(lamps):
        x, y, z = left.position
        for j in range(i):
            right = lamps[j]
            if (x * right.position[0] < 0 and left.optics == right.optics
                    and dist((-x, y, z), right.position) <= .03):
                matches[i].append(j)
                matches[j].append(i)
    edits = defaultdict(dict)
    for i, partners in matches.items():
        if len(partners) != 1 or len(matches[partners[0]]) != 1:
            continue
        lamp, partner = lamps[i], lamps[partners[0]]
        if all(abs(a - b) < 1e-6 for row, target in zip(lamp.rest, partner.reflected) for a, b in zip(row, target)):
            continue
        own, opposite = (core.euler_yzx_from_matrix3(core.rotation_transpose_matrix3(rotation))
                         for rotation in (lamp.reflected, partner.reflected))
        edits[lamp.part][lamp.index] = DippedBeamAim(lamp.mount, lamp.position[0], own, opposite)
    return edits


def apply_dipped_beam_aim(core, array, plan, nodes, inherited):
    table = sjson.decode(array)
    edits = {}
    for index, header, values, row in _table_rows(table, inherited):
        aim = plan.get(index)
        if aim is None or tuple(row.get(key) for key in header[:5]) != aim.mount:
            continue
        position = core.prop_row_pivot_position(lamp_pose_text(header, row), nodes, None, inherited)
        if position is None:
            continue
        # 2026-12-08: If the housing crossed the car it already carries the
        # other side's bulb. Reflect that bulb's own aim once at its new mount.
        rotation = aim.across_car if position[0] * aim.source_x < 0 else aim.in_place
        values.extend(row.get(key) for key in header[len(values):])
        _set_field(values, header, "baseRotationGlobal", dict(zip("xyz", rotation)))
        edits[index] = sjson.encode_beamng_json(values)
    return replace_lamp_rows(core, array, table, edits)
