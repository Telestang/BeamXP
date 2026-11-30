"""2026-11-15: Mirror reference corners without moving the vehicle's orientation frame."""

import math

from beamxp.jbeam_structure_motion import option_replacements


def reflected_corners(row, positions, targets, transform):
    # 2026-11-15: vehicle/jbeam/stage2.lua/processRefNodes passes ref/back/left/up
    # and leftCorner/rightCorner separately to setReferenceNodes. Moving the
    # corner pair needs a role swap; it does not require reflecting the frame.
    fields = ("ref", "back", "left", "up", "leftCorner", "rightCorner")
    keys = {}
    for key in row.effective:
        if ":" not in key or "[" in key or key.split(":", 1)[1] not in ("", "nodes"):
            continue
        field = key.split(":", 1)[0]
        if field not in fields or field in keys:
            return None, "Reference row contains an unsupported or ambiguous node link."
        keys[field] = key
    if keys.keys() != set(fields):
        return None, "Reference corners require a complete orientation frame and explicit corner pair."
    refs = {field: row.effective[key] for field, key in keys.items()}
    if any(not isinstance(ref, str) or ref not in positions for ref in refs.values()):
        return None, "Reference row contains unresolved nodes."
    after = {ref: targets.get(ref, positions[ref]) for ref in refs.values()}
    if any(not all(math.isfinite(v) for v in point) for point in [*after.values(), *(positions[n] for n in after)]):
        return None, "Reference nodes contain non-finite coordinates."
    if any(math.dist(after[refs[field]], positions[refs[field]]) > 1e-7 for field in fields[:4]):
        return None, "Correction would move the vehicle's orientation reference frame."
    left, right = (refs[field] for field in fields[4:])
    if all(math.dist(after[n], positions[n]) <= 1e-7 for n in (left, right)):
        return {}, ""
    scale, delta = transform
    if scale != -1 or not math.isfinite(delta) or any(
        math.dist(after[n], (-positions[n][0] + delta, *positions[n][1:])) > 1e-7 for n in (left, right)
    ):
        return None, "Both reference corners must follow the same reflection."
    axis = tuple(a - b for a, b in zip(positions[refs['left']], positions[refs['ref']]))
    length = math.dist(axis, (0, 0, 0))
    def lateral(a, b):
        return sum((x - y) * v for x, y, v in zip(a, b, axis))
    if (length < 1e-7 or lateral(positions[left], positions[right]) <= length * 1e-7
            or lateral(after[right], after[left]) <= length * 1e-7):
        return None, "Reflected reference corners do not preserve distinct left/right roles."
    if any(row.raw.get(keys[field]) != refs[field] or "$" in refs[field] for field in fields[4:]):
        return None, "Reference corners contain tunable node references."
    try:
        return option_replacements(row.header, row.values, {
            keys['leftCorner']: right, keys['rightCorner']: left,
        }), ""
    except ValueError as error:
        return None, str(error)
