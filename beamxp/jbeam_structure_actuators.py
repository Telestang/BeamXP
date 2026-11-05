"""2026-11-02: Preserve moved controls on a reflected stationary mounting cage."""

import numpy as np


def reversed_reference_arm(section, before, after):
    """Prove a translated torsion lever with an opposite stationary reference.

    2026-11-02: stage2.lua/processTorsionbars initializes the rest frame from
    node positions; hydros.lua/init drives setTorsionbarAngle about centre 0.
    Reversing only a perpendicular reference arm changes its rest phase by pi,
    not the axis, either lever length, or the relative angular displacement.
    This is deliberately not permission to stretch or skew a torsion frame.
    """
    if section != "torsionHydros":
        return False
    old, new = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if old.shape != (4, 3) or new.shape != (4, 3) or not np.isfinite([old, new]).all():
        return False
    delta = new[1] - old[1]
    if not np.allclose(old[:3] + delta, new[:3], atol=1e-8, rtol=0):
        return False
    axis = old[2] - old[1]
    reference = old[3] - old[2]
    arm = old[0] - old[1]
    if min(np.linalg.norm(axis), np.linalg.norm(reference), np.linalg.norm(np.cross(axis, arm))) < 1e-8:
        return False
    if abs(np.dot(axis, reference)) > 1e-8 * np.linalg.norm(axis) * np.linalg.norm(reference):
        return False
    return bool(np.allclose(new[3] - new[2], -reference, atol=1e-8, rtol=0))


def translated_control_arms(nodes, rows, names, transform, transform_for, consumers, opposite):
    """Use the selected prop's electrical channel, not mesh/node names."""
    targets = {}
    for row in rows:
        if row.section != "torsionHydros" or len(row.refs) != 4:
            continue
        arm, pivot, axis, reference = row.refs
        if pivot not in names or arm in names or any(n not in nodes for n in row.refs):
            continue
        node = nodes[arm]
        if node.part != nodes[pivot].part or node.groups or not node.editable or consumers[arm]:
            continue
        props = [p for p in rows if p.section == "props"
                 and p.effective.get("func") == row.effective.get("inputSource", "steering")]
        moves = {transform_for(p.effective.get("mesh")) for p in props}
        if len(moves) != 1:
            continue
        move = next(iter(moves))
        if move is None or move[0] != 1:
            continue
        mapped = {n: n if n in names else opposite(n, transform) for n in (pivot, axis, reference)}
        if any(n is None for n in mapped.values()):
            continue
        def placed(n, mapped=mapped):
            p = nodes[n].position
            return (transform[0] * p[0] + transform[1], *p[1:]) if n in names else nodes[mapped[n]].position
        old = [nodes[n].position for n in row.refs]
        target = (node.position[0] + move[1], *node.position[1:])
        new = [target, *(placed(n) for n in (pivot, axis, reference))]
        if not reversed_reference_arm(row.section, old, new):
            continue
        # 2026-11-02: Only the two pivot/axis braces may hold this ungrouped
        # arm. Other constraints or consumers require their own proof.
        touched = [r for r in rows if arm in r.refs and r.section in
                   {"beams", "triangles", "quads", "hydros", "torsionbars", "torsionHydros"}]
        beams = [r for r in touched if r.section == "beams"]
        if ({n for r in beams for n in r.refs} != {arm, pivot, axis}
                or any(r is not row and r.section != "beams" for r in touched)):
            continue
        targets[arm] = target
    return targets
