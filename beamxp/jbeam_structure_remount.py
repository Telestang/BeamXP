"""Bounded per-beam improvements to an already validated opposite mount layout."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.linalg import eigvalsh


def improve_passive_mounts(nodes, rows, names, transform, mapping, excluded_parts=(), protected_nodes=()):
    # 2026-10-30: stage2.lua/pushToPhysics supplies spring/damping independently
    # and derives rest length from the final endpoints. This search preserves
    # those properties, every moving node and every internal/actuated link.
    # Linear axial spring/damping estimates screen improvements; they are not
    # a claim of equivalence to the game's nonlinear deformation simulation.
    if transform[0] != 1 or not 3 <= len(names) <= 24:
        return {}, {}
    beams = [r for r in rows if r.section == 'beams' and names.intersection(r.refs)]
    boundary = [r for r in beams if len(r.refs) == 2 and len(names.intersection(r.refs)) == 1]
    if len(boundary) < 4:
        return {}, {}
    forbidden = {'precompressionRange', 'beamPrecompressionRange', 'beamPrecompressionTime',
                 'beamLongExtent', 'beamShortExtent', 'longBoundRange', 'shortBoundRange'}
    for row in beams:
        if (len(row.refs) != 2 or row.effective.get('beamType', '|NORMAL') not in ('NORMAL', '|NORMAL')
                or row.effective.get('beamPrecompression', 1) != 1
                or forbidden.intersection(row.effective)
                or any(type(row.effective.get(k)) not in (int, float)
                       or not math.isfinite(row.effective[k]) or row.effective[k] <= 0
                       for k in ('beamSpring', 'beamDamp'))):
            return {}, {}
    external = [next(n for n in r.refs if n not in names) for r in boundary]
    owners = {nodes[n].part for n in external}
    if len(owners) != 1:
        return {}, {}
    moving = [next(n for n in r.refs if n in names) for r in boundary]
    initial = [mapping[n] for n in external]
    anchor_xyz = np.array([nodes[n].position for n in initial])
    lower, upper = anchor_xyz.min(axis=0), anchor_xyz.max(axis=0)
    if lower[0] * upper[0] <= 0:
        return {}, {}
    if upper[0] < 0:
        upper[0] = 0
    else:
        lower[0] = 0
    masses = [nodes[n].effective.get('nodeWeight') for n in initial]
    if any(type(m) not in (int, float) or not math.isfinite(m) or m <= 0 for m in masses):
        return {}, {}
    adjacent = defaultdict(set)
    for row in rows:
        if row.section == 'beams' and len(row.refs) == 2 and not names.intersection(row.refs):
            a, b = row.refs
            adjacent[a].add(b)
            adjacent[b].add(a)
    patch = []
    for name, node in sorted(nodes.items()):
        mass = node.effective.get('nodeWeight')
        if (name in names or name in protected_nodes or node.part not in owners or node.part in excluded_parts
                or type(mass) not in (int, float) or not math.isfinite(mass) or mass < min(masses)
                or node.effective.get('fixed') or np.any(np.array(node.position) < lower - 1e-8)
                or np.any(np.array(node.position) > upper + 1e-8)):
            continue
        patch.append(name)
    ordered = sorted(names)
    index = {n: i * 3 for i, n in enumerate(ordered)}
    after = {n: (nodes[n].position[0] + transform[1], *nodes[n].position[1:]) for n in names}

    def contribution(row, ends, original=False):
        points = [nodes[n].position if original else after.get(n, nodes[n].position) for n in ends]
        vector = np.asarray(points[1]) - points[0]
        length = float(np.linalg.norm(vector))
        if length < 1e-8:
            raise ValueError('Degenerate mount')
        derivative = np.zeros(3 * len(names))
        for sign, name in zip((-1, 1), ends):
            if name in index:
                derivative[index[name]:index[name] + 3] = sign * vector / length
        unit = np.outer(derivative, derivative)
        return np.array([row.effective[k] * unit for k in ('beamSpring', 'beamDamp')]), length

    try:
        original = sum(contribution(r, r.refs, True)[0] for r in beams)
        if any(np.linalg.eigvalsh(matrix).min() <= np.linalg.norm(matrix) * 1e-12 for matrix in original):
            return {}, {}
        internal = sum((contribution(r, r.refs)[0] for r in beams if set(r.refs) <= names),
                       np.zeros_like(original))
        lengths = np.array([contribution(r, r.refs, True)[1] for r in boundary])
        contributions = {}
        choices = []
        for i, row in enumerate(boundary):
            connected = adjacent[initial[i]] | {n for a in adjacent[initial[i]] for n in adjacent[a]}
            reference = nodes[initial[i]]
            candidates = {initial[i]}
            for target in patch:
                node = nodes[target]
                # 2026-10-30: These chassis nodes already exist and stay put.
                # Their flexbody labels and self-collision flags are unchanged;
                # neither identifies which passive beam may terminate here.
                if (target in connected and set(node.groups).intersection(reference.groups)
                        and all(node.effective.get(k) == reference.effective.get(k)
                                for k in ('nodeMaterial', 'fixed', 'breakGroup'))):
                    candidates.add(target)
            choices.append(sorted(candidates))
            for target in candidates:
                contributions[i, target] = contribution(row, (moving[i], target))

        def evaluate(targets):
            pieces = [contributions[i, target] for i, target in enumerate(targets)]
            ratios = np.array([p[1] for p in pieces]) / lengths
            if min(p[1] for p in pieces) < .02 or ratios.min() < .25 or ratios.max() > 4:
                return None
            matrices = internal + sum(p[0] for p in pieces)
            eigen = np.array([eigvalsh(matrix, source) for matrix, source in zip(matrices, original)])
            if eigen.min() <= 0:
                return None
            return np.r_[np.square(np.log(ratios)).mean(), np.square(np.log(eigen)).mean(axis=1)], eigen

        first = evaluate(initial)
        if first is None or min(first[0]) <= 1e-12:
            return {}, {}
        targets, previous = list(initial), first
        for _ in range(24):
            best = None
            for i, options in enumerate(choices):
                for target in options:
                    if target == targets[i] or any(j != i and moving[j] == moving[i] and t == target
                                                  for j, t in enumerate(targets)):
                        continue
                    trial = targets.copy()
                    trial[i] = target
                    score = evaluate(trial)
                    if (score is None or np.any(score[0] >= previous[0] - 1e-10)
                            or np.any(score[1].min(axis=1) < first[1].min(axis=1) - 1e-10)
                            or np.any(score[1].max(axis=1) > first[1].max(axis=1) + 1e-10)):
                        continue
                    merit = float((score[0] / first[0]).sum())
                    if best is None or merit < best[0]:
                        best = merit, trial, score
            if best is None:
                break
            _, targets, previous = best
    except (ValueError, np.linalg.LinAlgError):
        return {}, {}
    changes = {r.key: {external[i]: targets[i]} for i, r in enumerate(boundary) if targets[i] != initial[i]}
    evidence = {'model': 'linear axial springs and damping; fixed chassis anchors',
                'beforeScores': first[0].tolist(), 'afterScores': previous[0].tolist(),
                'changedBeams': len(changes)} if changes else {}
    return changes, evidence
