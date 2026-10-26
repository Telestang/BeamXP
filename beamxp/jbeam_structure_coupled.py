"""2026-10-26: Validate connected assemblies without unifying their transforms."""

from __future__ import annotations

from collections import defaultdict


def coordinate_candidates(nodes, rows, candidates, evaluations, evaluate):
    """Retry connected failed candidates together, accepting the whole group.

    2026-10-26: Each candidate keeps its requested rigid transform. Only two-ended
    beams may cross between candidates; changed mount lengths, internal mechanisms
    and fixed mounts retain the usual validation. At least one fixed physical attachment
    must ground the combined assembly. A failure leaves the original evaluations.
    """
    owner = defaultdict(set)
    for index, (_, names, _, recovery) in enumerate(candidates):
        if recovery is None:
            for name in names:
                owner[name].add(index)
    edges = defaultdict(set)
    physical = {"beams", "triangles", "quads", "hydros", "torsionbars", "torsionHydros"}
    for row in rows:
        if row.section not in physical:
            continue
        touched = set().union(*(owner[name] for name in row.refs))
        for index in touched:
            edges[index].update(touched - {index})
    groups = []
    seen = set()
    for start in sorted(edges):
        if start in seen:
            continue
        component, pending = set(), [start]
        while pending:
            index = pending.pop()
            if index in component:
                continue
            component.add(index)
            pending.extend(edges[index] - component)
        seen.update(component)
        if len(component) < 2 or all(evaluations[index][0] is not None for index in component):
            continue
        names = set().union(*(candidates[index][1] for index in component))
        if any(len(owner[name]) != 1 for name in names):
            continue
        dependent = [row for row in rows if row.section in physical and names.intersection(row.refs)]
        if not any(set(row.refs) - names for row in dependent):
            continue
        cross = [row for row in dependent if len(set().union(*(owner[name] for name in row.refs)) & component) > 1]
        # 2026-10-26: Mixed transforms cannot establish a rigid surface or an
        # actuator frame. Restrict coordination to two-ended spring mounts.
        if any(row.section != "beams" or len(row.refs) != 2 for row in cross):
            continue
        targets = {name: (transform[0] * nodes[name].position[0] + transform[1], *nodes[name].position[1:])
                   for index in component for _, own, transform, _ in [candidates[index]] for name in own}
        proposed = {}
        for index in sorted(component):
            companions = {name: point for name, point in targets.items() if name not in candidates[index][1]}
            result, reason = evaluate(index, companions)
            if result is None:
                break
            proposed[index] = (result, reason)
        else:
            edits = {}
            compatible = True
            for result, _ in proposed.values():
                for key, replacement in result[1].items():
                    if key in edits and edits[key] != replacement:
                        compatible = False
                    edits[key] = replacement
            if not compatible:
                continue
            for index, evaluation in proposed.items():
                evaluations[index] = evaluation
                evaluation[0][3]["coordinatedNodes"] = sorted(names)
            groups.append(component)
    return groups
