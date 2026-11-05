"""2026-10-21: Match physical mounts using geometry, ownership and connectivity."""

from __future__ import annotations

import math
from collections import defaultdict

EXACT_TOLERANCE = 0.001
MAX_MOUNT_ERROR = 0.2
PHYSICAL_SECTIONS = {"beams", "triangles", "quads", "hydros", "torsionbars", "torsionHydros"}


def _point(transform, point):
    return (transform[0] * point[0] + transform[1], point[1], point[2])


def _signature(node):
    return tuple(repr(node.effective.get(key)) for key in
                 ("nodeWeight", "nodeMaterial", "collision", "selfCollision", "fixed"))


def attachment_mapping(nodes, rows, names, transform, excluded_parts=(), equivalent_owners=None, moving_anchors=None,
                       *, equivalent_mounts=None, extra_refs=()):
    moving_anchors = moving_anchors or {}
    physical = [row for row in rows if row.section in PHYSICAL_SECTIONS and names.intersection(row.refs)]
    external = (set().union(*(set(row.refs) for row in physical)) | set(extra_refs)) - names
    if not external:
        return None, "No fixed attachment evidence.", {}
    if any(name not in nodes for name in external):
        return None, "Attachment references an unresolved node.", {}
    if any(nodes[name].part in excluded_parts for name in external):
        return None, "Attachment belongs to a separately converted physical part.", {}
    moving_external = external & moving_anchors.keys()
    fixed_external = external - moving_external
    occupied = names | moving_anchors.keys()
    owners = {}

    def exact(source, placement):
        expected = _point(placement, nodes[source].position)
        matches = [name for name, node in nodes.items() if name not in occupied
                   and (_signature(node) == _signature(nodes[source])
                        or equivalent_mounts is not None and equivalent_mounts(source, name, placement))
                   and math.dist(expected, node.position) <= EXACT_TOLERANCE]
        same_owner = [name for name in matches if nodes[name].part == nodes[source].part]
        if same_owner:
            return same_owner
        result = []
        for name in matches:
            pair = (nodes[source].part, nodes[name].part, placement)
            if pair not in owners:
                owners[pair] = equivalent_owners is not None and equivalent_owners(*pair)
            if owners[pair]:
                result.append(name)
        return result

    mapping = {name: name for name in names | moving_external}
    all_exact = True
    for source in sorted(fixed_external):
        matches = exact(source, transform)
        if len(matches) > 1:
            return None, "Attachment has no unique equivalent node at its destination.", {}
        if not matches:
            all_exact = False
            break
        mapping[source] = matches[0]
    strategy = "exact"
    placement = transform
    if not all_exact:
        # 2026-10-21: A translated mechanism retains its handed axes, but its
        # mounts may belong to the opposite dashboard/door layout. Evaluate
        # that layout as one reflection, never a mixture of nearest strategies.
        if transform[0] == 1:
            old_center = sum(nodes[name].position[0] for name in names) / len(names)
            new_center = old_center + transform[1]
            if old_center * new_center >= 0:
                return None, "Attachment has no unique equivalent node at its destination.", {}
            placement = (-1.0, 0.0)
        strategy = "opposite-mount-layout"
        mapping = {name: name for name in names | moving_external}
        fixed_edges = defaultdict(set)
        for row in rows:
            if row.section == "beams" and len(row.refs) == 2 and not occupied.intersection(row.refs):
                a, b = row.refs
                if a in nodes and b in nodes:
                    fixed_edges[a].add(b)
                    fixed_edges[b].add(a)

        def nearest(source):
            node = nodes[source]
            expected = _point(placement, node.position)
            choices = sorted((math.dist(expected, other.position), name) for name, other in nodes.items()
                             if name not in occupied and other.part == node.part
                             and other.groups == node.groups and _signature(other) == _signature(node))
            if not choices or choices[0][0] > MAX_MOUNT_ERROR:
                return None
            # 2026-10-21: Bound error by both absolute distance and separation
            # from the next candidate, so close/coincident mounts stay ambiguous.
            if len(choices) > 1 and choices[1][0] - choices[0][0] < max(0.02, choices[0][0] * 0.25):
                return None
            return choices[0][1]

        approximate = []
        for source in sorted(fixed_external):
            matches = exact(source, placement)
            if len(matches) > 1:
                return None, "Attachment has no unique equivalent node at its destination.", {}
            target = matches[0] if matches else nearest(source)
            if target is None or (not matches and nearest(target) != source):
                return None, "Attachment has no unique equivalent node at its destination.", {}
            mapping[source] = target
            if not matches:
                approximate.append(source)
        for source in approximate:
            target = mapping[source]
            matched_edges = 0
            for neighbour in fixed_edges[source]:
                neighbour_matches = exact(neighbour, placement)
                counterpart = neighbour_matches[0] if len(neighbour_matches) == 1 else nearest(neighbour)
                if counterpart in fixed_edges[target]:
                    matched_edges += 1
            if matched_edges < 2:
                return None, "Approximate attachment lacks matching physical connectivity.", {}
    if len(set(mapping.values())) != len(mapping):
        return None, "Attachment mapping collapses distinct nodes.", {}
    if any(nodes[mapping[name]].part in excluded_parts for name in external):
        return None, "Destination attachment belongs to a separately converted physical part.", {}
    evidence = {"strategy": strategy, "anchors": [], "mountingBeams": [], "changedMountingRows": []}
    row_mappings = {}
    if strategy == 'opposite-mount-layout' and not moving_external:
        from beamxp.jbeam_structure_remount import improve_passive_mounts
        row_mappings, improvement = improve_passive_mounts(
            nodes, rows, names, transform, mapping, excluded_parts, moving_anchors)
        if row_mappings:
            evidence['passiveRemountImprovement'] = improvement
            evidence['rowMappings'] = [{'key': list(key), 'mapping': value} for key, value in sorted(row_mappings.items())]
    if moving_external:
        evidence["movingAnchors"] = sorted(moving_external)
    for name in sorted(fixed_external):
        evidence["anchors"].append({"source": name, "target": mapping[name],
                                    "error": math.dist(_point(placement, nodes[name].position), nodes[mapping[name]].position)})
    for row in physical:
        if row.section != "beams" or len(row.refs) != 2 or len(set(row.refs) & names) != 1:
            continue
        row_mapping = {**mapping, **row_mappings.get(row.key, {})}
        before = [nodes[name].position for name in row.refs]
        after = [_point(transform, nodes[name].position) if name in names
                 else moving_anchors.get(name, nodes[row_mapping[name]].position) for name in row.refs]
        old, new = math.dist(*before), math.dist(*after)
        if abs(old - new) <= min(EXACT_TOLERANCE, old * 0.002):
            continue
        # 2026-10-21: nodeBeam.lua/processBeams initializes rest length from
        # final node positions. Permit bounded remounting of ordinary springs;
        # bounded beams and internal/actuated geometry stay exact.
        # 2026-10-25: stage2.lua/pushToPhysics sets a |SUPPORT beam as
        # anisotropic with no expansion spring or damping, and its
        # beamLongBound is a ratio of that rest length, so it remounts like an
        # ordinary spring. beamLongExtent is absolute and stays exact. The
        # Percheron blind-spot mirror braces onto the cab's c21rr with two.
        beam_type = row.effective.get("beamType", "|NORMAL")
        remountable = beam_type in ("|NORMAL", "NORMAL") or (
            beam_type in ("|SUPPORT", "SUPPORT") and "beamLongExtent" not in row.effective)
        # 2026-10-26: A brace between independently moved assemblies is a
        # mounting spring too. Its two final endpoints are known together;
        # keep the same rest-length/preload limits as opposite-layout mounts.
        if (strategy == "exact" and not moving_external.intersection(row.refs)) or not remountable:
            return None, "Attachment would change a constraint's rest geometry.", {}
        preload = row.effective.get("beamPrecompression", 1)
        if type(preload) not in (int, float) or not math.isfinite(preload):
            return None, "Mount preload is unresolved.", {}
        ratio = new / old if old > 1e-8 else 0
        if new < 0.02 or not 0.25 <= ratio <= 4 or (preload != 1 and not 0.8 <= ratio <= 1.2):
            return None, "Mount would require excessive length or preload changes.", {}
        if {"beamPrecompressionRange", "precompressionRange"}.intersection(row.effective):
            return None, "Mount has an absolute precompression range.", {}
        evidence["changedMountingRows"].append(list(row.key))
        evidence["mountingBeams"].append({"part": row.part, "section": row.section, "index": row.index,
                                         "sourceNodes": list(row.refs), "targetNodes": [row_mapping[name] for name in row.refs],
                                         "beforeLength": old, "afterLength": new, "ratio": ratio})
    return mapping, "Verified physical mount counterparts.", evidence
