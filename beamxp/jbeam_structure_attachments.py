"""2026-10-21: Match physical mounts using geometry, ownership and connectivity."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

from beamxp.jbeam_structure_diagnostics import reject
from beamxp.jbeam_tolerance_search import within

EXACT_TOLERANCE = 0.001
MAX_MOUNT_ERROR = 0.2
PHYSICAL_SECTIONS = {"beams", "triangles", "quads", "hydros", "torsionbars", "torsionHydros"}


def _point(transform, point):
    return (transform[0] * point[0] + transform[1], point[1], point[2])


def _signature(node):
    return tuple(repr(node.effective.get(key)) for key in
                 ("nodeWeight", "nodeMaterial", "collision", "selfCollision", "fixed"))


def _sibling_mounts(nodes, rows, source, target, placement, occupied, excluded_parts):
    left, right = nodes[source], nodes[target]
    parent = getattr(left, "singleton_parent", None)
    if (not parent or parent != getattr(right, "singleton_parent", None) or parent in excluded_parts
            or placement[0] != -1 or math.dist(_point(placement, left.position), right.position) > 1e-7):
        return False
    identity = {"id", "posX", "posY", "posZ"}
    if any(left.effective.get(key) != right.effective.get(key)
           for key in (left.effective.keys() | right.effective.keys()) - identity):
        return False

    # 2026-11-26: A one-node child has no internal beams to compare. Its
    # fitted parent's ordinary springs can establish the mounting on each side.
    connections = {source: defaultdict(Counter), target: defaultdict(Counter)}
    for row in rows:
        if row.part != parent or row.section not in PHYSICAL_SECTIONS or (source not in row.refs and target not in row.refs):
            continue
        if row.section in {"triangles", "quads"}:
            continue
        if (row.section != "beams" or len(row.refs) != 2
                or row.effective.get("beamType", "|NORMAL") not in ("|NORMAL", "NORMAL")):
            return False
        anchor, other = row.refs if row.refs[0] in connections else reversed(row.refs)
        if other in connections or other in occupied or other not in nodes or nodes[other].part in excluded_parts:
            return False
        # 2026-11-26: The existing springs retain their own damage-group
        # labels. Compare their settings, including whether a label is present.
        options = {key: bool(value) if key in {"breakGroup", "deformGroup"} else value
                   for key, value in row.effective.items() if key not in {"id1:", "id2:", "id1:nodes", "id2:nodes"}}
        connections[anchor][other][json.dumps(options, sort_keys=True)] += 1

    before, after = connections[source], connections[target]
    if len(before) < 3 or len(before) != len(after):
        return False
    paired = set()
    for name, beams in before.items():
        expected = _point(placement, nodes[name].position)
        signature = _signature(nodes[name])
        matches = [n for n in after if nodes[name].part == nodes[n].part and _signature(nodes[n]) == signature
                   and math.dist(expected, nodes[n].position) <= 1e-7]
        if len(matches) != 1 or matches[0] in paired or beams != after[matches[0]]:
            return False
        paired.add(matches[0])
    return True


def attachment_mapping(nodes, rows, names, transform, excluded_parts=(), equivalent_owners=None, moving_anchors=None,
                       *, equivalent_mounts=None, extra_refs=(), retain_fixed_mounts=False, mount_allowance=None):
    moving_anchors = moving_anchors or {}
    physical = [row for row in rows if row.section in PHYSICAL_SECTIONS and names.intersection(row.refs)]
    external = (set().union(*(set(row.refs) for row in physical)) | set(extra_refs)) - names
    def failure(message, refs):
        affected = [row for row in physical if set(refs).intersection(row.refs)]
        return None, reject(message, nodes=set(refs) | {n for row in affected for n in row.refs}, rows=affected), {}
    def row_failure(message, row):
        return None, reject(message, nodes=row.refs, rows=[row]), {}
    if not external:
        return None, "No fixed attachment evidence.", {}
    if any(name not in nodes for name in external):
        return failure("Attachment references an unresolved node.", external - nodes.keys())
    if any(nodes[name].part in excluded_parts for name in external):
        return failure("Attachment belongs to a separately converted physical part.",
                       {n for n in external if nodes[n].part in excluded_parts})
    moving_external = external & moving_anchors.keys()
    fixed_external = external - moving_external
    occupied = names | moving_anchors.keys()
    owners = {}
    retained = []
    reviewed = {}
    # 2026-11-15: Compare the same source properties once per node, rather
    # than rebuilding repr tuples for every possible mount pairing.
    signatures = {name: _signature(node) for name, node in nodes.items()}

    def can_retain(source, choices):
        # 2026-11-14: A missing opposite mount need not move the engine or
        # reject its whole cab. Retain the authored anchor only for ordinary
        # mounting springs; stage2.lua/pushToPhysics initializes them from
        # final endpoints. The length/preload checks below still apply.
        # Ambiguous nearby counterparts and specialised constraints stay strict.
        if (not retain_fixed_mounts or transform[0] != -1 or not choices
                or choices[0][0] <= MAX_MOUNT_ERROR or source in extra_refs):
            return False
        affected = [row for row in rows if source in row.refs and names.intersection(row.refs)]
        return bool(affected) and all(
            row.section == 'beams' and len(row.refs) == 2 and len(names.intersection(row.refs)) == 1
            and row.effective.get('beamType', '|NORMAL') in ('|NORMAL', 'NORMAL')
            for row in affected)

    def attachment(source):
        return f"Attachment {source} ({nodes[source].part})"

    def ambiguous_exact(source, matches):
        # 2026-11-14: Candidate IDs explain the rejection without becoming red
        # node evidence; failure() still records only the original affected rows.
        candidates = sorted(matches)
        summary = ", ".join(candidates[:3])
        if len(candidates) > 3:
            summary += f" (+{len(candidates) - 3} more)"
        return (f"{attachment(source)}: ambiguous destination; {len(candidates)} equivalent nodes "
                f"within {EXACT_TOLERANCE * 1000:.1f} mm: {summary}.")

    def nearest_failure(source, choices):
        prefix = attachment(source)
        if not choices:
            return f"{prefix}: no compatible fixed-node candidates for the opposite-side mount layout."
        distance, candidate = choices[0]
        if distance > MAX_MOUNT_ERROR:
            original = " (original attachment)" if candidate == source else ""
            return (f"{prefix}: no compatible node within {MAX_MOUNT_ERROR * 1000:.1f} mm of the "
                    f"opposite-side mount destination. Nearest compatible node: "
                    f"{candidate}{original}, {distance * 1000:.1f} mm away.")
        second_distance, second = choices[1]
        required_gap = max(0.02, distance * 0.25)
        return (f"{prefix}: ambiguous nearest candidates: {candidate} ({distance * 1000:.1f} mm) and "
                f"{second} ({second_distance * 1000:.1f} mm). Their distances differ by "
                f"{(second_distance - distance) * 1000:.1f} mm; at least {required_gap * 1000:.1f} mm is required.")

    def exact(source, placement):
        expected = _point(placement, nodes[source].position)
        matches = [name for name, node in nodes.items() if name not in occupied
                   and (signatures[name] == signatures[source]
                        or equivalent_mounts is not None and equivalent_mounts(source, name, placement))
                   and math.dist(expected, node.position) <= EXACT_TOLERANCE]
        same_owner = [name for name in matches if nodes[name].part == nodes[source].part]
        if same_owner:
            return same_owner
        result = []
        for name in matches:
            pair = (nodes[source].part, nodes[name].part, placement)
            if pair not in owners:
                owners[pair] = ((equivalent_owners is not None and equivalent_owners(*pair))
                                or _sibling_mounts(nodes, rows, source, name, placement, occupied, excluded_parts))
            if owners[pair]:
                result.append(name)
        return result

    mapping = {name: name for name in names | moving_external}
    all_exact = True
    for source in sorted(fixed_external):
        matches = exact(source, transform)
        if len(matches) > 1:
            return failure(ambiguous_exact(source, matches), [source])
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
                return failure(
                    f"{attachment(source)}: no equivalent node within {EXACT_TOLERANCE * 1000:.1f} mm "
                    "of the translated destination. Opposite-side mount matching is unavailable because "
                    "this move does not cross the vehicle centreline.", [source])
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
                             and other.groups == node.groups and signatures[name] == signatures[source])
            if not choices or choices[0][0] > MAX_MOUNT_ERROR:
                return None, choices
            # 2026-10-21: Bound error by both absolute distance and separation
            # from the next candidate, so close/coincident mounts stay ambiguous.
            if len(choices) > 1 and choices[1][0] - choices[0][0] < max(0.02, choices[0][0] * 0.25):
                return None, choices
            return choices[0][1], choices

        def reviewed_match(source):
            # 2026-12-12: stage2.lua/addBeamByData resolves endpoints by ID. The
            # stationary target keeps its own mass. Confirm its place in the
            # fixed beam network before remounting an ordinary spring onto it.
            if mount_allowance is None or source in extra_refs or placement[0] != -1:
                return None
            allowed, percent = mount_allowance
            if any(row.section != 'beams' or len(row.refs) != 2
                   or row.effective.get('beamType', '|NORMAL') not in ('|NORMAL', 'NORMAL')
                   for row in rows if source in row.refs and names.intersection(row.refs)):
                return None

            def peer(name):
                node = nodes[name]
                expected = _point(placement, node.position)
                groups = set(node.groups)
                matches = sorted((math.dist(expected, other.position), key) for key, other in nodes.items()
                                 if key not in occupied and other.part not in excluded_parts
                                 and (node.position[0] - placement[1] / 2) * (other.position[0] - placement[1] / 2) < 0
                                 and signatures[key][1:] == signatures[name][1:]
                                 and (node.part == other.part or not groups.isdisjoint(other.groups))
                                 and all(map(math.isfinite, other.position)))
                if not matches or matches[0][0] > MAX_MOUNT_ERROR:
                    return None
                if len(matches) > 1 and matches[1][0] - matches[0][0] < max(.02, matches[0][0] * .25):
                    return None
                return matches[0]

            match = peer(source)
            if not match:
                return None
            error, target = match
            inverse = peer(target)
            if not inverse or inverse[1] != source:
                return None
            old, new = (nodes[n].effective.get('nodeWeight') for n in (source, target))
            mass_error = 0.
            if old is not None or new is not None:
                if not all(type(w) in (int, float) and math.isfinite(w) and w > 0 for w in (old, new)):
                    return None
                mass_error = abs(new - old) / old * 100
            paired = set()
            for neighbour in fixed_edges[source]:
                if nodes[neighbour].part in excluded_parts:
                    continue
                matches = exact(neighbour, placement)
                if len(matches) == 1 and matches[0] in fixed_edges[target] and nodes[matches[0]].part not in excluded_parts:
                    paired.add(matches[0])
            if len(paired) < 3:
                return None
            if not within(error, allowed) or not within(mass_error, percent):
                review_failures[source] = (f"{attachment(source)}: verified opposite mount {target} exceeds "
                                           f"the {percent:g}% setting (position difference {error * 1000:.2f} mm, "
                                           f"node weight difference {mass_error:.2f}%).")
                return None
            reviewed[source] = {"source": source, "target": target, "sourcePart": nodes[source].part,
                                "targetPart": nodes[target].part, "sourceWeight": old, "targetWeight": new,
                                "error": error, "matchedNeighbours": len(paired), "weightDifferencePercent": mass_error,
                                "tolerancePercent": percent, "positionAllowance": allowed}
            return target

        approximate = []
        review_failures = {}
        for source in sorted(fixed_external):
            matches = exact(source, placement)
            if len(matches) > 1:
                return failure(ambiguous_exact(source, matches), [source])
            if matches:
                target = matches[0]
            else:
                target, choices = nearest(source)
                if target is None:
                    target = reviewed_match(source)
                    if target is None and not can_retain(source, choices):
                        return failure(review_failures.get(source) or nearest_failure(source, choices), [source])
                    if target is None:
                        target = source
                        retained.append(source)
                else:
                    reverse, reverse_choices = nearest(target)
                    if reverse != source:
                        detail = (f"its reverse match is {reverse}, not {source}." if reverse is not None
                                  else f"its reverse search failed. {nearest_failure(target, reverse_choices)}")
                        return failure(f"{attachment(source)}: candidate {target} is not a reciprocal match; {detail}", [source])
            mapping[source] = target
            if not matches and source not in retained and source not in reviewed:
                approximate.append(source)
        for source in approximate:
            target = mapping[source]
            matched_edges = 0
            for neighbour in fixed_edges[source]:
                neighbour_matches = exact(neighbour, placement)
                counterpart = neighbour_matches[0] if len(neighbour_matches) == 1 else nearest(neighbour)[0]
                if counterpart in fixed_edges[target]:
                    matched_edges += 1
            if matched_edges < 2:
                return failure(f"{attachment(source)}: approximate counterpart {target} has "
                               f"{matched_edges} matching fixed connections; at least 2 are required.", [source])
    if len(set(mapping.values())) != len(mapping):
        duplicates = {n for n, target in mapping.items() if list(mapping.values()).count(target) > 1}
        return failure("Attachment mapping collapses distinct nodes.", duplicates)
    if any(nodes[mapping[name]].part in excluded_parts for name in external):
        return failure("Destination attachment belongs to a separately converted physical part.",
                       {n for n in external if nodes[mapping[n]].part in excluded_parts})
    evidence = {"strategy": strategy, "anchors": [], "mountingBeams": [], "changedMountingRows": []}
    if retained:
        evidence['retainedAnchors'] = retained
    if reviewed:
        evidence['reviewedMounts'] = list(reviewed.values())
    row_mappings = {}
    if strategy == 'opposite-mount-layout' and not moving_external and not retained and not reviewed:
        from beamxp.jbeam_structure_remount import improve_passive_mounts
        row_mappings, improvement = improve_passive_mounts(
            nodes, rows, names, transform, mapping, excluded_parts, moving_anchors)
        if row_mappings:
            evidence['passiveRemountImprovement'] = improvement
            evidence['rowMappings'] = [{'key': list(key), 'mapping': value} for key, value in sorted(row_mappings.items())]
    if moving_external:
        evidence["movingAnchors"] = sorted(moving_external)
    for name in sorted(fixed_external):
        error = math.dist(_point(placement, nodes[name].position), nodes[mapping[name]].position)
        if reviewed and not within(error, mount_allowance[0]):
            return failure(f"{attachment(name)}: the destination is {error * 1000:.2f} mm from its mirror "
                           f"image, beyond the {mount_allowance[0] * 1000:.2f} mm allowance.", [name])
        evidence["anchors"].append({"source": name, "target": mapping[name], "error": error})
    for row in physical:
        if row.section != "beams" or len(row.refs) != 2 or len(set(row.refs) & names) != 1:
            continue
        row_mapping = {**mapping, **row_mappings.get(row.key, {})}
        before = [nodes[name].position for name in row.refs]
        after = [_point(transform, nodes[name].position) if name in names
                 else moving_anchors.get(name, nodes[row_mapping[name]].position) for name in row.refs]
        if not all(math.isfinite(v) for point in before + after for v in point):
            return row_failure('Mount has unresolved coordinates.', row)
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
            return row_failure("Attachment would change a constraint's rest geometry.", row)
        preload = row.effective.get("beamPrecompression", 1)
        if type(preload) not in (int, float) or not math.isfinite(preload):
            return row_failure("Mount preload is unresolved.", row)
        ratio = new / old if old > 1e-8 else 0
        if new < 0.02 or not 0.25 <= ratio <= 4 or (preload != 1 and not 0.8 <= ratio <= 1.2):
            return row_failure("Mount would require excessive length or preload changes.", row)
        if {"beamPrecompressionRange", "precompressionRange"}.intersection(row.effective):
            return row_failure("Mount has an absolute precompression range.", row)
        evidence["changedMountingRows"].append(list(row.key))
        evidence["mountingBeams"].append({"part": row.part, "section": row.section, "index": row.index,
                                         "sourceNodes": list(row.refs), "targetNodes": [row_mapping[name] for name in row.refs],
                                         "beforeLength": old, "afterLength": new, "ratio": ratio})
    return mapping, "Verified physical mount counterparts.", evidence
