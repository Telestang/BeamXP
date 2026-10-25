"""2026-10-25: Bind reflected art to verified existing physical node groups."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict

from beamxp.jbeam_structure_motion import option_replacements


def groups_for(nodes):
    groups = defaultdict(set)
    for name, node in nodes.items():
        for group in node.groups:
            groups[group].add(name)
    return groups


def _signature(node):
    return node.part, tuple(repr(node.effective.get(key)) for key in
                            ("nodeWeight", "nodeMaterial", "collision", "selfCollision", "fixed"))


def equivalent_group(nodes, rows, groups, source, transform):
    """Match the complete bound set and its internal passive constraints."""
    mapping = {}
    for name in groups[source]:
        point = nodes[name].position
        expected = (transform[0] * point[0] + transform[1], point[1], point[2])
        matches = [other for other, node in nodes.items()
                   if _signature(node) == _signature(nodes[name])
                   and math.dist(node.position, expected) < 1e-7]
        if len(matches) != 1:
            return None
        mapping[name] = matches[0]
    if not mapping or len(set(mapping.values())) != len(mapping):
        return None
    matches = [group for group, names in groups.items() if names == set(mapping.values())]
    if source in matches:
        # 2026-10-25: Rebinding to exactly the same nodes changes neither
        # physics nor visual support; asymmetric internal beam tuning stays
        # where authored. Only spatial coverage is asserted in this case.
        return source
    elif len(matches) == 1:
        target = matches[0]
    else:
        return None

    def constraints(names, remap):
        result = Counter()
        for row in rows:
            if not row.refs or not set(row.refs) <= names or row.section not in {"beams", "triangles", "quads", "hydros", "torsionbars", "torsionHydros"}:
                continue
            # 2026-10-25: Reusing support must not equate actuators through
            # geometry alone. Passive beams supply sufficient evidence here.
            if row.section != "beams":
                return None
            refs = tuple(sorted(remap.get(name, name) for name in row.refs))
            # 2026-10-25: Damage-group labels stay with the existing support;
            # this operation changes no physics or mesh damage-group fields.
            options = {key: value for key, value in row.effective.items()
                       if key not in {"id1:", "id2:", "id1:nodes", "id2:nodes", "breakGroup", "deformGroup"}}
            result[(row.part, refs, json.dumps(options, sort_keys=True))] += 1
        return result

    before = constraints(groups[source], mapping)
    after = constraints(groups[target], {})
    return target if before and before == after else None


def existing_bindings(core, nodes, rows, transform_for, excluded_parts):
    groups = groups_for(nodes)
    edits, decisions, handled = {}, [], set()
    for row in rows:
        if row.section != "flexbodies" or row.part in excluded_parts:
            continue
        mesh = row.effective.get("mesh")
        transform = transform_for(mesh)
        if transform is None or any(row.effective.get(key) for key in ("breakGroup", "deformGroup")):
            continue
        names = core.jbeam_group_names(row.effective.get("[group]:"))
        if not names or any(group not in groups for group in names):
            continue
        bound = set().union(*(groups[group] for group in names))
        if any(nodes[name].part == row.part or nodes[name].part in excluded_parts for name in bound):
            continue
        replacements = [equivalent_group(nodes, rows, groups, group, transform) for group in names]
        if any(group is None for group in replacements):
            continue
        column = row.header.index("[group]:")
        if column >= len(row.values):
            continue
        if replacements != list(names):
            edits[row.key] = {column: replacements}
        handled.add(row.key)
        decisions.append({"meshes": [mesh], "status": "rebound" if replacements != list(names) else "existing",
                          "reason": "Verified existing physical groups support the transformed mesh.",
                          "sourceGroups": list(names), "targetGroups": replacements})
    return edits, decisions, handled


def moved_bindings(core, nodes, rows, meshes, targets, mapping, edits):
    """Carry an assembly's external group anchors to its verified mounts."""
    groups = groups_for(nodes)
    new_groups = defaultdict(set)
    evidence = []
    for row in rows:
        if row.section != "flexbodies" or row.effective.get("mesh") not in meshes:
            continue
        source = core.jbeam_group_names(row.effective.get("[group]:"))
        result = list(source)
        for index, group in enumerate(source):
            names = groups[group]
            if not names.intersection(targets) or not names <= mapping.keys():
                continue
            destination = {name if name in targets else mapping[name] for name in names}
            if names == destination:
                continue
            existing = [key for key, members in groups.items() if members == destination]
            if len(existing) == 1:
                result[index] = existing[0]
            else:
                # 2026-10-25: meshs.lua/processFlexbodies binds every node in
                # the declared groups. Use a private group rather than moving
                # the source group's membership for unrelated consumers.
                digest = hashlib.sha256(json.dumps([group, sorted(destination)]).encode()).hexdigest()[:16]
                result[index] = "beamxp_binding_" + digest
                for name in destination:
                    new_groups[name].add(result[index])
            evidence.append({"part": row.part, "mesh": row.effective["mesh"],
                             "sourceGroup": group, "targetGroup": result[index], "nodes": sorted(destination)})
        if result != list(source):
            edits.setdefault(row.key, {})[row.header.index("[group]:")] = result
    for name, additions in new_groups.items():
        node = nodes[name]
        row = next(row for row in rows if row.part == node.part and row.section == "nodes" and row.index == node.index)
        # 2026-10-25: Adding a literal group does not rewrite coordinates;
        # a cab-size expression can remain intact. Duplicate declarations
        # and variable-dependent group membership still cannot be edited.
        if (sum(other.section == "nodes" and other.effective.get("id") == name for other in rows) != 1
                or "$" in json.dumps(node.raw.get("group"))):
            return None
        replacement = option_replacements(row.header, row.values, {"group": sorted(set(node.groups) | additions)})
        edits.setdefault(row.key, {}).update(replacement)
    return evidence
