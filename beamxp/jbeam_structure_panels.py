"""Carry a fitted pair of mirrored body sides and their complete damage panels."""

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from beamxp.jbeam_structure_motion import option_replacements
from beamxp.jbeam_structure_visuals import supported_global_light


def paired_seeds(core, nodes, rows, seeds, groups, opposite):
    """2026-12-10: Pair explicit unilateral bindings on the same carrier by their reciprocal mounts."""
    if len(seeds) < 2:
        return []
    sides = defaultdict(list)
    for row in rows:
        if row.section != "flexbodies":
            continue
        declared = core.jbeam_group_names(row.effective.get("[group]:"))
        if len(declared) != 1:
            continue
        group = declared[0]
        members = groups.get(group, set())
        if members and any(nodes[n].part == row.part for n in members):
            xs = [nodes[n].position[0] for n in members]
            if min(xs) > 0 or max(xs) < 0:
                sides[row.effective.get("mesh")].append((row.part, group, min(xs) > 0))
    candidates = []
    for i, first in enumerate(seeds):
        for second in seeds[i + 1:]:
            if first[3] != second[3]:
                continue
            matches = {(owner, a, b) for mesh in first[0] for owner, a, side in sides[mesh]
                       for twin in second[0] for other, b, other_side in sides[twin]
                       if owner == other and side != other_side}
            verified = set()
            for owner, a, b in matches:
                # 2026-12-10: The asymmetric door openings cannot correspond
                # point for point. Establish both sides from shared exact mounts.
                pairs = [(n, target) for n in groups[a] if (target := opposite(n, first[3])) in groups[b]]
                mounts = np.asarray([nodes[n].position for n, _ in pairs])
                if (len(pairs) >= 3 and np.linalg.matrix_rank(mounts - mounts[0], tol=1e-7) >= 2
                        and all(opposite(t, first[3]) == n for n, t in pairs)):
                    verified.update(((owner, a), (owner, b)))
            if verified:
                candidates.append((first[0] | second[0], first[1] | second[1],
                                   first[2] | second[2], first[3], verified))
    return candidates


def _labels(row):
    from beamxp.jbeam_structures import _strings
    return set(_strings([row.effective.get("breakGroup"), row.effective.get("deformGroup")])) - {""}


def _damage_options(row, rename):
    updates = {}
    for key in ("breakGroup", "deformGroup"):
        value = row.effective.get(key)
        if isinstance(value, list):
            target = [rename.get(v, v) for v in value]
        elif isinstance(value, str):
            target = rename.get(value, value)
        else:
            continue
        if target != value:
            if "$" in str(row.raw.get(key)):
                raise ValueError("Variable damage group")
            updates[key] = target
    return updates


@dataclass
class DamagePanels:
    members: list
    shell: list
    visual_edits: dict
    rename: dict


def prepare_panels(core, nodes, rows, documents, repeated, excluded, transform_for, fitted_sides, transform):
    # 2026-12-10: beamstate.lua/beamBroken dispatches break/deform groups
    # across parts. Use the complete physical membership, including shared
    # frame/roof sensors, and keep stationary light damage on its fitted side.
    from beamxp.jbeam_structures import _strings
    tagged = [(r, labels) for r in rows if (labels := _labels(r))]
    selected = set()
    carriers = defaultdict(set)
    for owner, group in fitted_sides:
        carriers[owner].add(group)
    side_groups = {group for _, group in fitted_sides}
    for row, labels in tagged:
        if (row.section == "flexbodies" and transform_for(row.effective.get("mesh")) == transform
                and side_groups.intersection(core.jbeam_group_names(row.effective.get("[group]:")))):
            selected.update(labels)
    if not selected:
        return None
    positions = {n: node.position for n, node in nodes.items()}
    lights = defaultdict(list)
    for row, labels in tagged:
        if (row.section == "props" and len(labels) == 1 and supported_global_light(
                core, row, documents.get(row.part), positions, positions)):
            p = row.effective["baseTranslationGlobal"]
            point = tuple(round(p[k], 7) for k in "xyz")
            lights[row.part, row.effective["mesh"], point].append((row, next(iter(labels))))
    rename = {}
    verified_lights = set()
    for (part, mesh, p), instances in lights.items():
        across = (round(transform[1] - p[0], 7), *p[1:])
        peers = lights.get((part, mesh, across), [])
        if any(label in selected for _, label in instances + peers):
            if len(instances) != 1 or len(peers) != 1:
                return None
            row, a = instances[0]
            peer, b = peers[0]
            if rename.setdefault(a, b) != b or rename.setdefault(b, a) != a:
                return None
            selected.update((a, b))
            verified_lights.update((id(row), id(peer)))
    for doc in documents.values():
        for data in doc.values():
            tabular = isinstance(data, list) and data and isinstance(data[0], list)
            if not tabular and selected.intersection(_strings(data)):
                return None
    for row in rows:
        for key, value in row.effective.items():
            if key in {"breakGroup", "deformGroup"} or not selected.intersection(_strings(value)):
                continue
            children = getattr(row, 'selected_child_rows', ())
            if key == 'variables' and (id(row) in verified_lights or
                    (row.section == 'slots2' and children and all(id(r) in verified_lights for r in children))):
                continue
            return None
    members, visual_edits = [], {}
    for row, labels in tagged:
        if not selected.intersection(labels):
            continue
        if labels - selected:
            return None
        if id(row) in verified_lights:
            continue
        if row.part in excluded or repeated[row.part] != 1:
            return None
        if (row.section == "flexbodies" and transform_for(row.effective.get("mesh")) == transform
                and side_groups.intersection(core.jbeam_group_names(row.effective.get("[group]:")))):
            try:
                edits = option_replacements(row.header, row.values, _damage_options(row, rename))
            except (TypeError, ValueError):
                return None
            if edits:
                visual_edits[row.key] = edits
        elif row.section in {"beams", "triangles", "quads"} and row.refs:
            members.append(row)
        else:
            return None
    # 2026-12-10: A side panel's collision skin and bracing may sit entirely
    # on stationary mounts. Leaving those rows behind closes the new doorway
    # even when its moving leaves and all their rails are correctly reflected.
    member_keys = {row.key for row in members}
    shell = []
    for row in rows:
        if (row.key in member_keys or row.part not in carriers or row.section not in {"beams", "triangles", "quads"}
                or _labels(row)
                or not row.refs or not all(n in nodes for n in row.refs)):
            continue
        if not any(all(group in nodes[n].groups for n in row.refs) for group in carriers[row.part]):
            continue
        if (row.part in excluded or repeated[row.part] != 1 or row.effective.get("name")
                or row.effective.get("beamType") not in (None, "", "|NORMAL", "|SUPPORT", "|BOUNDED")):
            return None
        shell.append(row)
    return DamagePanels(members, shell, visual_edits, rename)


def complete_panels(panels, rows, physical, nodes, targets, transform, mapping, other_targets, opposite, excluded, repeated):
    members = panels.members + panels.shell
    refs = {n for r in members for n in r.refs}
    if any(n not in nodes or nodes[n].part in excluded or n in other_targets for n in refs):
        return None
    extra = {n: opposite(n, transform, targets) for n in refs - mapping.keys()}
    resolved = {**mapping, **extra}
    if None in extra.values() or len(set(resolved.values())) != len(resolved):
        return None
    for n in refs:
        expected = (transform[1] - nodes[n].position[0], *nodes[n].position[1:])
        actual = targets.get(n, nodes[resolved[n]].position)
        if resolved[n] in other_targets or math.dist(expected, actual) > 1e-7:
            return None
    included = {r.key for r in physical}
    additions = [r for r in panels.members if r.key not in included]
    occupied = {(r.part, tuple(sorted(r.refs))) for r in rows if r.section == "beams"}
    # 2026-12-10: A stationary brace can serve other hardware, including a
    # radiator damage sensor. Preserve both original springs when both mounts
    # already have that edge. Carry missing edges and oriented collision faces.
    additions.extend(r for r in panels.shell if r.key not in included and
                     (r.section != "beams" or (r.part, tuple(sorted(resolved[n] for n in r.refs))) not in occupied))
    # 2026-12-10: One side can have a glass damage sensor on a structural
    # spring where the other side has an ordinary spring. Exchange both rows
    # on reciprocal mounts to preserve a spring at each location.
    destinations = defaultdict(set)
    for r in additions:
        target = tuple(sorted(resolved[n] for n in r.refs))
        source = tuple(sorted(r.refs))
        if source != target:
            destinations[r.part, r.section, target].add(source)
    included.update(r.key for r in additions)
    for r in rows:
        if r.section not in {"beams", "triangles", "quads"} or r.key in included:
            continue
        sources = destinations.get((r.part, r.section, tuple(sorted(r.refs))))
        if not sources:
            continue
        back = {n: opposite(n, transform, targets) for n in r.refs}
        if (r.part in excluded or repeated[r.part] != 1 or _labels(r) or r.effective.get("name")
                or r.effective.get("beamType") not in (None, "", "|NORMAL")
                or any(t is None or n in other_targets or t in other_targets or resolved.get(n, t) != t
                       or resolved.get(t) != n for n, t in back.items())
                or {tuple(sorted(back.values()))} != sources):
            return None
        resolved.update(back)
        additions.append(r)
    if len(set(resolved.values())) != len(resolved):
        return None
    try:
        updates = {r.key: options for r in members if (options := _damage_options(r, panels.rename))}
    except (TypeError, ValueError):
        return None
    mapping.update(resolved)
    physical.extend(additions)
    return updates
