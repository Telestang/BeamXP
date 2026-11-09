"""2026-11-05: Independent cargo assemblies need no driver-hand transform."""
from __future__ import annotations

import json
import re
from collections import defaultdict, deque

from beamxp import transform_helpers
from beamxp.core import sjson


def _owner_cargo(core, context, part):
    body = core.part_body_for_context(context, part)
    if not body:
        return None
    # 2026-11-05: Payload attached to a moving seat/rack may need to follow it.
    # Exclude only a self-contained nonfunctional assembly, never arbitrary
    # geometry sharing an owner with a cargoStorage declaration.
    for section in ("props", "triggers", "triggers2", "hydros", "torsionHydros", "controller",
                    "pressureWheels", "wheels", "powertrain", "refNodes", "mirrors", "cameras",
                    "camerasInternal", "camerasExternal", "occupantSlots", "rails", "slidenodes",
                    "torsionbars", "couplers"):
        if (core.part_named_array_for_context(context, part, section)
                or transform_helpers.extract_keyed_object(body[0], section)):
            return None
    storage = core.part_named_array_for_context(context, part, "cargoStorage")
    groups = set()
    for row in core.iter_jbeam_table_rows(storage or "[]"):
        types = row.get("cargoTypes")
        group = row.get("groupId")
        if (isinstance(group, str) and "$" not in group and isinstance(types, (list, tuple))
                and types and all(isinstance(value, str) and "$" not in value for value in types)
                and "passenger" not in types):
            groups.add(group)
    if not groups:
        return None
    # 2026-11-05: interactCargoContainers.lua/buildContainerCache joins each
    # cargoStorage.groupId with node.cargoGroup in the same partPath. Its mass
    # node may have no visual group; same-owner beams bind the container shell.
    nodes = {row["id"]: row for row in core.iter_jbeam_table_rows(
        core.part_named_array_for_context(context, part, "nodes") or "[]")
        if isinstance(row.get("id"), str) and "$" not in row["id"]}
    if any(any(str(key).lower().startswith("coupler") and value not in (None, "", False)
               for key, value in row.items()) for row in nodes.values()):
        return None
    roots = {name for name, row in nodes.items()
             if isinstance(row.get("cargoGroup"), str) and row["cargoGroup"] in groups}
    if not roots:
        return None
    neighbours = defaultdict(set)
    for row in core.iter_jbeam_table_rows(core.part_named_array_for_context(context, part, "beams") or "[]"):
        first, second = row.get("id1:"), row.get("id2:")
        if not first or not second:
            continue
        if not isinstance(first, str) or not isinstance(second, str) or first not in nodes or second not in nodes:
            return None
        neighbours[first].add(second)
        neighbours[second].add(first)
    for section in ("triangles", "quads"):
        for row in core.iter_jbeam_table_rows(core.part_named_array_for_context(context, part, section) or "[]"):
            if any(not isinstance(value, str) or value not in nodes
                   for key, value in row.items() if key.startswith("id") and key.endswith(":")):
                return None
    closure, pending = set(roots), deque(roots)
    while pending:
        for node in neighbours[pending.popleft()] - closure:
            closure.add(node)
            pending.append(node)
    bindings = defaultdict(set)
    for node, row in nodes.items():
        for group in core.jbeam_group_names(row.get("group")):
            bindings[group].add(node)
    safe_groups = {group for group, members in bindings.items() if "$" not in group and members <= closure}
    if not safe_groups:
        return None
    return {"part": part, "cargoGroups": sorted(groups), "cargoNodes": sorted(roots),
            "bindingGroups": sorted(safe_groups), "connectedNodeCount": len(closure),
            "ownedNodes": nodes}


def _references(value, core):
    result = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if key.endswith(":") and not key.startswith("["):
                pending = [child]
                while pending:
                    item = pending.pop()
                    if isinstance(item, str):
                        result.add(item)
                    elif isinstance(item, (list, tuple)):
                        pending.extend(item)
            result.update(_references(child, core))
    elif isinstance(value, list):
        if value and isinstance(value[0], list) and all(isinstance(item, str) for item in value[0]):
            for row in core.iter_jbeam_table_rows(json.dumps(value)):
                result.update(_references(row, core))
        else:
            for item in value:
                result.update(_references(item, core))
    return result


def _externally_referenced(core, context, index, proofs):
    """2026-11-05: Parent parts can own ties to child cargo node IDs."""
    if not proofs:
        return set()
    ids = set().union(*(set(proof["ownedNodes"]) for proof in proofs.values()))
    token = re.compile(r'"(?:' + "|".join(re.escape(node) for node in sorted(ids)) + r')"')
    reachable = set(index.get("graph", {})) | set().union(*index["owners"].values())
    rejected = set()
    for part in sorted(reachable):
        found = core.part_body_for_context(context, part)
        if not found or not token.search(found[0]):
            continue
        try:
            body = sjson.decode("{" + found[0] + "}")[part]
        except (TypeError, ValueError, KeyError):
            # 2026-11-05: Unparsed potential mounts cannot prove isolation.
            rejected.update(proofs)
            continue
        references = _references(body, core) & ids
        nodes = {row["id"]: row for row in core.iter_jbeam_table_rows(
            core.part_named_array_for_context(context, part, "nodes") or "[]") if isinstance(row.get("id"), str)}
        for owner, proof in proofs.items():
            if part == owner or part in proofs and nodes == proof["ownedNodes"]:
                continue
            if (references | nodes.keys()) & proof["ownedNodes"].keys():
                rejected.add(owner)
    return rejected


def neutral_cargo(core, context, index, requested):
    """Prove all declarations are bound to independent cargo-owned structure."""
    owners = {part for mesh in requested for part in index["owners"].get(mesh, ())}
    cache = {part: _owner_cargo(core, context, part) for part in owners}
    external = _externally_referenced(core, context, index, {part: proof for part, proof in cache.items() if proof})
    result = {}
    for mesh in sorted(requested):
        owners = index["owners"].get(mesh, ())
        evidence = []
        for part in sorted(owners):
            proof = cache[part]
            if proof is None or part in external:
                break
            declarations = [row for row in core.iter_jbeam_table_rows(
                core.part_named_array_for_context(context, part, "flexbodies") or "[]") if row.get("mesh") == mesh]
            if not declarations or any(not core.jbeam_group_names(row.get("[group]:"))
                                       or not set(core.jbeam_group_names(row.get("[group]:"))) <= set(proof["bindingGroups"])
                                       for row in declarations):
                break
            evidence.append({key: value for key, value in proof.items() if key != "ownedNodes"})
        else:
            if evidence:
                result[mesh] = {"role": "self_contained_cargo", "owners": evidence,
                                "evidence": "Non-passenger cargoStorage mass nodes and wholly local beam/group bindings; no external mounts or functional sections."}
    return result
