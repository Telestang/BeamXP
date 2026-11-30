"""2026-11-03: Swap complete occupant-bearing seats behind Swap Mesh."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import defaultdict

from beamxp.core import sjson
from beamxp.jbeam_structures import _node_links, _table_rows
from beamxp.source_structure_cache import source_graph_for_selection

ATTACHMENTS = ("FL", "FR", "RL", "RR", "TL", "TR", "Rigifier")
OPPOSITE = dict(zip(ATTACHMENTS, ("FR", "FL", "RR", "RL", "TR", "TL", "Rigifier")))
CAMERA = ("$occupant_camNodeRef", "$occupant_camNodeLeft", "$occupant_camNodeBack")
PHYSICAL = {"nodes", "beams", "triangles", "quads", "torsionbars", "rails", "slidenodes"}
SUPPORTED = PHYSICAL | {"information", "slotType", "slots2", "flexbodies"}


def occupant(document):
    """Identify a seat through its declared occupant contract, never its name."""
    rows = [row for _, _, _, row in _table_rows(document.get("slots2"))
            if "seat_occupant" in row.get("allowTypes", [])]
    if len(rows) != 1:
        return None
    variables = rows[0].get("variables", {})
    if not all(isinstance(variables.get("$occupant_attachnode" + key), str) for key in ATTACHMENTS):
        return None
    return rows[0]


def seat_documents(core, context, parts):
    result = {}
    for part in parts:
        found = core.part_body_for_context(context, part)
        if found and '"seat_occupant"' in found[0]:
            document = sjson.decode(found[0])[part]
            if occupant(document):
                result[part] = document
    return result


def meshes(document):
    return {row["mesh"] for _, _, _, row in _table_rows(document.get("flexbodies"))}


def suspension_pair(documents, first, second):
    """2026-11-03: A rail-supported seat needs more than slot occupancy."""
    left = [doc for doc in documents.values() if first in meshes(doc)]
    right = [doc for doc in documents.values() if second in meshes(doc)]
    return (len(left) == len(right) == 1 and left[0] is not right[0]
            and any(bool(doc.get("rails")) and bool(doc.get("slidenodes")) for doc in (left[0], right[0])))


def _private(kind, target, name):
    digest = hashlib.sha256(json.dumps([target, name]).encode()).hexdigest()[:20]
    return f"beamxp_seat_{kind}_{digest}"


def _fail(message):
    raise ValueError("Seat Swap Mesh: " + message)


def _reflect(point):
    return -point[0], point[1], point[2]


def _camera_nodes(document, own, rows):
    variables = occupant(document)["variables"]
    seeds = {variables[key] for key in CAMERA if key in variables}
    if not seeds:
        return set()
    if len(seeds) != 3 or not seeds <= own:
        _fail("the camera reference frame is incomplete.")
    found = set(seeds)
    while True:
        added = {name for row in rows if row.section == "beams" and found.intersection(row.refs)
                 for name in row.refs if name in own} - found
        if not added:
            break
        found.update(added)
    if found & {variables["$occupant_attachnode" + key] for key in ATTACHMENTS}:
        _fail("the camera frame is connected to the moving seat mechanism.")
    return found


def _map_links(value, mapping):
    if isinstance(value, str):
        if value not in mapping:
            _fail(f"no verified reflected attachment for {value}.")
        return mapping[value]
    if isinstance(value, list):
        return [_map_links(item, mapping) for item in value]
    return value


def _table(header, records):
    return [header, *[[*[row.get(key) for key in header],
                       {key: value for key, value in row.items() if key not in header}]
                      for row in records]]


def plan(core, context, config, selected, modes, sources, hand, excluded=()):
    """Return replacement bodies only for complete, reciprocal selected seat swaps.

    2026-11-03: stage2.lua/processBeams, processRails and processSlidenodes
    consume distinct force laws and mechanisms. Copying options onto matching
    beam endpoints cannot transfer a suspension absent from the other seat.
    """
    documents = seat_documents(core, context, selected["parts"])
    owners = defaultdict(set)
    for part, document in documents.items():
        for mesh in meshes(document):
            owners[mesh].add(part)
    pairs = {}
    for part, document in documents.items():
        own_meshes = meshes(document)
        swapped = {mesh for mesh in own_meshes if modes.get(mesh) == core.MODE_MIRROR_STRUCTURAL}
        if not swapped:
            continue
        targets = {owner for mesh in swapped for owner in owners.get(sources.get(mesh), ()) if owner != part}
        if not targets:
            # 2026-11-03: A seat without an occupant-bearing twin retains the
            # ordinary visual swap path (for example a generic racing shell).
            continue
        if len(targets) != 1 or swapped != own_meshes:
            _fail(f"swap every mesh of {part} and its opposite seat together.")
        target = next(iter(targets))
        if {sources.get(mesh) for mesh in own_meshes} != meshes(documents[target]):
            _fail(f"{part} does not have a complete one-to-one mesh counterpart.")
        if part in excluded or target in excluded:
            _fail("the seat pair overlaps another part relocation.")
        pairs[part] = target
    for part, target in pairs.items():
        if pairs.get(target) != part or any(sources.get(sources.get(mesh)) != mesh for mesh in meshes(documents[part])):
            _fail(f"{part} and {target} need reciprocal Swap Mesh choices for every mesh.")
    if not pairs:
        return {}

    positions = core.selected_node_positions_for_config(context, config)
    nodes, rows, _, repeated, unreadable = source_graph_for_selection(core, context, selected, positions)
    own = {part: {name for name, node in nodes.items() if node.part == part} for part in pairs}
    cameras = {}
    for part in pairs:
        document = documents[part]
        if document.keys() - SUPPORTED:
            _fail(f"{part} has unsupported sections: {', '.join(sorted(document.keys() - SUPPORTED))}.")
        if len(list(_table_rows(document.get("slots2")))) != 1:
            _fail(f"{part} has additional child slots that need an assembly plan.")
        if repeated[part] != 1 or part in unreadable or not own[part]:
            _fail(f"{part} is not a uniquely resolved seat instance.")
        for name in own[part]:
            node = nodes[name]
            if not node.editable or math.dist(node.position, tuple(node.raw.get(k, math.inf) for k in ("posX", "posY", "posZ"))) > 1e-7:
                _fail(f"{part} has unresolved or transformed node coordinates.")
        cameras[part] = _camera_nodes(document, own[part], [row for row in rows if row.part == part])
        if any(nodes[name].groups for name in cameras[part]):
            _fail(f"{part}'s camera frame also supports a flexbody.")

    # 2026-11-03: Preserve geometrically matching public node IDs (including
    # occupant attachments). Extra suspension nodes get private IDs, rather
    # than guessing that ds/ps, l/r or a mesh spelling describes their role.
    mapping = {}
    for source, target in pairs.items():
        for name in own[source] - cameras[source]:
            matches = [other for other in own[target] - cameras[target]
                       if math.dist(_reflect(nodes[name].position), nodes[other].position) < 1e-7]
            if len(matches) > 1:
                _fail(f"ambiguous opposite node for {name}.")
            mapping[name] = matches[0] if matches else _private("node", target, name)
    if len(set(mapping.values())) != len(mapping):
        _fail("the reflected seat nodes are not one-to-one.")
    moving = set(mapping)
    removed = moving - set(mapping.values())
    rail_names = {name for part in pairs for name in documents[part].get("rails", {})}
    for row in rows:
        if row.part not in pairs and removed.intersection(row.refs):
            _fail(f"{row.part} also consumes a node replaced by the seat swap.")
        # 2026-11-03: stage2.lua/processSlidenodes resolves railName in a
        # separate namespace. An external slider cannot follow a moved rail.
        if row.part not in pairs and row.section == "slidenodes" and row.effective.get("railName") in rail_names:
            _fail(f"{row.part} also consumes a rail moved by the seat swap.")
    for source, target in pairs.items():
        source_vars = occupant(documents[source])["variables"]
        target_vars = occupant(documents[target])["variables"]
        # 2026-11-03: common/passengers/occupant_generic.jbeam consumes these
        # variables as left/right attachment roles. Keep the destination's
        # occupant slot, seatID, pose and camera frame, checking every role.
        for key in ATTACHMENTS:
            old = source_vars["$occupant_attachnode" + OPPOSITE[key]]
            if mapping.get(old) != target_vars["$occupant_attachnode" + key]:
                _fail(f"{target}'s occupant {key} attachment is not the reflected source.")

    external = {name for row in rows if row.part in pairs and row.section in PHYSICAL - {"nodes"}
                and not cameras[row.part].intersection(row.refs) for name in row.refs} - moving
    for name in external:
        if name not in nodes:
            _fail(f"missing attachment node {name}.")
        candidates = [other for other, node in nodes.items() if node.part not in pairs
                      and node.part == nodes[name].part
                      and math.dist(_reflect(nodes[name].position), node.position) < 1e-7]
        if len(candidates) != 1:
            _fail(f"{name} has no unique reflected stationary mount.")
        mapping[name] = candidates[0]

    group_owners = defaultdict(set)
    for node in nodes.values():
        for group in node.groups:
            group_owners[group].add(node.part)
    result = {}
    for target, source in pairs.items():
        document = copy.deepcopy(documents[source])
        target_document = documents[target]
        document["slotType"] = target_document["slotType"]
        document["slots2"] = copy.deepcopy(target_document["slots2"])
        group_map = {group: _private("group", target, group) for group, parts in group_owners.items()
                     if parts <= pairs.keys()}
        for row in rows:
            if row.part not in pairs and row.section == "flexbodies" and set(core.jbeam_group_names(row.effective.get("[group]:"))) & group_map.keys():
                _fail(f"{row.part} also renders a private seat group.")
        def groups(value, group_map=group_map):
            if isinstance(value, list):
                return [groups(item) for item in value]
            return group_map.get(value, value) if isinstance(value, str) else value

        for section in PHYSICAL:
            table = document.get(section)
            if section == "rails":
                if table is None:
                    continue
                if not isinstance(table, dict):
                    _fail("only named seat rails are supported.")
                for rail in table.values():
                    for key in _node_links(rail):
                        rail[key] = _map_links(rail[key], mapping)
                continue
            if table is None:
                continue
            records = []
            for _, header, _, raw in _table_rows(table):
                row = copy.deepcopy(raw)
                refs = {name for values in _node_links(row).values() for name in values}
                if section == "nodes":
                    if row["id"] in cameras[source]:
                        continue
                    row["id"] = mapping[row["id"]]
                    row["posX"] = -row["posX"]
                    if "group" in row:
                        row["group"] = groups(row["group"])
                elif refs & cameras[source]:
                    if section != "beams":
                        _fail("the camera frame participates in a seat constraint.")
                    continue
                for key in _node_links(row):
                    row[key] = _map_links(row[key], mapping)
                if section in {"triangles", "quads"}:
                    # 2026-11-03: Reflection reverses the surface winding.
                    row[header[1]], row[header[2]] = row[header[2]], row[header[1]]
                records.append(row)
            if section in {"nodes", "beams"}:
                for _, _, _, row in _table_rows(target_document.get(section)):
                    refs = {name for values in _node_links(row).values() for name in values}
                    if (section == "nodes" and row["id"] in cameras[target]) or refs & cameras[target]:
                        records.append(copy.deepcopy(row))
            document[section] = _table(table[0], records)

        mesh_map = {mesh: sources[mesh] for mesh in meshes(documents[source])}
        records = []
        for _, _, _, raw in _table_rows(document["flexbodies"]):
            row = copy.deepcopy(raw)
            row["mesh"] = mesh_map[row["mesh"]]
            row["[group]:"] = groups(row["[group]:"])
            if any(key in row for key in ("pos", "rot", "scale")):
                _fail("seat flexbodies with row transforms need an explicit placement plan.")
            records.append(row)
        document["flexbodies"] = _table(document["flexbodies"][0], records)
        # 2026-11-03: Match the actual swapped render mesh in occupant hover.
        for row in document["slots2"]:
            if isinstance(row, list):
                for options in row:
                    if isinstance(options, dict):
                        variables = options.get("variables", {})
                        highlight = variables.get("$TriggerHighlightMesh")
                        if highlight in meshes(target_document):
                            variables["$TriggerHighlightMesh"] = core.generated_mesh_name(highlight, hand)
        result[target] = json.dumps({target: document}, ensure_ascii=False, indent=2)[1:-1].strip()
    return result
