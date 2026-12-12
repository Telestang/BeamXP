"""2026-10-25: Follow direct component-supplied mesh names through export."""

from __future__ import annotations

import re
from collections import defaultdict

from beamxp import transform_helpers
from beamxp.core import sjson

_DIRECT_MESH = re.compile(r"\$=\s*\$components\.([A-Za-z0-9_.]+)\s*\Z")


def component_mesh_index(bodies):
    """Index only component paths consumed as mesh names, never name guesses."""
    references = {}
    definitions = {}
    for part, body in bodies.items():
        references[part] = {match[1] for mesh in transform_helpers.extract_part_mesh_names(body)
                            if (match := _DIRECT_MESH.fullmatch(mesh))}
        region = transform_helpers.extract_keyed_object(body, "components")
        if region:
            definitions[part] = sjson.decode("{" + region + "}").get("components", {})
    paths = set().union(*references.values()) if references else set()
    values = defaultdict(set)
    owners = defaultdict(dict)
    for part, definition in definitions.items():
        for path in paths:
            value = definition
            for key in path.split("."):
                value = value.get(key) if isinstance(value, dict) else None
            if isinstance(value, str) and not value.startswith("$"):
                values[path].add(value)
                owners[part][path] = value
    names = {}
    for part, paths_for_part in references.items():
        names[part] = set(owners[part].values())
        for path in paths_for_part:
            names[part].update(values[path])
    return names, dict(owners)


def _context_index(context):
    # 2026-10-25: This index depends on source bodies, not selected variables.
    # A dynamic context attribute avoids changing disk-cache fingerprints.
    cached = getattr(context, "_component_mesh_index", None)
    # 2026-11-11: Retain the actual source mapping so a worker pickle preserves
    # the identity guard. A numeric process-local ID cannot survive transfer.
    identity = context.part_body_index
    if cached is None or cached[0] is not identity:
        # 2026-11-11: Optional-fitment contexts copy the same source mapping.
        # Reuse its index lazily, after checking that the copy still agrees;
        # unavailable fitments need not parse component declarations at all.
        source = getattr(context, "_component_mesh_source", None)
        if source is not None and source is not context and source.part_body_index == context.part_body_index:
            names, owners = _context_index(source)
        else:
            names, owners = component_mesh_index({part: body for part, (body, _) in context.part_body_index.items()})
        cached = (identity, names, owners)
        context._component_mesh_index = cached
    return cached[1:]


def component_mesh_names(context, part):
    return _context_index(context)[0].get(part, set())


def component_mesh_choices(context, meshes):
    choices = defaultdict(set)
    for definitions in _context_index(context)[1].values():
        for path, mesh in definitions.items():
            if mesh in meshes:
                choices["$components." + path].add(mesh)
    return choices


def rewrite_component_meshes(context, part, body, mesh_map):
    owners = _context_index(context)[1].get(part, {})
    changes = {path: mesh_map[value] for path, value in owners.items()
               if value in mesh_map and mesh_map[value] != value}
    if not changes:
        return body
    region = transform_helpers.extract_keyed_object(body, "components")
    if not region:
        return body
    tree = sjson.decode("{" + region + "}")["components"]
    for path, target in changes.items():
        parent = tree
        keys = path.split(".")
        for key in keys[:-1]:
            parent = parent[key]
        parent[keys[-1]] = target
    # 2026-10-25: variables.lua/resolveJbeamVarString evaluates the original
    # expression against merged components. Rename its defining mesh value;
    # keep the expression and its cab/part-dependent selection intact.
    replacement = '"components": ' + sjson.encode_beamng_json(tree, indent=2)
    return body.replace(region, replacement, 1)
