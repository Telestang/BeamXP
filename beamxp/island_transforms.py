"""Compile island rows to ordinary fitted meshes before preview and generation."""

import math
import re
from collections import defaultdict
from dataclasses import replace

from beamxp.core import sjson
from beamxp.core.constants import (
    MODE_EDIT_ISLANDS,
    MODE_MIRROR,
    MODE_MIRROR_POSITION,
    MODE_SKIP,
    MODE_TRANSLATE,
    PART_TEXTURE_CORRECTION_KEY,
)
from beamxp.mesh_islands import island_source, mesh_name, source_identity

CHILD_MODES = (MODE_SKIP, MODE_TRANSLATE, MODE_MIRROR)
_TRANSFORM_MODES = (*CHILD_MODES, MODE_MIRROR_POSITION)
_OFFSETS = ("translateOffset", "translateOffsetY", "translateOffsetZ")
_VIEW_FLAGS = ("viewerVisible", "viewerSolo")


def _transform_values(settings, *, keep_blank=False):
    transform = {}
    if settings.get("mode") in _TRANSFORM_MODES:
        transform["mode"] = settings["mode"]
    if isinstance(settings.get(PART_TEXTURE_CORRECTION_KEY), bool):
        transform[PART_TEXTURE_CORRECTION_KEY] = settings[PART_TEXTURE_CORRECTION_KEY]
    for axis in _OFFSETS:
        value = settings.get(axis)
        if value is None or value == "":
            if keep_blank and axis in settings:
                transform[axis] = None
        elif type(value) in (int, float, str):
            try:
                number = float(value)
            except (ValueError, OverflowError):
                continue
            if math.isfinite(number):
                transform[axis] = number
    return transform


def reset_island_transforms(settings):
    """Snapshot the current whole-mesh transform without waiting for the geometry worker."""
    default = _transform_values(settings)
    if "mode" not in default:
        default = {"mode": MODE_SKIP}
    children = {}
    for key, child in settings.get("islands", {}).items():
        flags = {k: child[k] for k in _VIEW_FLAGS if k in child}
        if flags:
            children[key] = flags
    return {"islandDefault": default, "islands": children}


def normalized_settings(setting):
    if "islandDefault" in setting:
        default = setting["islandDefault"]
        setting = {**setting, "islandDefault": _transform_values(default) if isinstance(default, dict) else {}}
    elif setting.get("mode") == MODE_EDIT_ISLANDS:
        # 2026-12-11: Older island edits used Skip for every unspecified
        # island, including when imported over a mesh with a newer default.
        setting = {**setting, "islandDefault": {"mode": MODE_SKIP}}
    if "islands" not in setting:
        return setting
    children = {}
    source = setting["islands"]
    for key, value in (source.items() if isinstance(source, dict) else ()):
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{20}", key) or not isinstance(value, dict):
            continue
        child = _transform_values(value, keep_blank=True)
        for flag in _VIEW_FLAGS:
            if isinstance(value.get(flag), bool):
                child[flag] = value[flag]
        if child:
            children[key] = child
    return {**setting, "islands": children}


def effective_child_settings(parent_settings, key):
    default = parent_settings.get("islandDefault", {})
    child = {**default, **parent_settings.get("islands", {}).get(key, {})}
    # 2026-12-11: Projects saved before island Texture Fix kept the tick
    # on the parent. An explicit island choice, including False, takes priority.
    if parent_settings.get(PART_TEXTURE_CORRECTION_KEY):
        child.setdefault(PART_TEXTURE_CORRECTION_KEY, True)
    return child


def child_transform(parent_settings, key):
    settings = effective_child_settings(parent_settings, key)
    result = {k: settings[k] for k in _OFFSETS if k in settings}
    if settings.get(PART_TEXTURE_CORRECTION_KEY):
        result[PART_TEXTURE_CORRECTION_KEY] = True
    mode = settings.get("mode", MODE_SKIP)
    result["mode"] = mode if mode in _TRANSFORM_MODES else MODE_SKIP
    return result


def pose_recipe(recipe, targets):
    if not targets:
        return recipe
    base = recipe.get("parts", {})
    parts = dict(base)
    for name, (parent, key) in targets.items():
        settings = base.get(parent, {})
        if settings.get("mode") == MODE_EDIT_ISLANDS:
            parts[name] = child_transform(settings, key)
            if parts[parent] is settings:
                parts[parent] = {k: v for k, v in settings.items() if k not in ("islands", "islandDefault")}
    return {**recipe, "parts": parts}


def without_island_view_flags(settings):
    if "islands" not in settings:
        return settings
    children = {}
    for key, child in settings["islands"].items():
        values = {k: v for k, v in child.items() if k not in _VIEW_FLAGS}
        if values:
            children[key] = values
    result = dict(settings)
    if children or "islandDefault" in settings:
        result["islands"] = children
    else:
        result.pop("islands")
    return result


def active_parents(conversion):
    return tuple(sorted(mesh for group in ("parts", "instanceTransforms")
                        for mesh, settings in conversion.get(group, {}).items()
                        if isinstance(settings, dict) and settings.get("mode") == MODE_EDIT_ISLANDS))


def _conditional_rows(source, column, header_size, choice, alternatives, inherited_disable):
    if re.search(r"\brandom\s*\(", choice):
        raise ValueError("Edit Islands needs a single mesh choice for all islands. "
                         f"This JBeam row chooses {', '.join(alternatives)} at random.")
    values = sjson.decode(source)
    options = dict(values[header_size]) if len(values) > header_size and isinstance(values[header_size], dict) else {}
    disabled = options.get("disable", inherited_disable)
    condition = choice.removeprefix("$=")

    def gated(mesh, gate):
        # 2026-12-11: tableSchema.lua/processJbeamTableRow merges the inline
        # options over section defaults and drops the row only for boolean true.
        if disabled is True:
            value = True
        else:
            if isinstance(disabled, str) and disabled.startswith("$"):
                gate += f" or ({disabled.removeprefix('$=')}) == true"
            value = "$=" + gate
        row = values[:header_size] + [None] * max(0, header_size - len(values))
        row[column] = mesh
        return sjson.encode_beamng_json([*row, {**options, "disable": value}])

    tests = [f"({condition}) == {sjson.encode_beamng_json(mesh)}" for mesh in alternatives]
    rows = [gated(choice, " or ".join(tests))]
    for mesh, names in alternatives.items():
        gate = f"({condition}) ~= {sjson.encode_beamng_json(mesh)}"
        rows.extend(gated(name, gate) for name in names)
    return rows


def _expand_array(core, array, children, expressions=None):
    # 2026-12-11: meshs.lua/processProps and processFlexbodies bind each row
    # independently. Duplicate just its mesh cell, retaining scoped options,
    # node groups, reference nodes, animation coefficients and row ordering.
    spans = core._active_top_level_spans(array, modifiers=True)
    output, indices = [], {}
    header = None
    inherited_disable = False
    cursor, index = 0, 0
    for start, end in spans:
        source = array[start:end]
        if source.startswith("{"):
            if expressions and "disable" in source:
                inherited_disable = sjson.decode(source).get("disable", inherited_disable)
            continue
        if header is None:
            header = sjson.decode(source)
            if "mesh" not in header:
                return array, {}
            column = header.index("mesh")
            indices[0] = 0
            index += 1
            continue
        reader = sjson._Reader(source, repairs=[])
        pos = reader.skip_space(1)
        for _ in range(column):
            if source[pos] == "]":
                break
            _, pos = reader.read_value(pos)
            pos = reader.skip_space(pos)
        value, stop = reader.read_string(pos) if source[pos] == '"' else (None, pos)
        if value in children:
            rows = [source[:pos] + sjson.encode_beamng_json(name) + source[stop:] for name in children[value]]
        elif expressions and value in expressions:
            alternatives = {mesh: children[mesh] for mesh in expressions[value] if mesh in children}
            rows = _conditional_rows(source, column, len(header), value, alternatives, inherited_disable)
        else:
            rows = [source]
        output.extend((array[cursor:start], ",\n".join(rows)))
        for _ in rows:
            indices[len(indices)] = index
        index += 1
        cursor = end
    return "".join(output) + array[cursor:], indices


def _project_geometry(core, context, parents, check):
    objects = dict(context.objects)
    centers, pivots = dict(context.mesh_authored_centers), dict(context.mesh_pivots)
    positioned = set(context.jbeam_positioned_flexbodies)
    children, membership, owners = {}, {}, defaultdict(set)
    for mesh in parents:
        check()
        obj = objects[mesh]
        archive, member, islands = island_source(context, mesh, check)
        children[mesh] = []
        for island in islands:
            name = mesh_name(mesh, island.key)
            if name in objects:
                raise ValueError(f"Island name already in use: {name}")
            objects[name] = replace(obj, id=island.node, name=name, dae_path=member,
                                    dae_source_zip=archive, geometry_ids=island.geometries)
            centers[name] = island.center
            pivots[name] = pivots.get(mesh, (obj.x, obj.y, obj.z))
            if mesh in positioned:
                positioned.add(name)
            membership[name] = mesh, island.key
            children[mesh].append(name)
    declarations = core.part_resolution._mesh_owner_part_index(context, check)
    for mesh in children:
        for owner in declarations.get(mesh, ()):
            owners[owner].add(mesh)
    from beamxp.component_meshes import component_mesh_choices
    component_choices = component_mesh_choices(context, children)
    expressions = {}
    for expression, declared_by in declarations.items():
        if not expression.startswith("$="):
            continue
        matches = sorted(mesh for mesh in children if mesh in component_choices.get(expression[2:].strip(), ())
                         or any(q + mesh + q in expression for q in ("'", '"')))
        if matches:
            expressions[expression] = matches
            for owner in declared_by:
                owners[owner].update(matches)

    parts = dict(context.part_body_index)
    source_indices = {}
    for owner, meshes in owners.items():
        check()
        body, filename = parts[owner]
        routes = {m: children[m] for m in meshes}
        for section in ("flexbodies", "props"):
            def expand(array, section=section, routes=routes, owner=owner):
                expanded, indices = _expand_array(core, array, routes, expressions)
                source_indices[owner, section] = indices
                return expanded
            body = core.transform_helpers.replace_array_region(body, section, expand)
        parts[owner] = body, filename

    projected = replace(context, objects=objects, mesh_authored_centers=centers, mesh_pivots=pivots,
                        part_body_index=parts, jbeam_positioned_flexbodies=positioned,
                        selected_parts_cache={}, resolved_positions_cache={}, mesh_roles_cache={},
                        part_array_cache={}, part_mesh_names_cache={}, part_slot_defs_cache={},
                        node_groups_cache={}, selected_node_positions_cache={})
    projected._island_membership = membership
    projected._island_source_indices = source_indices
    projected._island_shared_meshes = {name for parent in parents if core.is_shared_dae_object(context, parent)
                                       for name in children[parent]}
    projected._instance_mesh_sources = getattr(context, "_instance_mesh_sources", {})
    projected._instance_part_sources = getattr(context, "_instance_part_sources", {})
    projected._instance_setting_keys = getattr(context, "_instance_setting_keys", {})
    return projected


def project(core, context, conversion, check):
    if hasattr(context, "_island_membership"):
        return context, conversion
    parts = conversion.get("parts", {})
    parents = tuple(sorted(mesh for mesh, settings in parts.items() if isinstance(settings, dict)
                           and settings.get("mode") == MODE_EDIT_ISLANDS and mesh in context.objects))
    if not parents:
        return context, conversion
    key = tuple((mesh, source_identity(context, mesh)) for mesh in parents)
    cached = getattr(context, "_island_projection", None)
    if cached is None or cached[0] != key:
        cached = key, _project_geometry(core, context, parents, check)
        context._island_projection = cached
    projected = cached[1]
    result = dict(parts)
    for mesh in parents:
        result[mesh] = {k: v for k, v in parts[mesh].items() if k not in ("islandDefault", "islands")}
        result[mesh]["mode"] = MODE_SKIP
    for name, (mesh, key) in projected._island_membership.items():
        result[name] = child_transform(parts[mesh], key)
    return projected, {**conversion, "parts": result}


def extra_names(context, meshes):
    membership = getattr(context, "_island_membership", {})
    if not membership or not meshes:
        return meshes
    parents = set(meshes)
    return (parents - {mesh for mesh, _ in membership.values()}) | {
        name for name, (mesh, _) in membership.items() if mesh in parents}
