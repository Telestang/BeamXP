"""Independent transforms for fitted JBeam mesh rows."""

import json
from collections import ChainMap

from beamxp.transform_helpers import LIGHT_PROP_TYPES


def transform_key(mesh, part, path, section, index):
    if not mesh or not part or not path or not section or not isinstance(index, int) or index < 1:
        return ""
    return mesh + "@@" + json.dumps([part, path, section, index], separators=(",", ":"))


def is_target(value):
    return isinstance(value, str) and "@@[" in value


def unpack(key):
    mesh, data = key.split("@@", 1)
    part, path, section, index = json.loads(data)
    if (not mesh or not isinstance(part, str) or not isinstance(path, str)
            or section not in ("props", "flexbodies") or type(index) is not int or index < 1):
        raise ValueError(key)
    return mesh, part, path, section, index


def valid_settings(values, objects):
    from beamxp.island_transforms import normalized_settings
    result = {}
    for key, settings in (values.items() if isinstance(values, dict) else ()):
        try:
            mesh, _, _, section, _ = unpack(key)
        except (TypeError, ValueError, AttributeError):
            continue
        if section == "props" and mesh in LIGHT_PROP_TYPES:
            continue
        if mesh in objects and isinstance(settings, dict):
            item = {k: v for k, v in settings.items() if k in (
                "mode", "translateOffset", "translateOffsetY", "translateOffsetZ",
                "textureCorrection", "mirrorSource", "includeChildren", "islands", "islandDefault")}
            if item:
                result[key] = normalized_settings(item)
    return result


def row_settings(conversion, row, base):
    override = conversion.get("instanceTransforms", {}).get(row.get("transform_key"))
    if not isinstance(base, dict):
        base = {}
    return {**base, **override} if override else base


def edit_target(app, row_id):
    if row_id in getattr(app, "_island_rows", {}):
        return row_id
    row = getattr(app, "part_instance_rows", {}).get(row_id, {})
    key = row.get("transform_key")
    if key and (row.get("numbered_mesh") or row.get("count_for_mesh", 1) > 1
                or row.get("display_count_for_mesh", 1) > 1 or key in app.conversion.get("instanceTransforms", {})):
        return key
    return app._part_row_mesh_id(row_id)


def edit_settings(conversion, key, base):
    return ChainMap(conversion.setdefault("instanceTransforms", {}).setdefault(key, {}), base)


def preview_key(row):
    section = {"prop": "props", "flex": "flexbodies"}.get(row.get("kind"))
    return transform_key(row["mesh"], row.get("part"), row.get("slot_path"), section, row.get("row_index"))


def pose_recipe(conversion, keys):
    if not keys:
        return conversion
    base = conversion.get("parts", {})
    overrides = conversion.get("instanceTransforms", {})
    return {**conversion, "instanceTransforms": {}, "parts": {**base, **{
        key: {**base.get(key.split("@@", 1)[0], {}), **overrides.get(key, {})} for key in keys}}}


def _token(value):
    from hashlib import sha256
    return sha256(value.encode()).hexdigest()[:16]


def instance_alias(key):
    return f"{key.split('@@', 1)[0]}__bx_{_token(key)}"


def _rename_rows(core, array, section, changes):
    spans = core._active_top_level_spans(array, modifiers=False)
    column = int(section == "props")
    by_index = {}
    for index, mesh, alias in changes:
        by_index.setdefault(index, {})[mesh] = alias
    for index, aliases in sorted(by_index.items(), reverse=True):
        if index >= len(spans):
            continue
        start, end = spans[index]
        row = array[start:end]
        # 2026-11-26: Only the mesh column names geometry. The same string
        # can also name a prop channel, node or group in this very row.
        tokens = list(core.TOP_LEVEL_STRING_RE.finditer(row))
        if len(tokens) <= column:
            continue
        token = tokens[column]
        name = json.loads(token.group())
        replacement = aliases.get(name, name)
        if name.startswith("$="):
            for mesh, alias in aliases.items():
                for quote in ("'", '"'):
                    replacement = replacement.replace(quote + mesh + quote, quote + alias + quote)
        if replacement == name:
            continue
        array = array[:start + token.start()] + json.dumps(replacement) + array[start + token.end():]
    return array


def _projection(core, source, keys, check):
    from collections import defaultdict
    from dataclasses import replace

    from beamxp import transform_helpers
    from beamxp.conversion_config_edits import SlotEdit, patch_config

    routes = defaultdict(lambda: defaultdict(list))
    aliases = {}
    for key in keys:
        mesh, part, path, section, index = unpack(key)
        if section == "props" and mesh in LIGHT_PROP_TYPES:
            continue
        if mesh in source.objects and part in source.part_body_index:
            alias = instance_alias(key)
            routes[part][path].append((section, index, mesh, alias))
            aliases[key] = alias

    uses = getattr(source, "_mesh_transform_mounts", None)
    if uses is None:
        uses = defaultdict(set)
        for config in source.variants:
            check()
            for item in core.selected_part_instances(core.selected_parts_for_config(source, config)):
                uses[item['part_id']].add(item['slot_path'])
        source._mesh_transform_mounts = uses
    parts = dict(source.part_body_index)
    installs = {}
    owner_names = {}
    for part, by_path in routes.items():
        body, filename = parts[part]
        for path, edits in by_path.items():
            owner = part
            if uses.get(part, set()) - {path} or len(by_path) > 1:
                owner = f"{part}__bx_{_token(path)}"
                installs[part, path] = owner
                owner_names[owner] = part
            rewritten = transform_helpers.replace_first(body, json.dumps(part), json.dumps(owner))
            for section in {item[0] for item in edits}:
                changes = [item[1:] for item in edits if item[0] == section]
                rewritten = transform_helpers.replace_array_region(rewritten, section,
                    lambda array, changes=changes, section=section: _rename_rows(core, array, section, changes))
            parts[owner] = (rewritten, filename)

    pc_cache = dict(source.pc_cache)
    if installs:
        slots = {path.rstrip('/').rsplit('/', 1)[-1] for _, path in installs}
        for config, variant in source.variants.items():
            check()
            selected = core.selected_parts_for_config(source, config)
            edits = []
            for item in core.selected_part_instances(selected):
                part, path, slot = item['part_id'], item['slot_path'], item['slot_id']
                if slot in slots:
                    edits.append(SlotEdit(path, path, slot, slot, part, installs.get((part, path), part), part, part))
            if any(edit.changed for edit in edits):
                pc_cache[variant.pc_path] = patch_config(core.load_context_pc(source, variant.pc_path),
                                                         edits, selected['main_part'], selected['main_part'])

    meshes = {alias: unpack(key)[0] for key, alias in aliases.items()}
    def extend(values):
        return {**values, **{alias: values[mesh] for alias, mesh in meshes.items() if mesh in values}}
    projected = replace(source, objects=extend(source.objects), part_body_index=parts,
                        mesh_pivots=extend(source.mesh_pivots), preview_by_id=extend(source.preview_by_id),
                        mesh_authored_centers=extend(source.mesh_authored_centers),
                        jbeam_positioned_flexbodies=source.jbeam_positioned_flexbodies |
                        {alias for alias, mesh in meshes.items() if mesh in source.jbeam_positioned_flexbodies},
                        selected_parts_cache={}, resolved_positions_cache={}, mesh_roles_cache={},
                        part_array_cache={}, part_mesh_names_cache={}, part_slot_defs_cache={},
                        pc_cache=pc_cache, node_groups_cache={}, selected_node_positions_cache={})
    projected._instance_mesh_sources = meshes
    projected._instance_part_sources = owner_names
    projected._instance_setting_keys = {alias: key for key, alias in aliases.items()}
    return projected, aliases


def project(core, context, conversion, check=lambda: None):
    """Compile fitted rows to logical mesh IDs while sharing their source DAE."""
    from beamxp.island_transforms import project as project_islands
    overrides = conversion.get("instanceTransforms")
    if not overrides or hasattr(context, "_instance_mesh_sources"):
        return project_islands(core, context, conversion, check)
    keys = tuple(sorted(overrides))
    cached = getattr(context, "_instance_transform_projection", None)
    if cached is None or cached[0] != keys:
        cached = keys, _projection(core, context, keys, check)
        context._instance_transform_projection = cached
    projected, aliases = cached[1]
    parts = dict(conversion.get("parts", {}))
    for key, alias in aliases.items():
        base = parts.get(projected._instance_mesh_sources[alias], {})
        parts[alias] = {**base, **overrides[key], "steeringRef": False}
    return project_islands(core, projected, {**conversion, "parts": parts}, check)


def display_instances(context, payload):
    membership = getattr(context, "_island_membership", {})
    if membership:
        targets = {}
        for row in payload["instances"]:
            section = "props" if row["kind"] == "prop" else "flexbodies"
            index = row.get("row_index")
            indices = context._island_source_indices.get((row.get("part"), section), {})
            if index in indices:
                row["row_index"] = indices[index]
            if row["mesh"] in membership:
                parent, key = membership[row["mesh"]]
                row["island_parent"] = context._instance_mesh_sources.get(parent, parent)
                targets[row["mesh"]] = getattr(context, "_instance_setting_keys", {}).get(parent, parent), key
        payload["island_targets"] = targets
    sources = getattr(context, "_instance_mesh_sources", {})
    if sources:
        owners = context._instance_part_sources
        for row in payload["instances"]:
            mesh = row["mesh"]
            if mesh in sources:
                row["configured_mesh"] = mesh
                row["mesh"] = sources[mesh]
                ref = row.get("instance_ref", "")
                if ref.startswith(mesh):
                    row["instance_ref"] = sources[mesh] + ref[len(mesh):]
            if row.get("part") in owners:
                row["part"] = owners[row["part"]]
    # 2026-11-26: Repeated rows can occupy the same slot and source mesh.
    # Use the authored index for picking, including separate stock/converted views.
    refs = {}
    for row in payload["instances"]:
        if "row_index" in row:
            refs.setdefault(row.get("instance_ref"), set()).add((row["kind"], row["row_index"]))
    for row in payload["instances"]:
        ref = row.get("instance_ref")
        if ref and "row_index" in row and len(refs[ref]) > 1:
            section = "props" if row["kind"] == "prop" else "flexbodies"
            row["instance_ref"] = f"{ref}#{section}{row['row_index']}"
    return payload


def retain_mount_choices(core, context, config, hand, pc, index, counterparts):
    """2026-11-26: fillSlots_rec reads the flat slot name before its full path."""
    owners = getattr(context, "_instance_part_sources", {})
    if not owners:
        return pc
    from collections import defaultdict

    selected = core.selected_parts_for_config(context, config)
    by_slot = defaultdict(dict)
    for item in core.selected_part_instances(selected):
        by_slot[item["slot_id"]][item["slot_path"]] = item["part_id"]
    conflicts = {path: part for fits in by_slot.values()
                 if len(set(fits.values())) > 1 and set(fits.values()) & owners.keys()
                 for path, part in fits.items()}
    if not conflicts:
        return pc
    suffix = core.suffix_for_hand(hand)
    answers = dict(pc.get("parts", {}))
    for depth in sorted({path.count("/") for path in conflicts}):
        tree = core.resolve_selected_parts({**pc, "parts": answers}, context.jbeam_texts,
                                           vehicle_id=context.source_vehicle_id, part_body_index=index)
        for item in core.selected_part_instances(tree):
            path = item["slot_path"]
            if path.count("/") != depth:
                continue
            stock = "/".join(slot.removesuffix(suffix) for slot in path.split("/"))
            source = conflicts.get(path) or conflicts.get(stock)
            if source is not None:
                answers.pop(item["slot_id"], None)
                answers[path] = counterparts.get((source, hand), source)
    return {**pc, "parts": answers}
