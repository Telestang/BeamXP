"""2026-11-05: Exact source geometry for a privately resolved optional fitment."""
from __future__ import annotations

import copy
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, fields
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

import numpy as np

from beamxp import mesh_preview, prop_origin_repair
from beamxp.core import sjson

from .recommendation_geometry import NS, _appearance_faces
from .triggers_workflow import TriggersWorkflowMixin

_VARIABLE = re.compile(r"\$[A-Za-z0-9_][A-Za-z0-9_.]*")


@dataclass(frozen=True)
class ResolvedFitment:
    context: object
    config_name: str
    meshes: frozenset[str]
    boxes: tuple[dict, ...]
    instances: tuple[dict, ...]
    unresolved: dict[str, str]


def _scope_key(texts, variables, cache):
    dependencies = cache.setdefault("dependencies", {})
    names, dynamic = set(), False
    for text in texts:
        if text not in dependencies:
            dependencies[text] = frozenset(_VARIABLE.findall(text)), "$." in text
        found, concatenates = dependencies[text]
        names.update(found)
        dynamic |= concatenates
    if dynamic:
        needed = variables.keys()
    else:
        needed = names & variables.keys()
        for name in names - variables.keys():
            needed.update(value for value in variables if value.startswith(name + ".") or name.startswith(value + "."))
    return tuple(sorted((name, repr(variables[name])) for name in needed))


def _resolved_array(core, array, variables, cache):
    arrays = cache.setdefault("arrays", {})
    key = array, _scope_key((array,), variables, cache)
    if key in arrays:
        return arrays[key]
    entries = sjson.decode(array)
    if not isinstance(entries, list) or not entries or not isinstance(entries[0], list):
        return "[]"
    header, options = entries[0], {}
    result = [header]
    # 2026-11-05: tableSchema.lua/processJbeamTableRow copies localOptions,
    # merges inline options, then writes the header cells. Raw active-row
    # iteration alone loses modifier-scoped nodeMove/pos/rot/scale values.
    for entry in entries[1:]:
        if isinstance(entry, dict):
            options.update(entry)
        elif isinstance(entry, list):
            effective = dict(options)
            for value in entry[len(header):]:
                if isinstance(value, dict):
                    effective.update(value)
                    break
            values = entry[:len(header)]
            effective.update(zip(header, values))
            values += [effective.get(key) for key in header[len(values):]]
            result.append([*values, effective])
    encoded = json.dumps(result)
    arrays[key] = core.resolve_jbeam_row_strings(core.drop_disabled_rows(encoded, variables), variables)
    return arrays[key]


def _part_array(core, context, part, section, cache):
    arrays = cache.setdefault("source_arrays", {})
    found = core.part_body_for_context(context, part)
    key = found, section
    if key not in arrays:
        arrays[key] = core.part_named_array_for_context(context, part, section)
    return arrays[key]


def _source_nodes_and_groups(core, context, selected, cache):
    nodes, groups = {}, set()
    parts = cache.setdefault("nodes", {})
    for instance in core.selected_part_instances(selected):
        part = str(instance.get("part_id") or "")
        options = core.part_instance_options(instance)
        variables = core.part_instance_variable_scope(selected, instance)
        sources = tuple(_part_array(core, context, part, section, cache) or ""
                        for section in ("nodes", "pressureWheels", "hubWheels", "wheels"))
        key = sources, options, _scope_key((*sources, *options), variables, cache)
        if key in parts:
            part_nodes, part_groups = parts[key]
            nodes.update(part_nodes)
            groups.update(part_groups)
            continue
        part_nodes, part_groups = {}, set()
        source = sources[0]
        if source:
            array = _resolved_array(core, source, variables, cache)
            for node, point, row in core.iter_node_rows(array, variables):
                if not _unresolved_placement(core, row, options, variables):
                    part_nodes[node] = core.pos_after_node_transforms(row, point, options, variables)
                    values = sjson.decode(row)
                    names = core.jbeam_group_names(values[-1].get("group"))
                    part_groups.update(name for name in names if "$" not in name)
        for source in sources[1:]:
            if source:
                part_groups.update(name for name in core.wheel_group_names(_resolved_array(core, source, variables, cache))
                                   if "$" not in name)
        parts[key] = part_nodes, part_groups
        nodes.update(part_nodes)
        groups.update(part_groups)
    return nodes, groups


def _unresolved_placement(core, row, options, variables):
    values = sjson.decode(row)
    fields = values[-1] if values and isinstance(values[-1], dict) else {}
    spatial = {"pos", "rot", "scale", "baseRotation", "baseRotationGlobal", "baseTranslation",
               "baseTranslationGlobal", "baseTranslationGlobalElastic", "baseTranslationGlobalRigid",
               "rotation", "translation", "translationOffset", "offset", "multiplier", "min", "max"}
    transforms = {}
    for inherited in [*(sjson.decode(core.resolve_jbeam_row_strings(text, variables)) for text in options), fields]:
        for key, value in inherited.items():
            if core.node_transform_kind(key) is None:
                continue
            if isinstance(value, dict):
                transforms.setdefault(key, {}).update(value)
            else:
                transforms.pop(key, None)
    return (any("$" in json.dumps(value) for key, value in fields.items() if key in spatial)
            or "$" in json.dumps(transforms))


def _file_stamp(path):
    try:
        stat = path.stat()
        return str(path), stat.st_mtime_ns, stat.st_size
    except OSError:
        return str(path), None, None


def _raw_dae(core, context, obj, source_stamp):
    source = obj.dae_source_zip or context.source_zip
    key = source_stamp, obj.dae_path
    cache = getattr(context, "_recommendation_fitment_raw", None)
    if cache is None:
        cache = context._recommendation_fitment_raw = {}
    if key in cache:
        return cache[key]
    root = core.parse_dae(source, obj.dae_path).getroot()
    # 2026-11-05: Bounds need source vertices only. Keep source sections lazy;
    # optional fitments must not decode UVs/triangles for the whole vehicle.
    geometries = {geometry.get("id"): {"element": geometry}
                  for geometry in root.findall("c:library_geometries/c:geometry", NS)}
    material_names = {material.get("id"): material.get("name") or material.get("id", "")
                      for material in root.findall("c:library_materials/c:material", NS)}
    nodes = {}

    def walk(node, parent):
        world = parent @ mesh_preview._node_local_matrix(node)
        entries = []
        for child in node:
            if child.tag == f"{{{NS['c']}}}instance_geometry":
                geometry_id = child.get("url", "").lstrip("#")
                if geometry_id not in geometries:
                    continue
                bindings = {}
                for material in child.findall(".//c:instance_material", NS):
                    target = material.get("target", "").lstrip("#")
                    bindings[material.get("symbol", "")] = material_names.get(target, target)
                entries.append((world, geometry_id, bindings))
            elif child.tag == f"{{{NS['c']}}}node":
                entries.extend(walk(child, world))
        for alias in core.dae_node_aliases(node):
            nodes.setdefault(alias, (world, tuple(entries)))
        return entries

    unit = core.dae_unit_scale(root)
    scene = root.find("c:library_visual_scenes/c:visual_scene", NS)
    if scene is not None:
        for node in scene.findall("c:node", NS):
            walk(node, np.diag([unit, unit, unit, 1.0]))
    cache[key] = nodes, geometries
    return cache[key]


def _placed_geometry(core, context, mesh, obj, world, kind, overrides, source_stamp):
    placed_cache = getattr(context, "_recommendation_fitment_placed", None)
    if placed_cache is None:
        placed_cache = context._recommendation_fitment_placed = {}
    key = (source_stamp, obj.dae_path, obj.id, kind, tuple(world.reshape(-1)),
           core.flexbody_row_needs_node_translation(context, mesh), tuple(sorted(overrides.items())))
    if key in placed_cache:
        return placed_cache[key]
    nodes, geometries = _raw_dae(core, context, obj, source_stamp)
    found = next((nodes[name] for name in core.preview_node_names(obj) if name in nodes), None)
    if found is None:
        return None
    own, entries = found
    if kind == "prop":
        # 2026-11-05: meshs.lua/processProps supplies the resolved rest rotation.
        # Match mesh_preview.build_scene: discard authored node rotation while
        # preserving its translation/scale and every child node's relative pose.
        rebase = mesh_preview.derotated_matrix(own) @ np.linalg.inv(own)
    else:
        rebase = np.eye(4)
        if not core.flexbody_row_needs_node_translation(context, mesh):
            rebase[:3, 3] = -own[:3, 3]
    chunks, placed_entries, materials = [], [], set()
    for node_matrix, geometry_id, bindings in entries:
        source_geometry = geometries[geometry_id]
        mesh = source_geometry["element"].find("c:mesh", NS)
        if "has_faces" not in source_geometry:
            source_geometry["has_faces"] = mesh is not None and any(
                primitive.tag.rsplit("}", 1)[-1] in {"triangles", "polylist", "polygons"}
                and any((indices.text or "").strip() for indices in primitive.findall("c:p", NS)) for primitive in mesh)
        if not source_geometry["has_faces"]:
            continue
        if "points" not in source_geometry:
            source_geometry["points"] = np.asarray(core.geometry_position_points(source_geometry["element"]), dtype=float).reshape((-1, 3))
        points = source_geometry["points"]
        if not points.size:
            continue
        # 2026-11-05: meshs.lua/processProps/processFlexbodies applies each
        # materialOverride to this instance. Keep the effective bindings in
        # its cache key and surface evidence, even when its pose is unchanged.
        bindings = {symbol: overrides.get(material, material) for symbol, material in bindings.items()}
        bindings.update({primitive.get("material"): overrides[primitive.get("material")]
                         for primitive in mesh if primitive.get("material") in overrides
                         and primitive.get("material") not in bindings})
        matrix = world @ rebase @ node_matrix
        placed = points @ matrix[:3, :3].T + matrix[:3, 3]
        if not np.isfinite(placed).all():
            return None
        chunks.append(placed)
        placed_entries.append((matrix, source_geometry, bindings))
        if mesh is not None:
            materials.update(bindings.get(symbol, symbol) for primitive in mesh
                             if (symbol := primitive.get("material")))
    if not chunks:
        return None
    points = np.concatenate(chunks)
    item = {"points": points, "materials": tuple(sorted(materials)), "bounds": (points.min(axis=0), points.max(axis=0)),
            "_fitment_entries": placed_entries}
    low, high = item["bounds"]
    item["_fitment_preview"] = {"center": ((low + high) * .5).tolist(), "bounds": [low.tolist(), high.tolist()],
                                "materials": item["materials"],
                                "sample_points": points[::max(1, len(points) // 600)][:600].tolist()}
    placed_cache[key] = item
    return item


def _geometry_provider(core, items, ids, *, appearance=False):
    result = {}
    for mesh in ids:
        item = items.get(mesh)
        if item is None:
            continue
        triangles, faces, appearance_known = [], [], True
        for matrix, source, bindings in item["_fitment_entries"]:
            if "triangles" not in item:
                if "triangles" not in source:
                    source["triangles"] = np.asarray(core.transform_helpers.geometry_surface_triangles(source["element"]), dtype=float).reshape((-1, 3, 3))
                triangles.append(source["triangles"] @ matrix[:3, :3].T + matrix[:3, 3])
            if appearance and "appearance" not in item:
                if "appearance" not in source:
                    source["appearance"] = _appearance_faces(source["element"])
                if source["appearance"] is None:
                    appearance_known = False
                else:
                    for xyz, uv, symbol in source["appearance"]:
                        faces.append((xyz @ matrix[:3, :3].T + matrix[:3, 3], uv, bindings.get(symbol, symbol)))
        if "triangles" not in item:
            item["triangles"] = np.concatenate(triangles) if triangles else np.empty((0, 3, 3))
        if appearance and "appearance" not in item:
            item["appearance"] = faces if appearance_known else None
        result[mesh] = item
    return result


def _part_geometry(core, context, arrays, options, variables, nodes, groups, origin_shifts, stamps, cache):
    specs_cache = cache.setdefault("mesh_rows", {})
    specs, refs, bound_groups, objects = [], set(), set(), []
    for kind, array in arrays:
        if (kind, array) not in specs_cache:
            entries = []
            for row in core.iter_resolved_rows(array, variables):
                mesh = core.flexbody_row_mesh(row) if kind == "flex" else core.prop_row_mesh(row)
                if not mesh or mesh in {"SPOTLIGHT", "POINTLIGHT"}:
                    continue
                values = sjson.decode(row)
                fields = values[-1] if isinstance(values[-1], dict) else {}
                frame = tuple(str(fields.get(key) or "") for key in ("idRef:", "idX:", "idY:")) if kind == "prop" else ()
                bound = core.jbeam_group_names(fields.get("[group]:")) if kind == "flex" else ()
                entries.append((kind, row, mesh, fields, frame, bound))
            specs_cache[kind, array] = tuple(entries)
        specs.extend(specs_cache[kind, array])
    if not specs:
        return (), {}
    for kind, _row, mesh, _fields, frame, bound in specs:
        refs.update(frame)
        bound_groups.update(bound)
        obj = context.objects.get(mesh)
        source = (obj.dae_source_zip or context.source_zip) if obj is not None else None
        objects.append((mesh, obj, stamps.get(source), context.mesh_pivots.get(mesh),
                        tuple(origin_shifts.get(mesh, ())), core.flexbody_row_needs_node_translation(context, mesh)))
    # 2026-11-05: A part's geometry depends on its effective source rows,
    # inherited operations, actually referenced node frames and bound groups.
    # Other fitted parts/config names cannot change this cached contribution.
    # Include material rows, source stamps and origin shifts without rounding.
    key = (tuple(arrays), options, _scope_key((*options, *(array for _kind, array in arrays)), variables, cache),
           tuple((node, nodes.get(node)) for node in sorted(refs)), tuple(sorted(groups & bound_groups)), tuple(objects))
    contributions = cache.setdefault("geometry", {})
    if key in contributions:
        return contributions[key]
    records, unresolved = [], {}
    for kind, row, mesh, fields, _frame, _bound in specs:
        obj = context.objects.get(mesh)
        if obj is None or not obj.dae_path:
            unresolved[mesh] = "enabled source row has no indexed geometry"
            continue
        if _unresolved_placement(core, row, options, variables):
            unresolved[mesh] = "source placement contains an unresolved expression"
            continue
        if kind == "flex":
            if not core.flexbody_row_is_bound(row, groups):
                continue
            world = core.flexbody_row_source_matrix(row, options, variables)
        else:
            if not core.prop_row_nodes_present(row, nodes):
                continue
            rotation, _source = core.prop_rest_rotation_override(row, nodes)
            world = core.prop_row_world_matrix(row, nodes, context.mesh_pivots.get(mesh), options, rotation, variables)
            if world is not None and mesh in origin_shifts:
                # 2026-11-05: Apply the verified correction once in prop space,
                # matching full_vehicle_preview_payload's source placement.
                world = core.multiply_matrix(world, core.translation_matrix(origin_shifts[mesh]))
        world = None if world is None else np.asarray(world, dtype=float)
        if (world is None or world.shape != (4, 4) or not np.isfinite(world).all()
                or core.is_far_placement(tuple(world[:3, 3]))):
            unresolved[mesh] = "enabled row has unresolved or intentionally hidden placement"
            continue
        pairs = fields.get("materialOverride", ())
        pairs = pairs if isinstance(pairs, (list, tuple)) else ()
        if "$" in json.dumps(pairs):
            unresolved[mesh] = "source material binding contains an unresolved expression"
            continue
        overrides = {pair[0]: pair[1] for pair in pairs if isinstance(pair, list) and len(pair) == 2
                     and all(isinstance(value, str) and not value.startswith("$") for value in pair)}
        try:
            geometry = _placed_geometry(core, context, mesh, obj, world, kind, overrides,
                                        stamps[obj.dae_source_zip or context.source_zip])
        except (OSError, ValueError, KeyError, ParseError, BadZipFile, np.linalg.LinAlgError):
            geometry = None
        if geometry is None:
            unresolved[mesh] = "enabled row has no readable placed surface"
            continue
        record = {"mesh": mesh, "kind": kind, "matrix": world.tolist(), "bounds": geometry["_fitment_preview"]["bounds"]}
        signature = kind, tuple(np.round(world, 10).reshape(-1)), tuple(sorted(overrides.items()))
        records.append((record, signature, geometry))
    contributions[key] = tuple(records), unresolved
    return contributions[key]


def _private_context(core, context, witness):
    private = copy.copy(context)
    # 2026-11-05: Context caches are mutable and many facade helpers populate
    # them. Copy every dataclass mapping and reset selection-dependent caches;
    # the user's original selection, preview and saved settings stay untouched.
    for field in fields(context):
        value = getattr(context, field.name)
        if isinstance(value, dict):
            setattr(private, field.name, dict(value))
        elif isinstance(value, set):
            setattr(private, field.name, set(value))
    for name in list(vars(private)):
        if name.startswith(("_recommendation_", "_full_", "_authored_", "_inactive_")):
            delattr(private, name)
    config = f"__beamxp_fitment_{witness.id}"
    pc_path = config + ".pc"
    private.variants = {config: core.VariantInfo(config, pc_path, None, config)}
    private.pc_cache = {pc_path: copy.deepcopy(witness.pc)}
    private.selected_parts_cache = {config: copy.deepcopy(witness.selected)}
    private.selected_node_positions_cache = {}
    private.resolved_positions_cache = {}
    private.mesh_roles_cache = {}
    private.node_groups_cache = {}
    private.variant_hands_cache = {}
    private.variant_dependent_meshes = set()
    private.preview_by_id = {}
    private._recommendation_geometry = {}
    private._recommendation_geometry_provider = lambda ids, *, appearance=False: _geometry_provider(
        core, private._recommendation_geometry, ids, appearance=appearance)
    private._recommendation_fitment_source = True
    # 2026-11-05: This index describes every source mirror declaration and is
    # selection-independent. Rebind its identity guard to the private map;
    # per-selection authored caches remain discarded above.
    private._authored_mirror_row_index = (private.part_body_index, len(private.part_body_index),
                                         core.authored_mirror_rows(context))
    assembly_key = id(context.part_body_index), len(context.part_body_index)
    assembly_inputs = getattr(context, "_optional_recommendation_assembly_inputs", None)
    if assembly_inputs is None or assembly_inputs[0] != assembly_key:
        assembly_inputs = context._optional_recommendation_assembly_inputs = (assembly_key, {})
    private._recommendation_assembly_inputs = assembly_inputs[1]
    return private, config


def fitment_context(core, context, witness):
    """Resolve a witness without any conversion recipe, build or texture work."""
    sources = {obj.dae_source_zip or context.source_zip for obj in context.objects.values()}
    stamps = {path: _file_stamp(path) for path in sources}
    stamp = (id(context.objects), id(context.part_body_index),
             tuple(sorted(stamps.values())), str(witness.id), tuple(sorted(witness.targets)))
    cache = getattr(context, "_recommendation_fitment_contexts", None)
    if cache is None:
        cache = context._recommendation_fitment_contexts = OrderedDict()
    if stamp in cache:
        cache.move_to_end(stamp)
        return cache[stamp]
    private, config = _private_context(core, context, witness)
    selected = private.selected_parts_cache[config]
    sections = getattr(context, "_recommendation_fitment_sections", None)
    if sections is None:
        sections = context._recommendation_fitment_sections = {}
    # 2026-11-05: Repeated fitments share unchanged part instances. Source text,
    # inherited transforms and every referenced (including dotted) variable
    # key these contributions; a new source pose never reuses another's nodes.
    nodes, groups = _source_nodes_and_groups(core, private, selected, sections)
    private.node_positions = nodes
    private.selected_node_positions_cache[config] = nodes
    repairs = prop_origin_repair.automatic_repairs(core, context)
    origin_shifts = prop_origin_repair.preview_shifts(core, context, repairs)
    instances, by_mesh, unresolved = [], {}, {}
    targets = frozenset(witness.targets)
    for part_instance in core.selected_part_instances(selected):
        part = str(part_instance.get("part_id") or "")
        options = core.part_instance_options(part_instance)
        variables = core.part_instance_variable_scope(selected, part_instance)
        arrays = []
        for kind, section in (("flex", "flexbodies"), ("prop", "props")):
            array = _part_array(core, private, part, section, sections)
            if array:
                arrays.append((kind, _resolved_array(core, array, variables, sections)))
        records, missing = _part_geometry(core, context, arrays, options, variables, nodes, groups, origin_shifts, stamps, sections)
        unresolved.update(missing)
        for record, signature, geometry in records:
            instances.append({**record, "part": part, "slot_path": str(part_instance.get("slot_path") or "/")})
            by_mesh.setdefault(record["mesh"], {})[signature] = geometry
    for mesh, placements in by_mesh.items():
        if mesh in unresolved:
            # 2026-11-05: One resolved instance cannot establish a global pose
            # when another enabled declaration of that mesh remains unknown.
            continue
        if len(placements) != 1:
            private.variant_dependent_meshes.add(mesh)
            unresolved[mesh] = "multiple distinct equipped placements or material bindings require instance-specific recommendations"
            continue
        item = next(iter(placements.values()))
        private.preview_by_id[mesh] = {
            **context.preview_by_id.get(mesh, {}), **item["_fitment_preview"],
        }
        private._recommendation_geometry[mesh] = item
        unresolved.pop(mesh, None)
    for mesh in targets - by_mesh.keys():
        unresolved.setdefault(mesh, "no enabled, bound and renderable row in this fitment")
    boxes = tuple(TriggersWorkflowMixin._collect_trigger_boxes(private, (config,)))
    result = ResolvedFitment(private, config, frozenset(private.preview_by_id), boxes, tuple(instances), unresolved)
    cache[stamp] = result
    # 2026-11-05: Raw source data is shared across all witnesses; retain only a
    # few fully placed contexts so a large optional inventory cannot retain a
    # separate copy of every whole vehicle at once.
    while len(cache) > 4:
        cache.popitem(last=False)
    return result
