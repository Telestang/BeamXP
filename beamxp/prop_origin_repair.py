"""Explicit, declaration-based repairs for incorrectly authored prop origins."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from beamxp import transform_helpers
from beamxp.core import sjson
from beamxp.core.constants import (
    MODE_MIRROR,
    MODE_MIRROR_STRUCTURAL,
    MODE_REPLACE_SOURCE,
    MODE_SKIP,
    MODE_TRANSLATE,
)
from beamxp.core.dae import dae_unit_scale

NS = transform_helpers.NS
_TAG = "{" + NS["c"] + "}"
_ALLOWED_MODES = {MODE_SKIP, MODE_TRANSLATE, MODE_MIRROR}

# 2026-11-04: Stock Percheron splitter switch, verified against the XML DAE,
# compiled CDAE v31/exporter124, and native GPUMesh capture. Its identity node
# contains vehicle-space vertices and processProps in common/jbeam/sections/
# meshs.lua adds baseTranslationGlobal again. Match the full numeric geometry,
# topology, node matrix, asset unit and declared pivot before correcting it;
# a future fixed/re-authored asset must not inherit this correction.
_KNOWN_SOURCE_REPAIRS = {
    "percheron_shifter_splitter_switch": {
        "pivot": (0.3088, -2.4812, 2.1203),
        "fingerprint": "1df44b45b6701fc4bc4f1f96cf5424efb8e0a9c9b80237ad5783980ec0af0f06",
    },
}


def enabled(conversion, mesh: str) -> bool:
    settings = conversion.get("parts", {}).get(mesh, {})
    return isinstance(settings, dict) and settings.get("propOriginRepair") is True


def _vector(value) -> tuple[float, float, float] | None:
    if not isinstance(value, dict):
        return None
    result = []
    for axis in "xyz":
        number = value.get(axis)
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            return None
        if not math.isfinite(number):
            return None
        result.append(float(number))
    return tuple(result)


def _rows(table):
    if not isinstance(table, list) or not table or not isinstance(table[0], list):
        return
    header = table[0]
    if not all(isinstance(key, str) for key in header):
        return
    options = {}
    for values in table[1:]:
        if isinstance(values, dict):
            options.update(values)
        elif isinstance(values, list):
            row = dict(options)
            for extra in values[len(header):]:
                if isinstance(extra, dict):
                    row.update(extra)
            # 2026-11-04: tableSchema.lua processJbeamTableRow gives authored
            # header cells priority over inline options, including vectors.
            row.update(zip(header, values))
            yield row


def _inventory(context):
    index = context.part_body_index
    cached = getattr(context, "_prop_origin_inventory", None)
    # 2026-11-04: Cache the source inventory until its index is replaced or grows;
    # retaining the object reference also prevents Python id reuse.
    if cached is not None and cached[0] is index and cached[1] == len(index):
        return cached[2]
    props, errors = {}, {}
    flexbodies = set()
    for part_id, (body, filename) in index.items():
        if '"props"' not in body and '"flexbodies"' not in body:
            continue
        for section in ("props", "flexbodies"):
            if f'"{section}"' not in body:
                continue
            array = None
            try:
                array = transform_helpers.extract_named_array(body, section)
                if array is None:
                    masked = transform_helpers.mask_comments_preserve_offsets(body)
                    if re.search(rf'"{section}"\s*:', masked) is None:
                        continue
                    raise ValueError("section is not an array")
                table = sjson.decode(array)
                if (not isinstance(table, list) or not table or not isinstance(table[0], list)
                        or not all(isinstance(key, str) for key in table[0]) or "mesh" not in table[0]):
                    raise ValueError("section has no mesh header")
            except (ValueError, TypeError) as exc:
                # 2026-11-04: Origin eligibility reads visual arrays only; bad
                # unrelated nodes/beams must not break the mesh table. If a visual
                # array is unreadable, conservatively reject mesh names it mentions.
                for quoted in re.findall(r'"(?:[^"\\]|\\.)*"', array or body):
                    try:
                        candidate = sjson.decode("[" + quoted + "]")[0]
                    except ValueError:
                        continue
                    if candidate in context.objects:
                        errors[candidate] = f"Cannot read {section} in {part_id} ({filename}): {exc}"
                continue
            for row in _rows(table):
                mesh = row.get("mesh")
                if not isinstance(mesh, str) or not mesh:
                    continue
                if section == "props":
                    props.setdefault(mesh, set()).add(_vector(row.get("baseTranslationGlobal")))
                else:
                    flexbodies.add(mesh)
    eligible = {
        mesh: next(iter(pivots))
        for mesh, pivots in props.items()
        if len(pivots) == 1 and None not in pivots and mesh not in flexbodies and mesh not in errors
    }
    context._prop_origin_inventory = (index, len(index), eligible)
    context._prop_origin_diagnostics = errors
    return eligible


def declared_pivot(core, context, mesh: str, config_name=None) -> tuple[float, float, float] | None:
    """Return an unambiguous explicit pivot shared by every declaration."""
    # 2026-11-04: Conversion settings apply to every config, including inactive
    # parts. A selected config therefore cannot make an ambiguous mesh eligible.
    return _inventory(context).get(mesh)


def _source_fingerprint(root, node_id, pivot):
    nodes = [node for node in root.findall(".//c:node", NS) if node.get("id") == node_id]
    if len(nodes) != 1:
        return None
    node = nodes[0]
    parents = {child: parent for parent in root.iter() for child in parent}
    if (parents[node].tag != _TAG + "visual_scene" or node.find(".//c:node", NS) is not None
            or node.find(".//c:instance_node", NS) is not None
            or node.find(".//c:instance_controller", NS) is not None):
        return None
    transforms = [child for child in node if child.tag.rsplit("}", 1)[-1] in {
        "matrix", "translate", "rotate", "scale", "lookat", "skew",
    }]
    if len(transforms) != 1 or transforms[0].tag != _TAG + "matrix":
        return None

    def number(value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("nonfinite source geometry")
        return (0.0 if value == 0 else value).hex()

    def geometry_signature(geometry):
        ids = {item.get("id"): str(index) for index, item in enumerate(geometry.iter()) if item.get("id")}

        def element_signature(element):
            tag = element.tag.rsplit("}", 1)[-1]
            attrs = {}
            for key, value in element.attrib.items():
                if key == "name":
                    # Accessor parameter names carry coordinate semantics.
                    if tag == "param":
                        attrs[key] = value
                elif key == "id":
                    attrs[key] = ids[value]
                elif value.startswith("#") and value[1:] in ids:
                    attrs[key] = "#" + ids[value[1:]]
                else:
                    attrs[key] = value
            words = (element.text or "").split()
            if tag == "float_array":
                text = [number(value) for value in words]
            elif tag in {"p", "vcount"}:
                text = [int(value) for value in words]
            else:
                text = " ".join(words)
            return tag, attrs, text, [element_signature(child) for child in element]

        return element_signature(geometry)

    try:
        matrix = transform_helpers.parse_matrix(transforms[0].text or "")
        unit_element = root.find("c:asset/c:unit", NS)
        unit = float(unit_element.get("meter", "1")) if unit_element is not None else 1.0
        if unit <= 0 or not math.isfinite(unit):
            return None
        geometries = {geometry.get("id"): geometry for geometry in root.findall("c:library_geometries/c:geometry", NS)}
        instances = node.findall("c:instance_geometry", NS)
        if not instances:
            return None
        signatures = []
        for instance in instances:
            url = instance.get("url", "")
            if not url.startswith("#") or url[1:] not in geometries:
                return None
            signatures.append(geometry_signature(geometries[url[1:]]))
        data = {
            "unit": number(unit),
            "matrix": [number(value) for row in matrix for value in row],
            "pivot": [number(value) for value in pivot],
            "geometry": signatures,
        }
    except (TypeError, ValueError, KeyError):
        return None
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def automatic_repairs(core, context) -> dict[str, tuple[float, float, float]]:
    """Recognize verified broken source versions without changing user settings."""
    shortlisted = {
        mesh: obj for mesh, obj in context.objects.items()
        if getattr(obj, "id", None) in _KNOWN_SOURCE_REPAIRS
    }
    if not shortlisted:
        return {}
    candidates = {}
    inventory = _inventory(context)
    for mesh, obj in shortlisted.items():
        pivot = inventory.get(mesh)
        node_id = obj.id
        known = _KNOWN_SOURCE_REPAIRS[node_id]
        if pivot != known["pivot"] or not obj.dae_path:
            continue
        archive = Path(obj.dae_source_zip or context.source_zip)
        try:
            stat = archive.stat()
        except OSError:
            continue
        identity = (str(archive.resolve()), stat.st_size, stat.st_mtime_ns, obj.dae_path)
        candidates[mesh] = (identity, node_id, pivot, known["fingerprint"])
    key = tuple(sorted(candidates.items()))
    cached = getattr(context, "_prop_origin_automatic_repairs", None)
    if cached is not None and cached[0] == key:
        return dict(cached[1])
    parsed, result = {}, {}
    for mesh, (identity, node_id, pivot, expected) in candidates.items():
        if identity not in parsed:
            try:
                parsed[identity] = core.parse_dae(Path(identity[0]), identity[3]).getroot()
            except (OSError, ValueError, KeyError, ET.ParseError):
                parsed[identity] = None
        root = parsed[identity]
        if root is not None and _source_fingerprint(root, node_id, pivot) == expected:
            result[mesh] = pivot
    context._prop_origin_automatic_repairs = key, result
    return dict(result)


def repairs(core, context, conversion) -> dict[str, tuple[float, float, float]]:
    result = automatic_repairs(core, context)
    selected = set(result) | {mesh for mesh in conversion.get("parts", {}) if enabled(conversion, mesh)}
    for mesh in sorted(selected):
        settings = conversion.get("parts", {}).get(mesh, {})
        settings = settings if isinstance(settings, dict) else {}
        if settings.get("mode", MODE_SKIP) not in _ALLOWED_MODES:
            raise ValueError(f"Mesh {mesh} supports Skip, Move or Mirror.")
        if mesh not in context.objects:
            raise ValueError(f"Cannot place {mesh}: source mesh is unavailable.")
        for other, other_settings in conversion.get("parts", {}).items():
            if (other != mesh and isinstance(other_settings, dict)
                    and other_settings.get("mode") in {MODE_MIRROR_STRUCTURAL, MODE_REPLACE_SOURCE}
                    and other_settings.get("mirrorSource") == mesh):
                raise ValueError(
                    f"Mesh {mesh} cannot supply {other}'s Swap Mesh or Replace Source."
                )
        pivot = declared_pivot(core, context, mesh)
        if pivot is None:
            diagnostic = getattr(context, "_prop_origin_diagnostics", {}).get(mesh)
            if diagnostic:
                raise ValueError(f"Cannot place {mesh}: {diagnostic}")
            raise ValueError(
                f"Cannot place {mesh}: requires a prop-only mesh with one explicit, "
                "finite numeric baseTranslationGlobal shared by all declarations."
            )
        result[mesh] = pivot
    return result


def _clone_geometry(geometry, used_ids):
    clone = copy.deepcopy(geometry)
    remap = {}
    for element in clone.iter():
        original = element.get("id")
        if original is None:
            continue
        candidate = original + "__beamxp_origin"
        serial = 2
        while candidate in used_ids:
            candidate = original + f"__beamxp_origin_{serial}"
            serial += 1
        used_ids.add(candidate)
        remap[original] = candidate
    for element in clone.iter():
        if element.get("id") in remap:
            element.set("id", remap[element.get("id")])
        for attr, value in tuple(element.attrib.items()):
            if value.startswith("#") and value[1:] in remap:
                element.set(attr, "#" + remap[value[1:]])
    return clone


def _shift_geometry(geometry, delta):
    mesh = geometry.find("c:mesh", NS)
    if mesh is None:
        raise ValueError("Mesh placement requires mesh geometry.")
    positions = {
        item.get("source", "")[1:]
        for item in mesh.findall("c:vertices/c:input", NS)
        if item.get("semantic") == "POSITION" and item.get("source", "").startswith("#")
    }
    if not positions:
        raise ValueError("Mesh placement could not find geometry POSITION sources.")
    sources = {source.get("id"): source for source in mesh.findall("c:source", NS)}
    for source_id in positions:
        source = sources.get(source_id)
        if source is None:
            raise ValueError("Mesh placement could not resolve a geometry POSITION source.")
        accessor = source.find("c:technique_common/c:accessor", NS)
        if accessor is None:
            raise ValueError("Mesh placement requires a POSITION accessor.")
        arrays = {item.get("id"): item for item in source.findall("c:float_array", NS)}
        array = arrays.get(accessor.get("source", "").removeprefix("#"))
        if array is None:
            raise ValueError("Mesh placement could not resolve a POSITION array.")
        try:
            values = [float(value) for value in (array.text or "").split()]
            stride = int(accessor.get("stride", "1"))
            offset = int(accessor.get("offset", "0"))
            count = int(accessor.get("count", "0"))
            names = [item.get("name", "").upper() for item in accessor.findall("c:param", NS)]
            axes = [names.index(axis) for axis in "XYZ"]
        except (TypeError, ValueError) as exc:
            raise ValueError("Mesh placement requires numeric XYZ geometry positions.") from exc
        if (count <= 0 or offset < 0 or stride <= max(axes)
                or offset + (count - 1) * stride + max(axes) >= len(values)
                or not all(math.isfinite(value) for value in values)):
            raise ValueError("Mesh placement encountered an invalid POSITION array.")
        for index in range(count):
            for axis, slot in enumerate(axes):
                values[offset + index * stride + slot] += delta[axis]
        array.text = " ".join(format(value, ".17g") for value in values)


def normalize_tree(root: ET.Element, mesh_node_id: str, pivot) -> tuple[float, float, float]:
    """Give a prop its declared origin while retaining its authored world surface."""
    nodes = [node for node in root.findall(".//c:node", NS) if node.get("id") == mesh_node_id]
    if len(nodes) != 1:
        raise ValueError(f"Cannot place {mesh_node_id}: requires one matching DAE node.")
    node = nodes[0]
    parents = {child: parent for parent in root.iter() for child in parent}
    if (parents[node].tag != _TAG + "visual_scene" or node.find(".//c:node", NS) is not None
            or node.find(".//c:instance_node", NS) is not None
            or node.find(".//c:instance_controller", NS) is not None):
        raise ValueError(f"Cannot place {mesh_node_id}: hierarchical or skinned nodes are unsupported.")
    transforms = [child for child in node if child.tag.rsplit("}", 1)[-1] in {
        "matrix", "translate", "rotate", "scale", "lookat", "skew",
    }]
    if len(transforms) > 1 or (transforms and transforms[0].tag != _TAG + "matrix"):
        raise ValueError(f"Cannot place {mesh_node_id}: requires a single matrix transform.")
    matrix_element = transforms[0] if transforms else None
    try:
        matrix = np.asarray(transform_helpers.parse_matrix(matrix_element.text or ""), dtype=float) if transforms else np.eye(4)
        unit = dae_unit_scale(root)
        target = np.asarray(pivot, dtype=float) / unit
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Cannot place {mesh_node_id}: invalid origin or DAE matrix.") from exc
    if (target.shape != (3,) or not np.all(np.isfinite(target)) or not math.isfinite(unit)
            or not np.all(np.isfinite(matrix)) or not np.allclose(matrix[3], [0, 0, 0, 1])):
        raise ValueError(f"Cannot place {mesh_node_id}: invalid origin or DAE matrix.")
    try:
        delta = np.linalg.solve(matrix[:3, :3], matrix[:3, 3] - target)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"Cannot place {mesh_node_id}: singular DAE matrix.") from exc
    if not np.all(np.isfinite(delta)):
        raise ValueError(f"Cannot place {mesh_node_id}: invalid DAE matrix.")
    library = root.find("c:library_geometries", NS)
    instances = node.findall("c:instance_geometry", NS)
    if library is None or not instances:
        raise ValueError(f"Cannot place {mesh_node_id}: requires direct geometry instances.")
    geometries = {geometry.get("id"): geometry for geometry in library.findall("c:geometry", NS)}
    used_ids = {element.get("id") for element in root.iter() if element.get("id")}
    clones = {}
    for instance in instances:
        source_id = instance.get("url", "").removeprefix("#")
        if source_id not in geometries or not instance.get("url", "").startswith("#"):
            raise ValueError(f"Cannot place {mesh_node_id}: unresolved geometry instance.")
        if source_id not in clones:
            clone = _clone_geometry(geometries[source_id], used_ids)
            _shift_geometry(clone, delta)
            clones[source_id] = clone
    # 2026-11-04: common/jbeam/sections/meshs.lua processProps passes explicit
    # baseTranslationGlobal to setBaseTranslationGlobal; it overrides the DAE
    # origin, not the vertex positions. Recenter art around that declared pivot.
    for instance in instances:
        instance.set("url", "#" + clones[instance.get("url")[1:]].get("id"))
    library.extend(clones.values())
    matrix[:3, 3] = target
    if matrix_element is None:
        matrix_element = ET.Element(_TAG + "matrix", {"sid": "transform"})
        node.insert(0, matrix_element)
    matrix_element.text = " ".join(format(value, ".17g") for value in matrix.ravel())
    # 2026-11-04: Native Percheron GPUMesh capture and mesh_preview.derotated_matrix
    # agree: prop art retains DAE axis scales but discards authored node rotation.
    shift = np.linalg.norm(matrix[:3, :3], axis=0) * delta * unit
    return tuple(float(value) for value in shift)


def preview_shifts(core, context, origin_repairs) -> dict[str, tuple[float, float, float]]:
    if not origin_repairs:
        return {}
    sources = {}
    for mesh, pivot in sorted(origin_repairs.items()):
        obj = context.objects[mesh]
        archive = Path(obj.dae_source_zip or context.source_zip)
        stat = archive.stat()
        identity = (str(archive.resolve()), stat.st_size, stat.st_mtime_ns, obj.dae_path)
        sources[mesh] = (identity, obj.id, tuple(pivot))
    key = tuple(sources.items())
    cached = getattr(context, "_prop_origin_preview_shifts", None)
    if cached is not None and cached[0] == key:
        return dict(cached[1])
    trees = {}
    normalized = {}
    shifts = {}
    for mesh, (identity, node_id, pivot) in sources.items():
        node_key = (identity, node_id)
        if node_key in normalized:
            old_pivot, shift = normalized[node_key]
            if old_pivot != pivot:
                raise ValueError(f"Cannot place {mesh}: aliases declare conflicting pivots.")
        else:
            if identity not in trees:
                # 2026-11-04: Even a caller-provided cached parser must never have
                # its source tree changed by a preview repair.
                trees[identity] = copy.deepcopy(core.parse_dae(Path(identity[0]), identity[3]).getroot())
            shift = normalize_tree(trees[identity], node_id, pivot)
            normalized[node_key] = (pivot, shift)
        shifts[mesh] = shift
    context._prop_origin_preview_shifts = (key, shifts)
    return dict(shifts)
