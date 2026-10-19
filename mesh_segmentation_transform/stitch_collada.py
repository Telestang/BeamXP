"""2026-09-20: Apply cut-boundary subdivisions without mixing corner attributes."""

from __future__ import annotations

from collections import defaultdict
from xml.etree import ElementTree as ET

import numpy as np


def apply_stitches(geometry, namespace, selection, patches, role, instance_index,
                   node_matrix, unit_scale, reverse_winding):
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as sym

    q = lambda name: sym.qname(namespace, name)
    mesh = geometry.find(q("mesh"))
    primitives = mesh.findall(q("triangles"))
    total = sum(int(primitive.get("count", "0")) for primitive in primitives)
    relevant = {(primitive, triangle): patch for (side, instance, primitive, triangle), patch in patches.items()
                if side == role and instance == instance_index}
    if not relevant:
        return total
    sources = {source.get("id"): source for source in mesh.findall(q("source"))}
    vertices = {vertex.get("id"): vertex for vertex in mesh.findall(q("vertices"))}
    values = {}
    appended = defaultdict(list)
    position_cache = {}
    seam_vertices = defaultdict(dict)
    modified_sources = set()
    inverse = np.linalg.inv(node_matrix)

    def source_rows(source_id):
        if source_id not in values:
            source = sources[source_id]
            array = source.find(q("float_array"))
            accessor = source.find(f"{q('technique_common')}/{q('accessor')}")
            if array is None or accessor is None:
                raise ValueError("stitching requires numeric corner attributes")
            stride, offset = int(accessor.get("stride", "1")), int(accessor.get("offset", "0"))
            count = int(accessor.get("count", "0"))
            flat = np.asarray(sym.parse_float_list(array.text), dtype=float)
            values[source_id] = flat[offset:offset + count * stride].reshape(count, stride)
        return values[source_id]

    def append(source_id, data):
        index = len(source_rows(source_id)) + len(appended[source_id])
        appended[source_id].append(data)
        return index

    for primitive, (source_primitive, chosen) in zip(primitives, sorted(
        (index, sorted(triangles)) for index, triangles in selection.items() if triangles
    )):
        inputs = primitive.findall(q("input"))
        stride = max(int(item.get("offset", "0")) for item in inputs) + 1
        rows = np.asarray(sym.parse_int_list(primitive.find(q("p")).text), dtype=int).reshape(-1, 3, stride)
        channels = []
        for item in inputs:
            offset = int(item.get("offset", "0"))
            target = item.get("source").lstrip("#")
            if item.get("semantic") == "VERTEX":
                for child in vertices[target].findall(q("input")):
                    attrs = dict(child.attrib)
                    source_id = attrs["source"].lstrip("#")
                    if attrs["semantic"] == "POSITION":
                        attrs.update(semantic="VERTEX", source=f"#{target}")
                    channels.append((attrs, source_id, offset, child.get("semantic")))
            else:
                channels.append((dict(item.attrib), target, offset, item.get("semantic")))
        result_rows = []
        for triangle, old in zip(chosen, rows):
            patch = relevant.get((source_primitive, triangle))
            if patch is None:
                result_rows.append(np.stack([old[:, offset] for _, _, offset, _ in channels], axis=-1)[None, :, :])
                continue
            original = old[::-1] if reverse_winding else old
            weights = patch.weights[:, ::-1] if reverse_winding else patch.weights
            world = patch.positions[:, ::-1] if reverse_winding else patch.positions
            local = (world / unit_scale) @ inverse[:3, :3].T + inverse[:3, 3]
            emitted = np.empty((*weights.shape[:2], len(channels)), dtype=int)
            for channel, (_attrs, source_id, offset, semantic) in enumerate(channels):
                source = source_rows(source_id)[original[:, offset]]
                interpolated = weights @ source
                if semantic == "POSITION":
                    interpolated[:, :, :3] = local
                elif semantic in {"NORMAL", "TANGENT", "BINORMAL", "TEXTANGENT", "TEXBINORMAL"}:
                    lengths = np.linalg.norm(interpolated[:, :, :3], axis=-1, keepdims=True)
                    interpolated[:, :, :3] /= np.maximum(lengths, 1e-30)
                indices = []
                seams = patch.seam_keys[:, ::-1] if reverse_winding and patch.seam_keys is not None else patch.seam_keys
                for corner, value in enumerate(interpolated.reshape(-1, source.shape[1])):
                    if semantic == "POSITION":
                        weight = weights.reshape(-1, 3)[corner]
                        old_indices = original[:, offset]
                        contributors = [(int(index), float(w)) for index, w in zip(old_indices, weight) if w > 1e-14]
                        if len(contributors) == 1:
                            # 2026-09-21: keep original vertex identity at a moved
                            # corner; emitting a new index tears every incident face.
                            index = contributors[0][0]
                            source_rows(source_id)[index] = value
                            modified_sources.add(source_id)
                        else:
                            key = source_id, tuple(sorted((i, round(w, 14)) for i, w in contributors))
                            if key not in position_cache:
                                position_cache[key] = append(source_id, value)
                            index = position_cache[key]
                        if seams is not None and seams.flat[corner]:
                            seam_vertices[source_id][index] = str(seams.flat[corner])
                    else:
                        index = append(source_id, value)
                    indices.append(index)
                emitted[:, :, channel] = np.asarray(indices).reshape(weights.shape[:2])
            result_rows.append(emitted)
        combined = np.concatenate(result_rows)
        total += len(combined) - len(rows)
        for item in inputs:
            primitive.remove(item)
        for offset, (attrs, _source, _old_offset, _semantic) in enumerate(channels):
            attrs["offset"] = str(offset)
            primitive.insert(offset, ET.Element(q("input"), attrs))
        primitive.set("count", str(len(combined)))
        primitive.find(q("p")).text = " ".join(str(int(value)) for value in combined.flat)
    # 2026-09-20: COLLADA has one vertices container per mesh. Expand its
    # bundled attributes on every primitive before retaining POSITION alone.
    for vertex in vertices.values():
        for item in list(vertex):
            if item.tag == q("input") and item.get("semantic") != "POSITION":
                vertex.remove(item)
    for source_id in set(appended) | modified_sources:
        extra = appended[source_id]
        source = sources[source_id]
        rows = np.concatenate((values[source_id], extra)) if extra else values[source_id]
        array = source.find(q("float_array"))
        accessor = source.find(f"{q('technique_common')}/{q('accessor')}")
        array.set("count", str(rows.size))
        array.text = " ".join(f"{value:.12g}" for value in rows.flat)
        accessor.set("count", str(len(rows)))
        accessor.set("offset", "0")
    if seam_vertices:
        technique = ET.SubElement(ET.SubElement(mesh, q("extra")), q("technique"), {"profile": "BEAMXP_STITCH"})
        for source_id, entries in seam_vertices.items():
            group = ET.SubElement(technique, q("vertex_groups"), {"source": f"#{source_id}"})
            for index, key in sorted(entries.items()):
                ET.SubElement(group, q("v"), {"index": str(index), "anchor": key})
    return total


def weld_stitched_geometry(geometry, pieces, namespace):
    """2026-09-21: Join approved seam indices after pieces share a POSITION pool."""
    q = lambda name: f"{{{namespace}}}{name}" if namespace else name
    marker_path = f"{q('mesh')}/{q('extra')}/{q('technique')}[@profile='BEAMXP_STITCH']"
    if not any(piece.find(marker_path) is not None for piece in pieces):
        return
    anchors = {}
    joins = []
    base = 0
    for piece in pieces:
        mesh = piece.find(q("mesh"))
        position = mesh.find(f"{q('vertices')}/{q('input')}[@semantic='POSITION']")
        source_id = position.get("source").lstrip("#")
        source = next(source for source in mesh.findall(q("source")) if source.get("id") == source_id)
        accessor = source.find(f"{q('technique_common')}/{q('accessor')}")
        for technique in mesh.findall(f"{q('extra')}/{q('technique')}[@profile='BEAMXP_STITCH']"):
            for group in technique.findall(q("vertex_groups")):
                if group.get("source") != f"#{source_id}":
                    continue
                for vertex in group.findall(q("v")):
                    index = base + int(vertex.get("index"))
                    key = vertex.get("anchor")
                    canonical = anchors.setdefault(key, index)
                    if canonical != index:
                        joins.append((index, canonical))
        base += int(accessor.get("count"))
    # 2026-09-21: these indices describe the pre-merge pools. Consume the
    # provenance so it cannot be applied again after compaction.
    output_mesh = geometry.find(q("mesh"))
    for extra in output_mesh.findall(q("extra")):
        for technique in extra.findall(q("technique")):
            if technique.get("profile") == "BEAMXP_STITCH":
                extra.remove(technique)
        if not len(extra):
            output_mesh.remove(extra)
    if not joins:
        return
    mesh = geometry.find(q("mesh"))
    vertices = mesh.find(q("vertices"))
    if len(vertices.findall(q("input"))) != 1:
        raise ValueError("stitch welding requires independent corner attributes")
    source_id = vertices.find(q("input")).get("source").lstrip("#")
    source = next(source for source in mesh.findall(q("source")) if source.get("id") == source_id)
    accessor = source.find(f"{q('technique_common')}/{q('accessor')}")
    array = source.find(q("float_array"))
    stride = int(accessor.get("stride", "1"))
    offset = int(accessor.get("offset", "0"))
    count = int(accessor.get("count"))
    values = np.fromstring(array.text, sep=" ")[offset:offset + count * stride].reshape(count, stride)
    mapping = np.arange(count)
    for index, canonical in joins:
        if not np.allclose(values[index, :3], values[canonical, :3], rtol=1e-9, atol=1e-9):
            raise ValueError("approved stitch anchors disagree after grouping")
        mapping[index] = canonical
    kept, compact = np.unique(mapping, return_inverse=True)
    for primitive in mesh.findall(q("triangles")):
        inputs = primitive.findall(q("input"))
        width = max(int(item.get("offset", "0")) for item in inputs) + 1
        indices = np.fromstring(primitive.find(q("p")).text, sep=" ", dtype=int).reshape(-1, width)
        vertex_input = next(item for item in inputs if item.get("semantic") == "VERTEX")
        vertex_offset = int(vertex_input.get("offset", "0"))
        # 2026-09-21: a shared offset can also address UV/normal data. Give the
        # remapped POSITION index its own column before changing it.
        if any(item is not vertex_input and int(item.get("offset", "0")) == vertex_offset for item in inputs):
            indices = np.column_stack((indices, indices[:, vertex_offset]))
            vertex_offset = width
            vertex_input.set("offset", str(vertex_offset))
        indices[:, vertex_offset] = compact[indices[:, vertex_offset]]
        primitive.find(q("p")).text = " ".join(map(str, indices.flat))
    array.text = " ".join(f"{value:.12g}" for value in values[kept].flat)
    array.set("count", str(len(kept) * stride))
    accessor.set("count", str(len(kept)))
    accessor.set("offset", "0")
