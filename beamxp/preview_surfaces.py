"""2026-10-26: COLLADA surface attributes for the in-app texture preview."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Surface:
    source_zip: str
    dae_member: str
    node: str
    symbol: str
    material: str
    first: int
    end: int
    mesh: str


def geometry_attributes(geometry):
    """2026-10-26: Split position/UV seams together; preserve polygon corners."""
    local = lambda element: element.tag.rsplit("}", 1)[-1]
    sources, vertices = {}, {}
    for element in geometry.iter():
        if local(element) == "source":
            array = next((e for e in element if local(e) == "float_array"), None)
            if array is None:
                continue
            accessor = next((e for e in element.iter() if local(e) == "accessor"), None)
            stride = int(accessor.get("stride", "1")) if accessor is not None else 1
            offset = int(accessor.get("offset", "0")) if accessor is not None else 0
            values = np.fromstring(array.text or "", sep=" ")
            count = int(accessor.get("count", str((len(values) - offset) // stride))) if accessor is not None else len(values) // stride
            sources[element.get("id")] = values[offset:offset + count * stride].reshape(-1, stride)
        elif local(element) == "vertices":
            vertices[element.get("id")] = [(e.get("semantic"), e.get("source", "").lstrip("#"), int(e.get("set", "0")))
                                           for e in element if local(e) == "input"]
    positions, triangles, uv_blocks, symbols = [], [], [], []
    base = 0
    for primitive in geometry.iter():
        tag = local(primitive)
        if tag not in {"triangles", "polylist", "polygons"}:
            continue
        inputs = []
        stride = 1
        for entry in primitive:
            if local(entry) != "input":
                continue
            offset = int(entry.get("offset", "0"))
            stride = max(stride, offset + 1)
            source = entry.get("source", "").lstrip("#")
            if entry.get("semantic") == "VERTEX":
                inputs.extend((semantic, ref, offset, uv_set) for semantic, ref, uv_set in vertices.get(source, ()))
            else:
                inputs.append((entry.get("semantic"), source, offset, int(entry.get("set", "0"))))
        position = next((item for item in inputs if item[0] == "POSITION"), None)
        if position is None or position[1] not in sources:
            continue
        chunks = [np.fromstring(p.text or "", sep=" ", dtype=np.int64).reshape(-1, stride)
                  for p in primitive if local(p) == "p"]
        if not chunks:
            continue
        rows = np.vstack(chunks)
        if tag == "triangles":
            corners = rows.reshape(-1, 3, stride)
        else:
            vcount = next((e for e in primitive if local(e) == "vcount"), None)
            counts = np.fromstring(vcount.text or "", sep=" ", dtype=np.int64) if vcount is not None else [len(c) for c in chunks]
            faces, cursor = [], 0
            for count in counts:
                faces.extend(rows[[cursor, cursor + k, cursor + k + 1]] for k in range(1, int(count) - 1))
                cursor += int(count)
            if not faces:
                continue
            corners = np.asarray(faces)
        uv_inputs = sorted((item for item in inputs if item[0] == "TEXCOORD" and item[1] in sources), key=lambda item: item[3])
        offsets = [position[2]] + [item[2] for item in uv_inputs]
        pairs, inverse = np.unique(corners[:, :, offsets].reshape(-1, len(offsets)), axis=0, return_inverse=True)
        points = sources[position[1]][pairs[:, 0], :3]
        uv_blocks.append({item[3]: sources[item[1]][pairs[:, index + 1], :2].astype(np.float32)
                          for index, item in enumerate(uv_inputs)})
        positions.append(points)
        triangles.append(inverse.reshape(-1, 3) + base)
        symbols.append((sum(len(t) for t in triangles[:-1]), sum(len(t) for t in triangles), primitive.get("material", "")))
        base += len(points)
    if not triangles:
        return None
    uv_sets = set().union(*(block.keys() for block in uv_blocks))
    uvs = {index: np.vstack([block.get(index, np.zeros((len(points), 2), dtype=np.float32))
                            for points, block in zip(positions, uv_blocks)]) for index in uv_sets}
    return np.vstack(positions).astype(np.float32), np.vstack(triangles).astype(np.int32), uvs, tuple(symbols)
