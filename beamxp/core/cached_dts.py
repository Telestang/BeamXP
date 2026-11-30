"""Read the three packed buffers of a static Torque DTS version 26 shape."""

import struct

import numpy as np

from beamxp.core.cached_collada import MAX_BODY, collada_tree


class _Lane:
    def __init__(self, data, start, end):
        self.data = data
        self.pos = start
        self.end = end

    def take(self, size):
        start = self.pos
        if size < 0 or size > self.end - start:
            raise ValueError("Invalid DTS buffer length")
        self.pos += size
        return memoryview(self.data)[start:self.pos]

    def word(self):
        return struct.unpack('<i', self.take(4))[0]

    def rows(self, count, dtype, width):
        size = np.dtype(dtype).itemsize * width
        return np.frombuffer(self.take(count * size), dtype).reshape(count, width)

    def name(self):
        end = self.data.find(b'\0', self.pos, self.end)
        if end < 0:
            raise ValueError("Missing DTS name terminator")
        return bytes(self.take(end + 1 - self.pos)[:-1]).decode('utf-8')


class _Shape:
    def __init__(self, data):
        if len(data) < 16 or len(data) > MAX_BODY:
            raise ValueError("Invalid DTS file size")
        version, size, start16, start8 = struct.unpack_from('<4I', data)
        if version & 255 != 26:
            raise ValueError(f"Unsupported DTS shape version {version & 255}")
        if not 0 <= start16 <= start8 <= size <= (len(data) - 16) // 4:
            raise ValueError("Invalid DTS buffer offsets")
        # 2026-11-30: Torque3D TSShape::read stores offsets in four-byte words.
        start16, start8, end = (16 + 4 * value for value in (start16, start8, size))
        self.words = _Lane(data, 16, start16)
        self.shorts = _Lane(data, start16, start8)
        self.bytes = _Lane(data, start8, end)
        self.tail = _Lane(data, end, len(data))
        self.next_guard = 0

    def guard(self):
        # 2026-11-30: TSShapeAlloc::checkGuard increments on all three lanes.
        guard = self.next_guard
        if (self.words.word() != guard or int.from_bytes(self.shorts.take(2), 'little') != guard % 65536
                or self.bytes.take(1)[0] != guard % 256):
            raise ValueError(f"Invalid DTS section guard {guard}")
        self.next_guard += 1

    def mesh(self):
        w = self.words
        kind = w.word()
        if kind == 4:
            return None
        if kind != 0:
            raise ValueError(f"Unsupported DTS mesh type {kind}")
        self.guard()
        if (w.word(), w.word(), w.word()) != (1, 1, -1):
            raise ValueError("Shared or animated DTS vertex frames require the authored DAE")
        w.take(10 * 4)  # bounds, centre, radius
        positions = w.rows(w.word(), '<f4', 3)
        uvs = [w.rows(w.word(), '<f4', 2), w.rows(w.word(), '<f4', 2)]
        colors = w.rows(w.word(), 'u1', 4)
        normals = w.rows(len(positions), '<f4', 3)
        self.bytes.take(len(positions))  # encoded copies of the normals
        primitives = w.rows(w.word(), '<u4', 3)
        indices = w.rows(w.word(), '<u4', 1).ravel()
        self.shorts.take(w.word() * 2)  # legacy merge indices
        if w.word() != len(positions):
            raise ValueError("Incomplete DTS vertex frame")
        w.word()  # flags
        self.guard()
        return positions, normals, uvs, colors, primitives, indices

    def materials(self):
        if self.tail.word() != 0:
            raise ValueError("Animated DTS shapes require the authored DAE")
        if self.tail.take(1)[0] != 1:
            raise ValueError("Unsupported DTS material list")
        count = self.tail.word()
        if count < 0:
            raise ValueError("Invalid DTS material count")
        materials = []
        for _ in range(count):
            name = bytes(self.tail.take(self.tail.take(1)[0])).decode('utf-8')
            materials.append(name.replace('\\', '/').rsplit('/', 1)[-1])
        self.tail.take(count * 6 * 4)  # six per-material properties in v26
        return materials

    def geometry(self, check):
        # 2026-11-30: GarageGames/Torque3D Engine/source/ts/tsShape.cpp,
        # TSShape::assembleShape, and tsMesh.cpp, TSMesh::assemble.
        w = self.words
        counts = struct.unpack('<17i', w.take(17 * 4))
        if any(n < 0 for n in counts):
            raise ValueError("Invalid DTS shape counts")
        (nodes, objects, decals, subshapes, ifl, rots, trans, uniform, aligned, arbitrary,
         ground, states, decal_states, triggers, details, mesh_count, name_count) = counts
        w.take(2 * 4)
        self.guard()
        w.take(11 * 4)
        self.guard()
        node_table = w.rows(nodes, '<i4', 5)
        self.guard()
        object_table = w.rows(objects, '<i4', 6)
        self.guard()
        for count in (5 * decals, 5 * ifl, 3 * subshapes, 3 * subshapes):
            w.take(count * 4)
            self.guard()
        rotations = self.shorts.rows(nodes, '<i2', 4)
        translations = w.rows(nodes, '<f4', 3)
        w.take(trans * 3 * 4)
        self.shorts.take(rots * 4 * 2)
        self.guard()
        w.take((uniform + 3 * aligned + 3 * arbitrary) * 4)
        self.shorts.take(arbitrary * 4 * 2)
        self.guard()
        w.take(ground * 3 * 4)
        self.shorts.take(ground * 4 * 2)
        self.guard()
        for count in (3 * states, decal_states, 2 * triggers, 13 * details):
            w.take(count * 4)
            self.guard()
        meshes = []
        for _ in range(mesh_count):
            check()
            meshes.append(self.mesh())
        self.guard()
        names = [self.bytes.name() for _ in range(name_count)]
        self.guard()
        return node_table, object_table, rotations, translations, names, meshes


def write_collada(data, output, check=lambda: None):
    shape = _Shape(data)
    materials = shape.materials()
    tree = collada_tree(*shape.geometry(check), materials, check)
    tree.write(output, encoding='utf-8', xml_declaration=True)


def compiled_alias_candidates(source, file_size):
    if file_size > MAX_BODY:
        raise ValueError("Compiled shape exceeds the supported size")
    shape = _Shape(source.read(file_size))
    names = shape.geometry(lambda: None)[4]
    return {alias for name in names for alias in (name, name.strip())}
