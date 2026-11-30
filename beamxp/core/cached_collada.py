"""Read the static vehicle geometry in BeamNG's version 31 cached COLLADA shape."""

import struct
from xml.etree import ElementTree as ET

import msgpack
import numpy as np
import zstandard
from scipy.spatial.transform import Rotation

# 2026-11-30: https://documentation.beamng.com/modding/file_formats/cdae/
# A v31 shape is a stream of MessagePack values, optionally framed by Zstandard.
MAX_BODY = 512 * 1024**2


def _header_size(prefix, file_size):
    if len(prefix) < 8:
        raise ValueError("Incomplete CDAE header")
    version, size = struct.unpack_from('<II', prefix)
    if version & 255 != 31 or size > file_size - 8:
        raise ValueError(f"Unsupported CDAE header (shape version {version & 255})")
    return size


def _compressed(header_bytes, body_size):
    header = msgpack.unpackb(header_bytes)
    if not isinstance(header, dict) or body_size != header.get('bodysize') or body_size > MAX_BODY:
        raise ValueError("Incorrect CDAE body size")
    return header.get('compression', False)


def shape_body(data):
    size = _header_size(data[:8], len(data))
    body = memoryview(data)[8 + size:]
    if _compressed(data[8:8 + size], len(body)):
        frame_size = zstandard.frame_content_size(body)
        if frame_size > MAX_BODY:
            raise ValueError("CDAE geometry exceeds the supported size")
        body = zstandard.ZstdDecompressor().decompress(body, max_output_size=MAX_BODY, allow_extra_data=False)
    return body


def _names(stream):
    return [stream.unpack() for _ in range(stream.unpack())]


def compiled_alias_candidates(source, file_size):
    """Read the shared shape's name table without decoding its meshes."""
    if file_size > MAX_BODY:
        raise ValueError("Compiled shape exceeds the supported size")

    def read_names(body):
        stream = msgpack.Unpacker(body, read_size=16384, max_buffer_size=MAX_BODY)
        # 2026-11-30: Six header values and nineteen packed vector triples
        # precede the names table. The bulk vertex data follows the table.
        for _ in range(6 + 19 * 3):
            stream.skip()
        return {alias for name in _names(stream) for alias in (name, name.strip())}

    size = _header_size(source.read(8), file_size)
    if _compressed(source.read(size), file_size - size - 8):
        with zstandard.ZstdDecompressor().stream_reader(source, closefd=False) as body:
            return read_names(body)
    return read_names(source)


def _vector(stream, dtype=None, width=1):
    count, stride, data = (stream.unpack() for _ in range(3))
    if not isinstance(data, bytes) or count < 0 or stride <= 0 or count * stride != len(data):
        raise ValueError("Invalid CDAE vector length")
    if dtype is not None:
        if np.dtype(dtype).itemsize * width != stride:
            raise ValueError("Unsupported CDAE vertex format")
        return np.frombuffer(data, dtype).reshape(count, width)


def _mesh(stream):
    kind = stream.unpack()
    if kind == 4:
        return None
    if kind != 0:
        raise ValueError(f"Unsupported compiled mesh type {kind}")
    frames, material_frames, parent = (stream.unpack() for _ in range(3))
    if (frames, material_frames, parent) != (1, 1, -1):
        raise ValueError("Compiled mesh has shared or animated vertex frames")
    for _ in range(3):
        stream.skip()
    positions = _vector(stream, '<f4', 3)
    uvs = [_vector(stream, '<f4', 2), _vector(stream, '<f4', 2)]
    colors = _vector(stream, 'u1', 4)
    normals = _vector(stream, '<f4', 3)
    _vector(stream)
    primitives = _vector(stream, '<u4', 3)
    indices = _vector(stream, '<u4').ravel()
    _vector(stream)
    if stream.unpack() != len(positions):
        raise ValueError("Incomplete CDAE positions")
    stream.skip()
    return positions, normals, uvs, colors, primitives, indices


def _faces(primitive, indices, vertex_count):
    start, count, flags = map(int, primitive)
    if flags & 0x20000000:
        if start + count > len(indices):
            raise ValueError("CDAE primitive exceeds its index buffer")
        rows = indices[start:start + count]
    else:
        if start + count > vertex_count:
            raise ValueError("CDAE primitive exceeds its vertex buffer")
        rows = np.arange(start, start + count)
    mode = flags >> 30
    if mode == 0:
        faces = rows.reshape(-1, 3)
    elif mode == 1:
        faces = np.column_stack((rows[:-2], rows[1:-1], rows[2:]))
        faces[1::2] = faces[1::2, [1, 0, 2]]
    elif mode == 2:
        faces = np.column_stack((np.repeat(rows[:1], max(0, len(rows)-2)), rows[1:-1], rows[2:]))
    else:
        raise ValueError("Unknown CDAE primitive topology")
    if faces.size and faces.max() >= vertex_count:
        raise ValueError("CDAE triangle references a missing vertex")
    # 2026-11-30: Torque draw primitives are clockwise. COLLADA front faces
    # wind counterclockwise and its texture V origin is opposite to the runtime's.
    return faces[:, [0, 2, 1]], None if flags & 0x10000000 else flags & 0x0fffffff


def _numbers(values):
    if not np.isfinite(values).all():
        raise ValueError("Non-finite compiled geometry")
    return ' '.join(map('%.9g'.__mod__, values.ravel()))


def _attribute(mesh, key, values, params):
    source = ET.SubElement(mesh, 'source', id=key)
    array = ET.SubElement(source, 'float_array', id=key+'-array', count=str(values.size))
    array.text = _numbers(values)
    accessor = ET.SubElement(ET.SubElement(source, 'technique_common'), 'accessor',
                             source='#'+array.get('id'), count=str(len(values)), stride=str(len(params)))
    for name in params:
        ET.SubElement(accessor, 'param', name=name, type='float')


def _write_geometry(geometry, instance, shape, materials):
    verts, normals, uvs, colors, primitives, indices = shape
    gid = geometry.get('id')
    mesh = ET.SubElement(geometry, 'mesh')
    _attribute(mesh, gid+'-positions', verts, 'XYZ')
    semantics = [('VERTEX', gid+'-vertices', {})]
    for name, data, params, semantic, attributes in (
        ('normals', normals, 'XYZ', 'NORMAL', {}),
        ('uv0', uvs[0], 'ST', 'TEXCOORD', {'set': '0'}),
        ('uv1', uvs[1], 'ST', 'TEXCOORD', {'set': '1'}),
        ('colors', colors, 'RGBA', 'COLOR', {'set': '0'}),
    ):
        if not len(data):
            continue
        if len(data) != len(verts):
            raise ValueError(f"Incomplete CDAE {name}")
        if semantic == 'TEXCOORD':
            data = data.copy()
            data[:, 1] = 1 - data[:, 1]
        elif semantic == 'COLOR':
            data = data.astype(np.float32) / 255
        key = gid+'-'+name
        _attribute(mesh, key, data, params)
        semantics.append((semantic, key, attributes))
    vertices = ET.SubElement(mesh, 'vertices', id=gid+'-vertices')
    ET.SubElement(vertices, 'input', semantic='POSITION', source='#'+gid+'-positions')
    bindings = ET.SubElement(ET.SubElement(instance, 'bind_material'), 'technique_common')
    bound = set()
    for primitive in primitives:
        faces, index = _faces(primitive, indices, len(verts))
        attrib = {}
        if index is not None:
            if index >= len(materials):
                raise ValueError("Compiled draw primitive references a missing material")
            symbol = materials[index]+'-material'
            attrib['material'] = symbol
            if index not in bound:
                ET.SubElement(bindings, 'instance_material', symbol=symbol, target=f'#bx-mat-{index}')
                bound.add(index)
        triangles = ET.SubElement(mesh, 'triangles', attrib, count=str(len(faces)))
        for offset, (semantic, key, attrs) in enumerate(semantics):
            ET.SubElement(triangles, 'input', attrs, semantic=semantic, source='#'+key, offset=str(offset))
        # 2026-11-30: Export surgery edits individual UV indices. Emit independent
        # input offsets even though compiled vertices already split attribute seams.
        ET.SubElement(triangles, 'p').text = ' '.join(map(str, np.repeat(faces.ravel(), len(semantics)).tolist()))


def _scene_nodes(scene, names, nodes, rotations, translations):
    if len(nodes) != len(rotations) or len(nodes) != len(translations):
        raise ValueError("Incomplete compiled node transforms")
    local = np.tile(np.eye(4), (len(nodes), 1, 1))
    if len(nodes):
        local[:, :3, :3] = Rotation.from_quat(rotations).inv().as_matrix()
    local[:, :3, 3] = translations
    elements = []
    for i, row in enumerate(nodes):
        if not 0 <= row[0] < len(names):
            raise ValueError("Invalid CDAE node name")
        name = names[row[0]]
        element = ET.Element('node', id=name, name=name, type='NODE')
        ET.SubElement(element, 'matrix', sid='transform').text = _numbers(local[i])
        elements.append(element)
    attached = set()
    for index in range(len(nodes)):
        path = []
        seen = set()
        parent = index
        while parent != -1 and parent not in attached:
            if not 0 <= parent < len(nodes) or parent in seen:
                raise ValueError("Invalid CDAE node hierarchy")
            seen.add(parent)
            path.append(parent)
            parent = int(nodes[parent, 1])
        container = scene if parent == -1 else elements[parent]
        for child in reversed(path):
            container.append(elements[child])
            container = elements[child]
            attached.add(child)
    return elements


def _shape_tree(stream, check):
    # 2026-11-30: The v31 shape header precedes nodes, objects, four subshape
    # vectors, rest transforms, then eleven animation/state/detail vectors.
    for _ in range(6):
        stream.skip()
    nodes = _vector(stream, '<i4', 5)
    objects = _vector(stream, '<i4', 6)
    for _ in range(4):
        _vector(stream)
    rotations = _vector(stream, '<i2', 4)
    translations = _vector(stream, '<f4', 3)
    for _ in range(11):
        _vector(stream)
    names = _names(stream)
    meshes = []
    for _ in range(stream.unpack()):
        check()
        meshes.append(_mesh(stream))
    if stream.unpack():
        raise ValueError("Animated compiled shapes require the authored DAE")
    try:
        count = stream.unpack()
    except msgpack.OutOfData:
        count = 0
    materials = []
    for _ in range(count):
        materials.append(stream.unpack())
        for _ in range(6):
            stream.skip()
    return collada_tree(nodes, objects, rotations, translations, names, meshes, materials, check)


def collada_tree(nodes, objects, rotations, translations, names, meshes, materials, check):
    root = ET.Element('COLLADA', xmlns='http://www.collada.org/2005/11/COLLADASchema', version='1.4.1')
    asset = ET.SubElement(root, 'asset')
    for tag in ('created', 'modified'):
        ET.SubElement(asset, tag).text = '1970-01-01T00:00:00Z'
    ET.SubElement(asset, 'unit', meter='1', name='meter')
    ET.SubElement(asset, 'up_axis').text = 'Z_UP'
    effects = ET.SubElement(root, 'library_effects')
    library = ET.SubElement(root, 'library_materials')
    for i, name in enumerate(materials):
        mat = ET.SubElement(library, 'material', id=f'bx-mat-{i}', name=name)
        ET.SubElement(mat, 'instance_effect', url=f'#bx-effect-{i}')
        fx = ET.SubElement(effects, 'effect', id=f'bx-effect-{i}')
        technique = ET.SubElement(ET.SubElement(fx, 'profile_COMMON'), 'technique', sid='common')
        diffuse = ET.SubElement(ET.SubElement(technique, 'lambert'), 'diffuse')
        ET.SubElement(diffuse, 'color').text = '1 1 1 1'
    geometries = ET.SubElement(root, 'library_geometries')
    scene = ET.SubElement(ET.SubElement(root, 'library_visual_scenes'), 'visual_scene', id='bx-scene')
    scene_nodes = _scene_nodes(scene, names, nodes, rotations, translations)
    for i, (name_index, length, first, node_index, _, _) in enumerate(objects):
        check()
        if not (0 <= name_index < len(names) and 0 <= first <= first + length <= len(meshes)):
            raise ValueError("Invalid compiled object binding")
        levels = [item for item in meshes[first:first+length] if item is not None]
        if not levels:
            continue
        if len(levels) != 1:
            raise ValueError("Multiple compiled detail meshes require the authored DAE")
        name = names[name_index]
        if not -1 <= node_index < len(scene_nodes):
            raise ValueError("Invalid compiled object node")
        node = scene if node_index == -1 else scene_nodes[node_index]
        if node is scene or node.get('name') != name:
            node = ET.SubElement(node, 'node', id=name, name=name, type='NODE')
            ET.SubElement(node, 'matrix', sid='transform').text = _numbers(np.eye(4))
        gid = f'bx-geom-{i}'
        inst = ET.SubElement(node, 'instance_geometry', url='#'+gid)
        _write_geometry(ET.SubElement(geometries, 'geometry', id=gid, name=name), inst, levels[0], materials)
    if not len(geometries):
        raise ValueError("Compiled shape has no usable mesh objects")
    ET.SubElement(ET.SubElement(root, 'scene'), 'instance_visual_scene', url='#bx-scene')
    return ET.ElementTree(root)


def write_collada(data, output, check=lambda: None):
    try:
        stream = msgpack.Unpacker(max_buffer_size=MAX_BODY)
        stream.feed(shape_body(data))
        tree = _shape_tree(stream, check)
    except (IndexError, KeyError, TypeError, struct.error, msgpack.UnpackException, zstandard.ZstdError) as exc:
        raise ValueError(f"Invalid compiled COLLADA shape: {exc}") from exc
    tree.write(output, encoding='utf-8', xml_declaration=True)
