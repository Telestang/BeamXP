import io
import os
import struct
import zipfile
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from beamxp.core import cached_dts
from beamxp.mesh_preview import geometry_from_root


def static_dts(*, sequences=0, mesh_type=0, material_index=0):
    words = bytearray()
    shorts = bytearray()
    octets = bytearray()
    guard_id = 0

    def ints(*values):
        words.extend(struct.pack(f'<{len(values)}i', *values))

    def floats(*values):
        words.extend(struct.pack(f'<{len(values)}f', *values))

    def guard():
        nonlocal guard_id
        ints(guard_id)
        shorts.extend(struct.pack('<H', guard_id))
        octets.append(guard_id)
        guard_id += 1

    def section(*values):
        ints(*values)
        guard()

    section(1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 2, 2, 0)
    section(*(0,) * 11)
    section(0, -1, -1, -1, -1)
    section(0, 1, 0, 0, 0, 0)
    section()
    section()
    section(0, 0, 0)
    section(1, 1, 0)
    shorts.extend(struct.pack('<4h', 0, 0, 0, 32767))
    floats(2, 0, 0)
    guard()
    section()
    section()
    section(0, 0, 0)
    section()
    section()
    section(*(0,) * 13)
    ints(mesh_type)
    guard()
    ints(1, 1, -1, *(0,) * 10, 3)
    floats(0, 0, 0, 0, 1, 0, 1, 0, 0)
    ints(3)
    floats(0, .75, .25, .25, 1, .75)
    ints(3)
    floats(.5, .5, .25, 0, 0, .75)
    ints(3)
    words.extend(bytes([255, 0, 128, 255]) * 3)
    floats(*(0, 0, 1) * 3)
    octets.extend(bytes(3))
    ints(1, 0, 3, 0x20000000 | material_index, 3, 0, 1, 2, 0, 3, 0)
    guard()
    guard()
    octets.extend(b'display\0detail2\0')
    guard()
    shorts.extend(bytes(-len(shorts) % 4))
    octets.extend(bytes(-len(octets) % 4))
    body = words + shorts + octets
    header = struct.pack('<4I', 26, len(body) // 4, len(words) // 4, (len(words)+len(shorts)) // 4)
    tail = struct.pack('<IBI', sequences, 1, 1) + b'\x05panel' + bytes(24)
    return header + body + tail


def test_static_dts_keeps_names_triangle_winding_attributes_and_bindings():
    data = static_dts()
    assert cached_dts.compiled_alias_candidates(io.BytesIO(data), len(data)) == {'display', 'detail2'}
    output = io.BytesIO()
    cached_dts.write_collada(data, output)
    root = ET.fromstring(output.getvalue())
    scene = geometry_from_root(root)
    (matrix, gid), = scene.nodes['display']
    np.testing.assert_allclose(matrix[:3, 3], (2, 0, 0))
    vertices, indices = scene.geoms[gid]
    np.testing.assert_allclose(vertices[indices[0]], [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    np.testing.assert_allclose(scene.normals[gid], [[0, 0, 1]] * 3)
    np.testing.assert_allclose(scene.uvs[gid][0][indices[0]], [[0, .25], [1, .25], [.25, .75]])
    np.testing.assert_allclose(scene.uvs[gid][1][indices[0]], [[.5, .5], [0, .25], [.25, 1]])
    colors = root.find('.//{*}source[@id="bx-geom-0-colors"]/{*}float_array')
    np.testing.assert_allclose(np.fromstring(colors.text, sep=' ').reshape(3, 4), [[1, 0, 128/255, 1]] * 3)
    assert scene.node_bindings['display'] == [{'panel-material': ('panel', 0)}]


@pytest.mark.parametrize('damage,reason', [
    (lambda d: d[:12], 'size'),
    (lambda d: d[:8] + b'\xff' * 4 + d[12:], 'offsets'),
    (lambda d: d[:92] + b'\xff' * 4 + d[96:], 'guard'),
    (lambda d: static_dts(sequences=1), 'Animated'),
    (lambda d: static_dts(mesh_type=1), 'mesh type'),
    (lambda d: static_dts(material_index=1), 'missing material'),
])
def test_unsupported_or_truncated_dts_reports_a_format_error(damage, reason):
    output = io.BytesIO()
    with pytest.raises(ValueError, match=reason):
        cached_dts.write_collada(damage(static_dts()), output)
    assert output.getvalue() == b''


@pytest.mark.skipif(not os.environ.get('BEAMXP_TEST_DACIA_ARCHIVE'), reason='requires original Dacia pack')
def test_dacia_garland_dts_matches_the_authored_mesh():
    from test_shape_recovery import assert_same_triangle_corners

    with zipfile.ZipFile(os.environ['BEAMXP_TEST_DACIA_ARCHIVE']) as mod:
        stem = 'vehicles/sandero/christmaslights/garland'
        authored = geometry_from_root(ET.fromstring(mod.read(stem + '.dae')))
        output = io.BytesIO()
        cached_dts.write_collada(mod.read(stem + '.cdae'), output)
    shape = geometry_from_root(ET.fromstring(output.getvalue()))
    assert len(next(iter(shape.geoms.values()))[1]) == 72_186
    assert_same_triangle_corners(authored, shape)
