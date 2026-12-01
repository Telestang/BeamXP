from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as sym


@pytest.mark.parametrize(("tag", "content", "expected"), [
    ("triangles", "<p>9 0 8 1 7 2 6 3</p><p>6 3 7 2 8 1</p>", [[0, 1, 2], [3, 2, 1]]),
    ("polylist", "<vcount>1 4</vcount><p>5 4 9 0 8 1 7 2 6 3</p>", [[0, 1, 2], [0, 2, 3]]),
    ("polygons", "<p>9 0 8 1 7 2 6 3</p>", [[0, 1, 2], [0, 2, 3]]),
    ("trifans", "<p>9 0 8 1 7 2 6 3</p>", [[0, 1, 2], [0, 2, 3]]),
    ("tristrips", "<p>9 0 8 1 7 2 6 3 5 4</p>", [[0, 1, 2], [2, 1, 3], [2, 3, 4]]),
])
def test_bulk_geometry_preserves_corner_attributes_winding_and_face_provenance(tag, content, expected):
    root = ET.fromstring(f'''<COLLADA><library_geometries><geometry id="example"><mesh>
      <source id="a"><float_array>4 5 6</float_array><technique_common><accessor stride="3"/>
        </technique_common></source>
      <source id="b"><float_array>0 0 0 0 1 0 2 0 0 0 3 0 0 0 4</float_array>
        <technique_common><accessor stride="3"/></technique_common></source>
      <vertices id="verts"><input semantic="POSITION" source="#b"/></vertices>
      <triangles material="point"><input semantic="POSITION" source="#a"/><p>0 0 0</p></triangles>
      <{tag} material="surface"><input semantic="TEXCOORD" offset="0" source="#uv"/>
        <input semantic="VERTEX" offset="1" source="#verts"/>{content}</{tag}>
      </mesh></geometry></library_geometries></COLLADA>''')
    loaded = sym.load_dae_tree(Path("shape.dae"), ET.ElementTree(root))
    raw = sym.parse_geometry(loaded, "example")
    indices = np.asarray(expected)
    np.testing.assert_array_equal(raw.vertices, [[4, 5, 6], [0, 0, 0], [0, 1, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4]])
    np.testing.assert_array_equal(raw.triangles, np.vstack(([0, 0, 0], indices + 1)))
    assert raw.face_sources == ((0, 0), *((1, i) for i in range(len(indices))))
    assert raw.primitives[1].attributes == {"material": "surface"}
    np.testing.assert_array_equal(raw.primitives[1].rows, np.stack((9 - indices, indices), axis=-1))
