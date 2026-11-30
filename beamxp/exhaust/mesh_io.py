"""2026-11-01: Material-preserving, metre-space exhaust mesh IO."""
from xml.etree import ElementTree as ET

import numpy as np

from beamxp.mesh_preview import parse_dae_geometry
from beamxp.preview_surfaces import transform_normals

from .splice import Mesh, combine


def load(path, node):
    geometry = parse_dae_geometry(path)
    meshes = []
    for (matrix, gid), bindings in zip(geometry.nodes[node], geometry.node_bindings[node]):
        vertices, faces = geometry.geoms[gid]
        positions = vertices @ matrix[:3, :3].T + matrix[:3, 3]
        normals = transform_normals(geometry.normals[gid], matrix)
        uv = geometry.uvs[gid]
        attrs = np.column_stack([positions, normals, uv.get(0, np.zeros((len(vertices), 2))),
                                 uv.get(1, np.zeros((len(vertices), 2)))])
        names = np.full(len(faces), '', dtype=object)
        for start, end, symbol in geometry.symbols[gid]:
            names[start:end] = bindings.get(symbol, (symbol, 0))[0]
        meshes.append(Mesh(attrs[faces], names, np.zeros(len(faces), dtype=int)))
    return combine(*meshes)

def write_dae(path, mesh, name):
    root = ET.Element('COLLADA', xmlns='http://www.collada.org/2005/11/COLLADASchema', version='1.4.1')
    asset = ET.SubElement(root, 'asset')
    ET.SubElement(asset, 'unit', name='meter', meter='1')
    ET.SubElement(asset, 'up_axis').text = 'Z_UP'
    effects = ET.SubElement(root, 'library_effects')
    materials = ET.SubElement(root, 'library_materials')
    names = sorted(set(mesh.materials))
    for index, material in enumerate(names):
        # 2026-11-09: Native import during meshs.lua/process requestMeshCommit
        # crashes on a material without instance_effect. Isolated Percheron
        # import passes with this profile_COMMON/lambert declaration. Preserve
        # the name so the authored game material still supplies its textures.
        effect = ET.SubElement(effects, 'effect', id=f'effect{index}')
        technique = ET.SubElement(ET.SubElement(effect, 'profile_COMMON'), 'technique', sid='common')
        diffuse = ET.SubElement(ET.SubElement(technique, 'lambert'), 'diffuse')
        ET.SubElement(diffuse, 'color').text = '0.8 0.8 0.8 1'
        entry = ET.SubElement(materials, 'material', id=f'material{index}', name=material)
        ET.SubElement(entry, 'instance_effect', url=f'#effect{index}')
    library = ET.SubElement(root, 'library_geometries')
    geometry = ET.SubElement(library, 'geometry', id='pipe-mesh', name=name)
    data = ET.SubElement(geometry, 'mesh')
    attrs = mesh.corners.reshape(-1, 10)
    for ident, columns, params in [('positions', slice(0, 3), 'XYZ'), ('normals', slice(3, 6), 'XYZ'),
                                   ('uv0', slice(6, 8), 'ST'), ('uv1', slice(8, 10), 'ST')]:
        values = attrs[:, columns]
        source = ET.SubElement(data, 'source', id=ident)
        ET.SubElement(source, 'float_array', id=ident+'-array', count=str(values.size)).text = ' '.join(f'{v:.10g}' for v in values.ravel())
        common = ET.SubElement(source, 'technique_common')
        accessor = ET.SubElement(common, 'accessor', source='#'+ident+'-array', count=str(len(values)), stride=str(values.shape[1]))
        for param in params:
            ET.SubElement(accessor, 'param', name=param, type='float')
    vertices = ET.SubElement(data, 'vertices', id='vertices')
    ET.SubElement(vertices, 'input', semantic='POSITION', source='#positions')
    for index, material in enumerate(names):
        selected = np.flatnonzero(mesh.materials == material)
        triangles = ET.SubElement(data, 'triangles', count=str(len(selected)), material=f'slot{index}')
        for semantic, source, extra in [('VERTEX', 'vertices', {}), ('NORMAL', 'normals', {}),
                                         ('TEXCOORD', 'uv0', {'set': '0'}), ('TEXCOORD', 'uv1', {'set': '1'})]:
            ET.SubElement(triangles, 'input', semantic=semantic, source='#'+source, offset='0', **extra)
        ET.SubElement(triangles, 'p').text = ' '.join(map(str, (selected[:, None]*3+np.arange(3)).ravel()))
    scenes = ET.SubElement(root, 'library_visual_scenes')
    scene = ET.SubElement(scenes, 'visual_scene', id='Scene')
    node = ET.SubElement(scene, 'node', id=name, name=name, type='NODE')
    instance = ET.SubElement(node, 'instance_geometry', url='#pipe-mesh')
    common = ET.SubElement(ET.SubElement(instance, 'bind_material'), 'technique_common')
    for index in range(len(names)):
        ET.SubElement(common, 'instance_material', symbol=f'slot{index}', target=f'#material{index}')
    ET.SubElement(ET.SubElement(root, 'scene'), 'instance_visual_scene', url='#Scene')
    ET.ElementTree(root).write(path, encoding='utf-8', xml_declaration=True)
