"""2026-11-01: Run isolated Hopper/Percheron mesh experiments, never install them.

python experiments/exhaust_splice_poc/run.py --vehicle hopper
Outputs default to .tmp/exhaust-splice-poc. Existing faces are deleted at
authored loops; loop pairs and normal-guided rotation-minimising sweeps are ranked.
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from splice import Mesh, combine, intersection_pairs, validation
from sweep import select_splice

from beamxp.mesh_preview import parse_dae_geometry
from beamxp.preview_surfaces import transform_normals

CASES = {
    'hopper': {'node': 'hopper_exhaust', 'member': 'vehicles/hopper/hopper.DAE',
               'inlet_seed': [.15, -.70, .605], 'outlet_seed': [.515, 1.8, .334]},
    'percheron': {'node': 'percheron_downpipe', 'member': 'vehicles/percheron/percheron.dae',
                  'inlet_seed': [-.33, -2.4, 1.3], 'outlet_seed': [-.65, -.95, .5]},
}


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
    materials = ET.SubElement(root, 'library_materials')
    names = sorted(set(mesh.materials))
    for index, material in enumerate(names):
        ET.SubElement(materials, 'material', id=f'material{index}', name=material)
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


def write_obj(path, mesh):
    rows = ['# 2026-11-01: Experimental splice, metres, original material names; not an installable mod.']
    attrs = mesh.corners.reshape(-1, 10)
    for prefix, columns in [('v', slice(0, 3)), ('vt', slice(6, 8)), ('vn', slice(3, 6))]:
        rows.extend(prefix+' '+' '.join(f'{v:.10g}' for v in row) for row in attrs[:, columns])
    last = None
    for i, material in enumerate(mesh.materials):
        if material != last:
            rows.append('usemtl '+material)
            last = material
        rows.append('f '+' '.join(f'{j}/{j}/{j}' for j in range(i*3+1, i*3+4)))
    path.write_text('\n'.join(rows), encoding='utf-8')


def overview(path, meshes, title):
    from PIL import Image, ImageDraw
    image = Image.new('RGB', (1500, 900), '#15191d')
    draw = ImageDraw.Draw(image)
    colors = ['#55b9ef', '#f6a45c', '#70e596']
    points = np.vstack([m.corners[:, :, :3].reshape(-1, 3) for m in meshes.values()])
    for col, axes in enumerate([(0, 1), (0, 2), (1, 2)]):
        lo, hi = points[:, axes].min(0), points[:, axes].max(0)
        scale = min(420/max(hi[0]-lo[0], .1), 330/max(hi[1]-lo[1], .1))
        for row, (label, mesh) in enumerate(meshes.items()):
            projected = (mesh.corners[:, :, axes] - (lo+hi)/2)*[scale, -scale]+[250+500*col, 240+410*row]
            for triangle, region in zip(projected, mesh.regions):
                draw.polygon([tuple(p) for p in triangle], fill=colors[int(region)], outline='#26343b')
            draw.text((col*500+20, 65+410*row), f'{label} / {"XYZ"[axes[0]]}{"XYZ"[axes[1]]}', fill='white')
    draw.text((20, 18), title+' | blue: original inlet; orange: mirrored outlet; green: bridge', fill='white')
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vehicle', choices=CASES, required=True)
    parser.add_argument('--output', type=Path, default=Path('.tmp/exhaust-splice-poc'))
    parser.add_argument('--archive-dir', type=Path, default=Path('G:/SteamLibrary/steamapps/common/BeamNG.drive/content/vehicles'))
    args = parser.parse_args()
    case = CASES[args.vehicle]
    out = args.output/args.vehicle
    out.mkdir(parents=True, exist_ok=True)
    archive = args.archive_dir/(args.vehicle+'.zip')
    with zipfile.ZipFile(archive) as z:
        source = out/'source.dae'
        source.write_bytes(z.read(case['member']))
    original = load(source, case['node'])
    mirrored = original.mirrored()
    inlet, outlet, transition, centers, selection = select_splice(original, case['inlet_seed'], case['outlet_seed'])
    result = combine(inlet, outlet, transition)
    diagnostics = validation(result)
    diagnostics['bridge_self_intersections'] = len(intersection_pairs(transition, transition, same=True))
    diagnostics['bridge_retained_intersections'] = len(intersection_pairs(transition, combine(inlet, outlet)))
    diagnostics['retained_piece_intersections'] = len(intersection_pairs(inlet, outlet))
    report = {'vehicle': args.vehicle, 'source_archive': str(archive), 'mesh': case['node'], 'inputs': case,
              'source': validation(original), 'result': diagnostics, 'selection': selection,
              'cut_ring_vertices': selection['cut_ring_vertices'],
              'bridge_centers': centers.tolist(),
              'limitations': ['Searches authored circular planar loops near crossings; inlet/outlet seeds remain explicit.',
                              'No in-game deformation or whole-vehicle clearance validation.',
                              'Bridge UVs interpolate source boundaries; arbitrary atlas seams need further handling.',
                              'Intersection check excludes coplanar contacts.']}
    write_obj(out/'splice.obj', result)
    write_dae(out/'splice.dae', result, case['node'])
    reload = load(out/'splice.dae', case['node'])
    assert validation(reload) == validation(result), 'DAE roundtrip changed topology'
    expected = np.concatenate([result.corners[result.materials == material] for material in sorted(set(result.materials))])
    np.testing.assert_allclose(reload.corners, expected, atol=2e-6, rtol=0)
    assert diagnostics['boundary_edges'] == report['source']['boundary_edges'], 'New holes'
    assert diagnostics['nonmanifold_edges'] == report['source']['nonmanifold_edges'], 'New nonmanifold edges'
    assert diagnostics['components'] == report['source']['components'], 'Changed component count'
    assert not diagnostics['degenerate_faces'] and not diagnostics['inconsistent_winding_edges']
    assert not diagnostics['retained_piece_intersections'] and diagnostics['finite_attributes']
    report['mesh_checks_passed'] = True
    report['dae_roundtrip_max_attribute_error'] = float(np.abs(reload.corners-expected).max())
    (out/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    np.savez_compressed(out/'meshes.npz', original=original.corners, mirrored=mirrored.corners,
                        result=result.corners, regions=result.regions, materials=result.materials.astype(str))
    overview(out/'comparison.png', {'Original and mirror': combine(original, mirrored), 'Spliced': result}, case['node'])
    print(args.vehicle, 'PASS', diagnostics, flush=True)


if __name__ == '__main__':
    main()
