"""Validate production plate callbacks against agreed Ardente/EV3 source assets.

2026-10-31: Requires optional lupa. This checks resolved-data preparation, not game rendering.
"""

import argparse
import copy
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from test_plate_runtime import ASSETS, instance, plate_data

from beamxp.core.sjson import decode
from beamxp.mesh_preview import geometry_from_root
from beamxp.plates import generator


def check_print_direction(geometry, node, material):
    # 2026-11-25: The plate backing samples a tiny corner of the atlas. Weight
    # normals by printed UV area to measure the facing used by the Lua loader.
    normal = np.zeros(3)
    for (matrix, gid), bindings in zip(geometry.nodes[node], geometry.node_bindings[node]):
        vertices, triangles = geometry.geoms[gid]
        for first, end, symbol in geometry.symbols[gid]:
            target, channel = bindings.get(symbol, (symbol, 0))
            if target != material:
                continue
            faces = triangles[first:end]
            points = vertices[faces] @ matrix[:3, :3].T
            normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
            uv = geometry.uvs[gid][channel][faces]
            ab, ac = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
            weights = np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
            normal += weights @ normals
    assert -normal[1] > .99 * np.linalg.norm(normal), f'{node}: printed face no longer points along local -Y'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, required=True)
    parser.add_argument('--ev3', type=Path, required=True)
    parser.add_argument('--old-conversion', type=Path, action='append', default=[])
    args = parser.parse_args()
    catalog = {}
    ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
    with ZipFile(args.game / 'content/vehicles/common.zip') as archive:
        definitions = {}
        for member in ('vehicles/common/licenseplates/default/main.materials.json',
                       'vehicles/common/licenseplates/driver_training/main.materials.json'):
            definitions.update(json.loads(archive.read(member)))
        for member in ('vehicles/common/licenseplate.dae',
                       'vehicles/common/licenseplates/driver_training/licenseplate-52-11.dae'):
            tree = ET.fromstring(archive.read(member))
            geometry = geometry_from_root(tree)
            names = {m.get('id'): m.get('name') for m in tree.findall('.//c:library_materials/c:material', ns)}
            for node in tree.findall('.//c:library_visual_scenes//c:node', ns):
                for bind in node.findall('./c:instance_geometry/c:bind_material/c:technique_common/c:instance_material', ns):
                    mat = names.get(bind.get('target', '').lstrip('#'))
                    stages = definitions.get(mat, {}).get('Stages', [])
                    tag = stages[0].get('baseColorMap', '') if stages else ''
                    fmt = {'@licenseplate-52-11': '52-11', '@licenseplate-default': '30-15',
                           '@licenseplate-30-15': '30-15'}.get(tag)
                    if fmt:
                        check_print_direction(geometry, node.get('name'), mat)
                        catalog[node.get('name')] = {'material': mat, 'format': fmt}
        sources = json.loads((ASSETS / 'source_materials.json').read_text())
        for name in ('licenseplate', 'licenseplate-52-11'):
            assert generator._rear_material_entry('check', 'bhdc-rear-wide', definitions[name]) == generator._rear_material_entry('check', 'bhdc-rear-wide', sources[name])
    assert catalog == json.loads((ASSETS / 'mesh_catalog.json').read_text())
    print('PASS catalog bindings and inherited rear material match installed game assets')
    sources = [
        (args.game / 'content/vehicles/vivace.zip', 'vehicles/vivace/ardente/ardente_licenseplate_EU.jbeam',
         [('ardente_licenseplate_F_EU', 'ardente_licenseplate_R_EU'),
          ('ardente_licenseplate_F_sport_EU', 'ardente_licenseplate_R_sport_EU'),
          ('ardente_licenseplate_F_ev_EU', 'ardente_licenseplate_R_ev_EU')]),
        (args.ev3, 'vehicles/sv1ev3/sv1ev3_licenseplate_EU.jbeam',
         [('sv1ev3_licenseplate_F_EU', 'sv1ev3_licenseplate_R_EU')]),
    ]
    for path, member, pairs in sources:
        with ZipFile(path) as archive:
            parts = decode(archive.read(member).decode('utf-8-sig'))
        for front, rear in pairs:
            data = plate_data()
            data['activePartsData'] = {front: parts[front], rear: parts[rear], 'design': data['activePartsData']['design']}
            rows = {}
            for name in (front, rear):
                for row in parts[name]['flexbodies'][1:]:
                    if isinstance(row, list):
                        item = {'mesh': row[0], 'partOrigin': name}
                        for cell in row[1:]:
                            if isinstance(cell, dict):
                                item.update(copy.deepcopy(cell))
                        rows[len(rows)] = item
            data['flexbodies'] = rows
            lua = instance(data)
            lua.execute('extension.onJbeamLoadingPhase2(nil,7,data); assert(report:find("PREPARED"),report)')
            result = lua.globals().data
            assert result['activePartsData'][front]['licenseplateFormat'] == '52-11'
            assert result['activePartsData'][rear]['licenseplateFormat'] == 'bhdc-rear-wide'
            assert result['config']['licenseName'] == 'KEEP 123'
            print('PASS authored layout:', front, '/', rear)
    for path in args.old_conversion:
        count = 0
        with ZipFile(path) as archive:
            for member in archive.namelist():
                if not member.endswith('.jbeam'):
                    continue
                parts = decode(archive.read(member).decode('utf-8-sig'))
                for name, part in parts.items():
                    if not isinstance(part, dict) or part.get('licenseplateFormat') not in ('bhdc-rear-wide', 'bhdc-rear-2-1'):
                        continue
                    data = plate_data()
                    data['activePartsData'][name] = part
                    lua = instance(data)
                    lua.execute("before=data.activePartsData; extension.onJbeamLoadingPhase2(nil,7,data); assert(before==data.activePartsData and report==nil)")
                    count += 1
        assert count, 'No legacy rear parts found in ' + str(path)
        print('PASS unchanged legacy rear parts:', path.name, count)


if __name__ == '__main__':
    main()
