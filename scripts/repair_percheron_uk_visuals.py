"""2026-10-26: Repair the Percheron UK pack's instrument and cabin visual assets.

Use the immutable installed-pack backup as input; installation is a separate step.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import xml.etree.ElementTree as ET
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.finish_percheron_uk import NS, VEH, json_bytes, parts, read_zip, xml_bytes


def node_geometry(root, name):
    node = next(n for n in root.findall('.//c:visual_scene//c:node', NS) if n.get('name') == name)
    geometry = next(g for g in root.findall('.//c:geometry', NS)
                    if g.get('id') == node.find('c:instance_geometry', NS).get('url')[1:])
    return node, geometry


def clone_binding(root, node, old_symbol, new_material):
    binding = next(b for b in node.findall('.//c:instance_material', NS) if b.get('symbol') == old_symbol)
    library = root.find('c:library_materials', NS)
    material = copy.deepcopy(next(m for m in library if m.get('id') == binding.get('target')[1:]))
    material.set('id', new_material + '-material')
    material.set('name', new_material)
    if not any(m.get('id') == material.get('id') for m in library):
        library.append(material)
    new_binding = copy.deepcopy(binding)
    new_binding.set('symbol', new_material)
    new_binding.set('target', '#' + new_material + '-material')
    node.find('.//c:technique_common', NS).append(new_binding)


def prune_bindings(node, geometry):
    used = {p.get('material') for p in geometry.find('c:mesh', NS) if p.get('material')}
    technique = node.find('.//c:technique_common', NS)
    for binding in list(technique):
        if binding.get('symbol') not in used:
            technique.remove(binding)


def repair_gauge_support(payload, stock):
    originals = parts(stock.read(VEH + 'jbeams/body/percheron_interior.jbeam'))['percheron_gauges']
    groups = {row[0]: row[1] for row in originals['flexbodies'][1:] if isinstance(row, list)}
    changed = []
    for filename in list(payload):
        if not filename.endswith('.jbeam'):
            continue
        documents = parts(payload[filename])
        dirty = False
        for name, document in documents.items():
            if 'analogOdometer' not in document:
                continue
            assert name in {'percheron_gauges_xp_rhd', 'percheron_gauges_xp_rhd__xl410'}, name
            # 2026-10-26: Stock percheron_interior.jbeam binds both faces and
            # needle triads to the dashboard. The structure pass rebound only
            # the faces to the adjustable steering column; settled faces then
            # occluded all six correctly loaded needles (runtime diagnostic).
            for row in document['flexbodies'][1:]:
                if not isinstance(row, list):
                    continue
                source_mesh = row[0].removesuffix('__xl410').removesuffix('_xp_rhd')
                assert source_mesh in groups, source_mesh
                assert row[1] in (['percheron_column'], groups[source_mesh]), row
                row[1] = copy.deepcopy(groups[source_mesh])
            changed.append(name)
            dirty = True
        if dirty:
            payload[filename] = json_bytes(documents)
    assert len(changed) == 2, changed
    return changed


def repair_plate_tags(payload):
    count = 0
    for filename in list(payload):
        if not filename.endswith('.materials.json'):
            continue
        materials = json.loads(payload[filename])
        dirty = False
        for material in materials.values():
            for stage in material.get('Stages', []):
                for key, value in list(stage.items()):
                    if isinstance(value, str) and value.startswith('@percheron_uk_licenseplate-'):
                        stage[key] = '@licenseplate-' + value.removeprefix('@percheron_uk_licenseplate-')
                        dirty = True
                        count += 1
        if dirty:
            payload[filename] = json_bytes(materials)
    return count


def stock_material(stock_materials, source, name):
    material = copy.deepcopy(stock_materials[source])
    material['name'] = material['mapTo'] = name
    return material


def append_translated_primitives(target_mesh, source_mesh, primitives, translation, prefix, materials):
    """Append selected faces to the destination's single COLLADA vertex table."""
    # 2026-10-26: COLLADA 1.4.1 mesh is source+, vertices (exactly one),
    # primitives*, extra*. Appending another vertices element after primitives
    # caused BeamNG's DOM resolver to reject its URI and crash on mesh import.
    # Specification: https://www.khronos.org/files/collada_spec_1_4.pdf, mesh.
    source_vertices = source_mesh.findall('c:vertices', NS)
    target_vertices = target_mesh.findall('c:vertices', NS)
    assert len(source_vertices) == len(target_vertices) == 1
    source_vertices, target_vertices = source_vertices[0], target_vertices[0]
    assert [i.get('semantic') for i in target_vertices] == ['POSITION']
    source_position = source_vertices.find("c:input[@semantic='POSITION']", NS).get('source')[1:]
    target_position = target_vertices.find("c:input[@semantic='POSITION']", NS).get('source')[1:]
    sources = {s.get('id'): s for s in source_mesh.findall('c:source', NS)}
    target = next(s for s in target_mesh.findall('c:source', NS) if s.get('id') == target_position)
    points = np.fromstring(sources[source_position].find('c:float_array', NS).text, sep=' ').reshape(-1, 3)
    array = target.find('c:float_array', NS)
    accessor = target.find('.//c:accessor', NS)
    assert int(accessor.get('stride')) == 3
    base = int(accessor.get('count'))
    assert len(np.fromstring(array.text, sep=' ')) == base * 3
    tables = []
    for primitive in primitives:
        inputs = primitive.findall('c:input', NS)
        stride = max(int(i.get('offset')) for i in inputs) + 1
        vertex = next(i for i in inputs if i.get('semantic') == 'VERTEX')
        indices = np.fromstring(primitive.find('c:p', NS).text, sep=' ', dtype=int).reshape(-1, stride)
        tables.append((indices, int(vertex.get('offset'))))
    used = np.unique(np.concatenate([indices[:, column] for indices, column in tables]))
    remap = np.full(len(points), -1, dtype=int)
    remap[used] = np.arange(len(used)) + base
    appended = points[used] + np.asarray(translation)
    array.text = array.text.rstrip() + ' ' + ' '.join(format(v, '.9g') for v in appended.ravel())
    array.set('count', str((base + len(used)) * 3))
    accessor.set('count', str(base + len(used)))
    needed = {i.get('source')[1:] for p in primitives for i in p.findall('c:input', NS)
              if i.get('semantic') != 'VERTEX'}
    identifiers = {e.get('id'): prefix + e.get('id') for key in needed
                   for e in sources[key].iter() if e.get('id')}
    for key in sorted(needed):
        new = copy.deepcopy(sources[key])
        for e in new.iter():
            if e.get('id') in identifiers:
                e.set('id', identifiers[e.get('id')])
            if e.get('source', '').startswith('#'):
                e.set('source', '#' + identifiers[e.get('source')[1:]])
        target_mesh.insert(list(target_mesh).index(target_vertices), new)
    for primitive, (indices, column) in zip(primitives, tables):
        new = copy.deepcopy(primitive)
        for i in new.findall('c:input', NS):
            if i.get('semantic') == 'VERTEX':
                i.set('source', '#' + target_vertices.get('id'))
            else:
                i.set('source', '#' + identifiers[i.get('source')[1:]])
        indices[:, column] = remap[indices[:, column]]
        assert indices[:, column].min() >= base
        new.find('c:p', NS).text = ' '.join(map(str, indices.ravel()))
        new.set('material', materials[new.get('material')])
        extra = target_mesh.find('c:extra', NS)
        target_mesh.insert(list(target_mesh).index(extra) if extra is not None else len(target_mesh), new)


def transplant_tachograph(root, original, suffix, gauge_material, decal_material):
    source_node, source_geo = node_geometry(original, 'percheron_cowl_interior')
    target_node, target_geo = node_geometry(root, 'percheron_cowl_interior_xp_rhd' + suffix)
    source_mesh = source_geo.find('c:mesh', NS)
    target_mesh = target_geo.find('c:mesh', NS)
    symbols = {'percheron_gauges-material': gauge_material, 'percheron_gauges_decals-material': decal_material}
    source_primitives = [p for p in source_mesh.findall('c:triangles', NS) if p.get('material') in symbols]
    assert [int(p.get('count')) for p in source_primitives] == [34, 16]
    sources = {s.get('id'): s for s in source_mesh.findall('c:source', NS)}
    vertices = {v.get('id'): v for v in source_mesh.findall('c:vertices', NS)}
    position_id = next(iter(vertices.values())).find('c:input', NS).get('source')[1:]
    source_points = np.fromstring(sources[position_id].find('c:float_array', NS).text, sep=' ').reshape(-1, 3)
    indices = []
    for p in source_primitives:
        inputs = p.findall('c:input', NS)
        stride = max(int(i.get('offset')) for i in inputs) + 1
        v = next(i for i in inputs if i.get('semantic') == 'VERTEX')
        indices.extend(np.fromstring(p.find('c:p', NS).text, sep=' ', dtype=int).reshape(-1, stride)[:, int(v.get('offset'))])
    face_points = source_points[indices]
    shift = -(face_points[:, 0].min() + face_points[:, 0].max())
    # 2026-10-26: Carry the complete authored front face to its reflected
    # location. Geometry, all UV sets, normals and both material layers stay
    # together, including the D-pad's arrow/OK embossing and printed glyphs.
    assert np.allclose(np.fromstring(source_node.find('c:matrix', NS).text, sep=' ').reshape(4, 4), np.eye(4))
    for primitive in list(target_mesh.findall('c:triangles', NS)):
        if 'gauges' in primitive.get('material', ''):
            target_mesh.remove(primitive)
    prefix = target_geo.get('id') + '__uk_tachograph_'
    append_translated_primitives(target_mesh, source_mesh, source_primitives, (shift, 0, 0), prefix, symbols)
    for source_symbol, name in symbols.items():
        binding = next(b for b in source_node.findall('.//c:instance_material', NS) if b.get('symbol') == source_symbol)
        old = copy.deepcopy(binding)
        target_node.find('.//c:technique_common', NS).append(old)
        clone_binding(root, target_node, source_symbol, name)
        target_node.find('.//c:technique_common', NS).remove(old)
    prune_bindings(target_node, target_geo)
    return {'triangles': 50, 'translationX': float(shift), 'stockUVsAndNormals': True}


def repair_controls(payload, stock, work):
    from mesh_segmentation_transform.mirror_texture_for_rhd import (
        source_dds_codec,
        write_dds,
    )

    original = ET.fromstring(stock.read(VEH + 'percheron.dae'))
    original_materials = json.loads(stock.read(VEH + 'main.materials.json'))
    report = {}
    for suffix, directory in (('', VEH), ('__xl410', VEH + 'xl410_assets/')):
        root = ET.fromstring(payload[directory + 'percheron_handdrive.dae'])
        radio, geometry = node_geometry(root, 'percheron_cb_radio_xp_rhd' + suffix)
        gauge_name = 'percheron_uk_control_surfaces' + suffix
        tacho_decals = 'percheron_uk_tachograph_decals' + suffix
        radio_decals = 'percheron_uk_radio_decals' + suffix
        materials = {gauge_name: stock_material(original_materials, 'percheron_gauges', gauge_name),
                     gauge_name + '_on': stock_material(original_materials, 'percheron_gauges_on', gauge_name + '_on'),
                     tacho_decals: stock_material(original_materials, 'percheron_gauges_decals', tacho_decals)}
        replacements = {'percheron_gauges_beamxp_tc_2' + suffix: gauge_name,
                        'percheron_gauges_decals_beamxp_tc' + suffix: radio_decals}
        for old, new in replacements.items():
            clone_binding(root, radio, old, new)
        for primitive in geometry.find('c:mesh', NS):
            if primitive.get('material') in replacements:
                primitive.set('material', replacements[primitive.get('material')])
        prune_bindings(radio, geometry)
        corrected = json.loads(payload[directory + 'beamxp_texture_correction.materials.json'])
        material = copy.deepcopy(corrected['percheron_gauges_decals_beamxp_tc' + suffix])
        material['name'] = material['mapTo'] = radio_decals
        for key in ('baseColorMap', 'opacityMap'):
            source = material['Stages'][0][key].lstrip('/')
            before = np.asarray(Image.open(BytesIO(payload[source])).convert('RGBA'))
            assert before.shape[:2] == (512, 512)
            after = before.copy()
            # 2026-10-26: The SQ lettering shares an irregular decal with the
            # curved knob scale. Reflect just the letters, leaving the mirrored
            # scale on the correct side of the knob. Colour and opacity agree.
            after[50:69, 188:216] = before[50:69, 188:216][:, ::-1]
            old_file = work / (radio_decals + '_' + key + '_source.dds')
            new_file = work / (radio_decals + '_' + key + '.dds')
            old_file.write_bytes(payload[source])
            write_dds(new_file, np.ascontiguousarray(after), codec=source_dds_codec(old_file),
                      source=old_file, changed=np.any(after != before, axis=2))
            target = directory + new_file.name
            payload[target] = new_file.read_bytes()
            material['Stages'][0][key] = '/' + target
        materials[radio_decals] = material
        for filename in list(payload):
            if not filename.startswith(directory + 'jbeam/') or not filename.endswith('.jbeam'):
                continue
            documents = parts(payload[filename])
            dirty = False
            for document in documents.values():
                glow = document.get('glowMap', {})
                old_switch = glow.get('percheron_gauges_beamxp_tc_2' + suffix)
                if old_switch:
                    # 2026-10-26: common/jbeam/materials.lua switches the whole PBR
                    # material. The corrected surfaces need their own aligned
                    # lit variant as well as the normal daylight material.
                    switch = copy.deepcopy(old_switch)
                    switch['off'] = gauge_name
                    switch['on'] = gauge_name + '_on'
                    glow[gauge_name] = switch
                    dirty = True
            if dirty:
                payload[filename] = json_bytes(documents)
        report[suffix or 'main21'] = transplant_tachograph(root, original, suffix, gauge_name, tacho_decals)
        payload[directory + 'percheron_handdrive.dae'] = xml_bytes(root)
        payload[directory + 'percheron_uk_controls.materials.json'] = json_bytes(materials)
    return report


def repair(payload, stock, work):
    report = {'date': '2026-10-26', 'gaugeSupportParts': repair_gauge_support(payload, stock),
              'plateTagsCorrected': repair_plate_tags(payload), 'controls': repair_controls(payload, stock, work)}
    for name in list(payload):
        if not name.endswith('structure_fixes.report.json'):
            continue
        data = json.loads(payload[name])
        for config in data['configs'].values():
            for candidate in config['candidates']:
                if candidate.get('meshes') in (['percheron_gauges_cluster'], ['percheron_gauges_screen']):
                    candidate['targetGroups'] = ['percheron_dashboard']
                    candidate['reason'] = 'UK finishing fix: retain the authored dashboard support shared with the needles.'
                    candidate.pop('supportReach', None)
                    candidate.pop('supportChange', None)
        data.setdefault('postBuild', {})['inGameVisualRepairs'] = report
        payload[name] = json_bytes(data)
    payload['handedness_conversion/uk_visual_repairs.json'] = json_bytes(report)
    manifest_path = 'handedness_conversion/uk_final_manifest.json'
    if manifest_path in payload:
        manifest = json.loads(payload[manifest_path])
        manifest.setdefault('postBuild', {})['inGameVisualRepairs'] = report
        payload[manifest_path] = json_bytes(manifest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('input', 'output', 'stock', 'work'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists(), args.output
    args.work.mkdir(parents=True, exist_ok=False)
    payload = read_zip(args.input)
    with zipfile.ZipFile(args.stock) as stock:
        report = repair(payload, stock, args.work)
    with zipfile.ZipFile(args.output, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in sorted(payload.items()):
            archive.writestr(name, data)
    (args.work / 'report.json').write_bytes(json_bytes(report))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
