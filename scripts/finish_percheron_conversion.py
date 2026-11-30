"""2026-11-18: Finish one current BeamXP Percheron export without altering its source.

Restore exterior door UVs, add selectable imperial instruments (RHD default,
optional on vanilla LHD), and name the existing plate design UK Modern. Requires the supplied
80 mph colour/glow PNGs via --mph-artwork. Output must be a new ZIP; install it
in place of the input conversion, not alongside it.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import os
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.finish_percheron_uk import (
    NS,
    VEH,
    json_bytes,
    parts,
    patch_doors,
    read_zip,
    xml_bytes,
)
from scripts.run_in_scratch import scratch_workspace

DAE = VEH + 'percheron_handdrive.dae'
JBEAM = VEH + 'jbeam/handdrive_visual_conversion.jbeam'
METRIC_PART = 'percheron_gauges_xp_rhd'
IMPERIAL_PART = METRIC_PART + '_imperial'
METRIC_MESH = 'percheron_gauges_cluster_xp_rhd'
IMPERIAL_MESH = METRIC_MESH + '_imperial'
MATERIAL = 'percheron_gauges_beamxp_80mph'
STOCK_INTERIOR = VEH + 'jbeams/body/percheron_interior.jbeam'
LHD_METRIC_PART = 'percheron_gauges'
LHD_IMPERIAL_PART = 'percheron_gauges_beamxp_imperial'
LHD_METRIC_MESH = 'percheron_gauges_cluster'
LHD_IMPERIAL_MESH = LHD_METRIC_MESH + '_beamxp_imperial'
GAUGE_PATH = ['Frame', 'Cab', 'Interior', 'Dashboard', 'Gauges']
MANIFEST = 'handedness_conversion/market_finish.json'
MPH_PER_MS = 3600 / 1609.344
DEG_PER_MPH = 3.1224
ZERO_MPH_DEG = -124.906
PLATE_RUNTIME = (
    'lua/ge/extensions/beamxpPlateLoader.lua',
    'lua/ge/extensions/beamxpTrailerPlates.lua',
    'scripts/beamxpPlateLoader/modScript.lua',
    'scripts/beamxpTrailerPlates/modScript.lua',
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _clone_cluster(root, source, source_name, target_name, suffix):
    nodes = source.findall('.//c:visual_scene//c:node', NS)
    matches = [n for n in nodes if n.get('name') == source_name]
    require(len(matches) == 1, f'Expected one gauge cluster: {source_name}')
    node = matches[0]
    require(not any(n.get('name') == target_name for n in root.findall('.//c:visual_scene//c:node', NS)),
            'Imperial cluster already exists')
    instance = node.find('c:instance_geometry', NS)
    geometry_id = instance.get('url')[1:]
    library = root.find('c:library_geometries', NS)
    geometry = next(g for g in source.find('c:library_geometries', NS) if g.get('id') == geometry_id)
    clone, mesh = copy.deepcopy(node), copy.deepcopy(geometry)
    # 2026-11-18: Clone IDs and local references together; both gauge choices
    # remain independent meshes with identical placement, UVs and deformation.
    ids = {e.get('id'): e.get('id') + suffix for element in (clone, mesh)
           for e in element.iter() if e.get('id')}
    for element in (clone, mesh):
        for entry in element.iter():
            if entry.get('id') in ids:
                entry.set('id', ids[entry.get('id')])
            for key, value in list(entry.attrib.items()):
                if value.startswith('#') and value[1:] in ids:
                    entry.set(key, '#' + ids[value[1:]])
    clone.set('name', target_name)
    clone.find('c:instance_geometry', NS).set('name', target_name)
    old_symbol = 'percheron_gauges-material'
    bindings = [b for b in clone.findall('.//c:instance_material', NS) if b.get('symbol') == old_symbol]
    primitives = [p for p in mesh.find('c:mesh', NS) if p.get('material') == old_symbol]
    require(len(bindings) == 1 and len(primitives) == 1,
            'Gauge cluster no longer uses the original dial atlas; reassess its UV layout')
    materials = root.find('c:library_materials', NS)
    material = copy.deepcopy(next(m for m in materials if '#' + m.get('id') == bindings[0].get('target')))
    material.set('id', MATERIAL + '-material')
    material.set('name', MATERIAL)
    bindings[0].set('symbol', MATERIAL + '-material')
    bindings[0].set('target', '#' + MATERIAL + '-material')
    primitives[0].set('material', MATERIAL + '-material')
    if not any(m.get('id') == material.get('id') for m in materials):
        materials.append(material)
    require({b.get('target')[1:] for b in clone.findall('.//c:instance_material', NS)}
            <= {m.get('id') for m in materials}, 'Stock gauge material bindings are missing from the converted DAE')
    library.append(mesh)
    parent = next(p for p in source.iter() if node in list(p))
    if source is not root:
        # 2026-11-21: The stock cluster is authored in vehicle coordinates.
        # Copy its actual mesh/matrix, never unmirror the corrected RHD copy.
        require(parent.tag == '{' + NS['c'] + '}visual_scene', 'Stock gauge cluster has an unexpected parent transform')
        require(root.find('c:asset/c:unit', NS).attrib == source.find('c:asset/c:unit', NS).attrib,
                'Stock and converted gauge mesh units differ')
        parent = root.find('c:library_visual_scenes/c:visual_scene', NS)
    parent.append(clone)


def clone_imperial_cluster(payload, stock=None):
    root = ET.fromstring(payload[DAE])
    _clone_cluster(root, root, METRIC_MESH, IMPERIAL_MESH, '_imperial')
    if stock is not None:
        source = ET.fromstring(stock.read(VEH + 'percheron.dae'))
        _clone_cluster(root, source, LHD_METRIC_MESH, LHD_IMPERIAL_MESH, '_beamxp_imperial')
    payload[DAE] = xml_bytes(root)


def _imperial_instruments(metric, metric_mesh, imperial_mesh):
    imperial = copy.deepcopy(metric)
    header = imperial['props'][0]
    speeds = [r for r in imperial['props'][1:] if isinstance(r, list) and r[0] == 'wheelspeed']
    require(len(speeds) == 1, 'Expected exactly one speedometer needle')
    speed = speeds[0]
    require(speed[header.index('rotation')] == {'x': 0, 'y': 0, 'z': -7.4}, 'Unexpected speed needle rotation')
    require([speed[header.index(k)] for k in ('min', 'max', 'offset', 'multiplier')]
            == [0, 36.1, -18.05, 1], 'Speedometer has already been recalibrated')
    placement = next((item for item in speed[len(header):] if isinstance(item, dict)
                      and 'baseRotationGlobal' in item), {})
    require(placement.get('baseRotationGlobal', {}).get('z') == 10, 'Speed needle rest orientation changed')
    # 2026-11-21: vehicle/props.lua::updateProp passes clamp(value * multiplier,
    # min, max) + offset to propUpdate. The supplied face spans -124.906 degrees
    # plus 3.1224 degrees/mph; retain each hand's complete fitted needle frame.
    speed[header.index('rotation')]['z'] = -DEG_PER_MPH
    for key, value in {'min': 0, 'max': 80, 'offset': (ZERO_MPH_DEG - 10) / DEG_PER_MPH,
                       'multiplier': MPH_PER_MS}.items():
        speed[header.index(key)] = value
    flex_header = imperial['flexbodies'][0]
    mesh_index = flex_header.index('mesh')
    clusters = [r for r in imperial['flexbodies'][1:] if isinstance(r, list) and r[mesh_index] == metric_mesh]
    require(len(clusters) == 1, 'Expected one gauge cluster flexbody')
    clusters[0][mesh_index] = imperial_mesh
    imperial.setdefault('glowMap', {})[MATERIAL] = {
        'simpleFunction': 'lowhighbeam_filament', 'off': MATERIAL, 'on': MATERIAL + '_on',
        'materialEmissiveScaling': {'on_max': 1},
    }
    for document, unit, label in ((metric, 'metric', 'Gauges - Metric (km/h)'),
                                  (imperial, 'imperial', 'Gauges - Imperial (mph)')):
        document['information']['name'] = label
        # 2026-11-21: The finishing pass introduces a genuine choice into what
        # may have been a fixed auxiliary dependency in the raw conversion.
        document['information']['isAuxiliary'] = False
        # 2026-11-18: gauges/analogOdometer.lua::initSecondStage consumes unit;
        # gauges/genericGauges.lua::initSecondStage overlays configuration on
        # UI settings. Explicit units keep the selectable metric LCD metric too.
        document['analogOdometer']['configuration']['unit'] = unit
        document['gauge']['configuration']['uiUnitLength'] = unit
    return imperial


def _gauge_slots(documents, metric_part, default):
    # 2026-11-21: io.lua/getSlotInfoDataForUi displays the parent slot's
    # description. Preserve its path, compatibility and authored slot options.
    from beamxp.jbeam_structure_visuals import _set_field
    from beamxp.jbeam_structures import _table_rows

    changed = 0
    for document in documents.values():
        for section in ('slots', 'slots2'):
            for _index, header, values, row in _table_rows(document.get(section, [])):
                if row.get('default') == metric_part:
                    _set_field(values, header, 'default', default)
                    _set_field(values, header, 'description', 'Gauges')
                    changed += 1
    return changed


def configure_instruments(payload):
    from beamxp.conversion_family import dependency_type

    documents = parts(payload[JBEAM])
    require(METRIC_PART in documents and IMPERIAL_PART not in documents, 'Expected an unfinished converted gauge part')
    metric = documents[METRIC_PART]
    require(metric['slotType'] in {'percheron_gauges', dependency_type('percheron', 'RHD', 'percheron_gauges')},
            'Unexpected gauge slot type')
    imperial = _imperial_instruments(metric, METRIC_MESH, IMPERIAL_MESH)
    documents[IMPERIAL_PART] = imperial
    defaults = _gauge_slots(documents, METRIC_PART, IMPERIAL_PART)
    require(defaults > 0, 'No converted dashboard gauge default found')
    payload[JBEAM] = json_bytes(documents)
    configs = []
    for name in sorted(payload):
        if not name.startswith(VEH) or not name.endswith('_rhd.pc'):
            continue
        pc = parts(payload[name])
        # 2026-11-21: fillSlots_rec supplies omitted choices from the parent.
        # Copy-and-edit exports keep those choices implicit; the default above
        # already selects imperial. Only existing explicit answers need edits.
        if 'parts' in pc:
            require(isinstance(pc['parts'], dict), f'Unsupported configuration structure: {name}')
            for key, value in pc['parts'].items():
                if value == METRIC_PART:
                    pc['parts'][key] = IMPERIAL_PART
        elif 'partsTree' in pc:
            require(isinstance(pc['partsTree'], dict), f'Unsupported configuration structure: {name}')
            pending = [pc['partsTree']]
            while pending:
                node = pending.pop()
                if node.get('chosenPartName') == METRIC_PART:
                    node['chosenPartName'] = IMPERIAL_PART
                pending.extend(node.get('children', {}).values())
        payload[name] = json_bytes(pc)
        configs.append(Path(name).stem)
    require(configs, 'No RHD configurations found')
    return {'metricPart': METRIC_PART, 'imperialPart': IMPERIAL_PART,
            'default': 'imperial', 'slotPath': GAUGE_PATH, 'configs': configs, 'needleDegreesPerMph': DEG_PER_MPH}


def configure_lhd_instruments(payload, stock):
    require(STOCK_INTERIOR not in payload, 'Input overrides the stock interior; use a fresh BeamXP build')
    documents = parts(stock.read(STOCK_INTERIOR))
    require(LHD_METRIC_PART in documents, 'Original LHD gauges are missing')
    metric = documents[LHD_METRIC_PART]
    require(metric['slotType'] == 'percheron_gauges', 'Unexpected stock gauge slot type')
    imperial = _imperial_instruments(metric, LHD_METRIC_MESH, LHD_IMPERIAL_MESH)
    # 2026-11-21: common/jbeam/io.lua::getCompatiblePartNamesForSlot accepts
    # this unique part through the native percheron_gauges type. Publish only
    # the new option; stock labels, defaults and display settings stay native.
    generated = parts(payload[JBEAM])
    require(LHD_IMPERIAL_PART not in generated, 'LHD imperial cluster already exists')
    generated[LHD_IMPERIAL_PART] = imperial
    payload[JBEAM] = json_bytes(generated)
    return {'metricPart': LHD_METRIC_PART, 'imperialPart': LHD_IMPERIAL_PART,
            'default': 'metric', 'slotPath': GAUGE_PATH}


def add_mph_artwork(payload, stock, artwork, work):
    from mesh_segmentation_transform.mirror_texture_for_rhd import (
        source_dds_codec,
        write_dds,
    )

    replacements = {}
    for layer in ('b', 'g'):
        basename = f'percheron_gauges_{layer}.color'
        source = work / f'{basename}.dds'
        source.write_bytes(stock.read(VEH + source.name))
        before = np.asarray(Image.open(source).convert('RGBA'))
        after = np.asarray(Image.open(artwork / f'{basename}.png').convert('RGBA'))
        require(before.shape == after.shape == (1024, 1024, 4), 'Unexpected speedometer atlas size')
        changed = np.any(before != after, axis=2)
        outside = changed.copy()
        outside[677:898, 486:730] = False
        require(changed.any() and not outside.any(), f'Artwork changes pixels outside the supplied speedometer dial: {layer}')
        filename = VEH + f'{MATERIAL}_{layer}.color.dds'
        target = work / Path(filename).name
        write_dds(target, np.ascontiguousarray(after), codec=source_dds_codec(source),
                  source=source, changed=changed)
        payload[filename] = target.read_bytes()
        for extension in ('.png', '.dds'):
            replacements['/' + VEH + basename + extension] = '/' + filename
    originals = parts(stock.read(VEH + 'main.materials.json'))
    materials = {}
    for suffix in ('', '_on'):
        material = copy.deepcopy(originals['percheron_gauges' + suffix])
        material['name'] = material['mapTo'] = MATERIAL + suffix
        for stage in material['Stages']:
            for key, value in list(stage.items()):
                if isinstance(value, str) and value in replacements:
                    stage[key] = replacements[value]
        materials[MATERIAL + suffix] = material
    payload[VEH + 'beamxp_80mph.materials.json'] = json_bytes(materials)


def finish_plates(payload):
    filename = VEH + 'jbeam/bhdc_licenseplates.jbeam'
    documents = parts(payload[filename])
    designs = [(key, p) for key, p in documents.items() if p.get('slotType') == 'licenseplate_design_2_1']
    require(len(designs) == 1, 'Expected one bundled UK Modern plate design')
    part_id, design = designs[0]
    require(design.get('beamxpLoadTimePlates') == 1, 'Bundled design lacks current plate runtime opt-in')
    require(all(name in payload for name in PLATE_RUNTIME), 'Current front/rear and trailer plate runtime must be included')
    path = design['licenseplate_path'].lstrip('/')
    paths = (path, path.removesuffix('.json') + '.sktemplate.json')
    for path in paths:
        document = parts(payload[path])
        formats = document.get('format') or document.get('data', {}).get('format', {})
        require({'52-11', 'bhdc-rear-wide'} <= formats.keys(), 'Front/rear plate formats are missing')

        def check_assets(value):
            if isinstance(value, dict):
                for child in value.values():
                    check_assets(child)
            elif isinstance(value, list):
                for child in value:
                    check_assets(child)
            elif isinstance(value, str) and value.lstrip('/').startswith('vehicles/common/licenseplates/bhdc'):
                require(value.lstrip('/') in payload, f'Bundled plate asset missing: {value}')

        check_assets(document)
        document['name'] = 'UK Modern'
        payload[path] = json_bytes(document)
    design['information']['name'] = 'UK Modern'
    payload[filename] = json_bytes(documents)
    return {'designPart': part_id, 'name': 'UK Modern', 'templates': list(paths),
            'runtimePreserved': list(PLATE_RUNTIME)}


def version_finished_dae(payload):
    # 2026-11-22: Native ZIP loads reuse percheron_handdrive.cdae from the raw
    # conversion, which has no imperial meshes. A content-based resource path
    # separates the finished geometry and changes again when a rebuild changes
    # it. JBeam references the contained mesh names, which remain unchanged.
    data = payload[DAE]
    digest = hashlib.sha256(data).hexdigest()
    path = VEH + 'percheron_ukdm_' + digest[:16] + '.dae'
    require(path not in payload, f'Finished mesh resource already exists: {path}')
    payload[path] = payload.pop(DAE)
    return {'source': DAE, 'path': path, 'sha256': digest}


def finish(payload, stock, artwork, work):
    require(MANIFEST not in payload, 'This archive is already finished; use a fresh BeamXP build')
    before = {name: hashlib.sha256(data).hexdigest() for name, data in payload.items()}
    doors = patch_doors(payload, stock)
    clone_imperial_cluster(payload, stock)
    instruments = configure_instruments(payload)
    instruments['lhd'] = configure_lhd_instruments(payload, stock)
    add_mph_artwork(payload, stock, artwork, work)
    plates = finish_plates(payload)
    # 2026-11-18: The current export already bundles rear formats and coupling
    # hooks. Preserve all such files and its completed physical/correction data.
    allowed = {DAE, JBEAM, VEH + 'jbeam/bhdc_licenseplates.jbeam', *plates['templates'],
               *(VEH + name + '.pc' for name in instruments['configs'])}
    changed = {name for name, digest in before.items() if hashlib.sha256(payload[name]).hexdigest() != digest}
    require(changed <= allowed, f'Unexpected changed files: {sorted(changed - allowed)}')
    geometry = version_finished_dae(payload)
    return {'version': 4, 'doors': doors, 'instruments': instruments, 'plates': plates, 'geometry': geometry,
            'changedInputFiles': sorted(changed), 'unchangedInputFiles': len(before) - len(changed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'stock', 'mph-artwork', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--scratch-parent', type=Path)
    args = parser.parse_args()
    require(args.output.suffix.lower() == '.zip', 'Output must be a ZIP')
    require(not args.output.exists(), f'Output already exists: {args.output}')
    inputs = [args.input, args.stock, *(args.mph_artwork / f'percheron_gauges_{x}.color.png' for x in ('b', 'g'))]
    hashes = {str(p.resolve()): file_hash(p) for p in inputs}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # 2026-11-18: A current input is ~193 MB. Only DDS intermediates and the
    # final archive touch disk; reserve 0.5 GB plus the workspace's 10 GB margin.
    with scratch_workspace(args.scratch_parent or args.output.parent, peak_gb=0.5) as work:
        print(f'Finishing {args.input.name} in {work}', flush=True)
        payload = read_zip(args.input)
        with zipfile.ZipFile(args.stock) as stock:
            report = finish(payload, stock, args.mph_artwork, work)
        require(hashes == {str(p.resolve()): file_hash(p) for p in inputs}, 'An input changed during finishing')
        report['inputs'] = hashes
        payload[MANIFEST] = json_bytes(report)
        payload['handedness_conversion/README_MARKET_FINISH.txt'] = (
            b'Percheron BeamXP finishing pass\n'
            b'Use this ZIP instead of the input conversion; the stock Percheron is required.\n'
            b'Parts menu: Frame > Cab > Interior > Dashboard > Gauges.\n'
            b'Gauges - Imperial (mph) is the RHD default; choose Gauges - Metric (km/h) for the original dial.\n'
            b'The vanilla LHD vehicle also offers Imperial (mph); its original Gauges remain the default.\n'
            b'The added gauge choices set odometer, trip, range and cruise-display length units.\n'
            b'Vanilla LHD gauges retain their original display settings; no stock interior file is replaced.\n'
            b'Both door exteriors retain their correct-side stock UVs; interior UVs and geometry are preserved.\n'
            b'UK Modern plate artwork, fonts and rear/trailer runtime are bundled. Registrations are unchanged.\n'
            b'BeamXP exhaust, physical JBeam and texture corrections are preserved.\n'
            b'Run the finishing script again against each fresh BeamXP build.\n'
        )
        fd, temporary = tempfile.mkstemp(prefix=args.output.stem + '-', suffix='.tmp', dir=args.output.parent)
        os.close(fd)
        temporary = Path(temporary)
        try:
            with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for name, data in sorted(payload.items()):
                    require(not Path(name).is_absolute() and '..' not in Path(name).parts, f'Invalid archive path: {name}')
                    archive.writestr(name, data)
            with zipfile.ZipFile(temporary) as archive:
                require(archive.testzip() is None, 'Finished archive CRC check failed')
            # 2026-11-18: Windows rename refuses an existing destination; the
            # input and installed mod are never overwritten by this command.
            require(not args.output.exists(), f'Output appeared during finishing: {args.output}')
            os.rename(temporary, args.output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f'Wrote {len(report["instruments"]["configs"])} configurations: {args.output}', flush=True)


if __name__ == '__main__':
    main()
