"""2026-11-18: Selectable instruments and preservation of current build output."""

import copy
from xml.etree import ElementTree as ET

import pytest

from scripts import finish_percheron_conversion as finish


def gauge_payload():
    metric = {
        'information': {'name': 'Gauges RHD', 'value': 280},
        'slotType': 'percheron_gauges',
        'flexbodies': [['mesh', '[group]:'], [finish.METRIC_MESH, ['dashboard']],
                       ['screen', ['dashboard'], {'deformGroup': 'break'}]],
        'props': [['func', 'mesh', 'rotation', 'min', 'max', 'offset', 'multiplier'],
                  ['wheelspeed', 'needle', {'x': 0, 'y': 0, 'z': -7.4}, 0, 36.1, -18.05, 1,
                   {'baseRotationGlobal': {'x': 66.9, 'y': 0, 'z': 10},
                    'baseTranslationGlobal': {'x': -0.7, 'y': -2.9, 'z': 2.2}, 'idRef': 'dash'}],
                  ['rpm', 'rpm_needle', {'x': 0, 'y': 0, 'z': -0.08}, 0, 3250, -1625, 1]],
        'analogOdometer': {'configuration': {'unit': 'metric', 'materialName': '@odo'}},
        'gauge': {'configuration': {'materialName': '@screen'}},
        'controller': [['fileName'], ['gauges/analogOdometer'], ['gauges/genericGauges']],
    }
    return {finish.JBEAM: finish.json_bytes({finish.METRIC_PART: metric, 'dashboard': {
        'slots2': [['name', 'allowTypes', 'denyTypes', 'default', 'description'],
                   ['gauges_converted', ['percheron_gauges'], [], finish.METRIC_PART, 'Gauges']],
        'nodes': [['id', 'posX', 'posY', 'posZ'], ['dash', 1, 2, 3]],
    }}), finish.VEH + 'test_rhd.pc': finish.json_bytes({
        'format': 2, 'licenseName': 'AB26 XYZ', 'parts': {
            'percheron_gauges': finish.METRIC_PART, 'gauges_converted': finish.METRIC_PART,
            'exhaust': 'rerouted_exhaust'}, 'vars': {'$height': 1},
    })}


def test_units_are_selectable_with_unchanged_physical_frames_and_other_instruments():
    payload = gauge_payload()
    original = finish.parts(payload[finish.JBEAM])
    pc = finish.parts(payload[finish.VEH + 'test_rhd.pc'])
    result = finish.configure_instruments(payload)
    documents = finish.parts(payload[finish.JBEAM])
    metric, imperial = documents[finish.METRIC_PART], documents[finish.IMPERIAL_PART]
    assert metric['props'] == original[finish.METRIC_PART]['props']
    assert metric['flexbodies'] == original[finish.METRIC_PART]['flexbodies']
    assert imperial['props'][2:] == metric['props'][2:]
    assert imperial['props'][1][-1] == metric['props'][1][-1]
    assert imperial['flexbodies'][1][1:] == metric['flexbodies'][1][1:]
    assert imperial['flexbodies'][2:] == metric['flexbodies'][2:]
    assert imperial['controller'] == metric['controller']
    assert documents['dashboard']['nodes'] == original['dashboard']['nodes']
    assert documents['dashboard']['slots2'][1][3] == finish.IMPERIAL_PART
    assert documents['dashboard']['slots2'][1][4] == 'Gauges'
    for document, unit in ((metric, 'metric'), (imperial, 'imperial')):
        assert document['slotType'] == 'percheron_gauges'
        assert document['analogOdometer']['configuration']['unit'] == unit
        assert document['gauge']['configuration']['uiUnitLength'] == unit
    for key in ('percheron_gauges', 'gauges_converted'):
        pc['parts'][key] = finish.IMPERIAL_PART
    assert finish.parts(payload[finish.VEH + 'test_rhd.pc']) == pc
    assert result['default'] == 'imperial'
    assert imperial['glowMap'][finish.MATERIAL]['on'] == finish.MATERIAL + '_on'


def test_scoped_conversion_gauges_keep_both_units_visible_and_compatible():
    from beamxp.conversion_family import dependency_type

    payload = gauge_payload()
    documents = finish.parts(payload[finish.JBEAM])
    kind = dependency_type('percheron', 'RHD', 'percheron_gauges')
    documents[finish.METRIC_PART]['slotType'] = kind
    documents[finish.METRIC_PART]['information']['isAuxiliary'] = True
    documents['dashboard']['slots2'][1][1] = [kind]
    payload[finish.JBEAM] = finish.json_bytes(documents)
    finish.configure_instruments(payload)
    documents = finish.parts(payload[finish.JBEAM])
    for part in (finish.METRIC_PART, finish.IMPERIAL_PART):
        assert documents[part]['slotType'] == kind
        assert documents[part]['information']['isAuxiliary'] is False
        assert 'RHD' not in documents[part]['information']['name']
    assert documents['dashboard']['slots2'][1][1] == [kind]


def test_lhd_choice_adds_only_new_part_without_overriding_stock_or_fitting_rhd():
    from types import SimpleNamespace

    from beamxp import hand_drive_core as core
    from beamxp.conversion_family import dependency_type

    payload = gauge_payload()
    documents = finish.parts(payload[finish.JBEAM])
    source = copy.deepcopy(documents[finish.METRIC_PART])
    source['flexbodies'][1][0] = finish.LHD_METRIC_MESH
    source['props'][1][1] = 'stock_needle'
    source['props'][1][-1]['baseTranslationGlobal']['x'] = .7
    stock_docs = {finish.LHD_METRIC_PART: source,
                  'dashboard': {'slots2': [['name', 'allowTypes', 'denyTypes', 'default', 'description'],
                    ['percheron_gauges', ['percheron_gauges'], [], finish.LHD_METRIC_PART, 'Gauges',
                     {'coreSlot': True, 'nodeMove': {'y': .2}}]]},
                  'other_part': {'slotType': 'other', 'nodes': [['id', 'posX'], ['keep', 1.25]]}}
    raw = finish.json_bytes(stock_docs).replace(b'"other_part":', b'// Retain this authored comment.\n"other_part":')
    kind = dependency_type('percheron', 'RHD', 'percheron_gauges')
    documents[finish.METRIC_PART]['slotType'] = kind
    documents['dashboard']['slots2'][1][1] = [kind]
    payload[finish.JBEAM] = finish.json_bytes(documents)
    finish.configure_instruments(payload)
    before = copy.deepcopy(payload)
    before_parts = finish.parts(before[finish.JBEAM])
    report = finish.configure_lhd_instruments(payload, SimpleNamespace(read=lambda name: raw))
    assert finish.STOCK_INTERIOR not in payload
    assert payload.keys() == before.keys()
    assert {name: data for name, data in payload.items() if name != finish.JBEAM} == {
        name: data for name, data in before.items() if name != finish.JBEAM}
    generated = finish.parts(payload[finish.JBEAM])
    imperial = generated[finish.LHD_IMPERIAL_PART]
    assert generated.keys() - before_parts.keys() == {finish.LHD_IMPERIAL_PART}
    assert {name: part for name, part in generated.items() if name != finish.LHD_IMPERIAL_PART} == before_parts
    assert finish.LHD_METRIC_PART not in generated
    assert report['default'] == 'metric'
    assert report['slotPath'] == ['Frame', 'Cab', 'Interior', 'Dashboard', 'Gauges']
    assert imperial['flexbodies'][1][0] == finish.LHD_IMPERIAL_MESH
    assert imperial['props'][1][1] == 'stock_needle'
    assert imperial['props'][1][-1] == source['props'][1][-1]
    assert imperial['props'][2:] == source['props'][2:]
    assert imperial['analogOdometer']['configuration']['unit'] == 'imperial'
    assert imperial['gauge']['configuration']['uiUnitLength'] == 'imperial'
    assert not imperial['information']['isAuxiliary']
    lhd = core.extract_slot_defs('"dashboard":' + finish.json_bytes(stock_docs['dashboard']).decode())[0]
    rhd = core.extract_slot_defs('"dashboard":' + finish.json_bytes(generated['dashboard']).decode())[0]
    assert core.part_fits_slot([imperial['slotType']], lhd)
    assert not core.part_fits_slot([imperial['slotType']], rhd)
    assert not core.part_fits_slot([generated[finish.IMPERIAL_PART]['slotType']], lhd)


def test_lhd_finishing_rejects_an_existing_stock_interior_override():
    payload = gauge_payload()
    payload[finish.STOCK_INTERIOR] = b'{}'
    before = copy.deepcopy(payload)
    with pytest.raises(ValueError, match='overrides the stock interior'):
        finish.configure_lhd_instruments(payload, None)
    assert payload == before


@pytest.mark.parametrize('tree', [False, True])
def test_finishing_respects_implicit_and_hierarchical_gauge_choices(tree):
    payload = gauge_payload()
    pc = {'mainPartName': 'percheron', 'custom': 'keep'}
    if tree:
        pc['partsTree'] = {'children': {'gauges': {'chosenPartName': finish.METRIC_PART, 'note': 'keep'}}}
    else:
        pc['parts'] = {'interior': 'interior_rhd'}
    payload[finish.VEH + 'test_rhd.pc'] = finish.json_bytes(pc)
    finish.configure_instruments(payload)
    actual = finish.parts(payload[finish.VEH + 'test_rhd.pc'])
    if tree:
        pc['partsTree']['children']['gauges']['chosenPartName'] = finish.IMPERIAL_PART
    assert actual == pc
    documents = finish.parts(payload[finish.JBEAM])
    assert documents['dashboard']['slots2'][1][3] == finish.IMPERIAL_PART


@pytest.mark.parametrize('mph, angle', [(-10, -124.906), (0, -124.906), (20, -62.458),
                                       (40, -0.01), (60, 62.438), (80, 124.886), (100, 124.886)])
def test_needle_reaches_supplied_dial_ticks_and_clamps_at_end_stops(mph, angle):
    payload = gauge_payload()
    finish.configure_instruments(payload)
    table = finish.parts(payload[finish.JBEAM])[finish.IMPERIAL_PART]['props']
    row = dict(zip(table[0], table[1]))
    metres_per_second = mph * 1609.344 / 3600
    value = min(max(metres_per_second * row['multiplier'], row['min']), row['max']) + row['offset']
    assert 10 - row['rotation']['z'] * value == pytest.approx(angle, abs=0.001)


def test_changed_needle_frame_requires_reassessment():
    payload = gauge_payload()
    documents = finish.parts(payload[finish.JBEAM])
    documents[finish.METRIC_PART]['props'][1][-1]['baseRotationGlobal']['z'] = 0
    payload[finish.JBEAM] = finish.json_bytes(documents)
    with pytest.raises(ValueError, match='rest orientation changed'):
        finish.configure_instruments(payload)


@pytest.mark.parametrize('with_lhd', [False, True])
def test_mph_mesh_is_independent_and_original_cluster_is_untouched(with_lhd):
    source = f'''<COLLADA xmlns="{finish.NS['c']}">
      <asset><unit name="meter" meter="1"/></asset>
      <library_materials><material id="percheron_gauges-material" name="percheron_gauges"><instance_effect url="#effect"/></material></library_materials>
      <library_effects><effect id="effect"/></library_effects>
      <library_geometries><geometry id="cluster"><mesh>
        <source id="position"><float_array id="array">0 0 0 1 0 0 0 1 0</float_array><technique_common><accessor source="#array"/></technique_common></source>
        <vertices id="vertices"><input semantic="POSITION" source="#position"/></vertices>
        <triangles material="percheron_gauges-material" count="1"><input semantic="VERTEX" source="#vertices" offset="0"/><p>0 1 2</p></triangles>
      </mesh></geometry></library_geometries>
      <library_visual_scenes><visual_scene><node id="{finish.METRIC_MESH}" name="{finish.METRIC_MESH}">
        <matrix>1 0 0 2 0 1 0 3 0 0 1 4 0 0 0 1</matrix>
        <instance_geometry url="#cluster"><bind_material><technique_common><instance_material symbol="percheron_gauges-material" target="#percheron_gauges-material"/></technique_common></bind_material></instance_geometry>
      </node></visual_scene></library_visual_scenes></COLLADA>'''
    original = ET.fromstring(source)
    payload = {finish.DAE: source.encode()}
    stock = None
    if with_lhd:
        from types import SimpleNamespace

        lhd_source = source.replace(finish.METRIC_MESH, finish.LHD_METRIC_MESH).replace('1 0 0 2', '1 0 0 12')
        stock = SimpleNamespace(read=lambda name: lhd_source.encode())
    finish.clone_imperial_cluster(payload, stock)
    root = ET.fromstring(payload[finish.DAE])
    ids = [e.get('id') for e in root.iter() if e.get('id')]
    assert len(ids) == len(set(ids))
    for element in root.iter():
        for value in element.attrib.values():
            if value.startswith('#'):
                assert value[1:] in ids
    for query in ('.//c:geometry[@id="cluster"]', f'.//c:node[@id="{finish.METRIC_MESH}"]'):
        assert ET.tostring(root.find(query, finish.NS)) == ET.tostring(original.find(query, finish.NS))
    clone = root.find(f'.//c:node[@name="{finish.IMPERIAL_MESH}"]', finish.NS)
    assert clone.find('c:matrix', finish.NS).text == original.find('.//c:matrix', finish.NS).text
    assert root.find('.//c:geometry[@id="cluster_imperial"]//c:triangles', finish.NS).get('material') == finish.MATERIAL + '-material'
    if with_lhd:
        lhd = root.find(f'.//c:node[@name="{finish.LHD_IMPERIAL_MESH}"]', finish.NS)
        assert lhd.find('c:matrix', finish.NS).text.startswith('1 0 0 12 ')
        assert root.find('.//c:geometry[@id="cluster_beamxp_imperial"]//c:triangles', finish.NS).get('material') == finish.MATERIAL + '-material'
        assert len([m for m in root.find('c:library_materials', finish.NS) if m.get('name') == finish.MATERIAL]) == 1


def plate_payload():
    path = 'vehicles/common/licenseplates/bhdc_percheron/uk/licensePlate.json'
    native = path.removesuffix('.json') + '.sktemplate.json'
    formats = {'52-11': {'background': 'vehicles/common/licenseplates/bhdc_percheron/front.png'},
               'bhdc-rear-wide': {'background': 'vehicles/common/licenseplates/bhdc_percheron/rear.png'}}
    return {finish.VEH + 'jbeam/bhdc_licenseplates.jbeam': finish.json_bytes({
        'unique_bundled_id': {'slotType': 'licenseplate_design_2_1', 'beamxpLoadTimePlates': 1,
                              'information': {'name': 'UK Modern (bundled)'}, 'licenseplate_path': path},
        'rear': {'slotType': 'rear', 'licenseplateFormat': 'bhdc-rear-wide'},
    }), path: finish.json_bytes({'name': 'old', 'data': {'format': formats}}),
        native: finish.json_bytes({'name': 'old', 'format': formats}),
        formats['52-11']['background']: b'white', formats['bhdc-rear-wide']['background']: b'yellow',
        **{p: p.encode() for p in finish.PLATE_RUNTIME}}


def test_plate_rename_keeps_rear_formats_assets_and_coupling_runtime():
    payload = plate_payload()
    before = copy.deepcopy(payload)
    report = finish.finish_plates(payload)
    assert report['designPart'] == 'unique_bundled_id'
    doc = finish.parts(payload[finish.VEH + 'jbeam/bhdc_licenseplates.jbeam'])
    assert doc['unique_bundled_id']['information']['name'] == 'UK Modern'
    assert doc['rear']['licenseplateFormat'] == 'bhdc-rear-wide'
    for name in report['templates']:
        expected = finish.parts(before[name])
        expected['name'] = 'UK Modern'
        assert finish.parts(payload[name]) == expected
    for name in finish.PLATE_RUNTIME:
        assert payload[name] == before[name]
    assert payload['vehicles/common/licenseplates/bhdc_percheron/rear.png'] == b'yellow'


def test_incomplete_plate_bundle_is_rejected():
    payload = plate_payload()
    del payload['vehicles/common/licenseplates/bhdc_percheron/rear.png']
    with pytest.raises(ValueError, match='asset missing'):
        finish.finish_plates(payload)


def test_finished_geometry_has_its_own_cache_identity_and_preserves_payload():
    payload = {finish.DAE: b'<COLLADA>finished geometry</COLLADA>', 'part.jbeam': b'unchanged'}
    same = payload.copy()
    changed = {**payload, finish.DAE: b'<COLLADA>revised finished geometry</COLLADA>'}
    original = payload.copy()
    report = finish.version_finished_dae(payload)
    assert report == finish.version_finished_dae(same)
    assert finish.DAE not in payload
    assert payload.pop(report['path']) == original.pop(finish.DAE)
    assert payload == original
    assert finish.version_finished_dae(changed)['path'] != report['path']


def test_finished_geometry_refuses_to_overwrite_an_existing_resource():
    payload = {finish.DAE: b'geometry'}
    report = finish.version_finished_dae(payload.copy())
    payload[report['path']] = b'existing resource'
    original = payload.copy()
    with pytest.raises(ValueError, match='already exists'):
        finish.version_finished_dae(payload)
    assert payload == original
