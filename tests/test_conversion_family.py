"""2026-11-21: Native compatibility makes one conversion choice govern its dependencies."""

import copy
from pathlib import Path

from beamxp import hand_drive_core as core
from beamxp.conversion_family import dependency_type, publish
from beamxp.core import sjson
from beamxp.jbeam_slot_schema import validate_slot_tables
from beamxp.optional_fitments import normalize_source_pc


def _body(name, document):
    return sjson.encode_beamng_json({name: document})[1:-1]


def _part(kind, name=None, children=(), **content):
    result = {'slotType': kind, 'information': {'name': name or kind}, **content}
    if children:
        result['slots2'] = [['name', 'allowTypes', 'denyTypes', 'default', 'description'], *children]
    return result


def _slot(name, default, description=None, **options):
    row = [name, [name], [], default, description or name]
    return [*row, options] if options else row


def _fixture(outside=False):
    documents = {
        'car': _part('main', 'Car', [_slot('frame', 'frame')]),
        'frame': _part('frame', 'Standard Frame', [_slot('cab', 'cab'), _slot('exhaust', 'exhaust')]),
        'cab': _part('cab', 'Standard Cab', [_slot('interior', 'interior', 'Interior'), _slot('fascia', 'fascia')]),
        'interior': _part('interior', 'Standard Interior', [_slot('gauges', 'gauges', coreSlot=True),
            _slot('shifter', 'shifter', coreSlot=True), _slot('steering', 'wheel'), _slot('gps', '')]),
        'gauges': _part('gauges', 'Metric Gauges', nodes=[['id', 'posX'], ['gauge', 1]]),
        'gauges_alt': _part('gauges', 'Imperial Gauges', nodes=[['id', 'posX'], ['gauge', 1]]),
        'shifter': _part('shifter', 'Shifter', props=[['func', 'mesh'], ['gear', 'lever']]),
        'wheel': _part('steering', 'Standard Wheel'),
        'wheel_alt': _part('steering', 'Sport Wheel'),
        'gps': _part('gps', 'Navigator'),
        'fascia': _part('fascia', 'Front Fascia'),
        'exhaust': _part('exhaust', 'Exhaust', nodes=[['id', 'posX'], ['exhaust', 1]]),
    }
    changes = {'gauges': {'nodes': [['id', 'posX'], ['gauge', -1]]},
               'shifter': {'props': [['func', 'mesh'], ['gear', 'lever_rhd']]},
               'gps': {'flexbodies': [['mesh'], ['navigator_rhd']]}}
    if outside:
        changes['exhaust'] = {'nodes': [['id', 'posX'], ['exhaust', -1]]}
    generated = {name + '_xp_rhd': {**copy.deepcopy(documents[name]), **change} for name, change in changes.items()}
    context = core.VehicleContext(source_zip=Path('test.zip'), vehicle_id='car', vehicle_path='vehicles/car',
        dae_paths=[], variants={}, objects={}, preview_by_id={}, jbeam_texts={}, node_positions={},
        project_dir=Path('project'), part_body_index={name: (_body(name, doc), 'car.jbeam')
                                                    for name, doc in documents.items()})
    return context, documents, generated


def _publish(context, generated, pc=None):
    pc = pc or {'mainPartName': 'car', 'parts': {}}
    identities = {name: (name.removesuffix('_xp_rhd'), 'RHD') for name in generated}
    bodies, configs, manifest = publish(core, context, [_body(name, doc) for name, doc in generated.items()],
                                        identities, [('trim', 'RHD', pc)])
    result = sjson.decode('{' + ','.join(bodies) + '}')
    index = {**context.part_body_index, **{name: (_body(name, doc), 'converted.jbeam') for name, doc in result.items()}}
    selected = core.resolve_selected_parts(normalize_source_pc(configs.get('trim', pc)), {},
                                           vehicle_id='car', part_body_index=index)
    return result, configs, manifest, selected, index


def test_interior_governs_private_children_but_genuine_alternatives_remain():
    context, stock, generated = _fixture()
    output, configs, manifest, selected, index = _publish(context, generated)
    assert manifest['RHD']['anchors'] == ['interior_xp_rhd']
    assert output['interior_xp_rhd']['slotType'] == 'interior'
    assert output['interior_xp_rhd']['information']['name'] == 'Standard Interior RHD'
    assert 'frame_xp_rhd' not in output and 'cab_xp_rhd' not in output
    assert {'car', 'frame', 'cab', 'interior_xp_rhd', 'gauges_xp_rhd', 'shifter_xp_rhd', 'wheel', 'fascia', 'exhaust'} \
        == set(selected['parts'])
    assert not selected['missing_parts']
    assert output['gauges_xp_rhd']['information']['name'] == 'Metric Gauges'
    assert not output['gauges_xp_rhd']['information'].get('isAuxiliary')
    assert output['shifter_xp_rhd']['information']['isAuxiliary'] is True
    assert 'gps_xp_rhd' in output and 'gps_xp_rhd' not in selected['parts']
    assert output['gauges_alt_xp_rhd']['nodes'] == stock['gauges_alt']['nodes']
    parent = output['interior_xp_rhd']
    slots = core.extract_slot_defs(_body('interior_xp_rhd', parent))
    gauges = next(slot for slot in slots if slot.slot_type == 'gauges_xp_rhd')
    assert core.part_fits_slot([output['gauges_xp_rhd']['slotType']], gauges)
    assert core.part_fits_slot([output['gauges_alt_xp_rhd']['slotType']], gauges)
    assert not core.part_fits_slot(['gauges'], gauges)
    assert next(row for row in parent['slots2'][1:] if row[0] == 'steering') == stock['interior']['slots2'][3]
    assert configs['trim']['parts'] == {'interior': 'interior_xp_rhd'}
    # 2026-11-21: Selecting the public interior alone must supply its converted
    # children through defaults, without relying on the generated PC's answers.
    minimal = core.resolve_selected_parts({'mainPartName': 'car', 'parts': {'interior': 'interior_xp_rhd'}}, {},
                                         vehicle_id='car', part_body_index=index)
    assert set(minimal['parts']) == set(selected['parts'])


def test_changes_outside_interior_follow_the_frame_without_reparenting():
    context, stock, generated = _fixture(outside=True)
    stock['frame']['information']['isAuxiliary'] = True
    context.part_body_index['frame'] = (_body('frame', stock['frame']), 'car.jbeam')
    output, _configs, manifest, selected, index = _publish(context, generated)
    assert manifest['RHD']['anchors'] == ['frame_xp_rhd']
    assert output['frame_xp_rhd']['slotType'] == 'frame'
    assert output['frame_xp_rhd']['information']['isAuxiliary'] is False
    assert output['interior_xp_rhd']['slotType'] != 'interior'
    assert output['cab_xp_rhd']['information']['name'] == 'Standard Cab'
    assert 'fascia' in selected['parts'] and 'fascia_xp_rhd' not in output
    assert 'exhaust_xp_rhd' in selected['parts']
    minimal = core.resolve_selected_parts({'mainPartName': 'car', 'parts': {'frame': 'frame_xp_rhd'}}, {},
                                         vehicle_id='car', part_body_index=index)
    assert set(minimal['parts']) == set(selected['parts'])
    assert output['exhaust_xp_rhd']['nodes'] == generated['exhaust_xp_rhd']['nodes']
    assert stock['frame']['slots2'][1][0] == 'cab'


def test_missing_stock_default_has_no_descendant_slots_to_rewrite():
    context, stock, generated = _fixture()
    stock['interior']['slots2'].append(_slot('detent', 'absent_detent'))
    context.part_body_index['interior'] = (_body('interior', stock['interior']), 'car.jbeam')
    output, _, _, selected, _ = _publish(context, generated)
    assert selected['missing_parts'] == {'absent_detent'}
    assert 'absent_detent' not in selected['parts']
    assert all(i['part_id'] != 'absent_detent' for i in core.selected_part_instances(selected))
    assert 'detent' not in selected['selected_by_slot']
    [missing_path] = selected['missing_by_path']
    assert missing_path.endswith('/detent/') and missing_path not in selected['selected_by_path']
    assert stock['interior']['slots2'][-1] in output['interior_xp_rhd']['slots2']
    assert 'gauges_xp_rhd' in selected['parts']


def test_slot_description_follows_consistent_child_side_evidence():
    context, stock, generated = _fixture()
    stock['interior']['slots2'][1][4] = 'Right Curb Mirror'
    context.part_body_index['interior'] = (_body('interior', stock['interior']), 'car.jbeam')
    for name in ('gauges', 'gauges_alt'):
        generated[name + '_xp_rhd'] = {**copy.deepcopy(stock[name]),
            'information': {'name': 'Left Curb Mirror', 'beamxpMirrorSide': 'left'},
            'nodes': [['id', 'posX'], ['gauge', -1]]}
    output, *_ = _publish(context, generated)
    assert output['interior_xp_rhd']['slots2'][1][4] == 'Left Curb Mirror'
    generated['gauges_alt_xp_rhd']['information'].pop('beamxpMirrorSide')
    output, *_ = _publish(context, generated)
    assert output['interior_xp_rhd']['slots2'][1][4] == 'Right Curb Mirror'


def test_explicit_empty_and_alternative_choices_survive_scoping():
    context, _stock, generated = _fixture(outside=True)
    pc = {'mainPartName': 'car', 'parts': {'gauges': 'gauges_alt', 'shifter': '', 'steering': 'wheel_alt', 'gps': 'gps'},
          'vars': {'$test': 2}, 'licenseName': 'AB26 XYZ'}
    _output, configs, _manifest, selected, _index = _publish(context, generated, pc)
    assert {'gauges_alt_xp_rhd', 'gps_xp_rhd', 'wheel_alt'} <= set(selected['parts'])
    assert 'shifter_xp_rhd' not in selected['parts']
    assert configs['trim']['vars'] == pc['vars'] and configs['trim']['licenseName'] == pc['licenseName']
    assert pc['parts']['gps'] == 'gps'


def test_slot_options_and_legacy_schema_keep_their_engine_meaning():
    context, stock, generated = _fixture(outside=True)
    frame = stock['frame']
    frame.pop('slots2')
    frame['slots'] = [['type', 'default', 'description'], {'nodeMove': {'y': 1.94}},
        ['cab', 'cab', 'Cab', {'variables': {'$height': 2}, 'coreSlot': True}],
        {'nodeMove': {'y': 0}}, ['exhaust', 'exhaust', 'Exhaust']]
    context.part_body_index['frame'] = (_body('frame', frame), 'car.jbeam')
    output, _configs, _manifest, _selected, _index = _publish(context, generated)
    rows = output['frame_xp_rhd']['slots2']
    assert rows[1] == {'nodeMove': {'y': 1.94}}
    assert rows[2][-1] == {'variables': {'$height': 2}, 'coreSlot': True}
    assert rows[3] == {'nodeMove': {'y': 0}}
    assert 'slots' not in output['frame_xp_rhd']
    validate_slot_tables('{' + ','.join(_body(name, doc) for name, doc in output.items()) + '}')


def test_dependency_types_are_model_scoped_and_deterministic():
    assert dependency_type('truck', 'RHD', 'gps') == dependency_type('truck', 'rhd', 'gps')
    assert len({dependency_type(vehicle, hand, part) for vehicle, hand, part in
               [('car', 'RHD', 'gps'), ('truck', 'RHD', 'gps'), ('car', 'LHD', 'gps'), ('car', 'RHD', 'gauges')]}) == 4


def test_pure_routing_ancestors_become_shared_above_interior_and_keep_pc_choices():
    context, stock, generated = _fixture()
    for name, child in [('cab', 'interior'), ('frame', 'cab')]:
        generated[name + '_xp_rhd'] = copy.deepcopy(stock[name])
        generated[name + '_xp_rhd']['slots2'][1][0] += '_xp_rhd'
        generated[name + '_xp_rhd']['slots2'][1][3] = child + '_xp_rhd'
    generated['interior_xp_rhd'] = copy.deepcopy(stock['interior'])
    for row in generated['interior_xp_rhd']['slots2'][1:]:
        if row[3] + '_xp_rhd' in generated:
            row[0] += '_xp_rhd'
            row[3] += '_xp_rhd'
    pc = {'mainPartName': 'car', 'parts': {'frame': 'frame_xp_rhd', 'gauges_xp_rhd': 'gauges_alt',
                                        'gps': 'gps', 'gps_xp_rhd': 'gps'}}
    output, configs, manifest, selected, _index = _publish(context, generated, pc)
    assert manifest['RHD']['anchors'] == ['interior_xp_rhd']
    assert 'cab_xp_rhd' not in output and 'frame_xp_rhd' not in output
    assert {'frame', 'cab', 'interior_xp_rhd', 'gauges_alt_xp_rhd', 'gps_xp_rhd'} <= set(selected['parts'])
    assert configs['trim']['parts']['frame'] == 'frame'


def test_shared_part_installed_twice_preserves_independent_descendant_choices():
    context, stock, generated = _fixture()
    stock['cab']['slots2'].append(['second', ['interior'], [], 'interior', 'Second Interior'])
    context.part_body_index['cab'] = (_body('cab', stock['cab']), 'car.jbeam')
    pc = {'mainPartName': 'car', 'parts': {
        '/frame/cab/interior/gauges/': 'gauges', '/frame/cab/second/gauges/': 'gauges_alt',
        '/frame/cab/interior/gps/': 'gps', '/frame/cab/second/gps/': '',
    }}
    _output, configs, _manifest, selected, _index = _publish(context, generated, pc)
    assert selected['selected_by_path']['/frame/cab/interior/gauges_xp_rhd/'] == 'gauges_xp_rhd'
    assert selected['selected_by_path']['/frame/cab/second/gauges_xp_rhd/'] == 'gauges_alt_xp_rhd'
    assert configs['trim']['parts']['/frame/cab/second/gps_xp_rhd/'] == ''


def test_available_choices_respect_allow_and_deny_types():
    context, stock, generated = _fixture()
    stock['interior']['slots2'][1][2] = ['denied']
    stock['interior']['slots2'][1][1].append('denied')
    context.part_body_index['interior'] = (_body('interior', stock['interior']), 'car.jbeam')
    context.part_body_index['bad'] = (_body('bad', _part(['gauges', 'denied'])), 'car.jbeam')
    context.part_body_index['scalar_bad'] = (_body('scalar_bad', _part('denied')), 'car.jbeam')
    context.part_body_index['good'] = (_body('good', _part(['gauges', 'extra'])), 'car.jbeam')
    output, _configs, _manifest, _selected, _index = _publish(context, generated)
    assert 'bad_xp_rhd' not in output and 'good_xp_rhd' in output
    assert 'scalar_bad_xp_rhd' not in output
    assert 'gauges_alt_xp_rhd' in output


def test_tree_edit_preserves_geometry_bytes_and_repairs_are_still_reportable():
    context, _stock, generated = _fixture()
    raw = '"gauges_xp_rhd": {"slotType":"gauges", "information":{"name":"Gauges RHD"},\n' \
          '"nodes": [["id","posX"], /* keep annotation */ ["gauge", -]], "props": [["mesh"],["new"]]}'
    identities = {'gauges_xp_rhd': ('gauges', 'RHD')}
    bodies, _configs, _manifest = publish(core, context, [raw], identities,
                                        [('trim', 'RHD', {'mainPartName': 'car', 'parts': {}})])
    gauge = next(body for body in bodies if body.startswith('"gauges_xp_rhd"'))
    assert '/* keep annotation */ ["gauge", -]' in gauge
    repaired, notes = sjson.repair_invalid_numbers(gauge)
    assert notes and sjson.decode('{' + repaired + '}')['gauges_xp_rhd']['nodes'][1][1] == 0
    assert generated['gauges_xp_rhd']['nodes'][1][1] == -1


def test_native_handed_interior_cannot_be_replaced_with_stock_in_common_family():
    context, stock, generated = _fixture(outside=True)
    native = copy.deepcopy(stock['interior'])
    native['camerasInternal'] = [['idRef:'], ['right_hand_camera']]
    context.part_body_index['native_rhd'] = (_body('native_rhd', native), 'native.jbeam')
    identities = {name: (name.removesuffix('_xp_rhd'), 'RHD') for name in generated}
    bodies, configs, manifest = publish(core, context, [_body(name, doc) for name, doc in generated.items()],
        identities, [('trim', 'RHD', {'mainPartName': 'car', 'parts': {'interior': 'native_rhd'}})],
        authored_roots={'RHD': {'interior': 'native_rhd'}})
    output = sjson.decode('{' + ','.join(bodies) + '}')
    assert manifest['RHD']['anchors'] == ['frame_xp_rhd']
    assert 'interior_xp_rhd' not in output
    assert output['native_rhd_xp_rhd']['camerasInternal'] == native['camerasInternal']
    assert 'native_rhd_xp_rhd' in configs['trim']['parts'].values()
    allowed = output['cab_xp_rhd']['slots2'][1][1]
    assert allowed == [output['native_rhd_xp_rhd']['slotType']]


def test_skin_plate_and_occupant_semantics_survive_private_compatibility():
    context, stock, generated = _fixture(outside=True)
    stock['interior']['occupantSystem'] = False
    for kind in ['paint_design', 'skin_dashboard', 'licenseplate_design', 'car_licenseplate', 'seat_occupant']:
        stock['interior']['slots2'].append(_slot(kind, kind))
        doc = _part(kind, kind, nodes=[['id', 'posX'], [kind, 1]])
        if kind == 'paint_design':
            doc['skinType'] = 12
        context.part_body_index[kind] = (_body(kind, doc), 'car.jbeam')
        generated[kind + '_xp_rhd'] = {**doc, 'nodes': [['id', 'posX'], [kind, -1]]}
    context.part_body_index['interior'] = (_body('interior', stock['interior']), 'car.jbeam')
    output, _configs, _manifest, selected, _index = _publish(context, generated)
    assert output['paint_design_xp_rhd']['skinType'] == 'paint_design'
    assert output['skin_dashboard_xp_rhd']['skinType'] == 'skin_dashboard'
    assert all('skin_' in output[kind + '_xp_rhd']['slotType'] for kind in ['paint_design', 'skin_dashboard'])
    assert 'licenseplate_design' in output['licenseplate_design_xp_rhd']['slotType']
    assert '_licenseplate' in output['car_licenseplate_xp_rhd']['slotType']
    assert output['interior_xp_rhd']['occupantSystem']['enabled'] is True
    assert 'seat_occupant_xp_rhd' in selected['parts']


def test_copied_config_retains_unrelated_entries_and_implicit_defaults():
    context, _stock, generated = _fixture(outside=True)
    pc = {'mainPartName': 'car', 'parts': {'steering': 'wheel_alt', 'gps': 'none',
          'unreached_branch': 'future_choice', '/unused/slot/': ''},
          'custom': {'nested': ['retain']}, 'vars': {'$value': 12}}
    _output, configs, _manifest, selected, _index = _publish(context, generated, pc)
    actual = configs['trim']
    assert all(actual['parts'][key] == value for key, value in pc['parts'].items())
    assert actual['parts']['frame'] == 'frame_xp_rhd'
    assert actual['parts']['gps_xp_rhd'] == 'none'
    assert 'gauges_xp_rhd' not in actual['parts']
    assert 'shifter_xp_rhd' not in actual['parts']
    assert 'wheel_alt' in selected['parts'] and 'gps_xp_rhd' not in selected['parts']
    assert actual['custom'] == pc['custom'] and actual['vars'] == pc['vars']


def test_copied_hierarchical_config_keeps_shape_metadata_and_choices():
    context, _stock, generated = _fixture(outside=True)
    interior = {'chosenPartName': 'interior', 'note': 'preserve', 'children': {
        'gauges': {'chosenPartName': 'gauges_alt', 'custom': 7},
        'gps': {'chosenPartName': 'none'}, 'unreached': {'chosenPartName': 'future', 'note': 'untouched'}}}
    pc = {'mainPartName': 'car', 'format': 3, 'partsTree': {'chosenPartName': 'car', 'note': 'root', 'children': {
        'frame': {'chosenPartName': 'frame', 'children': {'cab': {'chosenPartName': 'cab',
            'children': {'interior': interior}}}}}}}
    _output, configs, _manifest, selected, _index = _publish(context, generated, pc)
    actual = configs['trim']
    assert 'parts' not in actual and actual['format'] == 3
    assert actual['partsTree']['note'] == 'root'
    frame = actual['partsTree']['children']['frame']
    target = frame['children']['cab_xp_rhd']['children']['interior_xp_rhd']
    assert target['note'] == 'preserve'
    assert target['children']['unreached'] == interior['children']['unreached']
    assert target['children']['gauges_xp_rhd']['custom'] == 7
    assert target['children']['gps_xp_rhd']['chosenPartName'] == 'none'
    assert {'frame_xp_rhd', 'gauges_alt_xp_rhd'} <= set(selected['parts'])
    assert 'gps_xp_rhd' not in selected['parts']
    assert 'frame_xp_rhd' not in str(pc)
