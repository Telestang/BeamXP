"""2026-11-14: Per-seat occupant following is atomic with the accepted carrier."""

import copy
import json

import numpy as np
import pytest
from test_jbeam_structure_seats import assembly
from test_jbeam_structures import context_for, mock_surface_cloud

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.jbeam_structure_occupants import (
    finalize_slots,
    mirrored_options,
    prepare,
)
from beamxp.jbeam_structures import _read_graph, plan_jbeam_structures


def occupant():
    def node(suffix):
        return "$='person_'..$seatID..'" + suffix + "'"
    return {
        'slotType': 'seat_occupant',
        'nodes': [['id', 'posX', 'posY', 'posZ'], {'group': "$='body_'..$seatID"},
                  [node('l'), .1, 0, .2], [node('r'), -.1, 0, .2],
                  {'group': ''}, [node('ref'), 0, -.1, .1], [node('left'), .1, -.1, .1], [node('back'), 0, .1, .1]],
        'beams': [['id1:', 'id2:'], { 'beamSpring': 12345, 'beamDamp': 42},
                  [node('l'), node('r')], [node('ref'), node('left')], [node('ref'), node('back')],
                  [node('l'), '$=$occupant_attachnodeFL'], [node('r'), '$=$occupant_attachnodeFR']],
        'camerasInternal': [['type', 'idRef:', 'idLeft:', 'idBack:', 'idRefOccupant:', 'idLeftOccupant:', 'idBackOccupant:'],
            ['$=$seatID', node('ref'), node('left'), node('back'), node('ref'), node('left'), node('back')]],
        'occupantSlots': [['id', 'defaultPermissionMode'], ['$=$seatID', 'passenger']],
        'triggers2': [['id', 'idRef:', 'idX:', 'idY:', 'type', 'size'],
            ["$='enter_'..$seatID", node('ref'), node('left'), node('back'), 'sphere', .1,
             {'baseTranslationGlobal': {'x': 0, 'y': 0, 'z': .2}}]],
        'flexbodies': [['mesh', '[group]:'], ['person_mesh', ["$='body_'..$seatID"]]],
    }


def fixture(*, second=False, change=None):
    docs = assembly()
    slot = docs['seat_mechanism']['slots2'][1]
    slot[3] = 'person'
    slot[-1]['variables'].update({'$seatID': 'A', '$TriggerHighlightMesh': 'seat_art'})
    slot[-1]['nodeMove'] = {'x': 1, 'y': .1, 'z': .5}
    docs['person'] = occupant()
    if change:
        change(docs)
    context, selected = context_for(docs)
    child = next(i for i in selected['part_instances'] if i['part_id'] == 'person')
    child.update(parent_instance_id='/seat_mechanism/', slot_id='person', inherited_options=(json.dumps(slot[-1]),))
    selected['part_instance_variables'] = {child['instance_id']: slot[-1]['variables']}
    if second:
        other = copy.deepcopy(child)
        other.update(instance_id='/other_person/', parent_instance_id='/unmoved_seat/', slot_id='other')
        options = copy.deepcopy(slot[-1])
        options['variables']['$seatID'] = 'B'
        options['variables'].update({'$occupant_attachnodeFL': 'a', '$occupant_attachnodeFR': 'b'})
        options['nodeMove']['x'] = 3
        other['inherited_options'] = (json.dumps(options),)
        selected['part_instance_variables'][other['instance_id']] = options['variables']
        selected['part_instances'].append(other)
    positions = core.selected_node_positions_for_config(context, 'config')
    nodes, rows, documents, _, _ = _read_graph(core, context, selected, positions)
    return context, selected, nodes, rows, documents


def planned(monkeypatch, *, second=False, change=None):
    context, selected, *_ = fixture(second=second, change=change)
    clouds = {'net_mesh': [(1, .1, .1), (1, .3, .3)],
              'seat_art': [(1.1, .1, .5), (.9, .1, .5), (1, .3, .6)]}
    mock_surface_cloud(monkeypatch, lambda c, m, *a, **kw: clouds.get(m, [(1, 0, 0)]))
    plan = plan_jbeam_structures(core, context, 'config', selected,
        {'net_mesh': core.MODE_MIRROR, 'seat_art': core.MODE_MIRROR}, {}, core.HAND_RHD,
        {'seat_mechanism', 'person'}, seat_candidates={'seat_mechanism'})
    return plan, context, selected


def test_native_occupant_slot_follows_accepted_mirrored_seat(monkeypatch):
    plan, context, selected = planned(monkeypatch)
    assert plan.carried_seats == {'seat_mechanism'}
    assert [e['slot'] for e in plan.carried_occupants] == ['person']
    assert plan.positions['person_Al'] == pytest.approx((-.9, .1, .7))
    assert 'person' not in plan.required_parts
    source = context.part_body_index['seat_mechanism'][0]
    body = plan.rewrite('seat_mechanism', source)
    slot = sjson.decode(body)['seat_mechanism']['slots2'][1][-1]
    assert slot['nodeMove']['x'] == -1
    assert slot['variables']['$occupant_attachnodeFL'] == 's2'
    assert slot['variables']['$occupant_attachnodeFR'] == 's1'
    assert plan.rewrite('person', context.part_body_index['person'][0]) == context.part_body_index['person'][0]
    child = next(i for i in selected['part_instances'] if i['part_id'] == 'person')
    child['inherited_options'] = (json.dumps(slot),)
    selected['part_instance_variables'][child['instance_id']] = slot['variables']
    reloaded, _ = context_for({p: sjson.decode(plan.rewrite(p, body))[p]
                               for p, (body, _) in context.part_body_index.items()})
    reloaded.selected_parts_cache['config'] = selected
    positions = core.selected_node_positions_for_config(reloaded, 'config')
    for name, target in plan.positions.items():
        assert positions[name] == pytest.approx(target)
    highlighted = finalize_slots(body, 'seat_mechanism', plan.carried_occupants, {'seat_art': 'seat_art_rhd'}, source, 'RHD')
    assert sjson.decode(highlighted)['seat_mechanism']['slots2'][1][-1]['variables']['$TriggerHighlightMesh'] == 'seat_art_rhd'


def test_same_shared_occupant_part_in_another_seat_is_untouched(monkeypatch):
    plan, _, _ = planned(monkeypatch, second=True)
    assert plan.carried_occupants
    assert any(name.startswith('person_A') for name in plan.positions)
    assert not any(name.startswith('person_B') for name in plan.positions)


def attach_seat_to_chassis(docs):
    seat = docs['seat_mechanism']
    del docs['net'], seat['rails'], seat['slidenodes']
    for beam, anchor in zip(seat['beams'][1:4], ('a', 'b', 'c')):
        beam[1] = anchor


@pytest.mark.parametrize('broken_mount', [False, True])
def test_mirrored_seat_on_stationary_chassis_honours_mesh_edit(monkeypatch, broken_mount):
    from beamxp.jbeam_structure_assessment import visual_only_meshes
    from beamxp.jbeam_structure_seats import mirrored_seat_parts

    def standalone(docs):
        attach_seat_to_chassis(docs)
        if broken_mount:
            docs['frame']['nodes'][3][1] = -8

    context, selected, *_ = fixture(second=True, change=standalone)
    mock_surface_cloud(monkeypatch, lambda *_a, **_kw: [(1.1, .1, .5), (.9, .1, .5), (1, .3, .6)])
    modes = {'seat_art': core.MODE_MIRROR}
    seat = 'seat_mechanism'
    assert mirrored_seat_parts(core, context, selected, set(modes), set()) == {seat}
    assert not mirrored_seat_parts(core, context, selected, set(modes), {seat})
    plan = plan_jbeam_structures(core, context, 'config', selected, modes, {}, core.HAND_RHD,
                                 {seat, 'person'}, seat_candidates={seat})
    outcomes = [d['status'] for d in plan.decisions if 'seat_art' in d['meshes']]
    if broken_mount:
        assert 'seat_art' in visual_only_meshes(plan)
        assert 'separate' not in outcomes and not plan.carried_seats and not plan.carried_occupants
    else:
        assert 'fixed' in outcomes and plan.carried_seats == {seat}
        assert plan.positions['s1'] == pytest.approx((-1.1, .1, .5))
        assert plan.positions['person_Al'] == pytest.approx((-.9, .1, .7))
        assert not any(n.startswith('person_B') for n in plan.positions)
        body = plan.rewrite(seat, context.part_body_index[seat][0])
        fitted = sjson.decode(body)[seat]
        assert fitted['slots2'][1][-1]['nodeMove']['x'] == -1
        assert [row[1] for row in fitted['beams'][1:4]] == ['a_target', 'b_target', 'c_target']


def test_unoccupied_standalone_seat_preserves_future_occupant_placement(monkeypatch):
    docs = assembly()
    attach_seat_to_chassis(docs)
    slot_options = docs['seat_mechanism']['slots2'][1][-1]
    slot_options['nodeMove'] = {'x': 1}
    for role, node in zip(('FL', 'FR', 'RL', 'RR', 'TL', 'TR'), ('s1', 's2', 's1', 's2', 's1', 's2')):
        slot_options['variables']['$occupant_attachnode' + role] = node
    slot_options['variables']['$TriggerHighlightMesh'] = 'seat_art'
    context, selected = context_for(docs)
    mock_surface_cloud(monkeypatch, lambda *_a, **_kw: [(1.1, .1, .5), (.9, .1, .5)])
    plan = plan_jbeam_structures(core, context, 'config', selected, {'seat_art': core.MODE_MIRROR}, {}, core.HAND_RHD,
                                 {'seat_mechanism'}, seat_candidates={'seat_mechanism'})
    assert plan.carried_seats == {'seat_mechanism'} and not plan.carried_occupants
    source = context.part_body_index['seat_mechanism'][0]
    body = finalize_slots(plan.rewrite('seat_mechanism', source), 'seat_mechanism', [], {'seat_art': 'seat_rhd'},
                          source, core.HAND_RHD, seat_edits=plan.edits)
    mount = sjson.decode(body)['seat_mechanism']['slots2'][1][-1]
    assert mount['nodeMove'] == {'x': -1}
    assert mount['variables']['$TriggerHighlightMesh'] == 'seat_rhd'
    assert mount['variables']['$occupant_attachnodeFL'] == 's2'


@pytest.mark.parametrize('problem', ['unknown_controller', 'external_consumer', 'preload', 'unmatched_mount',
                                     'bad_carrier', 'asymmetric_trigger'])
def test_unsupported_occupants_and_failed_carriers_never_emit_partial_slot_changes(monkeypatch, problem):
    def change(docs):
        if problem == 'unknown_controller':
            docs['person']['controller'] = [['fileName'], ['custom']]
        elif problem == 'external_consumer':
            docs['frame']['beams'] = [['id1:', 'id2:'], ['person_Al', 'a']]
        elif problem == 'preload':
            docs['person']['beams'][-2].append({'beamPrecompression': .7})
            docs['seat_mechanism']['nodes'][3][1] = .8
        elif problem == 'unmatched_mount':
            docs['seat_mechanism']['slots2'][1][-1]['variables']['$occupant_attachnodeFL'] = 'a'
        elif problem == 'asymmetric_trigger':
            docs['person']['triggers2'][1][-1]['baseTranslationGlobal']['x'] = .3
        else:
            docs['frame']['nodes'][3][1] = -8
    plan, _, _ = planned(monkeypatch, change=change)
    assert not plan.carried_seats and not plan.carried_occupants
    assert not any(key[1] == 'slots2' for key in plan.edits)
    assert not any(n.startswith('person_') for n in plan.positions)


def test_reflected_slot_pose_preserves_expressions_and_rotation_handedness():
    options = {'nodeMove': {'x': '$seatX', 'y': 2, 'z': 3},
               'nodeRotate1': {'x': 10, 'y': 20, 'z': 30, 'px': .4},
               'nodeOffset2': {'x': .2, 'y': 0, 'z': 0}}
    actual = mirrored_options(core, options)
    assert core.resolve_jbeam_value(actual['nodeMove']['x'], {'$seatX': 1.2}) == -1.2
    assert actual['nodeRotate1'] == {'x': 10, 'y': -20, 'z': -30, 'px': -.4}
    assert actual['nodeOffset2'] == options['nodeOffset2']
    assert options['nodeMove']['x'] == '$seatX'


def test_follower_data_cannot_mutate_the_shared_graph():
    context, selected, nodes, rows, documents = fixture(second=True)
    original = copy.deepcopy((nodes, rows, documents))
    follower = prepare(core, context, selected, nodes, rows, documents, {'seat_mechanism'},
                       {'s1', 's2', 's3', 'slider'}, (-1, 0))
    assert (nodes, rows, documents) == original
    assert follower.remaining_rows(rows)
    assert all(n.startswith('person_A') for n in follower.targets)
    source = np.asarray([nodes[n].position for n in sorted(follower.targets)])
    target = np.asarray([follower.targets[n] for n in sorted(follower.targets)])
    assert np.allclose(np.linalg.norm(source[:, None] - source, axis=2),
                       np.linalg.norm(target[:, None] - target, axis=2))


def test_native_fallback_activates_its_own_camera_nodes_without_cloning_the_occupant():
    def change(docs):
        seat = docs['seat_mechanism']
        seat['nodes'].extend([['cam', 1, 0, 0], ['left', 1.1, 0, 0], ['back', 1, .1, 0]])
        variables = seat['slots2'][1][-1]['variables']
        variables.update({'$occupant_camNodeRef': 'cam', '$occupant_camNodeLeft': 'left', '$occupant_camNodeBack': 'back'})
        person = docs['person']
        person['nodes'].extend([{'disable': '$= $occupant_camNodeRef ~= nil'},
            ["$='person_'..$seatID..'bref'", 0, -.1, .1],
            ["$='person_'..$seatID..'bleft'", .1, -.1, .1],
            ["$='person_'..$seatID..'bback'", 0, .1, .1]])
        person['camerasInternal'][1][1:4] = [
            "$= $occupant_camNodeRef or ('person_'..$seatID..'bref')",
            "$= $occupant_camNodeLeft or ('person_'..$seatID..'bleft')",
            "$= $occupant_camNodeBack or ('person_'..$seatID..'bback')"]
    context, selected, nodes, rows, documents = fixture(change=change)
    assert 'person_Abref' not in nodes
    follower = prepare(core, context, selected, nodes, rows, documents, {'seat_mechanism'},
                       {'s1', 's2', 's3', 'slider', 'cam', 'left', 'back'}, (-1, 0))
    assert 'person_Abref' in follower.targets
    variables = follower.edits[('seat_mechanism', 'slots2', 1)][5]['variables']
    assert not any(key.startswith('$occupant_camNode') for key in variables)


def test_direct_occupant_driver_role_travels_with_the_mirrored_seat():
    doc = {'bench': {'slots2': [['name', 'allowTypes', 'denyTypes', 'default', 'description'],
        ['driver', ['seat_occupant'], [], 'person', 'Driver', {'variables': {'$isDriver': 'LHD', '$seatID': 'A'}}],
        ['passenger', ['seat_occupant'], [], 'person', 'Passenger', {'variables': {'$seatID': 'B'}}]]}}
    cloned = copy.deepcopy(doc)
    cloned['bench']['slots2'][1][-1]['variables'].pop('$isDriver')
    cloned['bench']['slots2'][2][-1]['variables']['$isDriver'] = 'RHD'
    result = finalize_slots(json.dumps(cloned), 'bench', [{'seat': 'bench', 'slot': slot} for slot in ('driver', 'passenger')],
                            {}, json.dumps(doc), 'RHD')
    rows = sjson.decode(result)['bench']['slots2']
    assert rows[1][-1]['variables'] == {'$isDriver': 'RHD', '$seatID': 'A'}
    assert rows[2][-1]['variables'] == {'$seatID': 'B'}


def test_identical_repeated_occupant_instances_cannot_share_node_edits():
    context, selected, _, _, _ = fixture()
    child = next(i for i in selected['part_instances'] if i['part_id'] == 'person')
    duplicate = {**child, 'instance_id': '/duplicate_person/'}
    selected['part_instances'].append(duplicate)
    selected['part_instance_variables'][duplicate['instance_id']] = selected['part_instance_variables'][child['instance_id']]
    positions = core.selected_node_positions_for_config(context, 'config')
    nodes, rows, documents, _, _ = _read_graph(core, context, selected, positions)
    with pytest.raises(ValueError, match='ambiguous node namespace'):
        prepare(core, context, selected, nodes, rows, documents, {'seat_mechanism'},
                {'s1', 's2', 's3', 'slider'}, (-1, 0))


def test_cached_structure_preserves_occupant_following_and_slot_edits(monkeypatch, tmp_path):
    from beamxp.jbeam_preparation import prepare_structure_plan

    plan, context, selected = planned(monkeypatch)
    context.project_dir = tmp_path
    prepared = prepare_structure_plan(core, context, 'config', selected,
        {'net_mesh': core.MODE_MIRROR, 'seat_art': core.MODE_MIRROR}, {}, core.HAND_RHD,
        {'seat_mechanism', 'person'}, seat_candidates={'seat_mechanism'})
    assert prepared.plan.carried_occupants == plan.carried_occupants
    context._prepared_jbeam_structures.clear()
    cached = prepare_structure_plan(core, context, 'config', selected,
        {'net_mesh': core.MODE_MIRROR, 'seat_art': core.MODE_MIRROR}, {}, core.HAND_RHD,
        {'seat_mechanism', 'person'}, seat_candidates={'seat_mechanism'})
    assert cached.plan.report() == prepared.plan.report()
    assert cached.bodies == prepared.bodies
    assert 'person' not in cached.bodies
