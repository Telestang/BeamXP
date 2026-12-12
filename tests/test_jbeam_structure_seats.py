"""2026-11-14: Seat fallback is atomic, scoped and subordinate to existing paths."""

import copy
import json

import pytest
from test_jbeam_structures import context_for, mock_surface_cloud, window_net

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.jbeam_structure_seats import (
    eligible_parts,
    managed_slot_parts,
    preserve_driver_roles,
)
from beamxp.jbeam_structures import plan_jbeam_structures


def assembly():
    docs = window_net()
    docs['seat_mechanism'] = {
        'slotType': 'seat_mechanism',
        'slots2': [['name', 'allowTypes', 'denyTypes', 'default', 'description'],
                   ['person', ['seat_occupant'], [], '', 'Occupant',
                    {'variables': {'$occupant_attachnodeFL': 's1', '$occupant_attachnodeFR': 's2'}}]],
        'nodes': [['id', 'posX', 'posY', 'posZ'], {'group': 'chair'},
                  ['s1', 1.1, .1, .5], ['s2', .9, .1, .5], ['s3', 1, .3, .6],
                  {'group': ''}, ['slider', 1, .2, .3]],
        'beams': [['id1:', 'id2:'], ['s1', 'n1'], ['s2', 'n2'], ['s3', 'n3'],
                  ['s1', 's2'], ['s2', 's3'], ['s3', 's1'],
                  ['s3', 'slider', {'beamType': '|BOUNDED', 'beamDamp': 450}]],
        'flexbodies': [['mesh', '[group]:'], ['seat_art', ['chair']]],
        'rails': {'guide': {'links:': ['n1', 's3'], 'capped': True}},
        'slidenodes': [['id:', 'railName'], ['slider', 'guide', {'spring': 8100100}]],
    }
    return docs


def run(monkeypatch, docs=None, *, enable=True, seat_mode=None):
    docs = docs or assembly()
    context, selected = context_for(docs)
    clouds = {'net_mesh': [(1, .1, .1), (1, .3, .3)], 'seat_art': [(1.1, .1, .5), (.9, .1, .5), (1, .3, .6)]}
    mock_surface_cloud(monkeypatch, lambda c, mesh, *a, **kw: clouds.get(mesh, [(1, 0, 0)]))
    plan = plan_jbeam_structures(core, context, 'config', selected,
        {'net_mesh': core.MODE_MIRROR, 'seat_art': seat_mode or core.MODE_MIRROR}, {}, core.HAND_RHD,
        {'seat_mechanism'}, seat_candidates={'seat_mechanism'} if enable else ())
    return plan, context, selected


def test_complete_seat_and_rail_join_carrier_only_after_ordinary_path_fails(monkeypatch):
    baseline, _, _ = run(monkeypatch, enable=False)
    assert not baseline.positions
    plan, context, _ = run(monkeypatch)
    assert plan.carried_seats == {'seat_mechanism'}
    assert {'s1', 's2', 's3', 'slider', 'n1', 'n2', 'n3', 'n4'} <= plan.positions.keys()
    assert plan.positions['s1'] == (-1.1, .1, .5)
    output = sjson.decode(plan.rewrite('seat_mechanism', context.part_body_index['seat_mechanism'][0]))['seat_mechanism']
    assert output['rails'] == assembly()['seat_mechanism']['rails']
    assert output['slidenodes'] == assembly()['seat_mechanism']['slidenodes']
    assert output['beams'][-1][-1] == {'beamType': '|BOUNDED', 'beamDamp': 450}


@pytest.mark.parametrize('problem', ['different_mode', 'unknown_consumer', 'bad_mount', 'active_child', 'extra_slot'])
def test_seat_exception_never_waives_other_physical_checks(monkeypatch, problem):
    docs = assembly()
    if problem == 'unknown_consumer':
        docs['seat_mechanism']['unrecognisedControl'] = {'node': 's1'}
    elif problem == 'bad_mount':
        docs['frame']['nodes'][3][1] = -8
    elif problem == 'active_child':
        docs['person'] = {'slotType': 'seat_occupant', 'camerasInternal': [['idRef:'], ['s1']]}
    elif problem == 'extra_slot':
        docs['seat_mechanism']['slots2'].append(['addon', ['addon'], [], '', 'Addon'])
    plan, _, _ = run(monkeypatch, docs, seat_mode=core.MODE_SKIP if problem == 'different_mode' else None)
    assert not plan.carried_seats
    assert not {'s1', 's2', 's3', 'slider'} & plan.positions.keys()


def test_eligibility_uses_declared_slot_and_never_reopens_a_managed_part():
    docs = assembly()
    context, selected = context_for(docs)
    assert eligible_parts(core, context, selected, {'seat_mechanism', 'net'}, ()) == {'seat_mechanism'}
    assert not eligible_parts(core, context, selected, {'seat_mechanism'}, {'seat_mechanism'})
    selected['part_instances'].append(copy.deepcopy(selected['part_instances'][-1]))
    assert not eligible_parts(core, context, selected, {'seat_mechanism'}, ())


def test_carried_seat_authorization_reaches_clone_gate_and_cache(monkeypatch, tmp_path):
    from beamxp.jbeam_preparation import prepare_structure_plan

    accepted, context, selected = run(monkeypatch)
    assert accepted.carried_seats
    context.project_dir = tmp_path
    selected['parts'] = list(assembly())
    args = (core, context, 'config', selected,
            {'net_mesh': core.MODE_MIRROR, 'seat_art': core.MODE_MIRROR}, {}, core.HAND_RHD, {'seat_mechanism'})
    before = prepare_structure_plan(*args)
    after = prepare_structure_plan(*args, seat_candidates={'seat_mechanism'})
    assert before.key != after.key
    assert not before.plan.carried_seats and after.plan.carried_seats == {'seat_mechanism'}
    assert 'seat_mechanism' in after.bodies
    clone = core.write_generated_jbeam_and_configs.__globals__['_generated_clone_plan']
    clone_args = (context, selected, core.HAND_RHD, 'config', {}, {}, set())
    assert 'seat_mechanism' not in clone(*clone_args, required_structure_parts=after.plan.required_parts)
    assert 'seat_mechanism' in clone(*clone_args, required_structure_parts=after.plan.required_parts,
                                     carried_seat_parts=after.plan.carried_seats)


def test_slot_plan_already_owns_seat_beneath_a_moved_base():
    selected = {'part_instances': [
        {'part_id': 'platform', 'slot_path': '/root/base/'},
        {'part_id': 'chair', 'slot_path': '/root/base/cushion/'},
        {'part_id': 'unrelated', 'slot_path': '/root/cab/'}]}
    plans = [None, {'selections': [{'slotPath': '/root/base/'}]}]
    assert managed_slot_parts(core, selected, plans) == {'platform', 'chair'}
    assert managed_slot_parts(core, selected, [None, {}]) == set()


def test_bench_carries_empty_passenger_slots_and_requires_complete_attachments():
    from beamxp.jbeam_structure_occupants import mirrored_slot_edits
    from beamxp.jbeam_structure_seats import bench_slots

    fields = ["name", "allowTypes", "denyTypes", "default", "description"]
    refs = {f"$occupant_attachnode{role}": role for role in ("FL", "FR", "RL", "RR", "TL", "TR")}
    placement = {"variables": refs, "nodeMove": {"x": 1.2}, "nodeRotate1": {"z": -90}}
    doc = {"slots2": [fields, ["skin", ["skin"], [], "", "Trim"],
                      ["first", ["seat_occupant"], [], "", "A", placement],
                      ["second", ["seat_occupant"], [], "person", "B", placement]]}
    slots = bench_slots(doc)
    edits = mirrored_slot_edits(core, slots, set(refs.values()))
    assert set(edits) == {2, 3}
    for updates in edits.values():
        assert updates[5]["nodeMove"]["x"] == -1.2
        assert updates[5]["nodeRotate1"]["z"] == 90
        assert updates[5]["variables"]["$occupant_attachnodeFL"] == "FR"
    assert mirrored_slot_edits(core, slots, {"FL", "FR"}) is None
    refs["unknownControl"] = "FL"
    assert mirrored_slot_edits(core, bench_slots(doc), set(refs.values())) is None


def test_carried_driver_stays_with_its_seat_and_preserves_generated_defaults():
    header = ['name', 'allowTypes', 'denyTypes', 'default', 'description']
    doc = {'parent': {'slots2': [header,
        ['left', ['seat'], [], 'left_seat', 'Driver Seat', {'variables': {'$isDriver': 'LHD', '$other': 7}}],
        ['right', ['seat'], [], 'right_seat', 'Passenger Seat']]}}
    source = json.dumps(doc)
    cloned = copy.deepcopy(doc)
    rows = cloned['parent']['slots2']
    rows[1][3:6] = ['generated_left', 'Passenger Seat', {'variables': {'$other': 7}}]
    rows[2][3:] = ['generated_right', 'Driver Seat', {'variables': {'$isDriver': 'RHD'}}]
    selected = {'part_instances': [
        {'instance_id': 'p', 'part_id': 'parent'},
        {'instance_id': 'l', 'part_id': 'left_seat', 'parent_instance_id': 'p', 'slot_id': 'left'},
        {'instance_id': 'r', 'part_id': 'right_seat', 'parent_instance_id': 'p', 'slot_id': 'right'}]}
    body = preserve_driver_roles(core, json.dumps(cloned), source, 'parent', selected,
                                 {'left_seat', 'right_seat'}, 'RHD')
    rows = sjson.decode(body)['parent']['slots2']
    assert all(len(row) <= len(header) + 1 for row in rows[1:])
    assert rows[1][3:5] == ['generated_left', 'Driver Seat']
    assert rows[1][-1]['variables'] == {'$isDriver': 'RHD', '$other': 7}
    assert rows[2][3:5] == ['generated_right', 'Passenger Seat']
    assert rows[2][-1]['variables'] == {}
    assert preserve_driver_roles(core, source, source, 'parent', selected, set(), 'RHD') == source


@pytest.mark.parametrize('layout', ['options', 'header', 'absent'])
@pytest.mark.parametrize('hand', ['LHD', 'RHD'])
def test_driver_role_update_retains_one_options_cell_and_other_slot_settings(layout, hand):
    header = ['name', 'allowTypes', 'denyTypes', 'default', 'description']
    row = ['chair', ['seat'], [], 'seat', 'Driver Seat']
    if layout == 'header':
        header.append('variables')
        row.append({'$isDriver': 'LHD', '$other': 3})
        row.append({'nodeMove': {'x': 1.2}, 'coreSlot': True})
    elif layout == 'options':
        row.append({'variables': {'$isDriver': 'LHD', '$other': 3}, 'nodeMove': {'x': 1.2}, 'coreSlot': True})
    source = json.dumps({'parent': {'slots2': [header, row]}})
    selected = {'part_instances': [
        {'instance_id': 'p', 'part_id': 'parent'},
        {'instance_id': 's', 'part_id': 'seat', 'slot_id': 'chair', 'parent_instance_id': 'p'}]}
    output = preserve_driver_roles(core, source, source, 'parent', selected, {'seat'}, hand)
    from beamxp.jbeam_slot_schema import validate_slot_tables
    from beamxp.jbeam_structures import _table_rows
    validate_slot_tables(output)
    table = sjson.decode(output)['parent']['slots2']
    effective = next(iter(_table_rows(table)))[-1]
    assert len(table[1]) <= len(header) + 1
    assert effective['variables'] == ({'$isDriver': hand, '$other': 3} if layout != 'absent' else {})
    if layout != 'absent':
        assert effective['nodeMove'] == {'x': 1.2} and effective['coreSlot'] is True
    assert preserve_driver_roles(core, output, source, 'parent', selected, {'seat'}, hand) == output
