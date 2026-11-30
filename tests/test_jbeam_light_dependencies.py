"""2026-11-15: Shared light parts and scalar latch modifiers do not own new physics."""
import copy
import json

import pytest
from test_jbeam_structures import (
    context_for,
    latched_net,
    mock_surface_cloud,
    planned,
    rewritten,
    window_net,
)

from beamxp import hand_drive_core as core
from beamxp.jbeam_structures import plan_jbeam_structures


def lights(monkeypatch, problem=None):
    docs = window_net()
    docs['bulb'] = {'slotType': 'bulb', 'props': [
        ['func', 'mesh', 'idRef:', 'idX:', 'idY:', 'rotation', 'translation'],
        ['$electric', 'SPOTLIGHT', '$ref', '$left', '$back', {}, {},
         {'baseTranslationGlobal': {'x': '$px', 'y': .2, 'z': .2},
          'baseRotationGlobal': {'x': 0, 'y': 0, 'z': 0}}]]}
    docs['net']['slots2'] = [['name', 'allowTypes', 'denyTypes', 'default', 'description']]
    slots = []
    for i, refs in enumerate([('n1', 'n2', 'n3'), ('n4', 'n3', 'n2')]):
        variables = dict(zip(('$ref', '$left', '$back'), refs))
        variables.update({'$px': 1, '$electric': 'lamp'+str(i)})
        slots.append([f'lamp{i}', ['bulb'], [], 'unselected_default', '', {'variables': variables}])
    docs['net']['slots2'].extend(slots)
    context, selected = context_for(docs)
    selected['part_instances'] = [i for i in selected['part_instances'] if i['part_id'] != 'bulb']
    selected['part_instance_variables'] = {}
    for i, slot in enumerate(slots):
        child = {'instance_id': f'/net/lamp{i}/bulb', 'parent_instance_id': '/net/', 'slot_id': slot[0],
                 'slot_path': f'/net/lamp{i}/', 'part_id': 'bulb', 'inherited_options': (json.dumps(slot[-1]),)}
        selected['part_instances'].append(child)
        selected['part_instance_variables'][child['instance_id']] = slot[-1]['variables']
    if problem == 'animated':
        docs['bulb']['props'][1][5] = {'z': 1}
    elif problem == 'local':
        del docs['bulb']['props'][1][-1]['baseTranslationGlobal']
    elif problem == 'ordinary_mesh':
        docs['bulb']['props'][1][1] = 'lamp_housing'
    elif problem == 'controller':
        docs['bulb']['controller'] = [['fileName'], ['unknown', {'anchor:': '$ref'}]]
    elif problem == 'named_consumer':
        docs['bulb']['unknownConsumer'] = {'anchor': '$ref'}
    elif problem == 'bad_second_frame':
        selected['part_instance_variables']['/net/lamp1/bulb']['$left'] = 'n4'
    elif problem == 'wrong_parent':
        selected['part_instances'][-1]['parent_instance_id'] = '/unrelated/'
    context.part_body_index['bulb'] = (json.dumps({'bulb': docs['bulb']}), 'bulb.jbeam')
    mock_surface_cloud(monkeypatch, lambda *a, **k: [(1, .1, .1), (1, .3, .1), (1, .3, .3), (1, .1, .3)])
    plan = plan_jbeam_structures(core, context, 'config', selected, {'net_mesh': core.MODE_MIRROR}, {},
                                core.HAND_RHD, {'bulb'} if problem == 'excluded' else set())
    return plan, context, docs


def test_selected_global_bulb_instances_follow_without_editing_shared_source(monkeypatch):
    plan, context, docs = lights(monkeypatch)
    assert plan.positions['n1'] == (-1, .1, .1)
    assert 'bulb' not in plan.required_parts
    assert rewritten(plan, context, 'bulb') == docs['bulb']
    assert rewritten(plan, context)['slots2'] == docs['net']['slots2']


@pytest.mark.parametrize('problem', ['animated', 'local', 'ordinary_mesh', 'controller', 'named_consumer',
                                    'bad_second_frame', 'wrong_parent', 'excluded'])
def test_unproved_shared_light_consumers_still_block(monkeypatch, problem):
    plan, _, _ = lights(monkeypatch, problem)
    assert not plan.positions


@pytest.mark.parametrize('operator', ['$+', '$*', '$<', '$>'])
def test_scalar_force_modifiers_preserve_latch_and_source_values(operator):
    docs = latched_net('latch_break')
    docs['net']['adjuster'].update(closeForceMagnitude=900, closeForceDuration=2.5)
    docs['trim'] = {'slotType': 'trim', 'adjuster': {operator+'closeForceMagnitude': -250, operator+'closeForceDuration': -1.25}}
    original = copy.deepcopy(docs)
    plan, context = planned(docs)
    assert plan.positions['latch'][0] == -1
    assert rewritten(plan, context)['adjuster'] == original['net']['adjuster']
    assert rewritten(plan, context, 'trim') == original['trim']


@pytest.mark.parametrize('change', [{'forceCid1': 'n2'}, {'couplerNodes': [['cid1', 'cid2'], ['n1', 'a']]},
                                    {'$+closeForceMagnitude': 'n1'}, {'$+unknownSetting': 2}])
def test_other_split_controller_definitions_remain_unproved(change):
    docs = latched_net('latch_break')
    docs['trim'] = {'slotType': 'trim', 'adjuster': change}
    plan, _ = planned(docs)
    assert not plan.positions
