"""2026-11-15: Shared light parts and scalar latch modifiers do not own new physics."""
import copy
import json
from types import SimpleNamespace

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
from beamxp.core import sjson
from beamxp.core.geometry import mirrored_base_rotation_global
from beamxp.instance_transforms import transform_key, valid_settings
from beamxp.jbeam_structures import plan_jbeam_structures
from beamxp.lamp_placement import follow_lamp_meshes


def test_light_types_stay_out_of_mesh_inventory_and_keep_their_own_anchors():
    nodes = {"ref": (0., 0., 0.), "x": (1., 0., 0.), "y": (0., 1., 0.)}
    props = [["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation"]]
    for mesh, x in (("SPOTLIGHT", -.7), ("SPOTLIGHT", .7), ("POINTLIGHT", .22), ("lens", .65)):
        props.append(["running", mesh, "ref", "x", "y", {}, {}, {}, {"baseTranslation": {"x": x, "y": .2, "z": 0}}])
    body = json.dumps({"lamp": {"props": props}})
    index = {"lamp": (body, "lamp.jbeam")}
    objects, previews = core.collect_prop_only_objects({}, nodes, {}, index)
    assert set(objects) == set(previews) == core.transform_helpers.extract_part_mesh_names(body) == {"lens"}
    assert [core.prop_row_mesh(json.dumps(row)) for row in props[1:]] == [None, None, None, "lens"]
    overrides = {transform_key("SPOTLIGHT", "lamp", "/lamp/", section, 1): {"mode": "translate"}
                 for section in ("props", "flexbodies")}
    assert list(valid_settings(overrides, {"SPOTLIGHT"})) == [transform_key("SPOTLIGHT", "lamp", "/lamp/", "flexbodies", 1)]

    # 2026-12-08: The Golf save supplied one Move for every SPOTLIGHT. Even
    # a stale mesh map must leave each emitter's source placement and aim intact.
    mapping = {mesh: mesh + "_rhd" for mesh in ("SPOTLIGHT", "POINTLIGHT", "lens")}
    converted = json.loads(core.rewrite_prop_meshes_with_globals(
        json.dumps(props), mapping, dict.fromkeys(mapping, (-2., 0., 0.)),
        dict.fromkeys(mapping, ("translate", -.672)), nodes,
    ))
    assert converted[:-1] == props[:-1]
    assert converted[-1][1] == "lens_rhd"
    assert converted[-1][-1]["baseTranslationGlobal"]["x"] == pytest.approx(-.022)


@pytest.mark.parametrize(("mode", "x"), [("translate", .48), ("mirror", -.92), ("mirrorPosition", -.52)])
def test_direct_emitters_follow_only_their_moved_lens(mode, x):
    zero = dict.fromkeys("xyz", 0)
    nodes = {"ref": (0., 0., 0.), "x": (2., 0., 0.), "y": (0., 1., 0.)}
    props = [["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation"],
             {"deformGroup": "left_bulb", "lightRange": 48}]
    for kind, group in (("SPOTLIGHT", "left_bulb"), ("POINTLIGHT", "left_bulb"), ("SPOTLIGHT", "right_bulb")):
        props.append(["lowbeam", kind, "ref", "x", "y", zero, zero, zero,
                      {"deformGroup": group, "baseTranslation": {"x": .35, "y": .2, "z": 0.},
                       "baseRotationGlobal": {"x": 10, "y": 20, "z": 30}}])
    flex = [["mesh", "[group]:"], {"deformGroup": "left_bulb"}, ["glass", ["mount"], {"pos": {**zero, "x": .5}}],
            {"deformGroup": "right_bulb"}, ["other_glass", ["mount"]]]
    body = json.dumps({"lamp": {"flexbodies": flex, "props": props}})
    bake = SimpleNamespace(config_name="trim", context=SimpleNamespace(node_groups_cache={"trim": {"mount"}},
                           objects={"glass": SimpleNamespace(dae_path="lights.dae")}),
                           object_modes={"glass": mode}, translation_offsets={"glass": (0., .1, .25)})
    result = sjson.decode(follow_lamp_meshes(core, json.dumps(props), body, {"glass": (mode, -.22)}, bake, nodes, (), ()))
    for row in result[2:4]:
        opts = row[-1]
        assert opts["baseTranslationGlobal"] == pytest.approx({"x": x, "y": .3, "z": .25})
        expected = mirrored_base_rotation_global((10, 20, 30)) if mode == "mirror" else (10, 20, 30)
        assert opts["baseRotationGlobal"] == pytest.approx(dict(zip("xyz", expected)))
    assert result[:2] == props[:2]
    assert result[-1] == props[-1]
    # 2026-12-08: The same damage group can cover several fitted visuals.
    # Conflicting movement, or a lens whose binding is absent, supplies no pose.
    flex.append(["other_glass", ["mount"], {"deformGroup": "left_bulb"}])
    conflict = json.dumps({"lamp": {"flexbodies": flex, "props": props}})
    array = json.dumps(props)
    assert follow_lamp_meshes(core, array, conflict, {"glass": (mode, -.22)}, bake, nodes, (), ()) == array
    bake.context.node_groups_cache["trim"] = set()
    assert follow_lamp_meshes(core, array, body, {"glass": (mode, -.22)}, bake, nodes, (), ()) == array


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
