import pytest
from test_jbeam_structures import context_for

from beamxp import hand_drive_core as core
from beamxp.trigger_action_features import (
    action_signature,
    bilateral_signature,
    bilateral_targets,
    controller_counterparts,
    mirror_horizontal_signature,
    native_mirror_target,
    rebind_mirror_action,
)


def actuator(name, side, *, file="actuate", nodes=True):
    part = {"slotType": name, "controller": [["fileName", "name"], [file, name]]}
    if nodes:
        part["nodes"] = [["id", "posX", "posY", "posZ"],
                         [name+"a", side, 1, 2], [name+"b", side, 2, 2], [name+"c", side, 2, 3]]
    return part


def test_action_compares_all_phases_and_arguments_without_changing_the_command():
    a = {"onDown": "controller.getControllerSafe('red').start('fast, hard', VALUE);",
         "onUp": "controller.getControllerSafe('red').stop(false)"}
    b = {"onDown": 'controller . getControllerSafe("blue").start( "fast, hard",VALUE )',
         "onUp": 'controller.getControllerSafe("blue").stop(false)'}
    src, operation = action_signature(a)
    assert src == "red" and action_signature(b) == ("blue", operation)
    for changes in ({"onUp": ""}, {"onUp": b["onUp"].replace("false", "true")},
                    {"onUp": b["onUp"].replace(").", "):")}, {"onUp": b["onUp"].replace("Safe", "")}):
        assert action_signature(b | changes)[1] != operation


@pytest.mark.parametrize("other", [
    {"ctx": "elua"}, {"onRelative": "another()"},
    {"onDown": 'controller.getController("b").other(); globalCall()'},
    {"onDown": 'controller.getController("b").other(controller.getController("x"))'},
    {"onDown": 'controller.getController(name).other()'}, {"onDown": 1},
    {"onUp": 'controller.getController("different").release()'},
])
def test_action_with_unproven_effect_or_mixed_targets_is_not_a_feature(other):
    assert action_signature({"onDown": 'controller.getController("b").other()'} | other) is None


def test_distinct_fitted_shapes_prove_opposites_without_naming_conventions():
    docs = {"glass_one": actuator("unit7", 1), "other": actuator("motor", -1),
            "heater": actuator("unit2", -1, file="warm")}
    context, selected = context_for(docs)
    expected = {"unit7": "motor", "motor": "unit7"}
    assert controller_counterparts(core, context, selected) == expected
    assert controller_counterparts(core, context, selected, documents={"other": docs["other"]}) == expected
    positions = {r[0]: tuple(r[1:]) for doc in docs.values() for r in doc["nodes"][1:]}
    positions["unit7c"] = (1, 2, 4)
    assert controller_counterparts(core, context, selected, node_positions=positions) == {}


@pytest.mark.parametrize("problem", ["multiple_peers", "duplicate_type", "duplicate_name",
                                     "one_node", "unresolved_geometry", "opposite_names_only"])
def test_ambiguous_or_unproven_geometry_is_skipped(problem):
    a, b = actuator("motorL", 1), actuator("motorR", -1)
    docs = {"left": a, "right": b}
    if problem == "multiple_peers":
        docs["aux"] = actuator("extra", -1)
    elif problem == "duplicate_type":
        b["controller"].append(["actuate", "extra"])
    elif problem == "duplicate_name":
        docs["aux"] = actuator("motorR", -1, file="other")
    elif problem == "one_node":
        for part in (a, b):
            part["nodes"] = part["nodes"][:2]
    elif problem == "unresolved_geometry":
        a["nodes"].append(["extra", "$unknown", 2, 3])
    else:
        a["nodes"][2][2] += 0.1
    assert controller_counterparts(core, *context_for(docs)) == {}


def test_explicit_equivalent_mounts_cover_their_fitted_controller_children():
    docs = {"coverA": {"slotType": "coverA", "flexbodies": [["mesh", "[group]:"], ["blueTrim", ["caseA"]]]},
            "coverB": {"slotType": "coverB", "flexbodies": [["mesh", "[group]:"], ["ochreTrim", ["caseB"]]]},
            "switch1": actuator("a", 0, nodes=False), "switch2": actuator("b", 0, nodes=False)}
    context, selected = context_for(docs)
    for item in selected["part_instances"]:
        if item["part_id"] in ("switch1", "switch2"):
            item["parent_instance_id"] = {"switch1": "/coverA/", "switch2": "/coverB/"}[item["part_id"]]
    assert controller_counterparts(core, context, selected) == {}
    for a, b in [("coverA@@/coverA/", "coverB"), ("blueTrim", "ochreTrim")]:
        assert controller_counterparts(core, context, selected, [{"left": a, "right": b}]) == {"a": "b", "b": "a"}
    assert controller_counterparts(core, context, selected, [{"left": "coverA@@/other/", "right": "coverB"}]) == {}


def test_disabled_registration_or_unequipped_part_does_not_own_a_controller():
    a = actuator("one", 1)
    a["controller"].extend([{"disable": True}, ["actuate", "two"]])
    docs = {"a": a, "b": actuator("two", -1), "c": actuator("two", -1)}
    context, selected = context_for(docs)
    selected["part_instances"].pop()
    assert controller_counterparts(core, context, selected, documents=docs) == {"one": "two", "two": "one"}


def test_shared_ancestor_carrying_both_equivalent_meshes_supplies_no_side_information():
    docs = {"mount": {"flexbodies": [["mesh", "[group]:"], ["blue", ["case"]], ["ochre", ["case"]]]},
            "a": actuator("motorA", 1, nodes=False), "b": actuator("motorB", 1, nodes=False)}
    context, selected = context_for(docs)
    for item in selected["part_instances"][1:]:
        item["parent_instance_id"] = "/mount/"
    assert controller_counterparts(core, context, selected, [{"left": "blue", "right": "ochre"}]) == {}


def test_opaque_asymmetric_peer_slots_pair_only_their_unique_fitted_branches():
    docs = {"storage": {}, "stand": {}, "alpha": actuator("motor42", 1), "beta": actuator("motor10", -4)}
    context, selected = context_for(docs)
    storage, stand, alpha, beta = selected["part_instances"]
    storage["slot_id"], stand["slot_id"] = "site17", "site23"
    alpha["parent_instance_id"] = storage["instance_id"]
    beta["parent_instance_id"] = stand["instance_id"]
    pair = {"a": "site17", "b": "site23"}
    assert controller_counterparts(core, context, selected) == {}
    assert controller_counterparts(core, context, selected, slot_pairs=[pair]) == {"motor42": "motor10",
                                                                                   "motor10": "motor42"}
    assert controller_counterparts(core, context, selected, slot_pairs=[pair | {"enabled": False}]) == {}
    selected["part_instances"].append(storage | {"instance_id": "/extra/site17/"})
    assert controller_counterparts(core, context, selected, slot_pairs=[pair]) == {}


def test_explicit_and_physical_evidence_that_identify_different_peers_results_in_no_pair():
    docs = {"a": actuator("a1", 1), "b": actuator("b1", -1), "c": actuator("c1", -4)}
    context, selected = context_for(docs)
    assert controller_counterparts(core, context, selected) == {"a1": "b1", "b1": "a1"}
    assert controller_counterparts(core, context, selected, [{"left": "a", "right": "c"}]) == {}


@pytest.fixture
def targets():
    docs = {"console": {"controller": [["fileName"], ["selector"]]},
            "dome": actuator("unit7", -1), "pod": actuator("servo", 1)}
    for name, mesh, signal in (("dome", "bronze", "red_input"), ("pod", "zinc", "white_input")):
        docs[name]["mirrors"] = [["mesh", "idRef:", "id1:", "id2:"], [mesh, "n1", "n2", "n3"]]
        docs[name]["props"] = [["func", "mesh"], [signal, mesh + "_glass"]]
    return bilateral_targets(core, *context_for(docs), {"sidePairs": [{"left": "dome", "right": "pod"}]})


@pytest.mark.parametrize(("a", "b", "ctx"), [
    ("controller.getController('unit7').toggle()", "controller.getController('servo').toggle()", "vlua"),
    ("controller.getController('selector').selectSide('L')",
     "controller.getController('selector').selectSide('R')", "vlua"),
    ("controller.getController('selector').target('left', 2)",
     "controller.getController('selector').target('right', 2)", "vlua"),
    ("controller.getController('selector').target('dome')", "controller.getController('selector').target('pod')", "vlua"),
    ("controller.getController('selector').target('zinc')", "controller.getController('selector').target('bronze')", "vlua"),
    ("core_vehicle_mirror.setAngleOffset('bronze', 0, VALUE)", "core_vehicle_mirror.setAngleOffset('zinc', 0, VALUE)", "elua"),
    ("core_vehicle_mirror.vehicleEvent('onDown', VEHICLEID, 'zinc')",
     "core_vehicle_mirror.vehicleEvent('onDown', VEHICLEID, 'bronze')", "tlua"),
    ("extensions.core_vehicle_mirror.focusOnMirror('zinc')", "extensions.core_vehicle_mirror.focusOnMirror('bronze')", "elua"),
    ("electrics.values.red_input = VALUE", "electrics.values['white_input'] = VALUE", "vlua"),
    ("input.event('red', VALUE, FILTERTYPE)", "input.event('white', VALUE, FILTERTYPE)", "vlua"),
    ("input.toggleEvent('red')", "input.toggleEvent('white')", "vlua"),
])
def test_actions_identify_opposite_targets_with_the_same_operation(targets, a, b, ctx):
    original = bilateral_signature({"ctx": ctx, "onChange": a}, targets)
    assert original
    target, peer, operation = original
    assert target != peer and bilateral_signature({"ctx": ctx, "onChange": b}, targets) == (peer, target, operation)


def test_shared_controller_letter_has_corroborating_authored_side_in_same_action(targets):
    row = {"onDown": "controller.getController('selector').target('R')"}
    assert bilateral_signature(row, targets) is None
    assert bilateral_signature(row | {"title": "ui.actions.selectRightMirror.title"}, targets)
    assert bilateral_signature(row | {"title": "Select driver left or right"}, targets) is None
    assert bilateral_signature(row | {"title": "Select left mirror"}, targets) is None


@pytest.mark.parametrize(("ctx", "command"), [
    ("vlua", "controller.getController('selector').selectRange('L')"),
    ("vlua", "controller.getController('selector').selectSide(0)"),
    ("vlua", "controller.getController('selector').act('left', 'right')"),
    ("vlua", "controller.getController('absent').selectSide('left')"),
    ("vlua", "core_vehicle_mirror.setAngleOffset('bronze', 0, VALUE)"),
    ("elua", "core_vehicle_mirror.setAngleOffset('wing_left', 0, VALUE)"),
    ("elua", "core_vehicle_mirror.setAngleOffset('bronze')"),
    ("elua", "core_vehicle_mirror.vehicleEvent('onUp', 7, 'bronze')"),
    ("vlua", "electrics.values.channelLeft = 1"),
    ("vlua", "electrics.values.red_input = doStuff()"),
    ("vlua", "input.toggleEvent('notEquipped')"),
    ("vlua", "input.event('red')"),
])
def test_ambiguous_commands_wrong_hardware_or_context_supply_no_pair(targets, ctx, command):
    assert bilateral_signature({"ctx": ctx, "onDown": command}, targets) is None


@pytest.mark.parametrize("problem", ["", "same_frame_twice", "duplicate_mesh", "inexact"])
def test_two_mirrors_in_one_fitted_part_use_their_own_reference_frames(problem):
    nodes = [["id", "posX", "posY", "posZ"]]
    mirrors = [["mesh", "idRef:", "id1:", "id2:"]]
    for name, x in (("amber", -1), ("silver", 1)):
        nodes.extend([[name + "a", x, 0, 0], [name + "b", x, 0, 2], [name + "c", x, 2, 0]])
        mirrors.append([name, name + "a", name + "b", name + "c"])
    if problem == "same_frame_twice":
        mirrors.append(["third", *mirrors[1][1:]])
    if problem == "duplicate_mesh":
        mirrors.append(mirrors[1])
    if problem == "inexact":
        nodes[-1][2] = 2.1
    context, selection = context_for({"cab": {"nodes": nodes, "mirrors": mirrors}})
    targets = bilateral_targets(core, context, selection, {})
    assert targets.mirrors == ({} if problem else {"amber": "silver", "silver": "amber"})


def test_shared_controller_can_have_an_identical_neutral_release(targets):
    press = "controller.getController('selector').selectSide('{}')"
    release = "controller.getController('selector').release()"
    left = bilateral_signature({"onDown": press.format("L"), "onUp": release}, targets)
    right = bilateral_signature({"onDown": press.format("R"), "onUp": release}, targets)
    assert left and right == (left[1], left[0], left[2])
    assert bilateral_signature({"onDown": press.format("R"), "onUp": release.replace("release", "clear")}, targets)[2] != left[2]


def test_rebinding_only_changes_the_quoted_mesh_span_in_each_native_callback():
    action = {"ctx": "elua", "title": "bronze",
              "onDown": "extensions.core_vehicle_mirror.vehicleEvent( 'onDown', VEHICLEID , 'bronze' ); -- bronze",
              "onUp": ' core_vehicle_mirror.setAngleOffset("bronze", -25, VALUE, nil, true)  '}
    # 2026-12-02: Keep original delimiters and escape even quote-like mesh IDs as literal data.
    mesh = """new'"\\glass"""
    rebound = rebind_mirror_action(action, {"bronze": mesh})
    assert native_mirror_target(action) == "bronze"
    assert rebound == {**action,
                       "onDown": r"""extensions.core_vehicle_mirror.vehicleEvent( 'onDown', VEHICLEID , 'new\'"\\glass' ); -- bronze""",
                       "onUp": r""" core_vehicle_mirror.setAngleOffset("new'\"\\glass", -25, VALUE, nil, true)  """}
    assert rebind_mirror_action(rebound, {mesh: "bronze"}) == action
    assert native_mirror_target(rebound) == mesh


def test_rebind_mirror_focus_can_restore_camera_without_an_addressed_mesh_on_release():
    action = {"ctx": "tlua", "onDown": "core_vehicle_mirror.focusOnMirror('bronze')",
              "onUp": "core_vehicle_mirror.focusOnMirror(nil)"}
    assert rebind_mirror_action(action, {"bronze": "silver"}) == {
        **action, "onDown": "core_vehicle_mirror.focusOnMirror('silver')"}


@pytest.mark.parametrize("change", [
    {"ctx": "vlua"}, {"onUp": "sideEffect()"},
    {"onDown": "-- core_vehicle_mirror.focusOnMirror('bronze')"},
    {"onDown": "core_vehicle_mirror.focusOnMirror('bronze') -- comment\nsideEffect()"},
    {"onDown": "core_vehicle_mirror.focusOnMirror('bronze'); anything()"},
    {"onUp": "core_vehicle_mirror.focusOnMirror('silver')"},
    {"onDown": "core_vehicle_mirror.focusOnMirror(name)"},
    {"onDown": "core_vehicle_mirror.vehicleEvent('onDown', bronze, 'silver')"},
    {"onRelative": "opaque()"},
])
def test_rejects_partial_or_opaque_mirror_commands(change):
    action = {"ctx": "elua", "onDown": "core_vehicle_mirror.focusOnMirror('bronze')"} | change
    assert native_mirror_target(action) is None
    assert rebind_mirror_action(action, {"bronze": "blue", "silver": "purple"}) is None


@pytest.mark.parametrize("mapping", [{}, None, {"a": "a"}, {"a": ""}, {"a": "x\ny"}, {"a": 17}, {"a": "meshVALUE"}])
def test_unresolved_unchanged_and_invalid_emitted_mesh_names_supply_no_rebinding(mapping):
    action = {"ctx": "tlua", "onDown": "core_vehicle_mirror.focusOnMirror('a')"}
    assert rebind_mirror_action(action, mapping) is None


def test_native_horizontal_buttons_act_on_the_same_lone_mirror_at_opposite_yaw():
    ctx, selected = context_for({"cab": {"mirrors": [["mesh", "idRef:"], ["inside", "anchor"]]}})
    fit = bilateral_targets(core, ctx, selected, {})
    assert not fit.mirrors and "inside" in fit.mirror_meshes
    action = {"ctx": "elua", "onDown": "core_vehicle_mirror.setAngleOffset('inside', 3, -2.5, nil, true)",
              "onUp": "core_vehicle_mirror.focusOnMirror(nil)"}
    source, opposite, operation = mirror_horizontal_signature(action, fit)
    other = action | {"onDown": action["onDown"].replace("-2.5", "+2.50")}
    assert mirror_horizontal_signature(other, fit) == (opposite, source, operation)
    assert mirror_horizontal_signature(other | {"onUp": ""}, fit)[2] != operation
    assert mirror_horizontal_signature(other | {"onDown": other["onDown"].replace(", 3,", ", -3,")}, fit)[2] != operation
    assert mirror_horizontal_signature(other | {"onDown": other["onDown"].replace("true", "false")}, fit)[2] != operation
    assert mirror_horizontal_signature(other | {"onDown": other["onDown"].replace("2.50", "2.60")}, fit)[2] != operation


@pytest.mark.parametrize(("mesh", "angles", "extra"), [
    ("missing", "0, -15", {}),
    ("bronze", "-15, 0", {}),
    ("bronze", "0, VALUE", {}),
    ("bronze", "VALUE, -15", {}),
    ("bronze", "0, 'left'", {}),
    ("bronze", "0, 8", {"onUp": "core_vehicle_mirror.setAngleOffset('bronze', 0, -8)"}),
    ("bronze", "0, 8", {"onUp": "core_vehicle_mirror.setAngleOffset('zinc', 0, 8)"}),
    ("bronze", "0, 8", {"onUp": "core_vehicle_mirror.vehicleEvent('onUp', VEHICLEID, 'bronze')"}),
])
def test_dynamic_ambiguous_or_nonhorizontal_mirror_sets_have_no_yaw_signature(targets, mesh, angles, extra):
    row = {"ctx": "tlua", "onChange": f"core_vehicle_mirror.setAngleOffset('{mesh}', {angles})"} | extra
    assert mirror_horizontal_signature(row, targets) is None


def test_yaw_signature_does_not_address_duplicate_fitted_mirror_names():
    docs = {"cab": {"mirrors": [["mesh", "idRef:"], ["reused", "n1"], ["reused", "n2"]]}}
    targets = bilateral_targets(core, *context_for(docs), {})
    assert mirror_horizontal_signature({"ctx": "elua", "onUp": "core_vehicle_mirror.setAngleOffset('reused', 0, 9)"}, targets) is None
