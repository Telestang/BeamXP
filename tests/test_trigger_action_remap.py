import json
from copy import deepcopy

import pytest
from test_jbeam_structures import context_for

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.generated_part_conditions import conditional_counterpart
from beamxp.jbeam_structures import _table_rows
from beamxp.trigger_action_remap import retarget_part_links


def command(controller, method="toggle"):
    return {"onDown": f"controller.getControllerSafe('{controller}').{method}()"}


def switch(controls, *, modern=False):
    table = [["id", "label"], *[[button, ""] for button, *_ in controls]]
    if modern:
        return {"triggers2": table, "triggerEventLinks2": [
            ["triggerId:triggers2", "triggerInput", "inputAction"],
            *[[button, "action0", "vehicle:" + event] for button, event, _ in controls]]}
    return {"triggers": table, "triggerEventLinks": [
        ["triggerId:triggers", "action", "targetEventId:events"], *[[b, "action0", e] for b, e, _ in controls]],
        "events": [["id", "title", "desc"], *[[e, e + " title", e + " desc", command(c)] for _, e, c in controls]]}


def setup_panels(*, modern=False):
    a = [("square", "one", "amber"), ("circle", "two", "indigo")]
    b = [("triangle", "three", "indigo")]
    docs = {"panelA": switch(a, modern=modern), "panelB": switch(b, modern=modern),
            "deviceA": {"controller": [["fileName"], ["actuator", {"name": "amber"}]]},
            "deviceB": {"controller": [["fileName"], ["actuator", {"name": "indigo"}]]}}
    return docs, {e: command(c) for _, e, c in a + b} if modern else {}


def emitted(docs, interactions, owner, *, mode="mirrorStructural", receiver=None, lateral_spacing=.02, x_scale=-1,
            features=None):
    clone = deepcopy(docs[owner])
    section = "triggers2" if "triggers2" in clone else "triggers"
    for i, row in enumerate(clone[section][1:]):
        if isinstance(row, list):
            follow = {"mode": mode, "host": "artwork", "anchor_world": [0.6 + i * lateral_spacing, 0.2, 0.1],
                      "transform": [[x_scale, 0, 0, -0.1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]}
            if receiver:
                follow.update(swap_receiver="opposite artwork", swap_receiver_part=receiver)
            row.append({"beamxpFollow": follow, "beamxpMirrorLabel": True})
    name = owner + "_xp_rhd"
    body = json.dumps({name: clone})[1:-1]
    ctx, selected = context_for(docs)
    ctx._trigger_interaction_actions = interactions
    conversion = {"sidePairs": [{"left": "deviceA", "right": "deviceB"}]}
    output = retarget_part_links(core, ctx, selected, conversion, body, features if features is not None else {},
                                 source_part=owner)
    return body, sjson.decode(output)[name], output


def test_driver_bank_and_independent_passenger_switch_keep_geometry_and_use_authored_events():
    docs, interactions = setup_panels()
    _, bank, _ = emitted(docs, interactions, "panelA", receiver="panelB")
    assert [r[2] for r in bank["triggerEventLinks"][1:]] == ["two", "one"]
    assert [r[0] for r in bank["triggers"][1:]] == ["square", "circle"]
    assert bank["events"] == docs["panelA"]["events"]
    assert all(r[-1]["beamxpMirrorLabel"] is False for r in bank["triggers"][1:])
    _, passenger, _ = emitted(docs, interactions, "panelB", receiver="panelA")
    alias = passenger["triggerEventLinks"][1][2]
    events = {row["id"]: row for *_, row in _table_rows(passenger["events"])}
    assert alias not in {"one", "two", "three"}
    assert events[alias]["onDown"] == command("amber")["onDown"]
    assert (events[alias]["title"], events[alias]["desc"]) == ("one title", "one desc")
    assert events["three"]["onDown"] == command("indigo")["onDown"]
    assert passenger["triggers"][1][-1]["beamxpFollow"]["swap_receiver_part"] == "panelA"


def test_modern_panel_uses_existing_vehicle_namespace_and_counterpart_hover_label():
    docs, actions = setup_panels(modern=True)
    docs["panelA"]["triggers2"][1][1] = "Outboard"
    docs["panelA"]["triggers2"][2][1] = "Inboard"
    _, panel, _ = emitted(docs, actions, "panelA", mode="mirror")
    assert panel["triggerEventLinks2"][1:] == [["square", "action0", "vehicle:two"], ["circle", "action0", "vehicle:one"]]
    assert [r[1] for r in panel["triggers2"][1:]] == ["Inboard", "Outboard"]
    assert "events" not in panel


@pytest.mark.parametrize("condition", ["move", "no receiver", "opaque", "multiple inputs", "external link",
                                       "duplicate trigger", "ambiguous", "disabled", "latch", "interaction override"])
def test_unproven_or_stationary_bindings_are_unchanged(condition):
    docs, actions = setup_panels()
    owner, mode, receiver = "panelB", "mirrorStructural", "panelA"
    if condition == "move":
        mode = "translate"
    elif condition == "no receiver":
        mode, receiver = "mirror", None
    elif condition == "opaque":
        docs[owner]["events"][1][3]["onUp"] = "unrelated()"
    elif condition == "multiple inputs":
        docs[owner]["triggerEventLinks"].append(["triangle", "action1", "unresolved"])
    elif condition == "external link":
        docs["panelA"]["triggerEventLinks"].append(["triangle", "action1", "one"])
    elif condition == "duplicate trigger":
        docs["panelA"]["triggers"].append(["triangle", ""])
    elif condition == "ambiguous":
        doc = docs["panelA"]
        doc["triggers"].append(["diamond", ""])
        doc["triggerEventLinks"].append(["diamond", "action0", "four"])
        doc["events"].append(["four", "other title", "other desc", command("amber")])
    elif condition == "disabled":
        docs["panelA"]["triggers"][1].append({"disable": True})
    elif condition == "latch":
        docs[owner]["controller"] = [["fileName"], ["lock", {"name": "indigo"}]]
        docs[owner]["indigo"] = {"couplerNodes": [["cid1", "cid2"], ["pin", "receiver"]]}
        for part in ["panelA", owner]:
            for row in docs[part]["events"][1:]:
                row[3]["onDown"] = row[3]["onDown"].replace(".toggle()", ".toggleGroup()")
    elif condition == "interaction override":
        actions["one"] = command("amber", "anotherMethod")
    source, _, output = emitted(docs, actions, owner, mode=mode, receiver=receiver)
    assert output == source


def test_short_inherited_event_target_can_be_changed_without_leaking_into_next_row():
    docs, actions = setup_panels()
    docs["panelA"]["triggerEventLinks"][1:] = [
        {"targetEventId:events": "one"}, ["square", "action0"], ["circle", "action0", "two"]]
    _, panel, _ = emitted(docs, actions, "panelA", mode="mirror")
    assert panel["triggerEventLinks"][1:] == [
        {"targetEventId:events": "one"}, ["square", "action0", "two"], ["circle", "action0", "one"]]


@pytest.mark.parametrize(("spacing", "scale"), [(0, -1), (.02, 1)])
def test_bank_keeps_functions_if_buttons_are_stacked_or_lateral_order_is_preserved(spacing, scale):
    docs, actions = setup_panels()
    before, _, after = emitted(docs, actions, "panelA", receiver="panelB", lateral_spacing=spacing, x_scale=scale)
    assert before == after


def test_key_bindings_and_shared_unrelated_secondary_action_are_preserved():
    docs, actions = setup_panels(modern=True)
    for button in ("square", "circle"):
        docs["panelA"]["triggerEventLinks2"].append([button, "action1", "common:horn"])
    _, result, _ = emitted(docs, actions, "panelA", mode="mirror")
    assert result["triggerEventLinks2"][1:] == [
        ["square", "action0", "vehicle:two"], ["circle", "action0", "vehicle:one"],
        ["square", "action1", "common:horn"], ["circle", "action1", "common:horn"]]


@pytest.mark.parametrize("modern", [False, True])
@pytest.mark.parametrize("command_type", ["script", "selector"])
def test_four_way_adjuster_matches_only_the_horizontal_pair(modern, command_type):
    directions = ("Left", "Right", "Up", "Down")
    buttons = [("button" + side, "nudge" + side, "") for side in directions]
    panel = switch(buttons, modern=modern)
    actions = {}
    for i, side in enumerate(directions):
        handler = (f"modControls.nudge{side}()" if command_type == "script" else
                   f"controller.getController('adjuster').nudge({i})")
        action = {"onDown": handler}
        if modern:
            actions["nudge" + side] = action
        else:
            panel["events"][i + 1][3] = action
    docs = {"pad": panel, "hardware": {"controller": [["fileName"], ["adjuster"]]}}
    _, output, _ = emitted(docs, actions, "pad", mode="mirror")
    rows = output["triggerEventLinks2" if modern else "triggerEventLinks"][1:]
    assert [r[2].removeprefix("vehicle:") for r in rows] == ["nudgeRight", "nudgeLeft", "nudgeUp", "nudgeDown"]


@pytest.mark.parametrize("problem", ["different operation", "ambiguous", "additional statement",
                                     "same handler", "unrelated title", "different input options", "latch owner"])
def test_unclassified_bilateral_action_requires_authored_and_spatial_agreement(problem):
    buttons = [("buttonLeft", "nudgeLeft", ""), ("buttonRight", "nudgeRight", "")]
    if problem == "ambiguous":
        buttons.append(("buttonRight", "nudgeRight", ""))
    panel = switch(buttons, modern=True)
    actions = {"nudgeLeft": {"onDown": "accessories.setLeft()"}, "nudgeRight": {"onDown": "accessories.setRight()"}}
    if problem == "different operation":
        actions["nudgeRight"]["onDown"] = "accessories.eraseRight()"
    elif problem == "additional statement":
        for data in actions.values():
            data["onDown"] += "; extra()"
    elif problem == "same handler":
        actions["nudgeRight"] = actions["nudgeLeft"]
    elif problem == "unrelated title":
        panel["triggers2"][1][0] = panel["triggerEventLinks2"][1][0] = "round"
        panel["triggers2"][2][0] = panel["triggerEventLinks2"][2][0] = "square"
    elif problem == "different input options":
        panel["triggerEventLinks2"][2].append({"isInverted": True})
    elif problem == "latch owner":
        panel["controller"] = [["fileName"], ["advancedCouplerControl", {"name": "remoteLock"}]]
    before, _, after = emitted({"pad": panel}, actions, "pad", mode="mirror")
    assert before == after


@pytest.mark.parametrize("modern", [False, True])
@pytest.mark.parametrize("fit", ["renamed", "original", "missing", "ambiguous", "reserved", "central"])
def test_native_adjusters_follow_both_fitted_mirrors_or_keep_both_original_links(modern, fit):
    names = ("glassLeft", "glassRight")
    controls = [("selectLeft", "adjustLeft", ""), ("selectRight", "adjustRight", "")]
    docs = {"pad": switch(controls, modern=modern)}
    actions = {}
    for i, (part, mesh) in enumerate(zip(("deviceA", "deviceB"), names)):
        docs[part] = {"mirrors": [["mesh", "idRef:", "id1:", "id2:"], [mesh, "p", "q", "r"]]}
        cmd = {"ctx": "elua", "onDown": f"core_vehicle_mirror.setAngleOffset('{mesh}', 6, 4, nil, false)"}
        if modern:
            actions[controls[i][1]] = cmd
        else:
            docs["pad"]["events"][i + 1][3] = cmd
    fitted = {mesh: mesh + "_converted" if fit in ("renamed", "central", "reserved") else mesh for mesh in names}
    if fit == "central" and not modern:
        docs["central"] = {"events": docs["pad"].pop("events")}
    if fit == "reserved":
        fitted[names[0]] = "glass_VEHICLEID"
    if fit == "missing":
        fitted.pop(names[1])
    if fit == "ambiguous":
        docs["deviceB"]["mirrors"].append([names[1], "aa", "bb", "cc"])
    features = {"mirror_meshes": fitted}
    before, out, after = emitted(docs, actions, "pad", mode="mirror", features=features)
    if fit in ("missing", "ambiguous", "reserved"):
        assert before == after
        assert "action_definitions" not in features
        return
    table = "triggerEventLinks2" if modern else "triggerEventLinks"
    linked = [r[2].removeprefix("vehicle:") for r in out[table][1:]]
    if fit == "original":
        assert linked == ["adjustRight", "adjustLeft"]
        assert "action_definitions" not in features
        return
    assert all(k.startswith("beamxp_control_") for k in linked)
    expected = [f"core_vehicle_mirror.setAngleOffset('{fitted[mesh]}', 6, 4, nil, false)" for mesh in reversed(names)]
    assert [features["action_definitions"][k]["onDown"] for k in linked] == expected
    if not modern:
        events = {r["id"]: r for *_, r in _table_rows(out["events"])}
        assert [events[k]["onDown"] for k in linked] == expected
        if fit == "central":
            assert out["events"][0] == docs["central"]["events"][0]
            partial = sjson.decode(before)["pad_xp_rhd"]
            shared, gates = conditional_counterpart(("pad", "rhd"), {"fitted": out, "partial": partial},
                                                    {"fitted": {"full"}, "partial": {"one"}})
            for config, ids in (("full", set(linked)), ("one", set())):
                active = sjson.decode(core.drop_disabled_rows(json.dumps(shared["events"]), gates[config]))
                assert {r["id"] for *_, r in _table_rows(active)} == ids
        else:
            assert out["events"][-2:] == docs["pad"]["events"][1:]


@pytest.mark.parametrize("operation", ["horizontal", "vertical", "unequal presets", "controller methods"])
def test_adjusting_one_device_from_a_four_direction_pad(operation):
    docs, _ = setup_panels(modern=True)
    buttons = [("button" + side, "adjust" + side, "") for side in ("Left", "Right", "Up", "Down")]
    docs["panelA"] = switch(buttons, modern=True)
    for part, mesh in (("deviceA", "amberGlass"), ("deviceB", "indigoGlass")):
        docs[part]["mirrors"] = [["mesh", "idRef:", "id1:", "id2:"], [mesh, "ref", "x", "y"]]
    actions = {}
    for (_, name, _), (pitch, yaw) in zip(buttons, [(0, -6), (0, 6), (5, 0), (-5, 0)]):
        if operation == "controller methods":
            actions[name] = command("amber", name)
            continue
        if operation == "vertical":
            pitch, yaw = yaw, pitch
        elif operation == "unequal presets" and yaw < 0:
            yaw = -15
        actions[name] = {"ctx": "elua", "onDown": f"core_vehicle_mirror.setAngleOffset('amberGlass', {pitch}, {yaw})"}
    _, out, _ = emitted(docs, actions, "panelA", mode="mirror")
    expected = ["adjustLeft", "adjustRight", "adjustUp", "adjustDown"]
    if operation in ("horizontal", "controller methods"):
        expected[0], expected[1] = expected[1], expected[0]
    assert [r[2] for r in out["triggerEventLinks2"][1:]] == ["vehicle:" + name for name in expected]
