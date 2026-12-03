import json
from types import SimpleNamespace
from zipfile import ZipFile

from test_jbeam_structures import context_for

from beamxp import hand_drive_core as core
from beamxp.trigger_action_features import bilateral_targets
from beamxp.trigger_latches import affects_latch_action, operates_part_latch

COUPLER_ACTION = {"onUp": "controller.getControllerSafe('hingeLock').toggleGroup()"}
WINDOW_ACTION = {"onUp": "controller.getControllerSafe('windows').toggleGroup()"}


def panel():
    return {
        "controller": [["fileName"], ["customCoupler", {"name": "hingeLock"}], ["windows"]],
        "hingeLock": {"couplerNodes": [["cid1", "cid2"], ["pin", "striker"]]},
        "events": [["id"], ["release", COUPLER_ACTION], ["openGlass", WINDOW_ACTION]],
        "triggerEventLinks": [["triggerId:triggers", "action", "targetEventId:events"],
                              ["unlabelled", "action0", "release"], ["door_FL_int", "action0", "openGlass"]],
        "triggerEventLinks2": [["triggerId:triggers2", "triggerInput", "inputAction"],
                               ["modern", "action0", "release"], ["global", "action0", "common:release"]],
    }


def test_local_actuator_identifies_handle_without_matching_trigger_names():
    body = json.dumps(panel())
    context = SimpleNamespace()
    assert operates_part_latch(core, context, body, "unlabelled")
    assert not operates_part_latch(core, context, body, "door_FL_int")
    assert not operates_part_latch(core, context, body, "modern")
    assert not operates_part_latch(core, context, body, "unused")


def test_remote_button_without_local_latch_is_not_pinned():
    part = panel()
    del part["hingeLock"]
    assert not operates_part_latch(core, SimpleNamespace(), json.dumps(part), "unlabelled")


def test_interaction_actions_merge_per_vehicle_and_override_legacy_callbacks(tmp_path, monkeypatch):
    vehicle_zip = tmp_path / "mod.zip"
    common_zip = tmp_path / "common.zip"
    with ZipFile(common_zip, "w") as archive:
        archive.writestr("vehicles/common/handles.interaction.json", json.dumps(
            {"fileversion": 2, "actions": {"release": WINDOW_ACTION, "secondary": COUPLER_ACTION}}))
    with ZipFile(vehicle_zip, "w") as archive:
        archive.writestr("vehicles/car/interior.interaction.json", json.dumps(
            {"fileversion": 2, "actions": {"release": COUPLER_ACTION, "openGlass": WINDOW_ACTION}}))
        archive.writestr("vehicles/other/unrelated.interaction.json", json.dumps(
            {"fileversion": 2, "actions": {"secondary": WINDOW_ACTION}}))
    monkeypatch.setattr(core, "common_zip_candidates", lambda source: [source, common_zip])
    context = SimpleNamespace(source_zip=vehicle_zip, source_vehicle_id="car")
    part = panel()
    part["events"][1][1] = WINDOW_ACTION
    part["triggerEventLinks2"].append(["inherited", "action0", "vehicle:secondary"])
    body = json.dumps(part)
    assert operates_part_latch(core, context, body, "modern")
    assert operates_part_latch(core, context, body, "inherited")
    assert operates_part_latch(core, context, body, "unlabelled")
    assert not operates_part_latch(core, context, body, "global")
    assert not operates_part_latch(core, context, body, "door_FL_int")


def test_remote_handle_is_protected_when_definition_and_registration_live_in_different_parts():
    docs = {"devices": {"controller": [["fileName", "name"], ["customCoupler", "special"],
                                        ["windowController", "window"]]},
            "mount": {"special": panel()["hingeLock"]},
            "latch": {"controller": [["fileName", "name"], ["advancedCouplerControl", "other"]]},
            "dash": {"events": [["id"], ["releaseRemote", COUPLER_ACTION]]}}
    targets = bilateral_targets(core, *context_for(docs), {})
    names, parts = targets.latch_hardware
    assert names == {"special", "other"} and parts == {"devices", "mount", "latch"}
    assert affects_latch_action({"onUp": "controller.getController('special'):customRelease()"}, names)
    assert affects_latch_action({"onDown": "controller.getControllerSafe('other').detachGroup()"}, names)
    assert not affects_latch_action({"onUp": "controller.getControllerSafe('window').toggleGroup()"}, names)
    assert not affects_latch_action({"onUp": "controller.getControllerSafe('missing').releaseDoor()"}, names)


def test_native_coupler_calls_are_protected_without_guessing_from_labels():
    for command in ("beamstate.toggleCouplers('left')", "obj:detachCoupler(12,0)", "obj:attachLocalCoupler(1,2)"):
        assert affects_latch_action({"onChange": command}, frozenset())
        assert not affects_latch_action({"ctx": "tlua", "onChange": command}, frozenset())
    assert not affects_latch_action({"onDown": "custom.toggleCouplers('left')"}, frozenset())
