"""2026-10-30: Custom sound-only consumers require the audited source bytes."""
import hashlib
import zipfile
from types import SimpleNamespace

import pytest

from beamxp import jbeam_structure_controllers as controllers


def test_custom_controller_source_is_verified_and_cache_tracks_archive_changes(tmp_path, monkeypatch):
    source = b'local soundNodeId = 0\nreturn {}\n'
    name = 'propAnimation/testLever'
    fields = frozenset({'moveSoundNode:'})
    monkeypatch.setattr(controllers, 'SOUND_ONLY_CONTROLLERS', {name: (hashlib.sha256(source).hexdigest(), fields)})
    archive = tmp_path / 'car.zip'
    context = SimpleNamespace(source_zip=archive, vehicle_path='vehicles/car')
    rows = [SimpleNamespace(section='controller', effective={'fileName': name})]
    with zipfile.ZipFile(archive, 'w') as out:
        out.writestr('vehicles/car/lua/controller/' + name + '.lua', source.replace(b'\n', b'\r\n'))
    assert controllers.verified_sound_fields(context, rows) == {name: fields}
    with zipfile.ZipFile(archive, 'w') as out:
        out.writestr('vehicles/car/lua/controller/' + name + '.lua', source + b'-- different implementation')
    assert controllers.verified_sound_fields(context, rows) == {}


def test_missing_controller_source_does_not_authorize_by_name(tmp_path):
    context = SimpleNamespace(source_zip=tmp_path / 'missing.zip', vehicle_path='vehicles/car')
    rows = [SimpleNamespace(section='controller', effective={'fileName': 'propAnimation/monostableShifter'})]
    assert controllers.verified_sound_fields(context, rows) == {}


@pytest.mark.parametrize("obstacle", ["none", "second_consumer", "override", "duplicate", "malformed"])
def test_verified_emitter_follows_the_moving_structure(tmp_path, obstacle):
    from test_jbeam_structures import context_for, rewritten, window_net

    from beamxp import hand_drive_core as core
    from beamxp.jbeam_structures import plan_jbeam_structures

    docs = window_net()
    linear = "sound/linearMovement"
    frames = docs["frame"]
    frames["controller"] = [["fileName"], ["pneumatics/lowAirPressureWarning",
                            {"lowAirWarningSoundNode": "n1", "lowAirWarningSoundEvent": "alarm"}],
                            [linear, {"name": "leaf"}]]
    frames["leaf"] = {"movementSoundNode:": ["n2"], "positionSensorBeamTag": "stroke"}
    if obstacle == "second_consumer":
        frames["leaf"]["unknownNode"] = "n2"
    elif obstacle == "duplicate":
        frames["controller"].append(["unknown", {"name": "leaf"}])
    elif obstacle == "malformed":
        frames["leaf"]["movementSoundNode:"] = ["n1", "n2"]
    context, selected = context_for(docs)
    context.source_zip = tmp_path / "car.zip"
    with zipfile.ZipFile(context.source_zip, "w") as archive:
        if obstacle == "override":
            archive.writestr("vehicles/synthetic/lua/controller/" + linear + ".lua", "return {}")
    plan = plan_jbeam_structures(core, context, "config", selected, {"net_mesh": core.MODE_MIRROR}, {}, core.HAND_RHD)
    assert bool(plan.positions) == (obstacle == "none")
    assert rewritten(plan, context, "frame") == frames


def test_pressure_loop_keeps_its_events_and_requires_the_complete_beam_group(tmp_path):
    from test_jbeam_structures import context_for, rewritten, window_net

    from beamxp import hand_drive_core as core
    from beamxp.jbeam_structures import plan_jbeam_structures

    docs = window_net()
    frame = docs["frame"]
    frame["controller"] = [["fileName"], ["pneumatics/actuators", {"name": "air"}]]
    frame["air"] = {"groupSounds": "loops", "pressuredBeams": "cylinders"}
    frame["loops"] = [["groupName", "node:", "soundIncrease"], ["door", "a", "open-loop"]]
    frame["cylinders"] = [["groupName", "beamName"], ["door", "first"], ["door", "second"]]
    docs["net"]["beams"][2].append({"name": "first"})
    docs["net"]["beams"][3].append({"name": "second"})

    def resolve():
        context, selection = context_for(docs)
        context.source_zip = tmp_path / "car.zip"
        with zipfile.ZipFile(context.source_zip, "w"):
            pass
        plan = plan_jbeam_structures(core, context, "config", selection, {"net_mesh": core.MODE_MIRROR}, {}, core.HAND_RHD)
        return plan, context

    plan, context = resolve()
    assert rewritten(plan, context, "frame")["loops"][1] == ["door", "a_target", "open-loop"]
    docs["net"]["beams"][3].pop()
    frame["beams"] = [["id1:", "id2:"], ["a", "b", {"name": "second"}]]
    assert not resolve()[0].positions
