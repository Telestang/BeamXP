import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from beamxp import test_drive
from beamxp.hand_drive_ui import build_and_preview
from beamxp.hand_drive_ui.foreground_jobs import begin
from tests.test_foreground_jobs import Harness


def test_launch_stages_selected_mod_inputs_and_uses_physical_vehicle_folder(tmp_path, monkeypatch):
    game = tmp_path / "game"
    vehicles = game / "content/vehicles"
    vehicles.mkdir(parents=True)
    exe = game / "Bin64/BeamNG.drive.x64.exe"
    exe.parent.mkdir()
    exe.touch()
    mods = tmp_path / "user/current/mods"
    mods.mkdir(parents=True)
    source, conversion, library, custom = [
        mods / f"{s}.zip" for s in ("source", "conversion", "library", "custom")
    ]
    context = SimpleNamespace(
        source_vehicle_id="vivace",
        vehicle_id="tograc",
        vehicle_path="vehicles/vivace",
        source_zip=source,
        objects={"vanilla": SimpleNamespace(dae_source_zip=vehicles / "common.zip")},
        _beamxp_plate_design_sources={"used": custom, "unused": mods / "unrelated.zip"},
    )
    result = SimpleNamespace(
        installed_zip=conversion,
        installed_plates_zip=library,
        generated_configs=["trial_rhd"],
        unpacked_dir=tmp_path / "unpacked",
    )
    pc = result.unpacked_dir / "vehicles/vivace/trial_rhd.pc"
    pc.parent.mkdir(parents=True)
    pc.write_text(json.dumps({"parts": {"design": "used"}}))

    def helper(args, **kwargs):
        reply, binary, model, output, prefs, *archives = args[args.index("beamxp.test_drive") + 1 :]
        assert (Path(binary), model, output) == (exe, "vivace", "trial_rhd")
        assert set(map(Path, archives)) == {source, conversion, library, custom}
        assert Path(prefs) == mods.parent / "settings/cloud/settings.json"
        Path(reply).write_text("null")
        return Mock()

    monkeypatch.setattr(test_drive.subprocess, "Popen", helper)
    test_drive.launch(context, result, vehicles, "trial_rhd")
    with pytest.raises(ValueError, match="did not contain"):
        test_drive.launch(context, result, vehicles, "missing")


@pytest.mark.parametrize("fail", [False, True])
def test_session_runs_interactively_and_cleans_its_profile(tmp_path, monkeypatch, fail):
    source = tmp_path / "source file.zip"
    source.write_bytes(b"snapshot")
    prefs = tmp_path / "choices.json"
    prefs.write_text('{"onlineFeatures":"disable","onboardingPopupShown":true,"unrelated":true}')
    reply = tmp_path / "reply.json"
    profiles = []

    def game(args, *, cwd):
        profile = Path(args[args.index("-userpath") + 1])
        profiles.append(profile)
        assert (profile / "current/mods" / source.name).read_bytes() == source.read_bytes()
        assert (profile / "current/mods/beamxpGridmapTest.lua").is_file()
        assert json.loads((profile / "current/settings/cloud/settings.json").read_bytes()) == {
            "onlineFeatures": "disable",
            "onboardingPopupShown": True,
        }
        assert args[args.index("-vehicleConfig") + 1] == "model/trim.pc"
        assert "-headless" not in args and "-noui" not in args
        if fail:
            raise OSError("could not start game")
        return MagicMock()

    monkeypatch.setattr(test_drive.subprocess, "Popen", game)
    code = test_drive.run_session(reply, tmp_path / "Bin64/game.exe", "model", "trim", prefs, source)
    assert code == int(fail)
    assert json.loads(reply.read_bytes()) == ("could not start game" if fail else None)
    assert len(profiles) == 1 and not profiles[0].exists()
    assert source.read_bytes() == b"snapshot"


def test_cleanup_waits_for_windows_to_release_session_files(tmp_path, monkeypatch):
    lock = PermissionError("File is still open")
    lock.winerror = 32
    directory = Mock(name="owned_profile", cleanup=Mock(side_effect=[lock, None]))
    directory.name = str(tmp_path)
    monkeypatch.setattr(test_drive.tempfile, "TemporaryDirectory", Mock(return_value=directory))
    sleep = Mock()
    monkeypatch.setattr(test_drive.time, "sleep", sleep)
    with test_drive._session_profile() as profile:
        assert profile == tmp_path
    assert directory.cleanup.call_count == 2
    sleep.assert_called_once()


@pytest.mark.parametrize("selected,fail", [("second_lhd", False), (None, False), ("second_lhd", True)])
def test_build_test_lifecycle(monkeypatch, selected, fail):
    app = Harness()
    job = begin(app, app.context, cancellable=True)
    built = SimpleNamespace(
        installed_zip=Path("installed.zip"),
        installed_plates_zip=None,
        plate_summary={},
        generated_configs=["first_rhd", "second_lhd"],
        structure_concerns={"count": 1},
    )

    def build(*args, **kwargs):
        assert kwargs["install"]
        kwargs["commit_install"]()
        return built

    launcher = Mock(side_effect=OSError("game missing") if fail else None)
    app._refresh_build_button = Mock()
    monkeypatch.setattr(build_and_preview.core, "build_batch", build)
    monkeypatch.setattr(test_drive, "launch", launcher)
    app._build_worker(app.context, {}, True, Path("."), None, job, (Path("vehicles"), selected))
    app.drain()
    launcher.assert_called_once_with(app.context, built, Path("vehicles"), selected or "first_rhd")
    assert "Built and installed" in app.status_var.set.call_args.args[0]
    assert app._show_error.called == fail
    app.callbacks[0]()
    app._show_structure_concerns.assert_called_once_with(built.structure_concerns)


def test_cancelled_build_never_starts_test(monkeypatch):
    app = Harness()
    job = begin(app, app.context, cancellable=True)
    job.cancel()
    launcher = Mock()
    monkeypatch.setattr(test_drive, "launch", launcher)
    app._build_worker(app.context, {}, True, Path("."), None, job, (Path("vehicles"), "trim"))
    app.drain()
    launcher.assert_not_called()
    app.status_var.set.assert_called_with("Build cancelled")
