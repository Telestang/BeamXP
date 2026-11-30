"""2026-11-14: Blender preview discovers only versions with the DAE importer."""

import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp.hand_drive_ui import blender_setup as setup
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin


@pytest.mark.parametrize("version,valid", [("4.1.9", False), ("4.2.0", True), ("4.5.7 LTS", True),
                                          ("5.0.0", False), ("5.1.0", False)])
def test_validates_actual_executable_version(tmp_path, monkeypatch, version, valid):
    path = tmp_path / "blender.exe"
    path.touch()
    setup._probe_version.cache_clear()
    run = Mock(return_value=SimpleNamespace(stdout=f"Blender {version}\nBuild information"))
    monkeypatch.setattr(setup.subprocess, "run", run)
    if valid:
        assert setup.validate_blender(str(path)) == path.resolve()
        setup.validate_blender(str(path))
        assert run.call_count == 1
        path.write_bytes(b"replacement")
        setup.validate_blender(str(path))
        assert run.call_count == 2
    else:
        with pytest.raises(ValueError, match="not supported"):
            setup.validate_blender(str(path))
    assert run.call_args.args[0] == [str(path.resolve()), "--version"]
    assert run.call_args.kwargs["timeout"] == 5


@pytest.mark.parametrize("failure", [subprocess.TimeoutExpired("blender", 5), OSError("cannot run")])
def test_probe_failure_is_a_setup_error(tmp_path, monkeypatch, failure):
    path = tmp_path / "blender.exe"
    path.touch()
    setup._probe_version.cache_clear()
    monkeypatch.setattr(setup.subprocess, "run", Mock(side_effect=failure))
    with pytest.raises(ValueError, match="Could not run"):
        setup.validate_blender(str(path))


def test_invalid_saved_path_falls_back_to_path(tmp_path, monkeypatch):
    candidate = tmp_path / "blender.exe"
    monkeypatch.setattr(setup.shutil, "which", Mock(return_value=str(candidate)))
    validate = Mock(side_effect=[ValueError("old Blender"), candidate])
    monkeypatch.setattr(setup, "validate_blender", validate)
    assert setup.find_blender("old.exe") == (candidate, "")
    assert [call.args[0] for call in validate.call_args_list] == ["old.exe", str(candidate)]


@pytest.mark.parametrize("found,cancel", [(True, False), (False, False), (False, True)])
def test_discovery_prompts_only_when_needed_and_saves_success(tmp_path, monkeypatch, found, cancel):
    path = tmp_path / "blender.exe"
    app = SimpleNamespace(blender_var=Mock(get=lambda: ""), _save_app_settings_from_ui=Mock())
    monkeypatch.setattr(setup, "find_blender", Mock(return_value=(path if found else None, "missing")))
    choose = Mock(return_value=None if cancel else path)
    monkeypatch.setattr(setup, "choose_blender", choose)
    assert setup.resolve_blender(app) == (None if cancel else path)
    assert choose.call_count == (0 if found else 1)
    assert app._save_app_settings_from_ui.call_count == (0 if cancel else 1)
    assert app.blender_var.set.call_count == (0 if cancel else 1)


def test_cancelled_setup_does_not_start_build_or_show_error():
    app = SimpleNamespace(context=object(), preview_output_var=Mock(get=lambda: "Standard"),
                          preview_output_to_output={"Standard": "standard_rhd"},
                          preview_output_to_config={"Standard": "standard"},
                          _resolve_blender=Mock(return_value=None), _show_error=Mock())
    BuildAndPreviewMixin._start_blender_preview(app)
    app._resolve_blender.assert_called_once_with()
    app._show_error.assert_not_called()
