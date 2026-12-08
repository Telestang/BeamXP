import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest


def test_active_vehicle_can_be_reopened_after_clearing_cache(tmp_path):
    # 2026-12-05: A fresh interpreter isolates import-time data paths, including in spawned workers.
    profile = tmp_path / "profile"
    scratch = tmp_path / "temp"
    game = tmp_path / "vehicles"
    mods = tmp_path / "mods"
    for directory in (profile, scratch, game, mods):
        directory.mkdir()
    (profile / "hand_drive_tool_settings.json").write_text(json.dumps({
        "gameVehiclesFolder": str(game), "modsFolder": str(mods), "folderSetupPromptDismissed": True,
    }), encoding="utf-8")
    env = dict(os.environ, BEAMXP_DATA_DIR=str(profile), TEMP=str(scratch), TMP=str(scratch), TMPDIR=str(scratch))
    result = subprocess.run([sys.executable, "-m", "tests.test_cache_workflow", str(game)], env=env,
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                            timeout=80, check=False)
    if result.returncode == 77:
        pytest.skip("Tk display unavailable")
    assert result.returncode == 0, result.stdout + result.stderr


def exercise(game):
    import tkinter as tk
    from tkinter import messagebox

    from beamxp.core.cache_sessions import CacheSession
    from beamxp.core.constants import USER_DATA_DIR
    from beamxp.hand_drive_ui.app import HandDriveToolApp

    vehicle = "cacheprobe"
    source = game / f"{vehicle}.zip"
    with zipfile.ZipFile(source, "w") as archive:
        directory = f"vehicles/{vehicle}/"
        archive.writestr(directory + "info.json", '{"Brand":"Fixture","Name":"Cache Probe","Type":"Car"}')
        archive.writestr(directory + "base.pc", json.dumps({"format": 2, "model": vehicle, "parts": {}}))
        archive.writestr(directory + "base.jbeam", json.dumps({vehicle: {
            "slotType": "main", "flexbodies": [["mesh", "[group]:", "nonFlexMaterials"], ["panel", ["body"]]],
            "nodes": [["id", "posX", "posY", "posZ"], {"group": "body"},
                      ["a", 0, 0, 0], ["b", 1, 0, 0], ["c", 0, 1, 0]],
        }}))
        archive.writestr(directory + "body.dae", """<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema">
          <library_geometries><geometry id="g"><mesh><source id="p"><float_array id="pa" count="9">
          0 0 0 1 0 0 0 1 0</float_array><technique_common><accessor source="#pa" count="3" stride="3"/>
          </technique_common></source><vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
          <triangles count="1"><input semantic="VERTEX" source="#v"/><p>0 1 2</p></triangles></mesh></geometry>
          </library_geometries><library_visual_scenes><visual_scene id="scene"><node id="panel" name="panel">
          <instance_geometry url="#g"/></node></visual_scene></library_visual_scenes>
          <scene><instance_visual_scene url="#scene"/></scene></COLLADA>""")

    with patch.object(HandDriveToolApp, "_maximize_on_start", lambda self: None):
        try:
            app = HandDriveToolApp()
        except tk.TclError as error:
            if "display" in str(error).lower():
                raise SystemExit(77) from error
            raise
    app.withdraw()
    app._cache_session = CacheSession(USER_DATA_DIR)
    app._cache_session.start()
    issues = []
    app.report_callback_exception = lambda kind, value, trace: issues.append(str(value))
    app._show_error = lambda title, message, **kwargs: issues.append(f"{title}: {message}")

    def until(predicate):
        deadline = time.monotonic() + 20
        while not predicate():
            app.update()
            assert not issues, issues
            assert time.monotonic() < deadline, app.status_var.get()
            time.sleep(.005)

    def load():
        app._load_source_zip(source, vehicle)
        until(lambda: app.context is not None and not app.model_load_busy and app._config_autosave_ready)

    try:
        with patch.object(messagebox, "askyesno", return_value=True), patch.object(
                messagebox, "showwarning", side_effect=lambda *args, **kwargs: issues.append(str(args))):
            load()
            project = app.context.project_dir
            assert (project / "context.cache").is_file()
            other = project.parent / "other_fixture"
            other.mkdir()
            (other / "context.cache").write_bytes(b"previously opened vehicle")
            (other / "conversion.json").write_text("{}")
            # 2026-12-05: An edit still in the input field must survive closing the vehicle.
            app.structure_tolerance_var.set("17")
            app.manage_cache_button.invoke()
            dialog = app._cache_modal
            dialog.withdraw()
            until(lambda: project.name in dialog.entries)
            dialog.tree.selection_set((other.name,))
            app.update()
            dialog.delete.invoke()
            until(lambda: dialog.future is None and other.name not in dialog.entries)
            assert app.context.project_dir == project and (project / "context.cache").is_file()
            assert (other / "conversion.json").is_file() and not (other / "context.cache").exists()
            dialog.tree.selection_set((project.name,))
            app.update()
            dialog.delete.invoke()
            until(lambda: app.context is None and dialog.future is None and project.name not in dialog.entries)
            assert not (project / "context.cache").exists()
            assert json.loads((project / "conversion.json").read_text())["structureSymmetryTolerancePercent"] == 17
            dialog.request_close()
            load()
            assert (project / "context.cache").is_file()
            assert app.conversion["structureSymmetryTolerancePercent"] == 17
    finally:
        app._on_close()
        until(lambda: not app.tk.call("info", "commands", "."))
        app._cache_session.close()


if __name__ in {"__main__", "__mp_main__"}:
    # 2026-12-05: Only the fixture archives take part, also in spawned preview workers.
    from beamxp.core import files
    files._game_common_zips_cache = []

if __name__ == "__main__":
    exercise(Path(sys.argv[1]))
