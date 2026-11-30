"""Start an interactive Gridmap test with the archives for one completed build."""

import json
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def launch(context, result, game_vehicles, output):
    if not output:
        raise ValueError("The build produced no vehicle configs to test.")
    if result.installed_zip is None or output not in result.generated_configs:
        raise ValueError(f"The installed build did not contain the selected config {output!r}.")
    source = context.source_zip.resolve()
    for folder in (game_vehicles, source.parent):
        if folder is not None:
            game_root = Path(folder).resolve().parent.parent
            executable = game_root / "Bin64" / "BeamNG.drive.x64.exe"
            if executable.is_file():
                break
    else:
        raise FileNotFoundError(
            "Set Game vehicles to the content/vehicles folder in your BeamNG.drive installation."
        )

    sources = {source}
    common = source.with_name("common.zip")
    if common.is_file():
        sources.add(common)
    sources.update(obj.dae_source_zip for obj in context.objects.values() if obj.dae_source_zip)
    # 2026-11-29: A native plate can live in a standalone design mod. Consult
    # the emitted config so only designs fitted to this output join the test.
    designs = getattr(context, "_beamxp_plate_design_sources", {})
    if designs:
        config = result.unpacked_dir / context.vehicle_path / f"{output}.pc"
        parts = json.loads(config.read_text(encoding="utf-8-sig")).get("parts", {})
        sources.update(
            Path(designs[part]) for part in parts.values() if isinstance(part, str) and part in designs
        )
    archives = [
        p
        for p in sorted({Path(path).resolve() for path in sources})
        if not p.is_relative_to(game_root / "content")
    ]
    archives.append(result.installed_zip)
    if result.installed_plates_zip:
        archives.append(result.installed_plates_zip)

    # 2026-11-29: The session owner outlives the editor if the user closes
    # BeamXP while driving. Its temporary profile lasts only for the game process.
    helper = (
        [sys.executable, "--beamxp-test-session"]
        if getattr(sys, "frozen", False)
        else [sys.executable, "-m", "beamxp.test_drive"]
    )
    preferences = result.installed_zip.parent.parent / "settings/cloud/settings.json"
    with tempfile.TemporaryDirectory(prefix="beamxp-launch-") as handshake:
        reply = Path(handshake) / "started.json"
        owner = subprocess.Popen(
            [
                *helper,
                str(reply),
                str(executable),
                context.source_vehicle_id,
                output,
                str(preferences),
                *(str(p.resolve()) for p in dict.fromkeys(archives)),
            ],
            cwd=Path(__file__).resolve().parents[1],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        while not reply.is_file():
            if owner.poll() is not None and not reply.is_file():
                raise RuntimeError("The BeamNG test launcher exited before opening the game.")
            time.sleep(0.05)
        error = json.loads(reply.read_text(encoding="utf-8"))
        if error:
            raise RuntimeError(error)


def _copy_startup_choices(source, profile):
    # 2026-11-29: ui/legal.lua and ui/uiStateManager.lua consult these four
    # saved choices before entering play. New users get the game's own prompts.
    try:
        saved = json.loads(Path(source).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return
    keys = ("onlineFeatures", "telemetry", "showedInputLayoutPopupV37", "onboardingPopupShown")
    if isinstance(saved, dict) and (choices := {k: saved[k] for k in keys if k in saved}):
        target = profile / "current/settings/cloud/settings.json"
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(choices), encoding="utf-8")


@contextmanager
def _session_profile():
    directory = tempfile.TemporaryDirectory(prefix="beamxp-gridmap-")
    try:
        yield Path(directory.name)
    finally:
        # 2026-11-29: BeamNG's Chromium and crash reporter processes can hold
        # profile files briefly after the main window has closed on Windows.
        while True:
            try:
                directory.cleanup()
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (32, 33):
                    raise
                time.sleep(1)


def run_session(reply, executable, model, output, preferences, *archives):
    def started(error=None):
        pending = reply.with_suffix(".tmp")
        pending.write_text(json.dumps(error), encoding="utf-8")
        pending.replace(reply)

    reply = Path(reply)
    try:
        with _session_profile() as profile:
            _copy_startup_choices(preferences, profile)
            mods = profile / "current" / "mods"
            mods.mkdir(parents=True)
            # 2026-11-29: core/versionUpdate.lua can move loose lua/ files out
            # of a new userpath at startup. It preserves the mods directory.
            bootstrap = mods / "beamxpGridmapTest.lua"
            shutil.copyfile(Path(__file__).with_name("runtime") / bootstrap.name, bootstrap)
            for i, archive in enumerate(map(Path, archives)):
                destination = mods / archive.name
                while destination.exists():
                    destination = mods / f"{i}_{destination.name}"
                shutil.copyfile(archive, destination)
            with subprocess.Popen(
                [
                    executable,
                    "-userpath",
                    str(profile),
                    "-vehicle",
                    model,
                    "-vehicleConfig",
                    f"{model}/{output}.pc",
                    "-lua",
                    "dofile('/mods/beamxpGridmapTest.lua')",
                ],
                cwd=Path(executable).parent.parent,
            ) as game:
                started()
                game.wait()
    except (OSError, ValueError) as exc:
        if reply.parent.is_dir() and not reply.exists():
            started(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run_session(*sys.argv[1:]))
