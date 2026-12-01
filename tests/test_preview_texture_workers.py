"""2026-11-12: Live preview owns and cancels the same bounded texture pools as Build."""

import json
import multiprocessing
import os
import tempfile
import time
import zipfile
from concurrent.futures import CancelledError, ProcessPoolExecutor
from pathlib import Path
from threading import Event, Timer

import pytest

from beamxp import corrected_preview
from beamxp.core import constants
from beamxp.texture_workers import remote_texture_pools, texture_executor


def _task(index, directory, slow):
    root = Path(directory)
    (root / str(index)).write_text(str(os.getpid()))
    end = time.monotonic() + 6
    while len(list(root.iterdir())) < 2:
        if time.monotonic() > end:
            raise RuntimeError("no parallel peer")
        time.sleep(.01)
    if slow:
        time.sleep(20)
    return os.getpid(), os.getppid()


def _preview_worker(job, _assets, destination, connection):
    try:
        with remote_texture_pools(connection), tempfile.TemporaryDirectory(prefix="bx-textures-") as temporary:
            connection.send(("progress", {"workspace": temporary}))
            with texture_executor(ProcessPoolExecutor, temporary_directory=temporary, max_workers=2) as pool:
                futures = [pool.submit(_task, index, temporary, job.get("slow", False)) for index in range(2)]
                results = [future.result() for future in futures]
            (Path(destination) / "manifest.json").write_text(json.dumps({
                "version": corrected_preview.PREVIEW_VERSION, "materials": [], "geometry": [], "results": results}))
        connection.send(("done", None))
    finally:
        connection.close()


@pytest.mark.parametrize("cancel", [False, True])
def test_preview_pool_lifecycle_and_cancellation(tmp_path, monkeypatch, cancel):
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w"):
        pass
    monkeypatch.setattr(constants, "USER_DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(corrected_preview, "_worker", _preview_worker)
    cancelled = Event()
    workspaces = []
    previous = {child.pid for child in multiprocessing.active_children()}
    timer = None
    accepted_at = None

    def progress(event):
        nonlocal accepted_at, timer
        if "workspace" in event:
            workspaces.append(Path(event["workspace"]))
            if cancel:
                # 2026-12-01: Count cancellation latency after the runner
                # starts. A loaded Windows process can take seconds to import.
                accepted_at = time.monotonic()
                timer = Timer(2, cancelled.set)
                timer.start()
        if cancel and workspaces and len(list(workspaces[-1].iterdir())) == 2:
            cancelled.set()
    # 2026-11-12: Cancel while the tasks run, after the parent accepted the
    # request. The callback above also verifies regular progress forwarding.
    try:
        job = {"source": {"source_zip": str(archive)}, "slow": cancel}
        if cancel:
            with pytest.raises(CancelledError):
                corrected_preview.correction_bundle(job, [], cancelled, progress)
            assert accepted_at is not None and time.monotonic() - accepted_at < 8
            assert not list((constants.USER_DATA_DIR / "cache/corrected_preview").iterdir())
        else:
            result = corrected_preview.correction_bundle(job, [], cancelled, progress)
            assert len({pid for pid, _ in result["results"]}) == 2
            assert all(parent == os.getpid() for _, parent in result["results"])
        assert workspaces and all(not directory.exists() for directory in workspaces)
        assert {child.pid for child in multiprocessing.active_children()} <= previous
    finally:
        if timer:
            timer.cancel()
