"""2026-11-10: Real spawned texture batches belong to the app, not its daemon."""

import multiprocessing
import os
import tempfile
import time
from concurrent.futures import CancelledError, ProcessPoolExecutor
from pathlib import Path
from threading import Event, Timer
from types import SimpleNamespace

import pytest

from beamxp.preparation_process import ProcessPreparation
from beamxp.texture_workers import clean_texture_directories, texture_executor


def _task(name, directory, wait_for_peer=False):
    (Path(directory) / name).write_text(str(os.getpid()))
    if name == "broken":
        raise ValueError("deliberate task failure")
    if wait_for_peer:
        deadline = time.monotonic() + 8
        while len(list(Path(directory).glob("task*"))) < 2:
            if time.monotonic() >= deadline:
                raise RuntimeError("No concurrent peer")
            time.sleep(.01)
    if name == "slow":
        time.sleep(20)
    return name, os.getpid(), os.getppid(), multiprocessing.current_process().daemon


def _prepare(context, conversion, cancelled, progress):
    options = {"initializer": _bad_initializer} if conversion.get("bad_initializer") else {}
    with tempfile.TemporaryDirectory(prefix="bx-textures-") as workspace, texture_executor(
        ProcessPoolExecutor, max_workers=2, temporary_directory=workspace, **options,
    ) as pool:
        progress({"workspace": workspace})
        futures = [pool.submit(_task, name, context.directory, conversion.get("peers", False))
                   for name in conversion["tasks"]]
        for index, future in enumerate(futures):
            future.add_done_callback(lambda _future, index=index: progress({"completed": index}))
        results = []
        for future in futures:
            try:
                results.append(future.result())
            except RuntimeError as exc:
                results.append(str(exc))
        return results


def _bad_initializer():
    raise RuntimeError("deliberate initializer failure")


def test_daemon_uses_parallel_app_owned_children_and_forwards_completion(tmp_path):
    preparer = ProcessPreparation(_prepare)
    progress = []
    try:
        result = preparer(SimpleNamespace(directory=tmp_path), {"tasks": ["task0", "task1"], "peers": True},
                          Event(), progress.append)
        assert [r[0] for r in result] == ["task0", "task1"]
        assert len({r[1] for r in result}) == 2
        assert all(r[2:] == (os.getpid(), True) for r in result)
        assert sorted(p["completed"] for p in progress if "completed" in p) == [0, 1]
        assert all(not Path(p["workspace"]).exists() for p in progress if "workspace" in p)
    finally:
        preparer.close()


def test_task_failure_does_not_lose_other_results_or_poison_next_batch(tmp_path):
    preparer = ProcessPreparation(_prepare)
    context = SimpleNamespace(directory=tmp_path)
    try:
        result = preparer(context, {"tasks": ["broken", "task1"]}, Event(), lambda _: None)
        assert "deliberate task failure" in result[0]
        assert result[1][0] == "task1"
        result = preparer(context, {"tasks": ["task2"]}, Event(), lambda _: None)
        assert result[0][0] == "task2"
    finally:
        preparer.close()


def test_cancellation_stops_owned_texture_children(tmp_path):
    preparer = ProcessPreparation(_prepare)
    cancelled = Event()
    timer = Timer(2, cancelled.set)
    previous = {child.pid for child in multiprocessing.active_children()}
    progress = []
    timer.start()
    started = time.monotonic()
    try:
        with pytest.raises(CancelledError):
            preparer(SimpleNamespace(directory=tmp_path), {"tasks": ["slow"]}, cancelled, progress.append)
        assert time.monotonic() - started < 8
        assert {child.pid for child in multiprocessing.active_children()} <= previous
        assert all(not Path(p["workspace"]).exists() for p in progress if "workspace" in p)
    finally:
        timer.cancel()
        preparer.close()


def test_cleanup_refuses_unowned_directory(tmp_path):
    sentinel = tmp_path / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(ValueError, match="Unexpected texture worker directory"):
        clean_texture_directories([tmp_path])
    assert sentinel.read_text() == "keep"


def test_lost_pool_settles_all_futures_and_worker_accepts_next_batch(tmp_path):
    preparer = ProcessPreparation(_prepare)
    context = SimpleNamespace(directory=tmp_path)
    try:
        result = preparer(context, {"tasks": ["task0", "task1", "task2"], "bad_initializer": True},
                          Event(), lambda _: None)
        assert len(result) == 3 and all(isinstance(value, str) for value in result)
        result = preparer(context, {"tasks": ["task3"]}, Event(), lambda _: None)
        assert result[0][0] == "task3"
    finally:
        preparer.close()
