"""2026-11-09: Parallel completion, private caches and process ownership."""

import os
import pickle
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from beamxp.jbeam_workers import JbeamWorkers
from beamxp.preparation_process import ProcessPreparation


def work(context, conversion, inputs, config, check):
    (context.root / config).touch()
    if conversion.get("overlap"):
        deadline = time.monotonic() + 10
        while not all((context.root / name).exists() for name in ("a", "b")):
            assert time.monotonic() < deadline, "tasks did not overlap"
            check()
            time.sleep(.01)
        if config == "a":
            while not (context.root / "b-finished").exists():
                check()
                time.sleep(.01)
        else:
            (context.root / "b-finished").touch()
    if conversion.get("block"):
        time.sleep(30)
    if conversion.get("fail") and config == "a":
        raise ValueError("bad config")
    if conversion.get("crash"):
        os._exit(7)
    context.calls = getattr(context, "calls", 0) + 1
    return os.getpid(), context.calls, context.source, inputs


def request_batch(context, conversion, _cancelled, progress):
    progress({"phase": "start", "current": 0, "total": 2})
    return context._prepare_jbeam_batch(conversion, "inputs", ["a", "b"], 2)


def check_not_cancelled(event):
    if event.is_set():
        raise CancelledError()


def temporary_work(context, conversion, inputs, config, check):
    from beamxp.core.temporary_work import temporary_directory
    with temporary_directory(dir=context.root) as directory:
        (directory / 'source.dae').write_bytes(b'disposable source')
        (context.root / config).write_text(str(directory))
        time.sleep(30)


def test_cancelled_batch_cleans_files_owned_by_all_terminated_siblings(tmp_path):
    pool = JbeamWorkers(pickle.dumps(SimpleNamespace(root=tmp_path)), prepare=temporary_work)
    cancelled = threading.Event()
    try:
        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(pool.run, {}, None, ['a', 'b'], workers=2,
                                     check=lambda: check_not_cancelled(cancelled), completed=lambda *_: None)
            deadline = time.monotonic() + 10
            while not all((tmp_path / name).exists() for name in ('a', 'b')):
                assert time.monotonic() < deadline
                time.sleep(.01)
            directories = [Path((tmp_path / name).read_text()) for name in ('a', 'b')]
            assert all(path.exists() for path in directories)
            cancelled.set()
            with pytest.raises(CancelledError):
                future.result(timeout=5)
            assert all(not path.exists() for path in directories)
    finally:
        cancelled.set()
        pool.close()


def test_tasks_overlap_report_completion_and_reuse_private_workers(tmp_path):
    context = SimpleNamespace(root=tmp_path, source="original")
    pool = JbeamWorkers(pickle.dumps(context), prepare=work)
    events = []
    try:
        result = pool.run({"overlap": True}, "inputs", ["b", "a"], workers=2,
                          check=lambda: None, completed=lambda *event: events.append(event))
        assert list(result) == ["a", "b"]
        assert len({value[0] for value in result.values()}) == 2
        assert all(value[0] != os.getpid() for value in result.values())
        assert sorted(event[0] for event in events) == ["a", "b"]
        assert [event[1:] for event in events] == [(1, 2), (2, 2)]
        replay = pool.run({}, "new inputs", ["a", "b"], workers=2,
                          check=lambda: None, completed=lambda *_: None)
        assert {value[0] for value in replay.values()} == {value[0] for value in result.values()}
        assert all(value[1:] == (2, "original", "new inputs") for value in replay.values())
        assert not hasattr(context, "calls")
    finally:
        pool.close()
    assert pool.children == []


@pytest.mark.parametrize("failure", ["fail", "crash"])
def test_worker_failure_stops_siblings_and_allows_next_revision(tmp_path, failure):
    pool = JbeamWorkers(pickle.dumps(SimpleNamespace(root=tmp_path, source="original")), prepare=work)
    try:
        with pytest.raises((RuntimeError, EOFError)):
            pool.run({failure: True}, None, ["a", "b"], workers=2,
                     check=lambda: None, completed=lambda *_: None)
        assert pool.children == []
        assert len(pool.run({}, None, ["a", "b"], workers=2,
                            check=lambda: None, completed=lambda *_: None)) == 2
    finally:
        pool.close()


def test_uncooperative_cancellation_terminates_all_children(tmp_path):
    pool = JbeamWorkers(pickle.dumps(SimpleNamespace(root=tmp_path, source="original")), prepare=work)
    cancelled = threading.Event()
    try:
        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(pool.run, {"block": True}, None, ["a", "b"], workers=2,
                                     check=lambda: check_not_cancelled(cancelled), completed=lambda *_: None)
            deadline = time.monotonic() + 10
            while not all((tmp_path / name).exists() for name in ("a", "b")):
                assert time.monotonic() < deadline
                time.sleep(.01)
            processes = [process for process, _ in pool.children]
            cancelled.set()
            with pytest.raises(CancelledError):
                future.result(timeout=5)
            assert pool.children == []
            assert all(process._closed for process in processes)
    finally:
        cancelled.set()
        pool.close()


def test_daemon_delegates_to_parent_owned_siblings_and_preserves_counts(tmp_path, monkeypatch):
    from beamxp import jbeam_workers

    monkeypatch.setattr(jbeam_workers, "JbeamWorkers", partial(JbeamWorkers, prepare=work))
    owner = ProcessPreparation(request_batch)
    context = SimpleNamespace(root=tmp_path, source="original")
    events = []
    try:
        result = owner(context, {}, threading.Event(), events.append)
        assert owner._process.daemon
        assert len(owner._jbeam_workers.children) == 2
        assert [event["current"] for event in events] == [0, 1, 2]
        assert all(event["total"] == 2 for event in events)
        assert all(value[0] != owner._process.pid for value in result.values())
        old_children = [child for child, _ in owner._jbeam_workers.children]
        context.source = "new"
        fresh = owner(context, {}, threading.Event(), lambda _: None)
        assert all(value[2] == "new" for value in fresh.values())
        assert all(child._closed for child in old_children)
    finally:
        owner.close()
    assert owner._jbeam_workers is None


def test_delegated_cancellation_drains_reply_before_next_revision(tmp_path, monkeypatch):
    from beamxp import jbeam_workers

    monkeypatch.setattr(jbeam_workers, "JbeamWorkers", partial(JbeamWorkers, prepare=work))
    owner = ProcessPreparation(request_batch)
    context = SimpleNamespace(root=tmp_path, source="original")
    cancelled = threading.Event()
    try:
        with ThreadPoolExecutor(1) as executor:
            future = executor.submit(owner, context, {"block": True}, cancelled, lambda _: None)
            deadline = time.monotonic() + 10
            while not all((tmp_path / name).exists() for name in ("a", "b")):
                assert time.monotonic() < deadline
                time.sleep(.01)
            old_children = [child for child, _ in owner._jbeam_workers.children]
            cancelled.set()
            with pytest.raises(CancelledError):
                future.result(timeout=5)
            assert all(child._closed for child in old_children)
            result = owner(context, {}, threading.Event(), lambda _: None)
            assert len(result) == 2
    finally:
        cancelled.set()
        owner.close()
