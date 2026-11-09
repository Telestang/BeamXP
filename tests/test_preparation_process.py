"""2026-11-07: CPU work stays out of the UI interpreter and is replaceable."""

import os
import pickle
import queue
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp.preparation_process import ProcessPreparation, _run, source_snapshot


def process_work(context, conversion, _cancelled, progress):
    progress("started")
    if conversion.get("block"):
        time.sleep(15)
    if conversion.get("fail"):
        raise ValueError("invalid revision")
    context.calls = getattr(context, "calls", 0) + 1
    return {"pid": os.getpid(), "calls": context.calls, "source": context.source,
            "revision": conversion["revision"]}


def cooperative_work(context, conversion, cancelled, progress):
    context.calls = getattr(context, "calls", 0) + 1
    context.positions_cache["prepared source"] = "reused"
    if conversion.get("wait"):
        progress("waiting")
        assert cancelled.wait(10)
        if conversion["finish"] == "failure":
            raise ValueError("obsolete failure")
        if conversion["finish"] == "progress":
            progress("obsolete progress")
        if conversion["finish"] != "success":
            raise CancelledError()
    return {"revision": conversion["revision"], "pid": os.getpid(), "calls": context.calls,
            "cache": context.positions_cache}


@dataclass
class Context:
    source: str
    positions_cache: dict = field(default_factory=dict)


def test_source_snapshot_excludes_derived_caches_but_tracks_source_changes():
    context = Context("source")
    context.dynamic_cache = threading.Lock()
    key, snapshot = source_snapshot(context)
    context.positions_cache["mesh"] = 123
    assert source_snapshot(context)[0] == key
    assert snapshot.positions_cache == {}
    assert not hasattr(snapshot, "dynamic_cache")
    context.source = "updated source"
    assert source_snapshot(context)[0] != key


def test_revisions_reuse_process_and_context_without_mutating_ui_state():
    context = Context("original")
    worker = ProcessPreparation(process_work)
    try:
        first = worker(context, {"revision": 1}, threading.Event(), lambda _: None)
        context.positions_cache["new cache"] = True
        second = worker(context, {"revision": 2}, threading.Event(), lambda _: None)
        assert first["pid"] != os.getpid()
        assert second["pid"] == first["pid"]
        assert second["calls"] == 2
        assert not hasattr(context, "calls")
        context.source = "modified"
        third = worker(context, {"revision": 3}, threading.Event(), lambda _: None)
        assert third["source"] == "modified"
        assert third["calls"] == 1
    finally:
        worker.close()
    assert worker._process is None


def test_source_is_serialized_once_per_revision_and_in_place_changes_restart_worker(monkeypatch):
    from beamxp import preparation_process

    original_dumps = pickle.dumps
    sources = []

    def dumps(value, **kwargs):
        if isinstance(value, Context):
            sources.append(value)
        return original_dumps(value, **kwargs)

    monkeypatch.setattr(preparation_process.pickle, "dumps", dumps)
    context = Context({"part": "original"})
    worker = ProcessPreparation(process_work)
    try:
        first = worker(context, {"revision": 1}, threading.Event(), lambda _: None)
        assert len(sources) == 1
        context.source["part"] = "changed in place"
        second = worker(context, {"revision": 2}, threading.Event(), lambda _: None)
        assert len(sources) == 2
        assert second["pid"] != first["pid"] and second["calls"] == 1
        assert second["source"] == {"part": "changed in place"}
    finally:
        worker.close()


@pytest.mark.parametrize("finish", ["cancelled", "success", "failure", "progress"])
def test_cooperative_cancellation_reuses_process_and_drains_obsolete_messages(finish):
    context = Context("source")
    worker, cancelled, progress = ProcessPreparation(cooperative_work), threading.Event(), queue.Queue()
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            old = executor.submit(worker, context, {"revision": 1, "wait": True, "finish": finish}, cancelled, progress.put)
            assert progress.get(timeout=10) == "waiting"
            pid = worker._process.pid
            cancelled.set()
            with pytest.raises(CancelledError):
                old.result(timeout=5)
            result = executor.submit(worker, context, {"revision": 2}, threading.Event(), progress.put).result(timeout=10)
            assert result == {"revision": 2, "pid": pid, "calls": 2, "cache": {"prepared source": "reused"}}
            assert progress.empty()
            assert context.positions_cache == {}
        finally:
            cancelled.set()
            worker.close()


def test_cancellation_stops_uncooperative_work_and_latest_revision_can_run():
    context = SimpleNamespace(source="source")
    worker, cancelled, progress = ProcessPreparation(process_work), threading.Event(), queue.Queue()
    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            old = executor.submit(worker, context, {"revision": 1, "block": True}, cancelled, progress.put)
            assert progress.get(timeout=10) == "started"
            started = time.perf_counter()
            cancelled.set()
            with pytest.raises(CancelledError):
                old.result(timeout=5)
            assert time.perf_counter() - started < 5
            result = executor.submit(worker, context, {"revision": 2}, threading.Event(), progress.put).result(timeout=10)
            assert result["revision"] == 2
            assert result["calls"] == 1
        finally:
            cancelled.set()
            worker.close()


def test_process_failure_is_reported_and_next_revision_recovers():
    worker = ProcessPreparation(process_work)
    context = Context("source")
    try:
        with pytest.raises(RuntimeError, match="invalid revision"):
            worker(context, {"revision": 1, "fail": True}, threading.Event(), lambda _: None)
        assert worker(context, {"revision": 2}, threading.Event(), lambda _: None)["revision"] == 2
    finally:
        worker.close()


@pytest.mark.parametrize("finish", ["cancelled", "success", "failure", "progress"])
def test_parent_disconnection_closes_child_without_an_unhandled_shutdown_error(finish):
    connection = Mock()
    connection.recv.return_value = {"revision": 1}
    connection.send.side_effect = BrokenPipeError("parent closed during shutdown")

    def prepare(_context, _conversion, _cancelled, progress):
        if finish == "cancelled":
            raise CancelledError()
        if finish == "failure":
            raise ValueError("invalid revision")
        if finish == "progress":
            progress("working")
        return {"ready": True}

    _run(pickle.dumps(Context("source")), connection, threading.Event(), prepare)
    connection.close.assert_called_once()
