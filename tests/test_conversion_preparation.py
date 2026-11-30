"""2026-11-07: Preparation revisions are immutable, replaceable and joinable."""

from concurrent.futures import CancelledError
from copy import deepcopy
from queue import Queue
from threading import Event
from unittest.mock import Mock

import pytest

from beamxp.conversion_preparation import ConversionPreparer, snapshot_key


def test_unchecked_edit_keeps_shared_texture_work_then_skips_obsolete_generation():
    from beamxp.conversion_preparation import GENERATION_STAGE, TEXTURE_STAGE

    started, release = Event(), Event()
    context = object()
    def prepare(_context, settings, cancelled, progress):
        if settings['parts']['panel']['mode'] == 'skip':
            progress(TEXTURE_STAGE)
            started.set()
            assert release.wait(3) and not cancelled.is_set()
            progress(GENERATION_STAGE)
            assert cancelled.is_set()
        return settings

    service = ConversionPreparer(prepare=prepare)
    try:
        before = {'parts': {'panel': {'mode': 'skip'}}}
        after = {'parts': {'panel': {'mode': 'mirror'}}}
        old = service.submit(context, before)
        assert started.wait(3)
        service.cancel(replacing=(context, after))
        current = service.submit(context, after)
        release.set()
        assert current.result(3) == after
        with pytest.raises(CancelledError):
            old.result(3)
    finally:
        release.set()
        service.close()


def conversion():
    return {
        "fixJbeamStructures": True,
        "structureSymmetryTolerancePercent": 50,
        "parts": {"dashboard": {"mode": "mirror", "viewerVisible": True, "viewerSolo": False}},
        "variants": {"manual": {"build": True}, "automatic": {"build": False}},
        "triggers": [{"part": "dashboard", "mode": "mirror"}],
    }


def test_snapshot_ignores_only_mesh_view_flags_without_mutating_settings():
    context, original = object(), conversion()
    saved = deepcopy(original)
    changed = deepcopy(original)
    changed["parts"]["dashboard"].update(viewerVisible=False, viewerSolo=True)
    assert snapshot_key(context, changed) == snapshot_key(context, original)
    assert original == saved
    assert snapshot_key(object(), original) != snapshot_key(context, original)


def test_duplicate_submissions_do_not_copy_conversion_again(monkeypatch):
    from beamxp import conversion_preparation

    copies = Mock(wraps=deepcopy)
    monkeypatch.setattr(conversion_preparation, "deepcopy", copies)
    started, release = Event(), Event()
    context, settings = object(), conversion()

    def prepare(_context, _settings, _cancelled, _progress):
        started.set()
        assert release.wait(3)
        return "ready"

    worker = ConversionPreparer(prepare=prepare)
    try:
        pending = worker.submit(context, settings)
        assert started.wait(3)
        plate_edit = deepcopy(settings)
        plate_edit.update(defaultRegistration="EDIT 7", plate={"mode": "set", "setId": "uk"})
        plate_edit["variants"]["manual"].update(registration="TRIM", plate={"mode": "native", "partId": "stock"})
        assert worker.submit(context, plate_edit) is pending
        physical = deepcopy(plate_edit)
        physical["variants"]["manual"]["rearPlate"] = "none"
        assert snapshot_key(context, physical) != snapshot_key(context, settings)
        for _ in range(3):
            assert worker.submit(context, settings, refresh=True) is pending
            snapshot_key(context, settings)
        assert copies.call_count == 1
        release.set()
        assert pending.result(timeout=3) == "ready"
        assert worker.submit(context, settings) is pending
        assert copies.call_count == 1
    finally:
        release.set()
        worker.close()


@pytest.mark.parametrize("change", ["mode", "translation", "structures", "tolerance", "variant", "trigger", "quality"])
def test_snapshot_tracks_every_conversion_input(change):
    context, original = object(), conversion()
    changed = deepcopy(original)
    if change == "mode":
        changed["parts"]["dashboard"]["mode"] = "move"
    elif change == "translation":
        changed["parts"]["dashboard"]["translateOffsetY"] = 0.01
    elif change == "structures":
        changed["fixJbeamStructures"] = False
    elif change == "tolerance":
        changed["structureSymmetryTolerancePercent"] = 51
    elif change == "variant":
        changed["variants"]["automatic"]["build"] = True
    elif change == "trigger":
        changed["triggers"][0]["mode"] = "skip"
    else:
        changed["textureQuality"] = "fast"
    assert snapshot_key(context, changed) != snapshot_key(context, original)


def test_worker_receives_private_conversion_snapshot():
    started, release = Event(), Event()
    context, original = object(), conversion()

    def prepare(received_context, settings, _cancelled, _progress):
        assert received_context is context
        started.set()
        assert release.wait(3)
        received_mode = settings["parts"]["dashboard"]["mode"]
        settings["parts"]["dashboard"]["workerOnly"] = True
        return received_mode

    worker = ConversionPreparer(prepare=prepare)
    try:
        pending = worker.submit(context, original)
        assert started.wait(3)
        original["parts"]["dashboard"]["mode"] = "move"
        release.set()
        assert pending.result(timeout=3) == "mirror"
        assert "workerOnly" not in original["parts"]["dashboard"]
    finally:
        release.set()
        worker.close()


def test_build_joins_active_revision_then_refreshes_completed_validation():
    started, release = Event(), Event()
    context, settings, calls = object(), conversion(), []

    def prepare(_context, _settings, _cancelled, _progress):
        calls.append(len(calls) + 1)
        started.set()
        assert release.wait(3)
        return calls[-1]

    worker = ConversionPreparer(prepare=prepare)
    try:
        active = worker.submit(context, settings)
        assert started.wait(3)
        assert worker.submit(context, settings) is active
        assert worker.submit(context, settings, refresh=True) is active
        viewing = deepcopy(settings)
        viewing["parts"]["dashboard"]["viewerSolo"] = True
        assert worker.submit(context, viewing) is active
        release.set()
        assert active.result(timeout=3) == 1
        assert worker.submit(context, settings) is active
        refreshed = worker.submit(context, settings, refresh=True)
        assert refreshed is not active
        assert refreshed.result(timeout=3) == 2
        assert calls == [1, 2]
    finally:
        release.set()
        worker.close()


@pytest.mark.parametrize("after", ["after adoption", {"phase": "prepare_jbeam", "current": 2, "total": 4}])
def test_adopting_running_work_updates_notification_identity_without_restarting(after):
    started, release, completed = Event(), Event(), Queue()
    context, settings = object(), conversion()

    def prepare(_context, _settings, _cancelled, progress):
        progress("before adoption")
        started.set()
        assert release.wait(3)
        progress(after)
        return "ready"

    worker = ConversionPreparer(lambda *args: completed.put(args), prepare)
    try:
        active = worker.submit(context, settings, notification_key="preview")
        assert started.wait(3)
        assert completed.get(timeout=3)[0] == "preview"
        assert worker.submit(context, settings, refresh=True, notification_key="build") is active
        release.set()
        assert active.result(timeout=3) == "ready"
        assert completed.get(timeout=3) == ("build", {"progress": after}, None)
        assert completed.get(timeout=3) == ("build", "ready", None)
    finally:
        release.set()
        worker.close()


def test_obsolete_work_and_queued_intermediate_revision_cannot_publish():
    started, release = Event(), Event()
    context, completed, calls = object(), Queue(), []

    def prepare(_context, settings, cancelled, progress):
        revision = settings["revision"]
        calls.append(revision)
        if revision == "A":
            progress("A started")
            started.set()
            assert release.wait(3)
            assert cancelled.is_set()
            progress("A obsolete")
        return revision

    worker = ConversionPreparer(lambda *args: completed.put(args), prepare)
    try:
        first = worker.submit(context, {"revision": "A"})
        assert started.wait(3)
        assert completed.get(timeout=3)[1] == {"progress": "A started"}
        middle = worker.submit(context, {"revision": "B"})
        newest = worker.submit(context, {"revision": "C"})
        release.set()
        assert newest.result(timeout=3) == "C"
        with pytest.raises(CancelledError):
            first.result(timeout=3)
        with pytest.raises(CancelledError):
            middle.result(timeout=3)
        assert completed.get(timeout=3) == (snapshot_key(context, {"revision": "C"}), "C", None)
        assert completed.empty()
        assert calls == ["A", "C"]
    finally:
        release.set()
        worker.close()


def test_cancelled_revision_can_be_retried_without_stale_completion():
    started, stopped, release = Event(), Event(), Event()
    context, settings, completed, calls = object(), conversion(), Queue(), []

    def prepare(_context, _settings, cancelled, _progress):
        calls.append(True)
        if len(calls) == 1:
            started.set()
            assert cancelled.wait(3)
            stopped.set()
            assert release.wait(3)
        return "ready"

    worker = ConversionPreparer(lambda *args: completed.put(args), prepare)
    try:
        first = worker.submit(context, settings)
        assert started.wait(3)
        worker.cancel()
        assert stopped.wait(3)
        second = worker.submit(context, settings)
        release.set()
        with pytest.raises(CancelledError):
            first.result(timeout=3)
        assert second.result(timeout=3) == "ready"
        assert completed.get(timeout=3) == (snapshot_key(context, settings), "ready", None)
        assert completed.empty()
    finally:
        release.set()
        worker.close()


def test_failed_revision_retries_on_the_same_worker():
    context, settings, calls = object(), conversion(), []

    def prepare(_context, _settings, _cancelled, _progress):
        calls.append(True)
        if len(calls) == 1:
            raise ValueError("invalid temporary inputs")
        return "ready"

    worker = ConversionPreparer(prepare=prepare)
    try:
        failed = worker.submit(context, settings)
        with pytest.raises(ValueError, match="invalid temporary inputs"):
            failed.result(timeout=3)
        retried = worker.submit(context, settings)
        assert retried is not failed
        assert retried.result(timeout=3) == "ready"
    finally:
        worker.close()


def test_close_cancels_running_and_pending_preparation_without_publication():
    started, stopped = Event(), Event()
    completed, context = Queue(), object()

    def prepare(_context, _settings, cancelled, progress):
        started.set()
        assert cancelled.wait(3)
        progress("obsolete shutdown progress")
        stopped.set()
        return "obsolete result"

    worker = ConversionPreparer(lambda *args: completed.put(args), prepare)
    active = worker.submit(context, {"revision": "A"})
    try:
        assert started.wait(3)
        pending = worker.submit(context, {"revision": "B"})
        worker.close()
        assert stopped.wait(3)
        with pytest.raises(CancelledError):
            active.result(timeout=3)
        with pytest.raises(CancelledError):
            pending.result(timeout=3)
        assert completed.empty()
        with pytest.raises(RuntimeError, match="closed"):
            worker.submit(context, {"revision": "C"})
    finally:
        worker.close()
