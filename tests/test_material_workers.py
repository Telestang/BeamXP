"""2026-11-12: Parallel composition keeps ordered results and live progress."""

from concurrent.futures import CancelledError
from threading import Event, get_ident

import pytest

from beamxp.material_workers import MaterialBatch


def test_completions_reach_the_caller_before_the_last_job_finishes():
    started, release = Event(), Event()
    caller = get_ident()
    batch = MaterialBatch()

    def first(_errors, _warnings):
        assert started.wait(5)
        return "first"

    def second(_errors, _warnings):
        started.set()
        assert release.wait(5)
        return "second"

    batch.add(first)
    batch.add(second)
    completions = []

    def completed(index):
        assert get_ident() == caller
        completions.append(index)
        release.set()

    batch.run(2, completed)
    assert completions == [0, 1]
    assert [batch.result(i, [], []) for i in range(2)] == ["first", "second"]


def test_failed_or_cancelled_recipe_does_not_hide_its_error_or_lose_peer_results():
    batch = MaterialBatch()

    def fail(errors, warnings):
        errors.append("missing normal")
        warnings.append("unavailable runtime map")
        raise ValueError("missing colour")

    def cancel(_errors, _warnings):
        raise CancelledError()

    batch.add(fail)
    batch.add(lambda *_: "valid material")
    batch.add(cancel)
    batch.run(2)
    errors, warnings = [], []
    for _ in range(2):
        with pytest.raises(ValueError, match="missing colour"):
            batch.result(0, errors, warnings)
    assert errors == ["missing normal"] and warnings == ["unavailable runtime map"]
    assert batch.result(1, errors, warnings) == "valid material"
    with pytest.raises(CancelledError):
        batch.result(2, errors, warnings)
