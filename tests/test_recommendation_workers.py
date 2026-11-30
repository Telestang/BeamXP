"""2026-11-11: Fitment processes preserve serial evidence and parent ownership."""

import copy
import pickle
from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event
from zipfile import ZipFile

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui import recommendation_workers as workers
from beamxp.hand_drive_ui.recommendation_engine import _build_fitted_recommendations
from beamxp.optional_fitments import optional_fitments
from beamxp.source_analysis_inputs import source_analysis_inputs
from tests.test_optional_fitments import fixture as inventory_fixture
from tests.test_optional_fitments import mount
from tests.test_recommendation_fitment_context import fixture


def test_spawned_fitments_match_serial_results_in_original_order(tmp_path, monkeypatch):
    context, witness, _ = fixture(tmp_path)
    witnesses = tuple(replace(witness, id=f"case-{index:03}") for index in range(32))
    source_analysis_inputs(context)
    context._recommendation_workers = 1
    expected = list(workers.fitted_results(core, context, witnesses, witness.targets, frozenset(), [], set(),
                                         _build_fitted_recommendations))
    before = copy.deepcopy(context.pc_cache)
    pools = []
    pool_class = workers.JbeamWorkers

    def capture(*args, **kwargs):
        pool = pool_class(*args, **kwargs)
        pools.append(pool)
        return pool

    monkeypatch.setattr(workers, "JbeamWorkers", capture)
    context._recommendation_workers = 2
    actual = list(workers.fitted_results(core, context, witnesses, witness.targets, frozenset(), [], set(),
                                       _build_fitted_recommendations))
    assert actual == expected
    assert [record[1]["id"] for record in actual] == [w.id for w in witnesses]
    assert context.pc_cache == before
    assert len(pools) == 1 and pools[0].children == []


def test_cancelled_request_does_not_start_a_pool(tmp_path, monkeypatch):
    context, witness, _ = fixture(tmp_path)
    context._recommendation_workers = 2

    def cancelled():
        raise CancelledError()

    context._recommendation_cancel_check = cancelled
    monkeypatch.setattr(workers, "JbeamWorkers", lambda *a, **kw: pytest.fail("started after cancellation"))
    with pytest.raises(CancelledError):
        list(workers.fitted_results(core, context, (witness,) * 32, witness.targets, frozenset(), [], set(),
                                   _build_fitted_recommendations))


def test_cancelled_batch_closes_archives_after_completed_witness(tmp_path, monkeypatch):
    from beamxp.hand_drive_ui import recommendation_archives as archives

    context, witness, _ = fixture(tmp_path)
    opened = []

    def open_archive(path):
        archive = ZipFile(path)
        opened.append(archive)
        return archive

    def check():
        if opened:
            raise CancelledError()

    monkeypatch.setattr(archives, "ZipFile", open_archive)
    with pytest.raises(CancelledError):
        workers.evaluate_batch(context, [], (witness.targets, frozenset(), set()),
                               workers.FitmentBatch(0, (witness, witness)), check)
    assert opened and all(archive.fp is None for archive in opened)
    assert not hasattr(context, "_recommendation_dae_reader")


def test_source_snapshot_preserves_component_index_guard_without_callbacks(tmp_path, monkeypatch):
    from beamxp import component_meshes

    context, _witness, _ = fixture(tmp_path)
    assert core.part_mesh_names_for_context(context, "mount") == {"control"}
    context._recommendation_cancel_check = lambda: None
    context._recommendation_active_ready = lambda _rows: None
    snapshot = pickle.loads(workers._source_snapshot(context))
    assert not hasattr(snapshot, "_recommendation_cancel_check")
    assert not hasattr(snapshot, "_recommendation_active_ready")
    assert snapshot._component_mesh_index[0] is snapshot.part_body_index
    monkeypatch.setattr(component_meshes, "component_mesh_index", lambda *_: pytest.fail("rebuilt transferred index"))
    assert core.part_mesh_names_for_context(snapshot, "mount") == {"control"}


def discovery_context():
    context = inventory_fixture({"main": {"slotType": "main", "slots": [
        ["type", "default", "description"], ["accessory", "", "Accessory"]]},
        "part": mount()}, ["optional"])
    context.variants["second"] = replace(context.variants["base"], name="second")
    context._recommendation_workers = 2
    source_analysis_inputs(context)
    return context


def test_spawned_discovery_matches_serial_and_preserves_memory_reuse(monkeypatch):
    context = discovery_context()
    configs = tuple(context.variants)
    expected = optional_fitments(core, replace(context), {"optional"}, configs)
    before = copy.deepcopy(context.pc_cache)
    pools = []
    pool_class = workers.JbeamWorkers

    def capture(*args, **kwargs):
        pool = pool_class(*args, **kwargs)
        pools.append(pool)
        return pool

    monkeypatch.setattr(workers, "JbeamWorkers", capture)
    with workers.fitment_discovery(core, context, {"optional"}, configs,
                                  _build_fitted_recommendations, optional_fitments) as result:
        actual = result()
    assert actual == expected
    assert optional_fitments(core, context, {"optional"}, configs) is actual
    assert context.pc_cache == before
    assert len(pools) == 1 and pools[0].children == []
    monkeypatch.setattr(workers, "JbeamWorkers", lambda *a, **kw: pytest.fail("restarted cached discovery"))
    with workers.fitment_discovery(core, context, {"optional"}, configs,
                                  _build_fitted_recommendations, optional_fitments) as result:
        assert result() is actual


@pytest.mark.parametrize("failure", [RuntimeError, CancelledError])
def test_discovery_overlaps_active_work_and_joins_after_failure(monkeypatch, failure):
    context = discovery_context()
    running, closed = Event(), Event()

    class WaitingPool:
        def __init__(self, *a, **kw):
            pass

        def run(self, *a, check, **kw):
            running.set()
            while not closed.wait(.01):
                check()

        def close(self):
            closed.set()

    monkeypatch.setattr(workers, "JbeamWorkers", WaitingPool)
    with pytest.raises(failure), workers.fitment_discovery(
        core, context, {"optional"}, tuple(context.variants), _build_fitted_recommendations, optional_fitments,
    ):
        assert running.wait(5), "discovery did not start during active work"
        raise failure("active work stopped")
    assert closed.is_set()
    assert not hasattr(context, "_optional_fitment_inventory")


def test_discovery_child_failure_is_propagated_and_closed(monkeypatch):
    context = discovery_context()
    closed = Event()

    class FailedPool:
        def __init__(self, *a, **kw):
            pass

        def run(self, *a, **kw):
            raise RuntimeError("discovery failed")

        def close(self):
            closed.set()

    monkeypatch.setattr(workers, "JbeamWorkers", FailedPool)
    with pytest.raises(RuntimeError, match="discovery failed"), workers.fitment_discovery(
        core, context, {"optional"}, tuple(context.variants), _build_fitted_recommendations, optional_fitments,
    ) as result:
        result()
    assert closed.is_set()


def test_discovery_cancellation_is_checked_before_spawn(monkeypatch):
    context = discovery_context()

    def cancelled():
        raise CancelledError()

    context._recommendation_cancel_check = cancelled
    monkeypatch.setattr(workers, "JbeamWorkers", lambda *a, **kw: pytest.fail("started cancelled discovery"))
    with pytest.raises(CancelledError), workers.fitment_discovery(
        core, context, {"optional"}, tuple(context.variants), _build_fitted_recommendations, optional_fitments,
    ):
        pytest.fail("ran active work after cancellation")
