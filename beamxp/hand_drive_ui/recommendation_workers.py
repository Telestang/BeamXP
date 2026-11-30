"""2026-11-11: Bounded processes for independent optional-fitment evidence."""

import multiprocessing
import pickle
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from threading import Event

from beamxp.jbeam_workers import JbeamWorkers, worker_count


def _production_recommender(recommend):
    return (getattr(recommend, "__module__", "") == "beamxp.hand_drive_ui.recommendation_engine"
            and getattr(recommend, "__name__", "") == "_build_fitted_recommendations")


def _source_snapshot(context):
    source = replace(context)
    if inputs := getattr(context, "_source_analysis_inputs", None):
        source._source_analysis_inputs = inputs
    # 2026-11-11: Inventory already built this selection-independent index.
    # Its source-map reference remains shared with part_body_index in pickle,
    # so children can validate/reuse it without another vehicle-wide scan.
    components = getattr(context, "_component_mesh_index", None)
    if components is not None and components[0] is source.part_body_index:
        source._component_mesh_index = components
    return pickle.dumps(source, protocol=5)


def discover_fitments(context, meshes, configs, _task, check):
    from beamxp import hand_drive_core as core
    from beamxp.optional_fitments import optional_fitments
    from beamxp.source_analysis_inputs import source_analysis_inputs

    context._recommendation_cancel_check = check
    inputs = source_analysis_inputs(context)
    result = optional_fitments(core, context, meshes, configs)
    return result, inputs


@contextmanager
def fitment_discovery(core, context, meshes, configs, recommend, discover):
    from beamxp.optional_fitments import fitment_inventory_key
    from beamxp.source_analysis_inputs import source_analysis_inputs

    key = fitment_inventory_key(context, meshes, configs)
    cached = getattr(context, "_optional_fitment_inventory", None)
    if cached is not None and cached[0] == key:
        yield lambda: cached[1]
        return
    count = min(worker_count(2), getattr(context, "_recommendation_workers", 4))
    if (not meshes or len(configs) < 2 or count <= 1 or not _production_recommender(recommend)
            or multiprocessing.current_process().daemon):
        yield lambda: discover(core, context, meshes, configs)
        return
    check = getattr(context, "_recommendation_cancel_check", lambda: None)
    check()
    stopped = Event()

    def check_running():
        if stopped.is_set():
            raise CancelledError()
        check()

    # 2026-11-11: Snapshot before the parent starts active recommendations.
    # A separate process avoids the GIL and mutable-context races. Its owner
    # thread joins on every exit, including active-analysis failure/cancellation.
    pool = JbeamWorkers(_source_snapshot(context), prepare=discover_fitments)

    def run():
        try:
            return pool.run(meshes, configs, [0], check=check_running, completed=lambda *_: None, workers=1)[0]
        finally:
            pool.close()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="fitment-discovery") as executor:
        future = executor.submit(run)

        def result():
            inventory, inputs = future.result()
            check()
            source_analysis_inputs(context).merge(inputs)
            context._optional_fitment_inventory = key, inventory
            return inventory

        try:
            yield result
        finally:
            stopped.set()


@dataclass(frozen=True, order=True)
class FitmentBatch:
    number: int
    witnesses: tuple = field(compare=False, repr=False)


def evaluate_batch(context, active_rows, inputs, batch, check):
    from beamxp import hand_drive_core as core

    from .recommendation_archives import source_archive_session
    from .recommendation_engine import _build_fitted_recommendations
    from .recommendation_optional import evaluate_fitment

    optional, blocked, active_keys = inputs
    results = []
    with source_archive_session(context):
        for witness in batch.witnesses:
            check()
            results.append(evaluate_fitment(core, context, witness, optional, blocked,
                                           active_rows, active_keys, _build_fitted_recommendations))
    check()
    return results


def fitted_results(core, context, witnesses, optional, blocked, active_rows, active_keys, recommend):
    from .recommendation_optional import evaluate_fitment

    check = getattr(context, "_recommendation_cancel_check", lambda: None)
    count = min(worker_count(len(witnesses)), getattr(context, "_recommendation_workers", 4))
    production = _production_recommender(recommend)
    if len(witnesses) < 32 or count <= 1 or not production or multiprocessing.current_process().daemon:
        for witness in witnesses:
            check()
            yield evaluate_fitment(core, context, witness, optional, blocked, active_rows, active_keys, recommend)
        return
    check()
    # 2026-11-11: Send source data once per child. Dynamic result/geometry
    # caches and app callbacks stay in the parent; resolved immutable source
    # contributions seed each worker, which then retains its own local reuse.
    pool = JbeamWorkers(_source_snapshot(context), prepare=evaluate_batch)
    batches = [FitmentBatch(index, tuple(witnesses[index:index + 16])) for index in range(0, len(witnesses), 16)]
    try:
        result = pool.run(active_rows, (optional, blocked, active_keys), batches,
                          check=check, completed=lambda *_: None, workers=count)
        for batch in batches:
            check()
            yield from result[batch]
    finally:
        pool.close()
