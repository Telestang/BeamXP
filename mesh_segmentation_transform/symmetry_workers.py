"""2026-11-12: Independent mesh sweeps share the app-owned, bounded worker path."""

import pickle
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from threading import Lock

from beamxp.core.cache_management import texture_worker_directory
from beamxp.texture_workers import texture_executor

_SOURCE = None


def _initialise(path, config, source_digest=None):
    from mesh_segmentation_transform.correction_work_cache import SweepCache

    global _SOURCE
    # 2026-11-12: Preserve the caller's effective XML and parsed geometry,
    # including in-memory edits; reopening loaded.path could read stale art.
    with Path(path).open("rb") as stream:
        loaded = pickle.load(stream)
    _SOURCE = loaded, config, SweepCache(loaded, source_digest)


def _sweep(part):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    loaded, config, cache = _SOURCE
    rhd.TIMINGS.clear()
    result = rhd.sweep_part(loaded, part, config, cache)
    return result, rhd.TIMINGS.snapshot()


def _done(index, report, future):
    if not future.cancelled() and future.exception() is None:
        report(index)


class SweepBatch:
    """2026-11-12: Cache probes and ordered results for standalone or mixed pools."""

    def __init__(self, loaded, parts, config, cache, progress):
        from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
        from mesh_segmentation_transform.correction_work_cache import sweep_record

        self.parts, self.cache, self.progress = parts, cache, progress
        self.completed, self.pending, self.lock = set(), [], Lock()
        self.source_digest = None
        for index, part in enumerate(parts):
            rhd.emit_progress(progress, "begin", "sweep_parts", f"Analysing mesh symmetry for {part.label}",
                              current=len(self.completed), total=len(parts))
            if part.key not in cache:
                if self.source_digest is None and config.enable_correction_work_cache:
                    self.source_digest = cache.source_digest()
                _, _, result = sweep_record(loaded, part, config, self.source_digest)
                if result is not None:
                    cache[part.key] = result
            if part.key in cache:
                self.report(index)
            else:
                self.pending.append((index, part))

    def report(self, index):
        from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

        with self.lock:
            if index in self.completed:
                return
            self.completed.add(index)
            rhd.emit_progress(self.progress, "end", "sweep_parts",
                              f"Analysed mesh symmetry for {len(self.completed)}/{len(self.parts)} parts",
                              current=len(self.completed), total=len(self.parts))


def prepare_sweeps(loaded, parts, config, cache, log, progress):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    completed, pending = set(), []
    lock = Lock()

    def report(index):
        with lock:
            if index in completed:
                return
            completed.add(index)
            rhd.emit_progress(progress, "end", "sweep_parts",
                              f"Analysed mesh symmetry for {len(completed)}/{len(parts)} parts",
                              current=len(completed), total=len(parts))

    # 2026-11-12: A serial batch needs no preflight cache probe or snapshot;
    # sweep_part already handles its persistent cache in one lookup.
    if rhd.texture_correction_worker_count(config, len(parts)) <= 1:
        for index, part in enumerate(parts):
            rhd.emit_progress(progress, "begin", "sweep_parts", f"Analysing mesh symmetry for {part.label}",
                              current=len(completed), total=len(parts))
            if part.key not in cache:
                rhd.sweep_part(loaded, part, config, cache)
            report(index)
        return

    batch = SweepBatch(loaded, parts, config, cache, progress)
    pending, report = batch.pending, batch.report
    # 2026-11-12: Warm sweeps never start processes. Preserve submission-order
    # results and the existing per-mesh algorithm; only completion is unordered.
    workers = rhd.texture_correction_worker_count(config, len(pending))
    failed = []
    if workers > 1:
        with texture_worker_directory() as temporary:
            snapshot = Path(temporary) / "source.pickle"
            with snapshot.open("wb") as stream:
                pickle.dump(loaded, stream, protocol=5)
            with texture_executor(ProcessPoolExecutor, temporary_directory=temporary, max_workers=workers,
                                  initializer=_initialise, initargs=(snapshot, config, batch.source_digest)) as pool:
                futures = [(index, part, pool.submit(_sweep, part)) for index, part in pending]
                for index, _, future in futures:
                    future.add_done_callback(partial(_done, index, report))
                for index, part, future in futures:
                    try:
                        result, timings = future.result()
                    except Exception as exc:
                        log(f"  ! symmetry worker failed for {part.label}: {exc}; retrying in process")
                        failed.append((index, part))
                    else:
                        cache[part.key] = result
                        rhd.TIMINGS.absorb(timings)
    else:
        failed = pending
    # 2026-11-12: Release worker resources before retries, as with texture groups.
    # A serial failure still propagates; no failed mesh becomes an empty sweep.
    for index, part in failed:
        rhd.sweep_part(loaded, part, config, cache)
        report(index)
