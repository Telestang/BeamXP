"""2026-11-07: Isolate CPU-heavy live preparation from Tk's Python interpreter."""

import dataclasses
import hashlib
import multiprocessing
import pickle
import time
from concurrent.futures import CancelledError
from pathlib import Path


def _source_snapshot(context):
    if dataclasses.is_dataclass(context):
        # 2026-11-07: Derived context caches can grow as the focused preview
        # runs. They are not source edits and must not restart this worker.
        fields = dataclasses.fields(context)
        caches = {field.name: field.default_factory() for field in fields
                  if field.name.endswith("_cache") and field.default_factory is not dataclasses.MISSING}
        snapshot = dataclasses.replace(context, **caches)
        # 2026-11-25: Standalone plate mods supply source JBeam and artwork
        # outside the vehicle archives. Cold previews need the same selection
        # as a live design edit. Only the indexed design parts cross processes.
        designs = getattr(context, '_beamxp_native_plate_designs', None)
        if designs and hasattr(context, '_beamxp_plate_design_parts'):
            index = context._beamxp_plate_design_parts
            sources = context._beamxp_plate_design_sources
            snapshot._beamxp_native_plate_designs = designs
            snapshot._beamxp_plate_design_parts = {name: index[name] for name in designs}
            snapshot._beamxp_plate_design_sources = {name: sources[name] for name in designs if name in sources}
    else:
        snapshot = context
    return snapshot


def source_snapshot(context):
    snapshot = _source_snapshot(context)
    digest = hashlib.sha256(pickle.dumps(snapshot, protocol=5)).digest()
    return digest, snapshot


def _run(context_bytes, connection, cancelled, prepare):
    from beamxp.core.temporary_work import report_temporary_work
    from beamxp.texture_workers import remote_texture_pools

    context = pickle.loads(context_bytes)
    # 2026-11-19: Preview passes may share source-only placement caches. Exact
    # input bytes qualify that handoff independently of process-local IDs.
    context._preparation_source_key = hashlib.sha256(context_bytes).digest()

    def prepare_batch(conversion, inputs, configs, workers):
        connection.send(("jbeam_batch", (conversion, inputs, configs, workers)))
        kind, value = connection.recv()
        if kind == "jbeam_cancelled":
            raise CancelledError()
        if kind == "jbeam_error":
            raise RuntimeError(value)
        return value

    context._prepare_jbeam_batch = prepare_batch
    try:
        while True:
            try:
                conversion = connection.recv()
            except EOFError:
                return
            try:
                with remote_texture_pools(connection), report_temporary_work(connection):
                    result = prepare(context, conversion, cancelled,
                                     lambda message: connection.send(("progress", message)))
                connection.send(("done", result))
            except CancelledError:
                connection.send(("cancelled", None))
            except Exception as exc:
                connection.send(("error", str(exc)))
    except (EOFError, OSError):
        # 2026-11-07: Cancellation closes the parent's pipe before this
        # process exits; it no longer has a recipient for its final message.
        return
    finally:
        connection.close()


class ProcessPreparation:
    """2026-11-07: Reuse a worker/context while idle; stop obsolete calculations promptly."""

    def __init__(self, prepare):
        self.prepare = prepare
        self._process = self._connection = self._cancelled = self._source_key = None
        self._jbeam_workers = None
        self._texture_directories = set()
        self._temporary_directories = set()

    def __call__(self, context, conversion, cancelled, progress):
        if cancelled.is_set():
            raise CancelledError()
        # 2026-11-08: The exact private source bytes both fingerprint and start
        # the worker. Do not serialize the same large source graph twice.
        source_bytes = pickle.dumps(_source_snapshot(context), protocol=5)
        source_key = hashlib.sha256(source_bytes).digest()
        key = id(context), source_key
        if self._process is None or not self._process.is_alive() or key != self._source_key:
            self.close()
            spawn = multiprocessing.get_context("spawn")
            parent, child = spawn.Pipe()
            cancel_event = spawn.Event()
            process = spawn.Process(target=_run, args=(source_bytes, child,
                                                       cancel_event, self.prepare), daemon=True)
            self._process, self._connection, self._cancelled = process, parent, cancel_event
            try:
                process.start()
            except BaseException:
                self.close()
                raise
            finally:
                child.close()
            self._source_key = key
        self._cancelled.clear()
        try:
            self._connection.send(conversion)
            while not cancelled.is_set():
                if self._connection.poll(.05):
                    kind, value = self._connection.recv()
                    if kind == "done":
                        self._clean_texture_directories()
                        self._clean_temporary_directories()
                        return value
                    if kind == "error":
                        self._clean_temporary_directories()
                        raise RuntimeError(value)
                    if kind == "cancelled":
                        self._clean_temporary_directories()
                        raise CancelledError()
                    if kind == "temporary_directory":
                        self._remember_temporary(value)
                        continue
                    if kind == "jbeam_batch":
                        self._prepare_jbeam_batch(source_bytes, value, cancelled, progress)
                        continue
                    if kind == "texture_batch":
                        self._prepare_texture_batch(value, cancelled, progress)
                        continue
                    progress(value)
                elif not self._process.is_alive():
                    raise RuntimeError(f"Preparation worker stopped ({self._process.exitcode})")
            # 2026-11-08: Cooperative cancellation keeps the process's source
            # caches warm. Consume its terminal message before another request;
            # unresponsive work still gets force-stopped within a short bound.
            if not self._cancel_request():
                self.close()
            raise CancelledError()
        except (EOFError, OSError):
            self.close()
            raise

    def _prepare_jbeam_batch(self, source, request, cancelled, progress):
        from beamxp.jbeam_workers import JbeamWorkers

        conversion, inputs, configs, workers = request
        if self._jbeam_workers is None:
            self._jbeam_workers = JbeamWorkers(source)

        def check():
            if cancelled.is_set():
                raise CancelledError()
            if not self._process.is_alive():
                raise RuntimeError("Preparation worker stopped during JBeam preparation")

        def completed(config, current, total):
            progress({"phase": "prepare_jbeam", "current": current, "total": total, "workers": workers,
                      "message": f"Preparing JBeam: {current}/{total} configurations complete — {config}"})

        try:
            references = self._jbeam_workers.run(conversion, inputs, configs, check=check,
                                                completed=completed, workers=workers)
            self._connection.send(("jbeam_done", references))
        except CancelledError:
            self._connection.send(("jbeam_cancelled", None))
        except Exception as exc:
            self._connection.send(("jbeam_error", str(exc)))

    def _prepare_texture_batch(self, request, cancelled, progress):
        from beamxp.texture_workers import run_texture_batch

        if directory := request[0].get("temporary_directory"):
            self._texture_directories.add(directory)

        def check():
            if cancelled.is_set():
                raise CancelledError()
            if not self._process.is_alive():
                raise RuntimeError("Preparation worker stopped during texture preparation")

        try:
            run_texture_batch(request, self._connection, check=check, progress=progress,
                              register_temporary=self._remember_temporary)
        except CancelledError:
            self.close()
            raise
        except Exception as exc:
            self._connection.send(("texture_error", str(exc)))

    def _cancel_request(self):
        self._cancelled.set()
        deadline = time.monotonic() + .2
        while self._process is not None and self._process.is_alive() and time.monotonic() < deadline:
            if self._connection.poll(.02):
                kind, value = self._connection.recv()
                if kind == 'temporary_directory':
                    self._remember_temporary(value)
                if kind in {"done", "error", "cancelled"}:
                    self._clean_temporary_directories()
                    return True
        return False

    def close(self):
        if self._jbeam_workers is not None:
            self._jbeam_workers.close()
            self._jbeam_workers = None
        process, connection = self._process, self._connection
        self._process = self._connection = self._source_key = None
        if self._cancelled is not None:
            self._cancelled.set()
        self._cancelled = None
        if connection is not None:
            connection.close()
        if process is not None:
            if process.pid is not None:
                process.join(timeout=.1)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=3)
            process.close()
        self._clean_texture_directories()
        self._clean_temporary_directories()

    def _remember_temporary(self, value):
        from beamxp.core.temporary_work import PREFIX
        path = Path(value)
        if path.is_absolute() and path.name.startswith(PREFIX):
            self._temporary_directories.add((path, path.parent.resolve()))

    def _clean_temporary_directories(self):
        from beamxp.core.temporary_work import clean
        directories, self._temporary_directories = self._temporary_directories, set()
        clean(directories)

    def _clean_texture_directories(self):
        from beamxp.texture_workers import clean_texture_directories

        directories, self._texture_directories = self._texture_directories, set()
        clean_texture_directories(directories)
