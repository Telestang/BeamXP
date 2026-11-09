"""2026-11-07: Isolate CPU-heavy live preparation from Tk's Python interpreter."""

import dataclasses
import hashlib
import multiprocessing
import pickle
import time
from concurrent.futures import CancelledError


def _source_snapshot(context):
    if dataclasses.is_dataclass(context):
        # 2026-11-07: Derived context caches can grow as the focused preview
        # runs. They are not source edits and must not restart this worker.
        fields = dataclasses.fields(context)
        caches = {field.name: field.default_factory() for field in fields
                  if field.name.endswith("_cache") and field.default_factory is not dataclasses.MISSING}
        snapshot = dataclasses.replace(context, **caches)
    else:
        snapshot = context
    return snapshot


def source_snapshot(context):
    snapshot = _source_snapshot(context)
    digest = hashlib.sha256(pickle.dumps(snapshot, protocol=5)).digest()
    return digest, snapshot


def _run(context_bytes, connection, cancelled, prepare):
    context = pickle.loads(context_bytes)
    try:
        while True:
            try:
                conversion = connection.recv()
            except EOFError:
                return
            try:
                result = prepare(context, conversion, cancelled,
                                 lambda message: connection.send(("progress", str(message))))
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
                        return value
                    if kind == "error":
                        raise RuntimeError(value)
                    if kind == "cancelled":
                        raise CancelledError()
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

    def _cancel_request(self):
        self._cancelled.set()
        deadline = time.monotonic() + .2
        while self._process is not None and self._process.is_alive() and time.monotonic() < deadline:
            if self._connection.poll(.02):
                kind, _value = self._connection.recv()
                if kind in {"done", "error", "cancelled"}:
                    return True
        return False

    def close(self):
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
