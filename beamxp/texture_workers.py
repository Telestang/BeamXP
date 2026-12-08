"""2026-11-10: Parent-owned texture pools for cancellable preparation daemons."""

import multiprocessing
import shutil
import tempfile
from concurrent.futures import Future
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from multiprocessing.connection import wait
from pathlib import Path

_bridge = ContextVar("texture_worker_bridge", default=None)


def parallel_preparation_available():
    return _bridge.get() is not None or not multiprocessing.current_process().daemon


def texture_executor(factory, *, temporary_directory=None, **kwargs):
    bridge = _bridge.get()
    if bridge is not None:
        return _RemoteExecutor(bridge, {**kwargs, "temporary_directory": temporary_directory})
    return factory(**kwargs)


def clean_texture_directories(directories):
    from beamxp.core.cache_management import forget_texture_worker

    # 2026-11-10: Only remove the short, uniquely named roots this pool owns.
    root = Path(tempfile.gettempdir()).resolve()
    for value in directories:
        directory = Path(value).absolute()
        if (directory.parent.resolve() != root or not directory.name.startswith("bx-textures-")
                or directory.resolve() != root / directory.name):
            raise ValueError(f"Unexpected texture worker directory: {directory}")
        if directory.is_dir():
            shutil.rmtree(directory)
        with suppress(OSError):
            forget_texture_worker(directory)


@contextmanager
def remote_texture_pools(connection):
    token = _bridge.set(connection)
    try:
        yield
    finally:
        _bridge.reset(token)


class _RemoteFuture(Future):
    def __init__(self, executor):
        super().__init__()
        self.executor = executor

    def result(self, timeout=None):
        if not self.done():
            self.executor.resolve(self)
        return super().result(timeout)


class _RemoteExecutor:
    def __init__(self, connection, options):
        self.connection = connection
        self.options = options
        self.tasks = []
        self.futures = []
        self.started = False
        self.finished = False
        self.awaiting_ack = False

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.resolve()
        elif self.awaiting_ack:
            # 2026-12-02: A consumer can fail while reading staged pixels.
            # Release the pool before its caller cleans that staging directory.
            try:
                self.connection.send(("texture_stop", None))
                response, error = self.connection.recv()
                if response != "texture_done":
                    raise RuntimeError(f"Failed to stop texture pool: {error}")
            except (EOFError, OSError, RuntimeError) as error:
                value.add_note(f"While stopping texture pool: {error}")
            finally:
                self.finished = True
                self.awaiting_ack = False
                for future in self.futures:
                    future.cancel()

    def submit(self, function, *args):
        if self.started:
            raise RuntimeError("Texture batch was already dispatched")
        future = _RemoteFuture(self)
        self.tasks.append((function, args))
        self.futures.append(future)
        return future

    def resolve(self, requested=None):
        if self.finished or not self.tasks:
            return
        try:
            if not self.started:
                self.started = True
                self.connection.send(("texture_batch", (self.options, self.tasks)))
            while True:
                if self.awaiting_ack:
                    self.connection.send(("texture_ready", None))
                    self.awaiting_ack = False
                kind, value = self.connection.recv()
                if kind == "texture_done":
                    if not all(future.done() for future in self.futures):
                        raise RuntimeError("Texture pool returned an incomplete batch")
                    self.finished = True
                    return
                if kind == "texture_error":
                    raise RuntimeError(value)
                if kind != "texture_result":
                    raise RuntimeError(f"Unexpected texture pool response: {kind}")
                index, result, error = value
                self.awaiting_ack = True
                if error is None:
                    self.futures[index].set_result(result)
                else:
                    self.futures[index].set_exception(RuntimeError(error))
                # 2026-12-02: Return staged data to its consumer immediately;
                # other workers can keep computing while it releases the file.
                if requested is not None and requested.done():
                    return
        except Exception as exc:
            # 2026-11-10: A lost pool must settle every submitted future so
            # existing per-group serial retries cannot wait forever on peers.
            self.finished = True
            self.awaiting_ack = False
            for future in self.futures:
                if not future.done():
                    future.set_exception(RuntimeError(str(exc)))


def _worker(connection, initializer, initargs):
    try:
        if initializer is not None:
            initializer(*initargs)
        while True:
            index, function, args = connection.recv()
            try:
                result = function(*args)
            except Exception as exc:
                connection.send((index, None, f"{type(exc).__name__}: {exc}"))
            else:
                connection.send((index, result, None))
    except (EOFError, OSError):
        pass
    finally:
        connection.close()


def run_texture_batch(request, connection, *, check, progress, register_temporary=None):
    """2026-11-10: Own all children in the app; drain progress while dispatching."""
    options, tasks = request
    children, active = [], {}
    pending = iter(enumerate(tasks))
    spawn = multiprocessing.get_context("spawn")

    def submit(pipe, process):
        following = next(pending, None)
        if following is not None:
            index, (function, args) = following
            pipe.send((index, function, args))
            active[pipe] = process

    def forward(kind, value):
        if kind == "progress":
            progress(value)
        elif kind == "temporary_directory" and register_temporary is not None:
            register_temporary(value)
        else:
            raise RuntimeError(f"Unexpected message during texture preparation: {kind}")

    def consumer_ready():
        # 2026-12-02: Future callbacks synchronously send progress on this same
        # duplex pipe. Drain those messages before sending any more results:
        # two writes can otherwise block each other when both buffers fill.
        while True:
            check()
            if connection.poll(.05):
                kind, value = connection.recv()
                if kind == "texture_ready":
                    return True
                if kind == "texture_stop":
                    return False
                forward(kind, value)

    try:
        for _ in range(min(len(tasks), options["max_workers"])):
            check()
            parent, child = spawn.Pipe()
            process = spawn.Process(target=_worker, args=(child, options.get("initializer"),
                                                          options.get("initargs", ())), daemon=True)
            children.append((process, parent))
            try:
                process.start()
            finally:
                child.close()
            submit(parent, process)
        stopped = False
        while active and not stopped:
            check()
            for pipe in wait([*active, connection], timeout=.05):
                if pipe is connection:
                    # 2026-12-02: Another ready result may already have
                    # drained this notification while waiting for its ACK.
                    if connection.poll():
                        forward(*connection.recv())
                    continue
                process = active.pop(pipe)
                try:
                    result = pipe.recv()
                except EOFError as exc:
                    raise RuntimeError(f"Texture worker disconnected ({process.exitcode})") from exc
                check()
                connection.send(("texture_result", result))
                try:
                    submit(pipe, process)
                finally:
                    # 2026-12-02: Even a failed dispatch must drain the previous
                    # result's callbacks before the owner sends a pool error.
                    ready = consumer_ready()
                if not ready:
                    stopped = True
                    break
            for process in active.values():
                if not process.is_alive():
                    raise RuntimeError(f"Texture worker stopped ({process.exitcode})")
    finally:
        # 2026-11-10: Cancellation/process failure must not orphan GPU workers
        # or leave them holding the shared preparation's files open.
        for process, pipe in children:
            pipe.close()
            if process.pid is not None and process.is_alive():
                process.terminate()
        for process, _pipe in children:
            if process.pid is not None:
                process.join(timeout=3)
            process.close()
    connection.send(("texture_done", None))
