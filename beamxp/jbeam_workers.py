"""2026-11-09: Parent-owned, cancellable processes for independent JBeam configs."""

import multiprocessing
import os
import pickle
from concurrent.futures import CancelledError
from multiprocessing.connection import wait
from pathlib import Path


def worker_count(tasks):
    # 2026-11-09: Bound private geometry caches and leave CPU capacity for Tk
    # and the preview. A single config avoids process startup altogether.
    return max(1, min(tasks, 4, max(1, (os.cpu_count() or 1) - 2)))


def prepare_one(context, conversion, inputs, config, check):
    from beamxp import hand_drive_core as core
    from beamxp.jbeam_preparation import prepare_config_structure

    result = prepare_config_structure(core, context, conversion, config, inputs=inputs, cancel_check=check)
    return result.key, result.directory


def _worker(source, connection, cancelled, prepare):
    try:
        context = pickle.loads(source)

        def check():
            if cancelled.value:
                raise CancelledError()

        while True:
            conversion, inputs, config = connection.recv()
            try:
                check()
                from beamxp.core.temporary_work import report_temporary_work
                with report_temporary_work(connection):
                    result = prepare(context, conversion, inputs, config, check)
                check()
                connection.send(("done", result))
            except CancelledError:
                connection.send(("cancelled", None))
            except Exception as exc:
                connection.send(("error", f"{config}: {exc}"))
    except (EOFError, OSError):
        pass
    finally:
        connection.close()


class JbeamWorkers:
    """2026-11-09: Own every child in the caller, even for a daemon's request."""

    def __init__(self, source, *, prepare=prepare_one):
        self.source = source
        self.prepare = prepare
        self.children = []
        self._temporary_directories = set()
        # 2026-11-09: A force-stopped worker must not strand a synchronization
        # lock while reading cancellation; subsequent revisions reuse the pool.
        self.cancelled = multiprocessing.get_context("spawn").Value("b", 0, lock=False)

    def run(self, conversion, inputs, configs, *, check, completed, workers=None):
        configs = sorted(configs)
        count = min(len(configs), workers or worker_count(len(configs)))
        pending = iter(configs)
        results = {}
        active = {}
        self.cancelled.value = 0
        try:
            check()
            while len(self.children) < count:
                parent, child = multiprocessing.get_context("spawn").Pipe()
                process = multiprocessing.get_context("spawn").Process(
                    target=_worker, args=(self.source, child, self.cancelled, self.prepare), daemon=True,
                )
                self.children.append((process, parent))
                try:
                    process.start()
                finally:
                    child.close()
            for process, connection in self.children[:count]:
                config = next(pending)
                connection.send((conversion, inputs, config))
                active[connection] = (process, config)
            while active:
                check()
                for connection in wait(list(active), timeout=.05):
                    process, config = active[connection]
                    try:
                        kind, value = connection.recv()
                    except EOFError as exc:
                        raise RuntimeError(f"JBeam worker disconnected while preparing {config}") from exc
                    if kind == 'temporary_directory':
                        self._remember_temporary(value)
                        continue
                    active.pop(connection)
                    if kind == "cancelled":
                        raise CancelledError()
                    if kind == "error":
                        raise RuntimeError(value)
                    results[config] = value
                    completed(config, len(results), len(configs))
                    check()
                    following = next(pending, None)
                    if following is not None:
                        connection.send((conversion, inputs, following))
                        active[connection] = (process, following)
                for process, config in active.values():
                    if not process.is_alive():
                        raise RuntimeError(f"JBeam worker stopped while preparing {config} ({process.exitcode})")
            check()
            self._clean_temporaries()
            return {config: results[config] for config in configs}
        except BaseException:
            # 2026-11-09: Planners can spend seconds between cancellation
            # checks. Kill all owned siblings before accepting another revision.
            self.close()
            raise

    def close(self):
        self.cancelled.value = 1
        children, self.children = self.children, []
        for process, connection in children:
            if process.pid is not None and process.is_alive():
                process.terminate()
        for process, connection in children:
            if process.pid is not None:
                process.join(timeout=3)
            try:
                while connection.poll():
                    kind, value = connection.recv()
                    if kind == 'temporary_directory':
                        self._remember_temporary(value)
            except (EOFError, OSError):
                pass
            connection.close()
            process.close()
        self._clean_temporaries()

    def _remember_temporary(self, value):
        from beamxp.core.temporary_work import PREFIX
        path = Path(value)
        if path.is_absolute() and path.name.startswith(PREFIX):
            self._temporary_directories.add((path, path.parent.resolve()))

    def _clean_temporaries(self):
        from beamxp.core.temporary_work import clean
        directories, self._temporary_directories = self._temporary_directories, set()
        clean(directories)
