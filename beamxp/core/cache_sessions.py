"""Coordinate cache management between GUI instances sharing one data folder."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from itertools import count
from pathlib import Path
from threading import Lock
from time import monotonic, sleep

from .artifact_lock import preparation_lock


class CacheSessionBusy(RuntimeError):
    """Another session prevents the requested cache operation."""


class CacheSession:
    def __init__(self, data_dir: Path):
        # 2026-12-05: These lock files live outside all purgeable cache trees.
        # Slots can be reused after normal exit or a crash; deleting a lock file
        # could create two independently locked files with the same name.
        self._directory = Path(data_dir) / ".cache-sessions"
        self._state = Lock()
        self._slot = None
        self._lease = None

    def start(self):
        with self._state:
            if self._lease is not None:
                return
            # 2026-12-05: A simultaneous launch uses the gate for milliseconds.
            # An ongoing cleanup can take minutes and must never hang startup.
            deadline = monotonic() + 0.25
            while True:
                with preparation_lock(self._directory, "gate", blocking=False) as entered:
                    if entered:
                        for index in count():
                            name = f"session-{index}"
                            new_slot = not (self._directory / f"{name}.lock").exists()
                            with ExitStack() as lease:
                                acquired = lease.enter_context(preparation_lock(self._directory, name, blocking=False))
                                if acquired:
                                    self._slot = name
                                    self._lease = lease.pop_all()
                                    return
                                if new_slot:
                                    # 2026-12-05: The gate protects slot creation. A newly
                                    # created slot cannot be busy on a working lock backend.
                                    raise OSError(f"Could not lock a new BeamXP session in {self._directory}")
                if monotonic() >= deadline:
                    raise CacheSessionBusy("Another BeamXP window is managing this cache. Try again shortly.")
                sleep(0.025)

    @contextmanager
    def maintenance(self):
        # 2026-12-05: Hold the gate from the occupancy check through the last
        # deletion. Existing sessions may exit, but new sessions cannot enter.
        with preparation_lock(self._directory, "gate", blocking=False) as entered:
            if not entered:
                raise CacheSessionBusy("Another BeamXP window is starting or managing this cache. Try again shortly.")
            with self._state:
                if self._lease is None:
                    raise CacheSessionBusy("This BeamXP window has no active cache session.")
                for path in self._directory.iterdir():
                    if not path.match("session-*.lock") or path.stem == self._slot:
                        continue
                    with preparation_lock(self._directory, path.stem, blocking=False) as unused:
                        if not unused:
                            raise CacheSessionBusy("Close other BeamXP windows using this data folder before clearing its cache.")
            yield

    def close(self):
        with self._state:
            if self._lease is not None:
                self._lease.close()
                self._slot = None
                self._lease = None
