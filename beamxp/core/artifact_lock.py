"""2026-11-09: Cancellable OS locks for shared prepared artifacts."""

import errno
import os
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def preparation_lock(directory, key, check=lambda: None, *, blocking=True, existing_only=False):
    """2026-11-07: Process death releases the lock; incomplete work is never adopted."""
    directory = Path(directory)
    if not existing_only:
        directory.mkdir(parents=True, exist_ok=True)
    try:
        opened = (directory / f"{key}.lock").open("r+b" if existing_only else "a+b")
    except FileNotFoundError:
        if not existing_only:
            raise
        yield False
        return
    with opened as stream:
        acquired = False
        try:
            while not acquired:
                check()
                stream.seek(0)
                try:
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    if not blocking:
                        yield False
                        return
                    time.sleep(.05)
            # 2026-11-24: Windows can lock a byte beyond EOF. Initialise it
            # under that lock so simultaneous first-time extractors cannot
            # flush an empty file's first byte while another process owns it.
            if not existing_only and stream.seek(0, os.SEEK_END) == 0:
                stream.write(b"0")
                stream.flush()
            yield True
        finally:
            if acquired:
                stream.seek(0)
                if os.name == "nt":
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
