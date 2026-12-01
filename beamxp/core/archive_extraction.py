"""2026-11-09: Retain unchanged archive members across texture exports."""

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from contextlib import ExitStack, nullcontext
from functools import lru_cache
from pathlib import Path
from threading import Lock

from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.racing_texture_sources import racing_checksums, stock_name


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


@lru_cache(maxsize=8)
def _members(source, stamp):
    with zipfile.ZipFile(source) as archive:
        return {entry.filename: (entry.CRC, entry.file_size) for entry in archive.infolist()}


class ArchiveReaders:
    """2026-12-01: Share source directories during one material composition batch."""

    def __init__(self):
        self.handles = {}
        self.lock = Lock()

    def borrow(self, source, stamp):
        key = source, stamp
        with self.lock:
            archive = self.handles.get(key)
            if archive is None:
                if len(self.handles) >= 8:
                    return zipfile.ZipFile(source)
                archive = self.handles[key] = zipfile.ZipFile(source)
            return nullcontext(archive)

    def close(self):
        # 2026-12-01: The batch joins all reader threads before releasing the
        # handles, including when a preview is cancelled.
        for archive in self.handles.values():
            archive.close()
        self.handles.clear()


def private_shape_reference(source, member, workspace, name, check):
    """Keep a worker's read-only input available until its private workspace closes."""
    from beamxp.core.shape_source import open_prepared_member

    with zipfile.ZipFile(source) as archive, open_prepared_member(archive, member, check) as prepared:
        if prepared is None:
            return None
        # 2026-12-01: A UV worker may reopen the file after the cache prunes
        # its own name. A private hard link keeps those bytes alive for the job.
        cached = Path(prepared.name)
        target = workspace / '.bx-shapes' / cached.stem[:16] / name
        target.resolve().relative_to(workspace.resolve())
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(cached, target)
        except FileExistsError:
            return target if os.path.samestat(target.stat(), os.fstat(prepared.fileno())) else None
        except OSError:
            # 2026-12-01: Temporary storage can live on another volume.
            return None
        return target


def extract_member(source, member, target, workspace, *, check=lambda: None, readers=None):
    source, target, workspace = Path(source), Path(target), Path(workspace)
    target.resolve().relative_to(workspace.resolve())
    source = source.resolve()
    key = hashlib.sha256(str(target.resolve()).casefold().encode()).hexdigest()
    directory = workspace / ".beamxp-extraction"
    manifest = directory / f"{key}.json"
    with preparation_lock(directory, key, check), ExitStack() as opened:
        source_stamp = _stamp(source)
        archive = opened.enter_context(readers.borrow(source, source_stamp)) if readers is not None else None
        is_dae = member.lower().endswith(('.dae', '.cdae', '.dts'))
        if is_dae:
            from beamxp.core import shape_source

            identity = [3, shape_source.RECOVERY_VERSION, str(source), member, list(source_stamp)]
        elif stock_name(member):
            identity = [2, str(source), member, racing_checksums(source)[member]]
        else:
            if archive is None:
                crc, size = _members(source, source_stamp)[member]
            else:
                entry = archive.getinfo(member)
                crc, size = entry.CRC, entry.file_size
            identity = [1, str(source), member, crc, size]
        try:
            record = json.loads(manifest.read_text(encoding="utf-8"))
            if record == {"source": identity, "file": list(_stamp(target))}:
                return target
        except (OSError, ValueError):
            pass
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = None
        try:
            if archive is None:
                archive = opened.enter_context(zipfile.ZipFile(source))
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".bx-", suffix=".pending",
                                             delete=False) as output:
                pending = Path(output.name)
                if is_dae:
                    shape_source.copy_member(archive, member, output, check)
                else:
                    with archive.open(member) as handle:
                        shutil.copyfileobj(handle, output, length=1024 * 1024)
            if _stamp(source) != source_stamp:
                raise RuntimeError("Source archive changed during extraction")
            os.replace(pending, target)
            record = {"source": identity, "file": list(_stamp(target))}
            # 2026-11-09: A missing/interrupted manifest means re-extract, never
            # trust a same-sized file left over from an earlier archive.
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".pending", mode="w",
                                             encoding="utf-8", delete=False) as output:
                pending = Path(output.name)
                json.dump(record, output)
            os.replace(pending, manifest)
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)
    return target
