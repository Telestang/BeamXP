"""2026-11-09: Retain unchanged archive members across texture exports."""

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.racing_texture_sources import racing_checksums, stock_name


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


@lru_cache(maxsize=8)
def _members(source, stamp):
    with zipfile.ZipFile(source) as archive:
        return {entry.filename: (entry.CRC, entry.file_size) for entry in archive.infolist()}


def extract_member(source, member, target, workspace):
    source, target, workspace = Path(source), Path(target), Path(workspace)
    target.resolve().relative_to(workspace.resolve())
    source = source.resolve()
    key = hashlib.sha256(str(target.resolve()).casefold().encode()).hexdigest()
    directory = workspace / ".beamxp-extraction"
    manifest = directory / f"{key}.json"
    with preparation_lock(directory, key):
        source_stamp = _stamp(source)
        if stock_name(member):
            identity = [2, str(source), member, racing_checksums(source)[member]]
        else:
            crc, size = _members(source, source_stamp)[member]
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
            with (zipfile.ZipFile(source) as archive, archive.open(member) as handle,
                  tempfile.NamedTemporaryFile(dir=target.parent, prefix=".bx-", suffix=".pending",
                                              delete=False) as output):
                pending = Path(output.name)
                shutil.copyfileobj(handle, output, length=1024 * 1024)
            if _stamp(source) != source_stamp:
                raise RuntimeError("Texture source archive changed during extraction")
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
