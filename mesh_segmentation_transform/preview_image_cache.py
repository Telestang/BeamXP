"""2026-11-12: Reuse inspection-image conversions within one DAE export batch."""

import shutil
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path

from beamxp.core.artifact_lock import preparation_lock

_directory = ContextVar("preview_image_directory", default=None)


@contextmanager
def preview_image_cache(directory):
    token = _directory.set(Path(directory))
    try:
        yield
    finally:
        _directory.reset(token)


def copy_preview_image(source, output_dae, convert):
    directory = _directory.get()
    if directory is None:
        return convert(source, output_dae)
    # 2026-11-12: Sources are immutable during an export. Identity includes
    # the full path, so different atlases with the same basename stay distinct.
    source = Path(source)
    stat = source.stat()
    key = sha256(repr((str(source.resolve()), stat.st_size, stat.st_mtime_ns)).encode()).hexdigest()
    folder = directory / key
    name = f"{source.stem}.png" if source.suffix.lower() == ".dds" else source.name
    cached = folder / name
    with preparation_lock(directory, key):
        if not cached.is_file():
            # 2026-11-12: Publish only after the converter closes its output.
            # A failed conversion leaves no reusable partial image.
            staging = folder / "writing"
            staging.mkdir(parents=True, exist_ok=True)
            ready, _ = convert(source, staging / "preview.dae")
            ready.replace(cached)
    target = output_dae.parent / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cached, target)
    return target, ("DDS converted to PNG with Pillow" if source.suffix.lower() == ".dds"
                    else "image copied beside DAE")
