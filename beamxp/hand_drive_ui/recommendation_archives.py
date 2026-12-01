"""2026-11-11: Bounded, scoped archive readers for source geometry queries."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from zipfile import ZipFile

from beamxp.core import shape_source
from beamxp.recommendation_progress import cancel_check

_reader = ContextVar("recommendation_archive_reader", default=None)
_failures = ContextVar("recommendation_shape_failures", default=None)


def archive_stamp(path):
    try:
        stat = path.stat()
        return str(path), stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns, stat.st_ino
    except OSError:
        return str(path), None


def mesh_archive_stamps(context):
    sources = {obj.dae_source_zip or context.source_zip
               for obj in getattr(context, "objects", {}).values() if getattr(obj, "dae_path", None)}
    return tuple(sorted(map(archive_stamp, sources)))


@contextmanager
def track_shape_reads():
    failures = set()
    token = _failures.set(failures)
    try:
        yield failures
    finally:
        _failures.reset(token)
        report_shape_failures(failures)


def report_shape_failures(failures):
    active = _failures.get()
    if active is not None:
        active.update(failures)


def retry_shape_error(error, source, member):
    # 2026-12-01: Recovery adds the source path to exceptions. Follow its
    # cause to distinguish an unavailable importer/cache from invalid bytes.
    while error is not None:
        if isinstance(error, (OSError, shape_source.ShapeImporterUnavailable)):
            report_shape_failures(((str(source), member),))
            return True
        error = error.__cause__
    return False


@contextmanager
def source_archive_session(context):
    # 2026-11-11: A query or batch can request many DAEs from the same archive.
    # Keep at most four read-only directories open and close every handle on
    # exit. Source stamps still distinguish revisions within the session.
    # 2026-12-01: Worker threads can analyse the same context concurrently;
    # each run owns its own handles and nested fitted queries share those.
    previous = _reader.get()
    if previous is not None:
        yield previous
        return
    archives = OrderedDict()
    check = cancel_check(context)

    def read(source, path, stamp):
        cached = archives.get(source)
        if cached is not None and cached[0] != stamp:
            archives.pop(source)[1].close()
            cached = None
        if cached is None:
            cached = archives[source] = stamp, ZipFile(source)
        archives.move_to_end(source)
        while len(archives) > 4:
            archives.popitem(last=False)[1][1].close()
        # 2026-12-01: An archive member can be a DTS, CDAE, or a recoverable
        # authored DAE. Use the same cached editable shape as preview and export.
        return shape_source.parse_member(cached[1], path, check)

    token = _reader.set(read)
    try:
        yield read
    finally:
        _reader.reset(token)
        for _stamp, archive in archives.values():
            archive.close()
