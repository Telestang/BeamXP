"""2026-11-11: Bounded, scoped archive readers for source geometry queries."""

from collections import OrderedDict
from contextlib import contextmanager
from xml.etree.ElementTree import parse
from zipfile import ZipFile


@contextmanager
def source_archive_session(context):
    # 2026-11-11: A query or batch can request many DAEs from the same archive.
    # Keep at most four read-only directories open and close every handle on
    # exit. Source stamps still distinguish revisions within the session.
    archives = OrderedDict()
    previous = getattr(context, "_recommendation_dae_reader", None)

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
        with cached[1].open(path) as stream:
            return parse(stream)

    context._recommendation_dae_reader = read
    try:
        yield read
    finally:
        if previous is None:
            del context._recommendation_dae_reader
        else:
            context._recommendation_dae_reader = previous
        for _stamp, archive in archives.values():
            archive.close()
