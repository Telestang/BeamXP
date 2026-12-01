"""Reuse stock preview rasters across configurations with the same mounted assets."""

from collections import OrderedDict
from dataclasses import replace
from threading import Lock

from beamxp.core.artifact_lock import preparation_lock
from beamxp.preview_reuse import metadata_cache, metadata_key

# 2026-12-01: Source rasters and composites identified by exact input pixels
# retain their version when only the correction geometry changes.
MATERIAL_VERSION = 11
_ARCHIVES = OrderedDict()
_ARCHIVE_LOCK = Lock()


class SourceMaterialCache:
    def __init__(self, archives):
        from beamxp.core.texture_cache import PILLOW_VERSION, PIXEL_CACHE_VERSION

        self.store = metadata_cache()
        self.key = metadata_key("source_material_rasters_v1", (
            MATERIAL_VERSION, PIXEL_CACHE_VERSION, PILLOW_VERSION, archives))
        self.records = self.store.load(self.key) or {}
        self.added = {}

    def archive(self, workspace, scan):
        # 2026-11-25: Only the mount index is shared. Each preparation owns
        # its extraction directory and its unresolved-reference diagnostics.
        with _ARCHIVE_LOCK:
            index = _ARCHIVES.get(self.key)
            if index is not None:
                _ARCHIVES.move_to_end(self.key)
        if index is None:
            index = scan()
            with _ARCHIVE_LOCK:
                _ARCHIVES[self.key] = index
                if len(_ARCHIVES) > 2:
                    _ARCHIVES.popitem(last=False)
        return replace(index, workspace=workspace, unresolved_texture_references=set())

    def get(self, key, pixels):
        record = self.added.get(key) or self.records.get(key)
        if record and pixels.contains(record['key']) and all(pixels.contains(m['key']) for m in record['maps'].values()):
            return record

    def put(self, key, raster):
        self.added[key] = raster
        if len(self.added) > 512:
            del self.added[next(iter(self.added))]

    def save(self):
        if self.added:
            try:
                with preparation_lock(self.store.directory / 'locks', self.key):
                    records = self.store.load(self.key) or {}
                    records.update(self.added)
                    self.store.store(self.key, dict(tuple(records.items())[-512:]))
            except OSError:
                pass
