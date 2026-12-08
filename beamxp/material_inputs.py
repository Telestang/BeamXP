"""2026-11-12: Reuse immutable map inputs within one material preparation."""

import json
import weakref
from concurrent.futures import CancelledError, Future
from threading import Lock

import numpy as np

from beamxp.core.archive_extraction import ArchiveReaders
from beamxp.core.texture_cache import PixelReference


class MaterialInput:
    def __init__(self, pixels, metadata, reload):
        self.metadata = metadata
        self.reload = reload
        self.pixels = weakref.ref(pixels)

    def read(self):
        pixels = self.pixels()
        if pixels is None:
            pixels = self.reload()
            self.pixels = weakref.ref(pixels)
        return pixels


class MaterialInputs:
    def __init__(self, archive, cache):
        self.archive, self.cache = archive, cache
        self.readers = ArchiveReaders()
        self.pending = {}
        self.lock = Lock()
        self.runtime_lock = Lock()

    def _once(self, token, load):
        with self.lock:
            owner = token not in self.pending
            if owner:
                self.pending[token] = Future()
            future = self.pending[token]
        if owner:
            try:
                future.set_result(load())
            except Exception as exc:
                future.set_exception(exc)
                with self.lock:
                    self.pending.pop(token, None)
        return future.result()

    def _source(self, member):
        from beamxp.preview_map_specs import normal_encoding
        from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

        path = assets.extract_archive_member(self.archive, member, readers=self.readers)
        return path, normal_encoding(path)

    def display(self, spec, check):
        from beamxp.preview_display_browser import display_pixels

        def load():
            try:
                return display_pixels(spec, self.archive, self.cache, check), None, False
            except CancelledError:
                raise
            except (FileNotFoundError, ValueError) as exc:
                return None, str(exc), False
            except Exception as exc:
                # 2026-11-30: A browser startup or transport failure is transient.
                # Report an error so the source-material cache retries this frame.
                return None, str(exc), True

        return self._once(('display', json.dumps(spec, sort_keys=True)), load)

    def get(self, member, override):
        identity = ("pixels", override.key) if isinstance(override, PixelReference) else ("path", str(override))

        def load():
            # 2026-11-24: Corrected and original recipes read the same source
            # header. Extract it once before parallel workers open that file.
            path, encoding = self._once(('source', member), lambda: self._source(member))
            if isinstance(override, PixelReference):
                pixels, key = override.read(self.cache), override.key
            elif override is not None:
                pixels = np.load(override, allow_pickle=False)
                key = self.cache.store_pixels(pixels)
            else:
                pixels, key = self.cache.pixels_with_key(path)

            def reload():
                if isinstance(override, PixelReference):
                    return override.read(self.cache)
                value = self.cache.cached_pixels(key)
                if value is None:
                    if override is not None:
                        value = np.load(override, allow_pickle=False)
                        found = self.cache.store_pixels(value)
                    else:
                        value, found = self.cache.pixels_with_key(path)
                    if found != key:
                        raise ValueError(f"Material source changed during preparation: {member}")
                return value

            return MaterialInput(pixels, {"member": member, "key": key,
                "size": (pixels.shape[1], pixels.shape[0]), "normal_encoding": encoding}, reload)

        return self._once(('pixels', member, identity), load)

    def warning(self, member):
        from beamxp.preview_warning_textures import MISSING_NORMAL, warning_pixels

        def load():
            def read():
                return warning_pixels(self.archive.archive_paths, member)

            pixels = read()
            return MaterialInput(pixels, {"member": member, "key": self.cache.store_pixels(pixels),
                "size": (pixels.shape[1], pixels.shape[0]), "normal_encoding": int(member == MISSING_NORMAL)}, read)

        return self._once(('warning', member), load)
