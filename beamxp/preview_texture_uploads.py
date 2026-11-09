"""2026-11-07: Prepare bounded texture transfers away from Tk and OpenGL."""

from collections import deque
from concurrent.futures import CancelledError
from dataclasses import dataclass
from threading import Condition, Event, Thread

import numpy as np
from PIL import Image

from beamxp.core.texture_cache import decoded_texture_cache

CHUNK_BYTES = 4 * 1024**2


@dataclass(frozen=True)
class UploadRequest:
    key: str
    allocation: object
    sources: tuple[str, ...]
    array: bool = False


@dataclass(frozen=True)
class UploadChunk:
    request: UploadRequest
    width: int
    height: int
    layer: int
    y: int
    rows: int
    pixels: bytes
    final: bool


def prepare_chunks(request, cache, cancelled):
    allocation = request.allocation
    for layer, source in enumerate(request.sources):
        if cancelled.is_set():
            raise CancelledError()
        pixels = cache.cached_pixels(source.removeprefix("linear:"))
        if pixels is None:
            raise ValueError(f"Prepared texture pixels are unavailable: {source}")
        if request.array:
            pixels = np.asarray(Image.fromarray(pixels).resize(allocation.size, Image.Resampling.LANCZOS))
        elif pixels.shape[1] > allocation.width or pixels.shape[0] > allocation.height:
            resized = Image.fromarray(pixels)
            resized.thumbnail(allocation.size, Image.Resampling.LANCZOS)
            pixels = np.asarray(resized)
        pixels = np.ascontiguousarray(pixels[:, :, :allocation.components])
        height, width = pixels.shape[:2]
        rows_per_chunk = max(1, CHUNK_BYTES // (width * allocation.components))
        for y in range(0, height, rows_per_chunk):
            if cancelled.is_set():
                raise CancelledError()
            rows = min(rows_per_chunk, height - y)
            yield UploadChunk(request, width, height, layer, y, rows,
                              pixels[y:y + rows].tobytes(),
                              layer == len(request.sources) - 1 and y + rows == height)


class TextureUploadPreparation:
    """2026-11-07: One worker, two queued chunks, and only the latest generation."""

    def __init__(self, cache_factory=decoded_texture_cache):
        self._cache_factory = cache_factory
        self._condition = Condition()
        self._ready = deque()
        self._active = self._pending = None
        self._closed = False
        self._thread = Thread(target=self._run, name="beamxp-texture-upload", daemon=True)
        self._thread.start()

    def submit(self, generation, requests):
        with self._condition:
            self.cancel()
            if not self._closed:
                self._pending = generation, tuple(requests), Event()
                self._condition.notify_all()

    def cancel(self):
        with self._condition:
            if self._active is not None:
                self._active.set()
            if self._pending is not None:
                self._pending[2].set()
            self._pending = None
            self._ready.clear()
            self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self.cancel()

    def pop(self):
        with self._condition:
            if not self._ready:
                return None
            item = self._ready.popleft()
            self._condition.notify_all()
            return item

    def _put(self, generation, kind, value, cancelled):
        with self._condition:
            self._condition.wait_for(lambda: self._closed or cancelled.is_set() or len(self._ready) < 2)
            if self._closed or cancelled.is_set():
                raise CancelledError()
            self._ready.append((generation, kind, value))
            self._condition.notify_all()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                generation, requests, cancelled = self._pending
                self._pending = None
                self._active = cancelled
            try:
                for request in requests:
                    try:
                        for chunk in prepare_chunks(request, self._cache_factory(), cancelled):
                            self._put(generation, "pixels", chunk, cancelled)
                    except CancelledError:
                        raise
                    except Exception as exc:
                        self._put(generation, "error", (request.key, str(exc)), cancelled)
                self._put(generation, "done", None, cancelled)
            except CancelledError:
                pass
            finally:
                with self._condition:
                    self._active = None
