"""2026-10-26: Bounded, content-addressed RGBA pixels for export and preview."""

from __future__ import annotations

import hashlib
import os
import tempfile
import zipfile
from collections import OrderedDict
from pathlib import Path
from threading import RLock

import numpy as np
from PIL import Image
from PIL import __version__ as PILLOW_VERSION

from .texture_image import open_texture_image

PIXEL_CACHE_VERSION = 1
DISK_BYTES = 16 * 1024**3  # 2026-10-29: Retain multiple vehicles between sessions.
MEMORY_BYTES = 256 * 1024**2


class DecodedTextureCache:
    """2026-10-26: Immutable RGBA arrays; callers copy before applying flips."""

    def __init__(self, directory: Path, *, disk_bytes=DISK_BYTES, memory_bytes=MEMORY_BYTES):
        self.directory = Path(directory)
        self.disk_bytes = disk_bytes
        self.memory_bytes = memory_bytes
        self._memory: OrderedDict[str, np.ndarray] = OrderedDict()
        self._bytes = 0
        self._lock = RLock()
        self.hits = 0
        self.misses = 0

    def source_key(self, path: Path) -> str:
        # 2026-10-26: Hash bytes, not extraction paths/timestamps. This also
        # catches replaced same-size assets and shares pixels across projects.
        digest = hashlib.sha256(f"{PIXEL_CACHE_VERSION}:{PILLOW_VERSION}:RGBA:".encode())
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def pixels(self, path: Path | str) -> np.ndarray:
        path = Path(path)
        key = self.source_key(path)
        with self._lock:
            pixels = self._memory.get(key)
            if pixels is not None:
                self._memory.move_to_end(key)
                self.hits += 1
                return pixels
            target = self.directory / f"{key}.npz"
            try:
                # 2026-10-26: Uncompressed NPZ avoids PNG decode while retaining
                # ZIP CRC checks, so damaged pixel bytes become cache misses.
                with np.load(target, allow_pickle=False) as stored:
                    pixels = stored["rgba"]
                if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 4:
                    raise ValueError("invalid decoded texture")
                if not pixels.shape[0] or not pixels.shape[1]:
                    raise ValueError("empty decoded texture")
                self.hits += 1
                try:
                    target.touch()
                except OSError:
                    pass
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                self.misses += 1
                with open_texture_image(path) as image:
                    pixels = np.array(image.convert("RGBA"), dtype=np.uint8)
                # 2026-10-26: A concurrent source replacement must not publish
                # new pixels under an old content key. Retry on the next read.
                if self.source_key(path) == key:
                    self._save(target, pixels)
                else:
                    pixels.setflags(write=False)
                    return pixels
            pixels.setflags(write=False)
            self._remember(key, pixels)
            return pixels

    def _remember(self, key, pixels):
        if pixels.nbytes > self.memory_bytes:
            return
        while self._memory and self._bytes + pixels.nbytes > self.memory_bytes:
            _, oldest = self._memory.popitem(last=False)
            self._bytes -= oldest.nbytes
        self._memory[key] = pixels
        self._bytes += pixels.nbytes

    def contains(self, key: str) -> bool:
        """2026-10-27: Check residency without reading pixels; reads still validate CRCs."""
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("invalid texture cache key")
        with self._lock:
            return key in self._memory or (self.directory / f"{key}.npz").is_file()

    def cached_pixels(self, key: str) -> np.ndarray | None:
        """2026-10-26: Preview reads by identity after temporary sources close."""
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("invalid texture cache key")
        with self._lock:
            pixels = self._memory.get(key)
            if pixels is not None:
                self._memory.move_to_end(key)
                return pixels
            try:
                with np.load(self.directory / f"{key}.npz", allow_pickle=False) as stored:
                    pixels = stored["rgba"]
                if (pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 4
                        or not pixels.shape[0] or not pixels.shape[1]):
                    return None
            except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                return None
            pixels.setflags(write=False)
            self._remember(key, pixels)
            return pixels

    def _save(self, target, pixels):
        if pixels.nbytes + 1024 > self.disk_bytes:
            return
        temporary = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                np.savez(stream, rgba=pixels)
            os.replace(temporary, target)
            self._prune()
        except OSError:
            pass
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def _prune(self):
        entries = []
        for path in self.directory.glob("*.npz"):
            try:
                stat = path.stat()
                entries.append((stat.st_mtime_ns, path, stat.st_size))
            except OSError:
                continue
        total = sum(size for _, _, size in entries)
        for _, path, size in sorted(entries):
            if total <= self.disk_bytes:
                break
            try:
                path.unlink(missing_ok=True)
                total -= size
            except OSError:
                continue

    def clear_memory(self):
        with self._lock:
            self._memory.clear()
            self._bytes = 0

    def store_pixels(self, pixels: np.ndarray) -> str:
        """2026-10-26: Store a derived preview without modifying source pixels."""
        pixels = np.array(pixels, dtype=np.uint8, order="C", copy=True)
        if pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError("expected RGBA pixels")
        digest = hashlib.sha256(f"{PIXEL_CACHE_VERSION}:derived:{pixels.shape}:".encode())
        digest.update(pixels)
        key = digest.hexdigest()
        with self._lock:
            if key not in self._memory:
                self._save(self.directory / f"{key}.npz", pixels)
                pixels.setflags(write=False)
                self._remember(key, pixels)
        return key


_DEFAULT_CACHE = None
_DEFAULT_LOCK = RLock()


def decoded_texture_cache() -> DecodedTextureCache:
    from .constants import USER_DATA_DIR

    global _DEFAULT_CACHE
    directory = USER_DATA_DIR / "cache" / "texture_pixels"
    with _DEFAULT_LOCK:
        if _DEFAULT_CACHE is None or _DEFAULT_CACHE.directory != directory:
            _DEFAULT_CACHE = DecodedTextureCache(directory)
        return _DEFAULT_CACHE


def open_cached_texture_image(path: Path | str, *, enabled=True) -> Image.Image:
    """2026-10-26: Pillow copy-on-write views keep consumer edits off the cache.

    This supplies pixels only. DDS encoding continues to read the original
    file's codec, colour-space tag, mipmaps and unchanged compressed blocks.
    """
    if not enabled:
        return open_texture_image(path)
    return Image.fromarray(decoded_texture_cache().pixels(path))
