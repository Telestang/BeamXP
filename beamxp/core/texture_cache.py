"""2026-10-26: Bounded, content-addressed RGBA pixels for export and preview."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import zipfile
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, RLock

import numpy as np
from PIL import Image
from PIL import __version__ as PILLOW_VERSION

from .texture_image import open_texture_image

PIXEL_CACHE_VERSION = 1
DISK_BYTES = 16 * 1024**3  # 2026-10-29: Retain multiple vehicles between sessions.
MEMORY_BYTES = 256 * 1024**2


def pixel_description(pixels):
    """2026-11-12: Both existing pixel identities, computed without byte copies."""
    pixels = np.ascontiguousarray(pixels)
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 4:
        raise ValueError("expected RGBA pixels")
    digest = hashlib.sha256(f"{PIXEL_CACHE_VERSION}:derived:{pixels.shape}:".encode())
    digest.update(pixels)
    return {"key": digest.hexdigest(), "sha256": hashlib.sha256(pixels).hexdigest(), "shape": pixels.shape}


def retain_pixel_file(source, target):
    """2026-11-12: Copy a verified NPZ atomically, without decoding/re-encoding."""
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        shutil.copyfile(source, temporary)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class PixelReference:
    """2026-11-12: Already-hashed pixels with a caller-owned NPZ fallback."""

    key: str
    path: Path

    def read(self, cache):
        pixels = cache.cached_pixels(self.key, fallback=self.path)
        if pixels is None:
            raise FileNotFoundError(f"Prepared pixels unavailable: {self.path}")
        return pixels


class DecodedTextureCache:
    """2026-10-26: Immutable RGBA arrays; callers copy before applying flips."""

    def __init__(self, directory: Path, *, disk_bytes=DISK_BYTES, memory_bytes=MEMORY_BYTES):
        self.directory = Path(directory)
        self.disk_bytes = disk_bytes
        self.memory_bytes = memory_bytes
        self._memory: OrderedDict[str, np.ndarray] = OrderedDict()
        self._bytes = 0
        self._lock = RLock()
        self._key_locks = {}
        self._prune_lock = Lock()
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
        return self.pixels_with_key(path)[0]

    @contextmanager
    def _key_guard(self, key):
        # 2026-11-12: Only readers/writers of the same pixels wait for each
        # other. The memory lock never spans file reads, decoding or writes.
        with self._lock:
            lock, count = self._key_locks.get(key, (RLock(), 0))
            self._key_locks[key] = lock, count + 1
        try:
            with lock:
                yield
        finally:
            with self._lock:
                lock, count = self._key_locks[key]
                if count == 1:
                    del self._key_locks[key]
                else:
                    self._key_locks[key] = lock, count - 1

    def pixels_with_key(self, path: Path | str) -> tuple[np.ndarray, str]:
        """2026-11-12: Return the content identity already used to load the map."""
        path = Path(path)
        for _attempt in range(3):
            key = self.source_key(path)
            with self._key_guard(key):
                pixels = self.cached_pixels(key)
                if pixels is not None:
                    with self._lock:
                        self.hits += 1
                    return pixels, key
                with self._lock:
                    self.misses += 1
                with open_texture_image(path) as image:
                    pixels = np.array(image.convert("RGBA"), dtype=np.uint8)
                # 2026-11-12: A paired identity must describe these pixels.
                # Retry replacements instead of returning a mismatched key.
                if self.source_key(path) != key:
                    continue
                self._save(self.directory / f"{key}.npz", pixels)
                pixels.setflags(write=False)
                with self._lock:
                    self._remember(key, pixels)
                return pixels, key
        raise OSError(f"Texture changed repeatedly while decoding: {path}")

    def _remember(self, key, pixels):
        previous = self._memory.pop(key, None)
        if previous is not None:
            self._bytes -= previous.nbytes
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

    def cached_pixels(self, key: str, *, fallback: Path | None = None) -> np.ndarray | None:
        """2026-10-26: Preview reads by identity after temporary sources close."""
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("invalid texture cache key")
        with self._key_guard(key):
            with self._lock:
                pixels = self._memory.get(key)
                if pixels is not None:
                    self._memory.move_to_end(key)
                    return pixels
            # 2026-11-12: A prepared bundle pins its own immutable pixels.
            # Eviction of the shared cache must not force another hash/write
            # or turn an available corrected map into a missing texture.
            paths = [self.directory / f"{key}.npz"]
            if fallback is not None:
                paths.append(fallback)
            for path in paths:
                try:
                    with np.load(path, allow_pickle=False) as stored:
                        pixels = stored["rgba"]
                    if (pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 4
                            or not pixels.shape[0] or not pixels.shape[1]):
                        continue
                except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile):
                    continue
                pixels.setflags(write=False)
                try:
                    path.touch()
                except OSError:
                    pass
                with self._lock:
                    self._remember(key, pixels)
                return pixels
            return None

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
            with self._prune_lock:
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

    def retain_reference(self, reference):
        """2026-11-12: Retain a caller-verified map with its existing identity.

        The producer validates the bytes in this request before handing them
        over. Independent copies retain cache/bundle corruption isolation.
        """
        key = reference.key
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("invalid texture cache key")
        with self._key_guard(key):
            if reference.path.stat().st_size > self.disk_bytes:
                return
            try:
                retain_pixel_file(reference.path, self.directory / f"{key}.npz")
                with self._prune_lock:
                    self._prune()
            except OSError:
                # 2026-11-12: The caller's durable fallback still owns pixels
                # when the optional shared cache cannot retain another copy.
                pass

    def store_pixels(self, pixels: np.ndarray) -> str:
        """2026-10-26: Store a derived preview without modifying source pixels."""
        pixels = np.array(pixels, dtype=np.uint8, order="C", copy=True)
        if pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError("expected RGBA pixels")
        digest = hashlib.sha256(f"{PIXEL_CACHE_VERSION}:derived:{pixels.shape}:".encode())
        digest.update(pixels)
        key = digest.hexdigest()
        with self._key_guard(key):
            with self._lock:
                present = key in self._memory
            if not present:
                self._save(self.directory / f"{key}.npz", pixels)
                pixels.setflags(write=False)
                with self._lock:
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
