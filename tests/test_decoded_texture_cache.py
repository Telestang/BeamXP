"""2026-10-26: Exact decoded pixels, invalidation, isolation and disk recovery."""

import os
import struct
import zipfile
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from beamxp.core import texture_cache as caching
from beamxp.core.texture_image import open_texture_image


def test_disk_hit_skips_decoder_and_pixels_survive_pillow_edits(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    pixels = np.arange(8 * 8 * 4, dtype=np.uint8).reshape(8, 8, 4)
    Image.fromarray(pixels).save(source)
    cache = caching.DecodedTextureCache(tmp_path / "cache")
    np.testing.assert_array_equal(cache.pixels(source), pixels)
    reloaded = caching.DecodedTextureCache(cache.directory)
    monkeypatch.setattr(caching, "decoded_texture_cache", lambda: reloaded)
    monkeypatch.setattr(caching, "open_texture_image", lambda _: (_ for _ in ()).throw(AssertionError("decoded again")))
    with caching.open_cached_texture_image(source) as image:
        image.putpixel((0, 0), (255, 255, 255, 255))
    result = reloaded.pixels(source)
    assert not result.flags.writeable
    np.testing.assert_array_equal(result, pixels)
    assert reloaded.misses == 0


def test_same_size_replacement_and_identical_copies_use_content_identity(tmp_path):
    source = tmp_path / "source.bmp"
    Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(source)
    cache = caching.DecodedTextureCache(tmp_path / "cache")
    first = cache.pixels(source)
    duplicate = tmp_path / "copy.bmp"
    duplicate.write_bytes(source.read_bytes())
    assert cache.pixels(duplicate) is first
    stat = source.stat()
    Image.new("RGBA", (8, 8), (0, 255, 0, 255)).save(source)
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert source.stat().st_size == stat.st_size
    assert tuple(cache.pixels(source)[0, 0]) == (0, 255, 0, 255)
    assert cache.misses == 2


def test_corrupt_pixel_payload_is_redecoded(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGBA", (8, 8), (17, 29, 61, 123)).save(source)
    cache = caching.DecodedTextureCache(tmp_path / "cache")
    original = cache.pixels(source).copy()
    path = next(cache.directory.glob("*.npz"))
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("rgba.npy")
    contents = bytearray(path.read_bytes())
    names, extra = struct.unpack_from("<HH", contents, info.header_offset + 26)
    offset = info.header_offset + 30 + names + extra + info.compress_size - 1
    contents[offset] ^= 1
    path.write_bytes(contents)
    fresh = caching.DecodedTextureCache(cache.directory)
    np.testing.assert_array_equal(fresh.pixels(source), original)
    assert fresh.misses == 1


def test_memory_disk_limits_and_unwritable_cache(tmp_path):
    cache = caching.DecodedTextureCache(tmp_path / "cache", memory_bytes=1024, disk_bytes=2500)
    for i in range(3):
        path = tmp_path / f"{i}.png"
        Image.new("RGBA", (16, 16), (i, i, i, 255)).save(path)
        cache.pixels(path)
        assert cache._bytes <= 1024
        assert sum(p.stat().st_size for p in cache.directory.glob("*.npz")) <= 2500
    blocked = tmp_path / "file"
    blocked.write_bytes(b"not a folder")
    np.testing.assert_array_equal(caching.DecodedTextureCache(blocked).pixels(path), cache.pixels(path))


def test_concurrent_reads_decode_once(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGBA", (32, 32), (1, 2, 3, 4)).save(source)
    cache = caching.DecodedTextureCache(tmp_path / "cache")
    with ThreadPoolExecutor(max_workers=3) as pool:
        values = list(pool.map(cache.pixels, [source] * 6))
    assert cache.misses == 1
    assert all(value is values[0] for value in values)


def test_bc1_srgb_alpha_and_source_container_are_preserved(tmp_path):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    source = tmp_path / "source.dds"
    pixels = np.full((8, 8, 4), (255, 0, 0, 255), dtype=np.uint8)
    pixels[4:, :, 3] = 0
    rhd.write_dds(source, pixels, "bc1_srgb")
    before = source.read_bytes()
    with open_texture_image(source) as image:
        expected = np.array(image.convert("RGBA"))
    cache = caching.DecodedTextureCache(tmp_path / "cache")
    np.testing.assert_array_equal(cache.pixels(source), expected)
    np.testing.assert_array_equal(caching.DecodedTextureCache(cache.directory).pixels(source), expected)
    assert source.read_bytes() == before


def test_decoder_version_invalidates_pixels(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    Image.new("RGBA", (4, 4)).save(source)
    cache = caching.DecodedTextureCache(tmp_path / "cache")
    cache.pixels(source)
    monkeypatch.setattr(caching, "PILLOW_VERSION", "changed")
    cache.pixels(source)
    assert cache.misses == 2


def test_preview_can_read_pixels_after_extraction_directory_is_gone(tmp_path):
    source = tmp_path / "source.png"
    Image.new("RGBA", (8, 8), (3, 5, 7, 11)).save(source)
    cache = caching.DecodedTextureCache(tmp_path / "cache")
    key = cache.source_key(source)
    expected = cache.pixels(source).copy()
    source.unlink()
    fresh = caching.DecodedTextureCache(cache.directory)
    np.testing.assert_array_equal(fresh.cached_pixels(key), expected)
    assert fresh.cached_pixels("f" * 64) is None


def test_prepared_reference_survives_eviction_without_rehashing_or_writing(tmp_path, monkeypatch):
    cache = caching.DecodedTextureCache(tmp_path / "cache", disk_bytes=0, memory_bytes=0)
    expected = np.arange(8 * 8 * 4, dtype=np.uint8).reshape(8, 8, 4)
    key = cache.store_pixels(expected)
    retained = tmp_path / "retained.npz"
    np.savez(retained, rgba=expected)
    reference = caching.PixelReference(key, retained)
    def forbidden(*_args, **_kwargs):
        raise AssertionError("prepared pixels were hashed or written again")
    monkeypatch.setattr(cache, "store_pixels", forbidden)
    monkeypatch.setattr(cache, "_save", forbidden)
    for _ in range(2):
        actual = reference.read(cache)
        np.testing.assert_array_equal(actual, expected)
        assert not actual.flags.writeable
    assert cache._bytes == 0 and not cache.contains(key)
    retained.write_bytes(b"damaged")
    with pytest.raises(FileNotFoundError, match="Prepared pixels unavailable"):
        reference.read(cache)


def test_paired_pixels_reuse_the_source_hash_on_a_hit(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    Image.new("RGBA", (8, 8), (17, 29, 61, 123)).save(source)
    cache = caching.DecodedTextureCache(tmp_path / "cache")
    before, key = cache.pixels_with_key(source)
    hashed = Mock(wraps=cache.source_key)
    monkeypatch.setattr(cache, "source_key", hashed)
    after, actual = cache.pixels_with_key(source)
    assert after is before and actual == key
    assert hashed.call_count == 1


def test_replacement_during_decode_never_receives_the_previous_key(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(source)
    cache = caching.DecodedTextureCache(tmp_path / "cache")
    previous = cache.source_key(source)
    original = caching.open_texture_image
    calls = []

    def decode(path):
        if not calls:
            Image.new("RGBA", (8, 8), (0, 255, 0, 255)).save(source)
        calls.append(True)
        return original(path)

    monkeypatch.setattr(caching, "open_texture_image", decode)
    pixels, key = cache.pixels_with_key(source)
    assert key == cache.source_key(source) != previous
    assert tuple(pixels[0, 0]) == (0, 255, 0, 255)
    assert not cache.contains(previous)


def test_independent_disk_reads_overlap_without_exceeding_memory_budget(tmp_path, monkeypatch):
    cache = caching.DecodedTextureCache(tmp_path / "cache", memory_bytes=256)
    keys = [cache.store_pixels(np.full((8, 8, 4), value, np.uint8)) for value in (1, 2)]
    cache.clear_memory()
    barrier, load = Barrier(2), np.load

    def concurrent_load(*args, **kwargs):
        barrier.wait(timeout=5)
        return load(*args, **kwargs)

    monkeypatch.setattr(caching.np, "load", concurrent_load)
    with ThreadPoolExecutor(max_workers=2) as pool:
        values = list(pool.map(cache.cached_pixels, keys))
    assert [int(array[0, 0, 0]) for array in values] == [1, 2]
    assert all(not array.flags.writeable for array in values)
    assert cache._bytes == sum(array.nbytes for array in cache._memory.values()) <= 256
    assert not cache._key_locks


def test_retained_reference_is_independent_and_needs_no_pixel_hash_or_encode(tmp_path, monkeypatch):
    pixels = np.full((8, 8, 4), 127, np.uint8)
    info = caching.pixel_description(pixels)
    source = tmp_path / "verified.npz"
    np.savez(source, rgba=pixels)
    reference = caching.PixelReference(info["key"], source)
    cache = caching.DecodedTextureCache(tmp_path / "cache")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("verified bytes were hashed or encoded again")

    monkeypatch.setattr(cache, "store_pixels", forbidden)
    monkeypatch.setattr(cache, "_save", forbidden)
    cache.retain_reference(reference)
    target = cache.directory / f"{info['key']}.npz"
    assert source.read_bytes() == target.read_bytes()
    target.write_bytes(b"broken")
    np.testing.assert_array_equal(reference.read(cache), pixels)
    assert not reference.read(cache).flags.writeable
