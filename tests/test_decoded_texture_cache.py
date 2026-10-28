"""2026-10-26: Exact decoded pixels, invalidation, isolation and disk recovery."""

import os
import struct
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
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
