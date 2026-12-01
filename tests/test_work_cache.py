"""2026-11-07: Compact shared graphs remain typed, safe and atomically persisted."""

import json
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from beamxp.core import work_cache
from beamxp.core.work_cache import WorkCache

KEY = "a" * 64


@dataclass(frozen=True)
class Descriptor:
    pixels: np.ndarray
    layers: list


def write_manifest(cache, manifest, **arrays):
    cache.directory.mkdir(parents=True, exist_ok=True)
    np.savez(cache.path(KEY), manifest=np.frombuffer(json.dumps(manifest).encode(), np.uint8), **arrays)


def test_shared_graph_roundtrip_preserves_identity_and_types(tmp_path):
    cache = WorkCache(tmp_path)
    pixels = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    layer = {"path": Path("maps/colour.dds"), "opacity": .5}
    layers = [layer, layer]
    descriptor = Descriptor(pixels, layers)
    value = {"first": descriptor, "again": descriptor, "pixels": pixels,
             "layers": layers, "tuple": (layer, pixels), "set": {3, 1},
             "frozen": frozenset((4, 2)), "scalar": np.int32(7)}
    assert cache.store(KEY, value)
    restored = cache.load(KEY, classes=(Descriptor,))
    assert restored["first"] is restored["again"]
    assert restored["first"].pixels is restored["pixels"]
    assert restored["first"].layers is restored["layers"]
    assert restored["layers"][0] is restored["layers"][1] is restored["tuple"][0]
    assert restored["tuple"][1] is restored["pixels"]
    assert isinstance(restored["tuple"], tuple)
    assert type(restored["set"]) is set and restored["set"] == {1, 3}
    assert type(restored["frozen"]) is frozenset and restored["frozen"] == frozenset((2, 4))
    assert restored["layers"][0]["path"] == Path("maps/colour.dds")
    assert restored["scalar"] == 7
    np.testing.assert_array_equal(restored["pixels"], pixels)
    assert restored["pixels"].dtype == pixels.dtype
    with np.load(cache.path(KEY), allow_pickle=False) as stored:
        assert set(stored.files) == {"manifest", "a0"}


def test_corrupted_compressed_array_is_a_cache_miss(tmp_path):
    cache = WorkCache(tmp_path)
    assert cache.store(KEY, np.zeros((40, 40), dtype=np.uint16), compressed=True)
    path = cache.path(KEY)
    with zipfile.ZipFile(path) as archive:
        header = archive.getinfo("a0.npy").header_offset
    data = bytearray(path.read_bytes())
    name_length, extra_length = struct.unpack_from("<HH", data, header + 26)
    data[header + 30 + name_length + extra_length] = 0xff
    path.write_bytes(data)
    assert cache.load(KEY) is None


def test_equal_independent_objects_stay_independent(tmp_path):
    cache = WorkCache(tmp_path)
    first = Descriptor(np.zeros((3, 2)), [{"value": [1, 2]}])
    second = Descriptor(np.zeros((3, 2)), [{"value": [1, 2]}])
    assert cache.store(KEY, [first, second])
    restored = cache.load(KEY, classes=(Descriptor,))
    assert restored[0] is not restored[1]
    assert restored[0].pixels is not restored[1].pixels
    assert restored[0].layers is not restored[1].layers
    assert restored[0].layers[0] is not restored[1].layers[0]
    restored[0].layers[0]["value"].append(3)
    assert restored[1].layers[0]["value"] == [1, 2]
    restored[0].pixels[0, 0] = 5
    assert restored[1].pixels[0, 0] == 0


def test_string_dictionary_order_and_arbitrary_keys_roundtrip(tmp_path):
    cache = WorkCache(tmp_path)
    value = {"z": {"second": 2, "first": 1}, "a": {(1, 2): "tuple", 7: "integer", "text": "string"}}
    assert cache.store(KEY, value)
    restored = cache.load(KEY)
    assert restored == value
    assert list(restored) == ["z", "a"]
    assert list(restored["z"]) == ["second", "first"]
    assert list(restored["a"]) == [(1, 2), 7, "text"]
    with np.load(cache.path(KEY), allow_pickle=False) as stored:
        manifest = json.loads(stored["manifest"].tobytes())
    assert manifest["kind"] == "strdict"
    assert manifest["value"]["a"]["kind"] == "dict"


def test_old_record_format_remains_readable(tmp_path):
    cache = WorkCache(tmp_path)
    write_manifest(cache, {"kind": "dict", "value": [
        ["descriptor", {"kind": "record", "class": "Descriptor", "value": {
            "pixels": {"kind": "array", "value": "a0"},
            "layers": {"kind": "list", "value": [{"kind": "path", "value": "map.dds"}]}}}],
        ["tuple", {"kind": "tuple", "value": [1, 2]}],
    ]}, a0=np.array([3, 4], np.int16))
    result = cache.load(KEY, classes=(Descriptor,))
    assert isinstance(result["descriptor"], Descriptor)
    assert result["descriptor"].layers == [Path("map.dds")]
    np.testing.assert_array_equal(result["descriptor"].pixels, [3, 4])
    assert result["tuple"] == (1, 2)
    assert cache.load(KEY) is None


@pytest.mark.parametrize("manifest", [
    {"kind": "ref", "value": 9},
    {"kind": "ref", "value": True},
    {"kind": "ref", "value": -1},
    {"kind": "ref", "value": 0, "id": 0},
    {"kind": "list", "id": 0, "value": [{"kind": "ref", "value": 0}]},
    {"kind": "list", "id": 0, "value": [{"kind": "list", "id": 0, "value": []}]},
    {"kind": "list", "id": "0", "value": []},
    {"kind": "array", "id": 0, "value": "missing"},
    {"kind": "strdict", "value": []},
    {"kind": "record", "class": "Descriptor", "value": []},
])
def test_corrupted_references_are_cache_misses(tmp_path, manifest):
    cache = WorkCache(tmp_path)
    write_manifest(cache, manifest)
    assert cache.load(KEY) is None


def test_failed_atomic_replace_preserves_previous_record_and_cleans_temporary(tmp_path, monkeypatch):
    cache = WorkCache(tmp_path)
    assert cache.store(KEY, {"before": [1, 2]})
    previous = cache.path(KEY).read_bytes()

    def failed_replace(source, destination):
        assert Path(source).parent == tmp_path
        assert Path(destination) == cache.path(KEY)
        raise OSError("injected atomic replace failure")

    monkeypatch.setattr(work_cache.os, "replace", failed_replace)
    assert not cache.store(KEY, {"after": [3, 4]})
    assert cache.path(KEY).read_bytes() == previous
    assert cache.load(KEY) == {"before": [1, 2]}
    assert list(tmp_path.glob("*.pending")) == []


def test_uncacheable_cycle_preserves_previous_record(tmp_path):
    cache = WorkCache(tmp_path)
    assert cache.store(KEY, {"valid": True})
    cycle = []
    cycle.append(cycle)
    assert not cache.store(KEY, cycle)
    assert cache.load(KEY) == {"valid": True}
    assert list(tmp_path.glob("*.pending")) == []
