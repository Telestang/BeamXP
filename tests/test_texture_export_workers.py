"""2026-11-12: Concurrent export keeps serial decisions, failures and assets."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from mesh_segmentation_transform import (
    dae_workers,
    mask_workers,
    surgery_glyphs,
    symmetry_workers,
)
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform.preview_image_cache import (
    copy_preview_image,
    preview_image_cache,
)


def test_preview_image_cache_shares_conversion_and_separates_same_names(tmp_path):
    sources = [tmp_path / "a/map.dds", tmp_path / "b/map.dds"]
    for index, source in enumerate(sources):
        source.parent.mkdir()
        source.write_bytes(bytes([index]))
    converted = []

    def convert(source, dae):
        converted.append(source)
        target = dae.parent / "map.png"
        target.write_bytes(source.read_bytes())
        return target, "DDS converted to PNG with Pillow"

    def copy(index):
        with preview_image_cache(tmp_path / "cache"):
            return copy_preview_image(sources[index % 2], tmp_path / str(index) / "part.dae", convert)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(copy, range(8)))
    assert sorted(converted) == sources
    assert [path.read_bytes() for path, _ in results] == [bytes([i % 2]) for i in range(8)]
    assert all(note == "DDS converted to PNG with Pillow" for _, note in results)


def test_failed_image_conversion_is_never_reused(tmp_path):
    source = tmp_path / "map.dds"
    source.write_bytes(b"source")
    calls = []

    def convert(_source, dae):
        calls.append(True)
        target = dae.parent / "map.png"
        target.write_bytes(b"partial" if len(calls) == 1 else b"complete")
        if len(calls) == 1:
            raise ValueError("decode failed")
        return target, "DDS converted to PNG with Pillow"

    with preview_image_cache(tmp_path / "cache"):
        with pytest.raises(ValueError, match="decode failed"):
            copy_preview_image(source, tmp_path / "out/part.dae", convert)
        image, _ = copy_preview_image(source, tmp_path / "out/part.dae", convert)
    assert image.read_bytes() == b"complete"
    assert len(calls) == 2


def test_mask_memo_computes_each_domain_once_and_jobs_overlap(monkeypatch):
    barrier = Barrier(2)
    calls, lock = [], Lock()

    def build(_loaded, _parts, symbols, *_args):
        with lock:
            calls.append(symbols)
        barrier.wait(timeout=5)
        return np.array(sorted(symbols))

    monkeypatch.setattr(rhd, "build_domain_masks", build)
    memo = mask_workers.MaskMemo()

    def item(key):
        return memo.build(key, None, [], {key}, (4, 4), None, None, None, None)

    config = replace(rhd.DEFAULT_RHD_CONFIG, texture_job_workers=2)
    results = mask_workers.ordered_map(item, ["a", "b", "a", "b"], config)
    assert len(calls) == 2
    assert results[0] is results[2]
    assert results[1] is results[3]


def test_parallel_domains_match_serial_masks_and_greedy_grouping(monkeypatch):
    parts = [SimpleNamespace(key=str(index), label=str(index), node_id=str(index), node_name=str(index))
             for index in range(3)]
    jobs = [rhd.TextureCorrectionJob(part, "panel", frozenset({"panel"}), "materials", "panel")
            for part in parts]
    uv = np.array([[.1, .1], [.3, .1], [.1, .3]])
    xyz = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]])

    def split(_loaded, part, *_args, **_kwargs):
        return [uv + float(part.key) * .3], [], [xyz]

    monkeypatch.setattr(rhd, "split_mirrored_and_rigid", split)

    def run(workers):
        memo, compatibility = mask_workers.MaskMemo(), {}
        config = replace(rhd.DEFAULT_RHD_CONFIG, texture_job_workers=workers)
        return mask_workers.ordered_map(lambda member: mask_workers.measure_domains(
            jobs, member, (32, 32), None, config, {}, memo, compatibility, None, lambda _: None),
            ["colour", "normal", "roughness"], config)

    serial, parallel = run(1), run(3)
    for (left, skipped), (right, skipped_parallel) in zip(serial, parallel, strict=True):
        assert skipped == skipped_parallel == []
        assert len(left) == len(right) == 1
        assert [p.key for p in left[0][2]] == [p.key for p in right[0][2]] == ["0", "1", "2"]
        a, b = left[0][3], right[0][3]
        for field in ("mirror", "rigid", "axis_map", "mirrored_uv", "mirrored_xyz"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
        assert a.mirrored_triangles == b.mirrored_triangles == 3


def test_mixed_pool_interleaves_work_and_retries_after_closing(tmp_path, monkeypatch):
    parts = [SimpleNamespace(key=str(i), label=str(i)) for i in range(2)]
    pending = [(i + 1, [(0, SimpleNamespace(member=str(i)))]) for i in range(2)]
    batch = SimpleNamespace(pending=list(enumerate(parts)), cache={}, source_digest=None, report=Mock())
    context = {"loaded": SimpleNamespace(path=tmp_path / "source.dae"), "archive": object(),
               "config": None, "mser_config": None, "relief_mser_config": None}
    submitted, closed, merged, saved = [], [], [], []

    class Sweep(Future):
        def result(self, *args, **kwargs):
            assert saved == [1, 2]
            return super().result(*args, **kwargs)

    class Pool:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            closed.append(True)
        def submit(self, function, *args):
            submitted.append(function)
            future = Sweep() if function is symmetry_workers._sweep else Future()
            if function is symmetry_workers._sweep:
                if args[0].key == "0":
                    future.set_exception(RuntimeError("lost worker"))
                else:
                    future.set_result((args[0].key, None))
            else:
                future.set_result(([(args[0][0].member, "evidence")], None))
            return future

    def retry(_loaded, part, _config, cache):
        assert closed
        cache[part.key] = part.key

    monkeypatch.setattr(surgery_glyphs, "texture_executor", lambda *_args, **kwargs: Pool())
    monkeypatch.setattr(rhd, "sweep_part", retry)
    surgery_glyphs._mixed_detection(batch, pending, context, tmp_path, 2,
                                    merged.extend, lambda index, values: saved.append(index), lambda _: None)
    assert submitted == [symmetry_workers._sweep, surgery_glyphs._detect_group_worker] * 2
    assert batch.cache == {"0": "0", "1": "1"}
    assert merged == [("0", "evidence"), ("1", "evidence")]


def test_dae_retries_and_duplicate_names_publish_in_original_order(tmp_path, monkeypatch):
    parts = [SimpleNamespace(key=str(i), label=str(i), node_name="same") for i in range(4)]
    config = replace(rhd.DEFAULT_RHD_CONFIG, texture_job_workers=2)
    output = tmp_path / "output"
    output.mkdir()
    closed = []

    def exported(loaded, sweep, target, **kwargs):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(sweep)
        (target.parent / "atlas.png").write_text(sweep)
        return {"output_texture": str(target.parent / "atlas.png")}

    class Pool:
        def __enter__(self):
            return self
        def __exit__(self, *_):
            closed.append(True)
        def submit(self, function, index, part, target, colours, aliases):
            future = Future()
            if index == 0:
                future.set_exception(RuntimeError("lost worker"))
            else:
                future.set_result((exported(None, part.key, target), 0.))
            return future

    def retry(*args, **kwargs):
        assert closed
        if args[1] == "3":
            raise ValueError("invalid material")
        return exported(*args, **kwargs)

    monkeypatch.setattr(dae_workers, "texture_executor", lambda *_args, **_kwargs: Pool())
    monkeypatch.setattr(rhd, "sweep_part", lambda _loaded, part, *_: part.key)
    monkeypatch.setattr(rhd, "_part_preview_base_colours", lambda *_: {})
    monkeypatch.setattr(rhd, "export_transformed_part_dae", retry)
    events = []
    # 2026-11-12: One permanent failure must retain its error while peers
    # publish successfully and the completion count includes the skipped part.
    original_submit = Pool.submit
    def submit(pool, function, index, *args):
        if index == 3:
            future = Future()
            future.set_exception(ValueError("invalid material"))
            return future
        return original_submit(pool, function, index, *args)
    monkeypatch.setattr(Pool, "submit", submit)
    results = dae_workers.export_daes(None, None, parts, config, {}, output, {}, set(), lambda _: None, events.append)
    assert [results[i][0].name for i in range(3)] == ["same_rhd.dae", "same_2_rhd.dae", "same_3_rhd.dae"]
    assert [(output / results[i][0].name).read_text() for i in range(3)] == ["0", "1", "2"]
    assert (output / "atlas.png").read_text() == "2"
    assert all(results[i][1]["output_texture"] == str(output / "atlas.png") for i in range(3))
    assert isinstance(results[3][2], ValueError)
    assert events[-1]["failed"] and events[-1]["current"] == events[-1]["total"] == 4
