"""2026-11-13: Exercise GPU dispatch, resource lifetime and CPU failure fallback."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from mesh_segmentation_transform import gpu_clearance
from mesh_segmentation_transform import surface_clearance as clearance
from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
    _nearest_triangle_distances,
)


@pytest.fixture(autouse=True)
def enabled_gpu(monkeypatch):
    monkeypatch.delenv("BEAMXP_CLEARANCE_COMPUTE", raising=False)
    monkeypatch.setattr(clearance, "_gpu_unavailable", False)


@pytest.fixture
def device():
    try:
        gpu = gpu_clearance.GpuClearance()
    except Exception as exc:
        pytest.skip(f"OpenGL 4.3 unavailable: {exc}")
    try:
        yield gpu
    finally:
        gpu.close()


def scene(count=8193, extra_triangles=0):
    triangle = np.array([[-2., -2, 0], [2, -2, 0], [0, 2, 0]])
    triangles = np.array([triangle] + [triangle + [10 + i, 0, 0] for i in range(extra_triangles)])
    normals = np.tile([0., 0, 1], (len(triangles), 1))
    points = np.zeros((count, 3))
    points[:, 2] = np.resize([-.02, .02, .2], count)
    return points, triangles, normals


def query(points, triangles, normals, function=_nearest_triangle_distances):
    return clearance.signed_clearances(points, triangles, normals, triangles.min(axis=1),
                                       triangles.max(axis=1), .1, {}, function)


@pytest.mark.parametrize("extra", [0, 256])
def test_gpu_dispatch_preserves_signs_and_band_without_cpu_rechecks(monkeypatch, device, extra):
    points, triangles, normals = scene(16389, extra_triangles=extra)
    expected = query(points, triangles, normals)
    monkeypatch.setattr(gpu_clearance, "GpuClearance", lambda: device)
    cpu = Mock(side_effect=AssertionError("Unexpected CPU distance query"))
    with clearance.clearance_query_workers():
        actual = query(points, triangles, normals, cpu)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0, equal_nan=True)
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    np.testing.assert_array_equal(actual < 0, expected < 0)
    assert device.calls > 0
    cpu.assert_not_called()


def test_direct_gpu_path_skips_cell_sorting(monkeypatch, device):
    points, triangles, normals = scene()
    monkeypatch.setattr(gpu_clearance, "GpuClearance", lambda: device)
    monkeypatch.setattr(clearance.np, "lexsort", Mock(side_effect=AssertionError("Unexpected cell sort")))
    with clearance.clearance_query_workers():
        result = query(points, triangles, normals)
    assert (result < 0).any() and (result > 0).any() and np.isnan(result).any()


def test_gpu_rebases_coordinates_and_handles_dispatch_remainder(device):
    points, triangles, _ = scene(262151)
    points += [1000, -1000, 2000]
    triangles += [1000, -1000, 2000]
    indices = np.zeros(len(points), np.int64)
    result = device.distances(points, triangles, indices)
    np.testing.assert_allclose(result, np.abs(points[:, 2] - 2000), atol=1e-6, rtol=0)
    assert np.all(indices == 0)
    assert device.points == len(points)
    buffers = dict(device.buffers)
    device.distances(points[:10], triangles, indices[:10])
    assert device.buffers == buffers


@pytest.mark.parametrize("failure", [ImportError("missing dependency"), RuntimeError("unsupported context")])
def test_gpu_initialization_failure_uses_cpu_once_per_process(monkeypatch, failure):
    points, triangles, normals = scene()
    expected = query(points, triangles, normals)
    factory = Mock(side_effect=failure)
    monkeypatch.setattr(gpu_clearance, "GpuClearance", factory)
    for _ in range(2):
        with clearance.clearance_query_workers():
            np.testing.assert_array_equal(query(points, triangles, normals), expected)
    assert factory.call_count == 1


@pytest.mark.parametrize("extra", [0, 256])
def test_partial_dispatch_failure_retries_complete_query_on_cpu(monkeypatch, extra):
    points, triangles, normals = scene(16389, extra_triangles=extra)
    expected = query(points, triangles, normals)
    def fail(points, triangles, nearest, band=None):
        nearest[:100] = 999999
        raise RuntimeError("readback failed")
    gpu = SimpleNamespace(distances=Mock(side_effect=fail), close=Mock())
    factory = Mock(return_value=gpu)
    monkeypatch.setattr(gpu_clearance, "GpuClearance", factory)
    with clearance.clearance_query_workers():
        np.testing.assert_array_equal(query(points, triangles, normals), expected)
        np.testing.assert_array_equal(query(points, triangles, normals), expected)
    factory.assert_called_once()
    gpu.distances.assert_called_once()
    gpu.close.assert_called_once()


@pytest.mark.parametrize("mode,count", [("auto", 8191), ("cpu", 8193)])
def test_small_and_cpu_only_queries_do_not_create_gpu(monkeypatch, mode, count):
    monkeypatch.setenv("BEAMXP_CLEARANCE_COMPUTE", mode)
    factory = Mock(side_effect=AssertionError("Unneeded GPU"))
    monkeypatch.setattr(gpu_clearance, "GpuClearance", factory)
    with clearance.clearance_query_workers():
        query(*scene(count))
    factory.assert_not_called()


def test_unscoped_and_cached_queries_do_not_create_gpu(monkeypatch):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    factory = Mock(side_effect=AssertionError("Unneeded GPU"))
    monkeypatch.setattr(gpu_clearance, "GpuClearance", factory)
    cached = object()
    assert rhd.sweep_part(None, SimpleNamespace(key="mesh"), None, {"mesh": cached}) is cached
    query(*scene())
    factory.assert_not_called()


def test_nested_sweeps_share_gpu_and_release_on_cancellation(monkeypatch):
    gpu = SimpleNamespace(distances=Mock(return_value=np.zeros(8193)), close=Mock())
    factory = Mock(return_value=gpu)
    monkeypatch.setattr(gpu_clearance, "GpuClearance", factory)
    with pytest.raises(KeyboardInterrupt), clearance.clearance_query_workers():
        query(*scene())
        with clearance.clearance_query_workers():
            query(*scene())
        gpu.close.assert_not_called()
        raise KeyboardInterrupt
    factory.assert_called_once()
    gpu.close.assert_called_once()
    assert clearance._query_workers.get() is None


def test_shader_compile_failure_releases_context(monkeypatch):
    import moderngl
    context = SimpleNamespace(compute_shader=Mock(side_effect=RuntimeError("compile failed")), release=Mock())
    monkeypatch.setattr(moderngl, "create_standalone_context", lambda **kwargs: context)
    with pytest.raises(RuntimeError, match="compile failed"):
        gpu_clearance.GpuClearance()
    context.release.assert_called_once()


def test_release_failure_does_not_leak_remaining_resources_or_repeat_release():
    gpu = gpu_clearance.GpuClearance.__new__(gpu_clearance.GpuClearance)
    resources = [SimpleNamespace(release=Mock()) for _ in range(4)]
    resources[0].release.side_effect = RuntimeError("device lost")
    gpu.buffers = dict(enumerate(resources[:2]))
    gpu.shader, gpu.context = resources[2:]
    gpu.close()
    gpu.close()
    for resource in resources:
        resource.release.assert_called_once()


def test_failed_buffer_resize_does_not_retain_released_buffer():
    gpu = gpu_clearance.GpuClearance.__new__(gpu_clearance.GpuClearance)
    old = SimpleNamespace(size=256, release=Mock())
    gpu.buffers = {"points": old}
    gpu.context = SimpleNamespace(buffer=Mock(side_effect=RuntimeError("allocation failed")))
    with pytest.raises(RuntimeError, match="allocation failed"):
        gpu.buffer("points", 1024)
    old.release.assert_called_once()
    assert "points" not in gpu.buffers
