"""2026-12-01: Follow fits the renderable source surfaces across trim changes and restarts."""

import os
import pickle
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from test_dae_implicit_identity import mesh_document
from test_shape_recovery import compiled_shape

from beamxp import hand_drive_core as core
from beamxp import mesh_preview, trigger_follow
from beamxp.core import shape_source


@pytest.fixture(autouse=True)
def isolated_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(shape_source, 'CACHE_DIR', tmp_path / 'recovered')
    monkeypatch.setattr(mesh_preview, '_geometry_memory_cache', {})


def context_for(tmp_path, archive, member, mesh, *, external=False):
    return SimpleNamespace(
        project_dir=tmp_path / 'project',
        source_zip=tmp_path / 'vehicle.zip' if external else archive,
        objects={mesh: SimpleNamespace(dae_source_zip=archive if external else None, dae_path=member)},
    )


@pytest.mark.parametrize('compiled', [False, True])
def test_follow_reuses_renderer_in_memory_and_across_restart(tmp_path, monkeypatch, compiled):
    source = tmp_path / 'source.zip'
    member, mesh, raw = (('vehicles/common/source.cdae', 'dashboard', compiled_shape()) if compiled else
                         ('vehicles/car/source.dae', 'accessory', mesh_document(.01)))
    with zipfile.ZipFile(source, 'w') as archive:
        archive.writestr(member, raw)

    def context():
        return context_for(tmp_path, source, member, mesh, external=compiled)

    bare = context()
    del bare.project_dir
    expected = trigger_follow.triangles_for(trigger_follow.source_geometry(core, bare, mesh), mesh)
    directory = context().project_dir / 'blender_preview' / 'dae_cache'
    extracted = core.extract_preview_dae(source, member, directory)
    rendered = mesh_preview.load_dae_geometry(extracted, directory / 'mesh_cache')
    np.testing.assert_array_equal(trigger_follow.triangles_for(rendered, mesh), expected)

    def unexpected(*args):
        pytest.fail('Follow reparsed a shape already validated and parsed by the renderer')

    monkeypatch.setattr(core, 'parse_dae', unexpected)
    monkeypatch.setattr(mesh_preview, 'parse_dae_geometry', unexpected)
    assert trigger_follow.source_geometry(core, context(), mesh) is rendered
    mesh_preview._geometry_memory_cache.clear()
    fresh = context()
    geometry = trigger_follow.source_geometry(core, fresh, mesh)
    np.testing.assert_array_equal(trigger_follow.triangles_for(geometry, mesh), expected)
    assert trigger_follow.source_geometry(core, fresh, mesh) is geometry
    assert not mesh_preview._geometry_memory_cache


def test_same_sized_archive_replacement_invalidates_fitted_and_disk_geometry(tmp_path):
    source = tmp_path / 'source.zip'
    member = 'vehicles/car/panel.dae'
    mesh = 'accessory'

    def write(path, art):
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr(member, art)

    def triangles(context):
        placement = [(mesh, 'prop', np.eye(4), '')]
        hit, = trigger_follow._placed_surfaces(core, context, placement, np.zeros(3), {mesh}, {})
        return hit[4]

    art = mesh_document(.01)
    write(source, art)
    original = source.stat()
    context = context_for(tmp_path, source, member, mesh)
    expected = triangles(context)
    replacement = tmp_path / 'replacement.zip'
    write(replacement, art.replace('20 0 0', '50 0 0'))
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    os.replace(replacement, source)
    assert source.stat().st_size == original.st_size
    assert source.stat().st_mtime_ns == original.st_mtime_ns
    actual = triangles(context)
    assert np.max(actual[..., 0]) == pytest.approx(.5)
    assert np.max(expected[..., 0]) == pytest.approx(.2)
    np.testing.assert_array_equal(triangles(context_for(tmp_path, source, member, mesh)), actual)


def test_follow_keeps_four_recent_shapes_in_lightweight_context(tmp_path, monkeypatch):
    source = tmp_path / 'source.zip'
    with zipfile.ZipFile(source, 'w') as archive:
        for i in range(5):
            archive.writestr(f'{i}.dae', mesh_document())
    context = SimpleNamespace(source_zip=source, objects={
        i: SimpleNamespace(dae_source_zip=None, dae_path=f'{i}.dae') for i in range(5)})
    reads = []
    parse = core.parse_dae

    def counted(archive, member):
        reads.append(member)
        return parse(archive, member)

    monkeypatch.setattr(core, 'parse_dae', counted)
    for mesh in (0, 1, 2, 3, 0, 4, 0, 1):
        trigger_follow.source_geometry(core, context, mesh)
    assert reads == ['0.dae', '1.dae', '2.dae', '3.dae', '4.dae', '1.dae']
    assert len(context._trigger_follow_geometry) == 4


def test_legacy_renderer_pickle_is_adopted_and_same_stamp_replacement_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / 'car.dae'
    path.write_text(mesh_document(.01), encoding='utf8')
    stat = path.stat()
    geometry = mesh_preview.parse_dae_geometry(path)
    stamp = (str(path.resolve()), stat.st_mtime_ns, stat.st_size, mesh_preview.GEOMETRY_CACHE_VERSION)
    published = tmp_path / f'car_{stat.st_size}.meshpkl'
    with published.open('wb') as handle:
        pickle.dump({'stamp': stamp, 'data': geometry}, handle)
    parser = mesh_preview.parse_dae_geometry
    reads = []

    def traced(source):
        reads.append(source)
        return parser(source)

    monkeypatch.setattr(mesh_preview, 'parse_dae_geometry', traced)
    original = mesh_preview.load_dae_geometry(path, tmp_path)
    assert not reads
    replacement = tmp_path / 'change.dae'
    replacement.write_text(mesh_document(.01).replace('20 0 0', '50 0 0'), encoding='utf8')
    # 2026-12-01: On Windows ctime reflects creation. The explicit pickle time
    # keeps this test deterministic on volumes with coarse timestamp resolution.
    os.utime(published, ns=(stat.st_atime_ns, stat.st_mtime_ns - 1_000_000_000))
    os.utime(replacement, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    os.replace(replacement, path)
    updated = mesh_preview.load_dae_geometry(path, tmp_path)
    assert reads == [path]
    assert updated is not original
    triangles = trigger_follow.triangles_for(updated, 'accessory')
    assert np.max(triangles[..., 0]) == pytest.approx(.5)


def test_parallel_cold_loads_publish_one_parse_and_leave_no_partial_pickle(tmp_path, monkeypatch):
    path = tmp_path / 'vehicle.dae'
    path.write_text(mesh_document(), encoding='utf8')
    cache_dir = tmp_path / 'mesh_cache'
    started = threading.Event()
    release = threading.Event()
    parser = mesh_preview.parse_dae_geometry
    calls = []

    def parse(path):
        calls.append(path)
        started.set()
        assert release.wait(5)
        return parser(path)

    monkeypatch.setattr(mesh_preview, 'parse_dae_geometry', parse)
    with ThreadPoolExecutor(2) as executor:
        first = executor.submit(mesh_preview.load_dae_geometry, path, cache_dir, retain=False)
        assert started.wait(5)
        second = executor.submit(mesh_preview.load_dae_geometry, path, cache_dir, retain=False)
        release.set()
        for load in (first, second):
            assert 'accessory' in load.result().nodes
    assert calls == [path]
    published, = cache_dir.glob('*.meshpkl')
    original = published.read_bytes()
    with published.open('rb') as handle:
        payload = pickle.load(handle)

    def interrupted(obj, handle, **kwargs):
        handle.write(b'incomplete')
        raise OSError('interrupted publication')

    monkeypatch.setattr(mesh_preview.pickle, 'dump', interrupted)
    mesh_preview._publish_geometry(published, payload['stamp'], payload['data'])
    assert published.read_bytes() == original
    assert not list(cache_dir.glob('*.pending'))
