import hashlib
import os
import subprocess
import sys
from concurrent.futures import CancelledError
from pathlib import Path

import pytest

from beamxp.core import cache_management as cache
from beamxp.prepared_build import identity


@pytest.fixture
def store(tmp_path):
    return cache.CacheStore(tmp_path / "BeamXP", tmp_path / "Temp")


def project(store, name):
    return store.data_dir / "handedness_conversion_projects" / name


def write(path, size):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(b"x" * size)
    return path


def sizes(store):
    return {entry.key: entry.size_bytes for entry in store.scan()}


def test_scan_and_multiselect_clear_only_reproducible_files(store):
    ardente = project(store, "vivace_ardente")
    sandero = project(store, "dacia_sandero")
    etki = project(store, "etki")
    paths = [
        write(ardente / "context.cache", 1),
        write(ardente / "exhaust_cache" / "path.npz", 2),
        write(ardente / "blender_preview/dae_cache/mesh_cache" / "mesh.meshpkl", 4),
        write(ardente / "prepared/source_graphs" / "graph.pickle", 8),
        write(ardente / "build/texture_correction" / "layer.dds", 16),
        write(sandero / "prepared_conversion/textures" / "source.dae", 32),
        write(sandero / "build/texture_correction_workspace" / "source.dds", 64),
        write(sandero / "parts_cache.json", 128),
        write(sandero / "mesh_roles_cache.json", 256),
        write(sandero / "mesh_numbering_cache.json", 512),
        write(sandero / "variant_hands_cache.json", 1024),
    ]
    keep = [write(path, 3) for path in (
        ardente / "build" / "result.zip", ardente / "unpacked_output" / "part.jbeam",
        ardente / "backups" / "conversion.json", ardente / "conversion.json", ardente / "plates.json",
        sandero / "post_build" / "custom.dae", sandero / "blender_preview" / "custom.blend",
        store.data_dir / "plates" / "custom.json", store.temp_dir / "bx-textures-example" / "map.dds",
        store.data_dir / "cache" / "unknown" / "manual", etki / "context.cache",
        store.data_dir / "cache" / "texture_pixels" / "shared.npz",
        project(store, ".tmp") / "prepared" / "scratch",
    )]
    assert sizes(store) == {ardente.name: 31, sandero.name: 2016, etki.name: 3, cache.SHARED_KEY: 3}
    assert store.clear([ardente.name, sandero.name, ardente.name, "../etki", str(etki)]) == ()
    assert sizes(store) == {etki.name: 3, cache.SHARED_KEY: 3}
    assert all(not path.exists() for path in paths)
    assert all(path.read_bytes() == b"xxx" for path in keep)


def test_shared_only_and_missing_roots(store):
    assert store.scan() == ()
    assert store.clear(["missing", cache.SHARED_KEY]) == ()
    assert not store.data_dir.exists() and not store.temp_dir.exists()
    cache_file = write(project(store, "etki") / "context.cache", 7)
    protected = write(store.data_dir / "plates" / "custom.json", 5)
    for family in ("corrected_preview", "prepared_corrections", "recovered_shapes"):
        write(store.data_dir / "cache" / family / "asset", 9)
    assert sizes(store) == {"etki": 7, cache.SHARED_KEY: 27}
    assert store.clear([cache.SHARED_KEY]) == ()
    assert sizes(store) == {"etki": 7}
    assert protected.is_file() and cache_file.is_file()


def test_existing_temp_workspace_ids_and_interrupted_generation(store):
    sandero = project(store, "daciapack_sandero")
    sandero.mkdir(parents=True)
    artifacts = (None, "prepared_conversion/textures", "build/texture_correction",
                 "build/texture_correction/structural_mirror", "prepared_conversion/textures/structural_mirror")
    for relative in artifacts:
        source = str(sandero)
        if relative:
            source += "\0" + str((sandero / relative).resolve())
        digest = hashlib.blake2b(source.lower().encode(), digest_size=8).hexdigest()[:8]
        write(store.temp_dir / "bxw" / digest / "archive" / "texture.dds", 10)
    stage = identity(str(sandero.resolve()))[:20]
    write(store.temp_dir / "bxg" / stage / "screen.dae", 1)
    unclaimed = write(store.temp_dir / "bxw" / "aaaaaaaa" / "elsewhere", 3)
    assert sizes(store) == {sandero.name: 51}
    assert store.clear([sandero.name]) == ()
    assert store.scan() == ()
    assert unclaimed.is_file()


def test_colliding_project_hashes_stay_shared(store, monkeypatch):
    monkeypatch.setattr(cache, "texture_workspace_name", lambda *args: "aaaaaaaa")
    for name in ("one", "two"):
        project(store, name).mkdir(parents=True)
    path = write(store.temp_dir / "bxw/aaaaaaaa" / "asset.dds", 8)
    assert sizes(store) == {cache.SHARED_KEY: 8}
    assert store.clear(["one", "two"]) == ()
    assert path.is_file()
    assert store.clear([cache.SHARED_KEY]) == ()
    assert not path.exists()


def test_relative_data_dir_matches_existing_workspace_identity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = cache.CacheStore("BeamXP", tmp_path / "Temp")
    source = Path("BeamXP") / "handedness_conversion_projects" / "vehicle"
    source.mkdir(parents=True)
    artifact = source / "build/texture_correction"
    workspace = cache.texture_workspace_name(source, artifact)
    path = write(store.temp_dir / "bxw" / workspace / "source.dds", 11)
    assert sizes(store) == {"vehicle": 11}
    assert store.clear(["vehicle"]) == ()
    assert not path.exists()


def link_directory(link, target):
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_redirects_do_not_touch_the_target(store):
    root = project(store, "vehicle")
    outside = store.temp_dir / "unrelated"
    protected = write(outside / "dae_cache" / "valuable.dae", 97)
    inside = write(root / "prepared" / "mesh.cache", 3)
    link_directory(root / "blender_preview", outside)
    link_directory(root / "prepared" / "nested", outside)
    link_directory(root.parent / "alias", outside)
    assert sizes(store) == {"vehicle": 3}
    assert store.clear(["vehicle", "alias"]) == ()
    assert not inside.exists()
    assert protected.stat().st_size == 97


def test_replaced_cache_types_are_never_traversed(store):
    root = project(store, "vehicle")
    protected = write(root / "context.cache" / "manual.json", 3)
    other = write(root / "prepared", 97)
    assert sizes(store) == {}
    assert store.clear(["vehicle"]) == ()
    assert protected.is_file() and other.is_file()


def test_cancel_can_interrupt_scan_and_deletion_without_damaging_projects(store):
    root = project(store, "vehicle")
    protected = write(root / "conversion.json", 77)
    children = [write(root / "prepared" / f"{i}.pickle", 1) for i in range(9)]

    def cancel():
        raise CancelledError

    with pytest.raises(CancelledError):
        store.scan(check_cancelled=cancel)
    with pytest.raises(CancelledError):
        store.clear(["vehicle"], check_cancelled=lambda: cancel() if any(not f.exists() for f in children) else None)
    assert 0 < sizes(store)["vehicle"] < 9
    assert store.clear(["vehicle"]) == ()
    assert protected.stat().st_size == 77


def test_locked_file_reports_failure_and_independent_roots_still_clear(store, monkeypatch):
    root = project(store, "vehicle")
    locked = write(root / "context.cache", 3)
    unlocked = write(root / "prepared" / "generated", 4)
    original = Path.unlink

    def unlink(path, **kwargs):
        if path == locked:
            raise PermissionError("context.cache is in use")
        return original(path, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    assert store.clear(["vehicle"]) == ("context.cache is in use",)
    assert not unlocked.exists()
    assert sizes(store) == {"vehicle": 3}


def test_live_texture_worker_is_excluded_and_unregisters_on_exit(store):
    store.temp_dir.mkdir()
    with cache.texture_worker_directory(data_dir=store.data_dir, temp_dir=store.temp_dir) as directory:
        path = write(Path(directory) / "source.dds", 129)
        assert len(list((store.data_dir / ".texture-workers").iterdir())) == 1
        assert not sizes(store)
        assert store.clear([cache.SHARED_KEY]) == ()
        assert path.is_file()
    assert not path.exists()
    assert not list((store.data_dir / ".texture-workers").iterdir())


def abandon_texture_worker(store):
    store.temp_dir.mkdir()
    subprocess.run([sys.executable, "-c", """
import os, sys
from pathlib import Path
from beamxp.core.cache_management import texture_worker_directory
with texture_worker_directory(data_dir=sys.argv[1], temp_dir=sys.argv[2]) as directory:
    (Path(directory) / 'input').write_bytes(b'x' * 51)
    os._exit(0)
""", str(store.data_dir), str(store.temp_dir)], check=True)


def test_only_abandoned_registered_worker_storage_can_be_cleared(store):
    abandon_texture_worker(store)
    foreign_store = cache.CacheStore(store.data_dir.parent / "another-profile", store.temp_dir)
    assert not sizes(foreign_store)
    assert foreign_store.clear([cache.SHARED_KEY]) == ()
    registry = store.data_dir / ".texture-workers"
    genuine, = registry.iterdir()
    marker = "1" * 32
    foreign = write(store.temp_dir / "bx-textures-counterfeit" / "important", 99)
    write(registry / f"{foreign.parent.name}.{marker}.lock", 1)
    assert sizes(store) == {cache.SHARED_KEY: 51}
    assert store.clear(["vehicle"]) == ()
    assert sizes(store) == {cache.SHARED_KEY: 51}
    assert store.clear([cache.SHARED_KEY]) == ()
    assert not sizes(store)
    assert not genuine.exists()
    assert foreign.stat().st_size == 99


def test_parent_reclaims_its_killed_workers_lease(store, monkeypatch):
    from beamxp import texture_workers

    abandon_texture_worker(store)
    monkeypatch.setattr(cache, "USER_DATA_DIR", store.data_dir)
    monkeypatch.setattr(texture_workers.tempfile, "tempdir", str(store.temp_dir))
    directory, = store.temp_dir.iterdir()
    texture_workers.clean_texture_directories([directory])
    assert not directory.exists()
    assert not list((store.data_dir / ".texture-workers").iterdir())
