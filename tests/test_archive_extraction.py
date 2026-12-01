"""2026-11-09: Persistent extraction keeps exact archive precedence and content."""

import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from unittest.mock import Mock

import pytest

from beamxp.core import archive_extraction as extraction


def write_zip(path, value, extra=""):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("vehicles/car/source.dds", value)
        archive.writestr("other", extra)


def test_unchanged_member_survives_archive_rescan_and_unrelated_changes(tmp_path, monkeypatch):
    source = tmp_path / "source.zip"
    workspace = tmp_path / "workspace"
    target = workspace / "vehicles/car/source.dds"
    write_zip(source, b"original")
    extraction.extract_member(source, "vehicles/car/source.dds", target, workspace)
    stamp = extraction._stamp(target)
    write_zip(source, b"original", "unrelated update")
    extraction._members.cache_clear()
    monkeypatch.setattr(extraction.shutil, "copyfileobj", Mock(side_effect=AssertionError("re-extracted")))
    extraction.extract_member(source, "vehicles/car/source.dds", target, workspace)
    assert extraction._stamp(target) == stamp


def test_same_size_source_change_override_local_damage_and_legacy_file_refresh(tmp_path):
    source, override = tmp_path / "source.zip", tmp_path / "override.zip"
    workspace = tmp_path / "workspace"
    target = workspace / "vehicles/car/source.dds"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"legacy!!")
    for archive, data in [(source, b"original"), (source, b"modified"), (override, b"override")]:
        write_zip(archive, data)
        extraction.extract_member(archive, "vehicles/car/source.dds", target, workspace)
        assert target.read_bytes() == data
    target.write_bytes(b"tampered")
    extraction.extract_member(override, "vehicles/car/source.dds", target, workspace)
    assert target.read_bytes() == b"override"


def test_interrupted_extraction_preserves_old_file_and_recovers(tmp_path, monkeypatch):
    source, workspace = tmp_path / "source.zip", tmp_path / "workspace"
    target = workspace / "vehicles/car/source.dds"
    write_zip(source, b"original")
    extraction.extract_member(source, "vehicles/car/source.dds", target, workspace)
    write_zip(source, b"modified")
    with monkeypatch.context() as patch:
        patch.setattr(extraction.shutil, "copyfileobj", Mock(side_effect=OSError("interrupted")))
        with pytest.raises(OSError, match="interrupted"):
            extraction.extract_member(source, "vehicles/car/source.dds", target, workspace)
    assert target.read_bytes() == b"original"
    assert not list(workspace.rglob("*.pending"))
    extraction.extract_member(source, "vehicles/car/source.dds", target, workspace)
    assert target.read_bytes() == b"modified"


def test_concurrent_extractors_publish_one_complete_copy(tmp_path, monkeypatch):
    source, workspace = tmp_path / "source.zip", tmp_path / "workspace"
    target = workspace / "vehicles/car/source.dds"
    write_zip(source, b"original")
    copy = Mock(wraps=extraction.shutil.copyfileobj)
    monkeypatch.setattr(extraction.shutil, "copyfileobj", copy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: extraction.extract_member(
            source, "vehicles/car/source.dds", target, workspace), range(2)))
    assert results == [target, target]
    assert target.read_bytes() == b"original"
    assert copy.call_count == 1


def test_extraction_rejects_paths_outside_workspace(tmp_path):
    with pytest.raises(ValueError):
        extraction.extract_member(tmp_path / "source.zip", "../outside", tmp_path / "outside", tmp_path / "workspace")


def test_material_batch_reuses_current_zip_and_releases_readers_on_cancel(tmp_path, monkeypatch):
    source, workspace = tmp_path / "source.zip", tmp_path / "workspace"
    write_zip(source, b"first", "second")
    opened = []
    read_directory = zipfile.ZipFile._RealGetContents

    def record_open(archive):
        opened.append(archive)
        return read_directory(archive)

    with pytest.raises(InterruptedError), closing(extraction.ArchiveReaders()) as readers:
        monkeypatch.setattr(zipfile.ZipFile, "_RealGetContents", record_open)
        for member, value in [("vehicles/car/source.dds", b"first"), ("other", b"second")]:
            path = extraction.extract_member(source, member, workspace / member, workspace, readers=readers)
            assert path.read_bytes() == value
        assert len(opened) == 1
        write_zip(source, b"replacement")
        member = "vehicles/car/source.dds"
        path = extraction.extract_member(source, member, workspace / member, workspace, readers=readers)
        assert path.read_bytes() == b"replacement"
        raise InterruptedError
    assert all(archive.fp is None for archive in opened)


def test_source_is_checked_after_waiting_for_another_extractor(tmp_path, monkeypatch):
    source, workspace = tmp_path / "source.zip", tmp_path / "workspace"
    target = workspace / "vehicles/car/source.dds"
    write_zip(source, b"original")
    extraction.extract_member(source, "vehicles/car/source.dds", target, workspace)
    lock = extraction.preparation_lock

    @contextmanager
    def updated_while_waiting(*args, **kwargs):
        with lock(*args, **kwargs) as acquired:
            write_zip(source, b"modified")
            yield acquired

    monkeypatch.setattr(extraction, "preparation_lock", updated_while_waiting)
    extraction.extract_member(source, "vehicles/car/source.dds", target, workspace)
    assert target.read_bytes() == b"modified"
