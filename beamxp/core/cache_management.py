"""Inventory and clear reproducible work owned by BeamXP."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import stat
import tempfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.constants import USER_DATA_DIR
from beamxp.core.files import safe_project_segment

SHARED_KEY = "@shared"

_PROJECT_FILES = (
    "context.cache", "parts_cache.json", "mesh_roles_cache.json",
    "mesh_numbering_cache.json", "variant_hands_cache.json",
)
_PROJECT_DIRECTORIES = (
    "prepared", "prepared_conversion", "exhaust_cache", "blender_preview/dae_cache",
    "build/texture_correction", "build/texture_correction_workspace",
)
_SHARED_DIRECTORIES = (
    "archive_materials", "corrected_preview", "correction_locks", "correction_work",
    "encoded_textures", "encoded_texture_references", "glyph_evidence",
    "mesh_seam_extents", "prepared_corrections", "preview_metadata", "recovered_shapes",
    "shape_materials", "symmetry_work", "texture_pixels",
)
_WORKER_LEASE = re.compile(r"(bx-textures-[a-z0-9_]+)\.([0-9a-f]{32})\.lock")


@dataclass(frozen=True)
class CacheEntry:
    key: str
    label: str
    size_bytes: int


def texture_workspace_name(project_dir, artifact_root=None):
    identity = str(project_dir)
    if artifact_root is not None:
        identity += "\0" + str(artifact_root.resolve())
    return hashlib.blake2b(identity.lower().encode("utf-8"), digest_size=8).hexdigest()[:8]


def _is_link(metadata):
    return stat.S_ISLNK(metadata.st_mode) or bool(
        getattr(metadata, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _safe_metadata(path, root):
    """2026-12-05: Reject redirection anywhere between the owned root and its target."""
    current = root
    try:
        metadata = current.lstat()
        for part in path.relative_to(root).parts:
            if _is_link(metadata) or not stat.S_ISDIR(metadata.st_mode):
                return None
            current = current / part
            metadata = current.lstat()
        return None if _is_link(metadata) else metadata
    except FileNotFoundError:
        return None


def _forget_lease(lease):
    with suppress(FileNotFoundError, PermissionError):
        lease.unlink()


def forget_texture_worker(directory):
    """2026-12-05: Parent cleanup can reclaim a terminated child's registration."""
    directory = Path(directory)
    registry = USER_DATA_DIR / ".texture-workers"
    if os.path.lexists(directory) or _safe_metadata(registry, USER_DATA_DIR) is None:
        return
    for lease in registry.glob(f"{directory.name}.*.lock"):
        match = _WORKER_LEASE.fullmatch(lease.name)
        metadata = _safe_metadata(lease, USER_DATA_DIR)
        if match and match[1] == directory.name and metadata and stat.S_ISREG(metadata.st_mode):
            with preparation_lock(registry, lease.stem, blocking=False, existing_only=True) as stale:
                if not stale:
                    continue
            _forget_lease(lease)


@contextmanager
def texture_worker_directory(*, data_dir=None, temp_dir=None):
    """2026-12-05: Hold a profile-owned lease for the entire life of a short texture workspace."""
    profile = Path(data_dir or USER_DATA_DIR).absolute()
    registry = profile / ".texture-workers"
    lease = None
    try:
        with ExitStack() as owner, tempfile.TemporaryDirectory(prefix="bx-textures-", dir=temp_dir) as temporary:
            directory = Path(temporary).absolute()
            nonce = uuid4().hex
            key = f"{directory.name}.{nonce}"
            try:
                registry.mkdir(mode=0o700, parents=True, exist_ok=True)
                metadata = _safe_metadata(registry, profile)
                if metadata is not None and stat.S_ISDIR(metadata.st_mode):
                    owner.enter_context(preparation_lock(registry, key))
                    lease = registry / f"{key}.lock"
                    (directory / f".beamxp-{nonce}").touch(exist_ok=False)
            except OSError:
                # 2026-12-05: A read-only profile still supports normal temporary work.
                pass
            yield temporary
    finally:
        if lease is not None and not os.path.lexists(directory):
            _forget_lease(lease)


def _visit(path, root, metadata, errors, check):
    """Return logical file bytes. Never follow links or remove special files."""
    check()
    if stat.S_ISREG(metadata.st_mode):
        if errors is not None:
            path.unlink(missing_ok=True)
        return metadata.st_size
    if not stat.S_ISDIR(metadata.st_mode):
        return 0

    if errors is not None and _safe_metadata(path, root) is None:
        return 0
    size = 0
    try:
        with os.scandir(path) as children:
            for child in children:
                try:
                    metadata = child.stat(follow_symlinks=False)
                    if not _is_link(metadata):
                        size += _visit(Path(child.path), root, metadata, errors, check)
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    if errors is None:
                        raise
                    errors.append(str(exc))
        if errors is not None:
            try:
                path.rmdir()
            except OSError as exc:
                # 2026-12-05: A link or special file deliberately left in place can keep its parent.
                if exc.errno != errno.ENOTEMPTY:
                    raise
    except FileNotFoundError:
        pass
    return size


class CacheStore:
    def __init__(self, data_dir=None, temp_dir=None):
        self._configured_data_dir = Path(data_dir or USER_DATA_DIR)
        self.data_dir = self._configured_data_dir.absolute()
        self.temp_dir = Path(temp_dir or tempfile.gettempdir()).absolute()

    def _targets(self, check):
        projects = self.data_dir / "handedness_conversion_projects"
        owners = defaultdict(list)
        for relative in _SHARED_DIRECTORIES:
            owners[SHARED_KEY].append((self.data_dir, self.data_dir / "cache" / relative, True))
        project_metadata = _safe_metadata(projects, self.data_dir)
        if project_metadata is None or not stat.S_ISDIR(project_metadata.st_mode):
            return owners
        from beamxp.prepared_build import identity

        workspaces = defaultdict(set)
        for project in projects.iterdir():
            check()
            try:
                metadata = project.lstat()
            except FileNotFoundError:
                continue
            if (_is_link(metadata) or not stat.S_ISDIR(metadata.st_mode)
                    or safe_project_segment(project.name) != project.name):
                continue
            for names, directory in ((_PROJECT_FILES, False), (_PROJECT_DIRECTORIES, True)):
                for name in names:
                    owners[project.name].append((self.data_dir, project / name, directory))
            # 2026-12-05: Recover legacy as well as current preparation and build extraction roots
            # without opening an archive or looking at other applications' temporary directories.
            artifacts = [None, project / "build/texture_correction_workspace"]
            for relative in ("build/texture_correction", "prepared_conversion/textures"):
                artifact = project / relative
                artifacts.extend((artifact, artifact / "structural_mirror"))
            project_identity = self._configured_data_dir / projects.name / project.name
            for artifact in artifacts:
                name = texture_workspace_name(project_identity, artifact)
                workspaces[self.temp_dir / "bxw" / name].add(project.name)
            name = identity(str(project.resolve()))[:20]
            workspaces[self.temp_dir / "bxg" / name].add(project.name)
        for workspace, keys in workspaces.items():
            owner = next(iter(keys)) if len(keys) == 1 else SHARED_KEY
            owners[owner].append((self.temp_dir, workspace, True))
        return owners

    @staticmethod
    def _label(key):
        return "Shared cache" if key == SHARED_KEY else key

    def _worker_bytes(self, errors, check):
        registry = self.data_dir / ".texture-workers"
        metadata = _safe_metadata(registry, self.data_dir)
        if metadata is None or not stat.S_ISDIR(metadata.st_mode):
            return 0
        size = 0
        for lease in registry.iterdir():
            check()
            match = _WORKER_LEASE.fullmatch(lease.name)
            metadata = _safe_metadata(lease, self.data_dir)
            if not match or metadata is None or not stat.S_ISREG(metadata.st_mode):
                continue
            directory = self.temp_dir / match[1]
            marker = directory / f".beamxp-{match[2]}"
            try:
                with preparation_lock(registry, lease.stem, blocking=False, existing_only=True) as stale:
                    if not stale:
                        continue
                    metadata = _safe_metadata(marker, self.temp_dir)
                    if metadata is not None and stat.S_ISREG(metadata.st_mode):
                        for child in directory.iterdir():
                            if child == marker:
                                continue
                            metadata = _safe_metadata(child, self.temp_dir)
                            if metadata is not None:
                                size += _visit(child, self.temp_dir, metadata, errors, check)
                        if errors is not None and all(p == marker for p in directory.iterdir()):
                            marker.unlink()
                            directory.rmdir()
                if errors is not None and not os.path.lexists(directory):
                    _forget_lease(lease)
            except FileNotFoundError:
                continue
            except OSError as exc:
                if errors is None:
                    raise
                errors.append(str(exc))
        return size

    def scan(self, *, check_cancelled=lambda: None, on_progress=lambda message: None):
        entries = []
        for key, targets in self._targets(check_cancelled).items():
            label = self._label(key)
            on_progress(f"Measuring {label}…")
            size = self._worker_bytes(None, check_cancelled) if key == SHARED_KEY else 0
            for root, path, directory in targets:
                check_cancelled()
                metadata = _safe_metadata(path, root)
                if metadata is not None and directory == stat.S_ISDIR(metadata.st_mode):
                    size += _visit(path, root, metadata, None, check_cancelled)
            if size:
                entries.append(CacheEntry(key, label, size))
        return tuple(sorted(entries, key=lambda item: (-item.size_bytes, item.label.casefold())))

    def clear(self, keys, *, check_cancelled=lambda: None, on_progress=lambda message: None):
        selected = set(keys)
        errors = []
        for key, targets in self._targets(check_cancelled).items():
            if key not in selected:
                continue
            on_progress(f"Clearing {self._label(key)}…")
            if key == SHARED_KEY:
                self._worker_bytes(errors, check_cancelled)
            for root, path, directory in targets:
                check_cancelled()
                try:
                    metadata = _safe_metadata(path, root)
                    if metadata is not None and directory == stat.S_ISDIR(metadata.st_mode):
                        _visit(path, root, metadata, errors, check_cancelled)
                except OSError as exc:
                    errors.append(str(exc))
        return tuple(errors)
