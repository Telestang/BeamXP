"""2026-11-07: One prepared geometry/pixel result for preview and packaged builds."""

from __future__ import annotations

import dataclasses
import errno
import json
import os
import shutil
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from beamxp.core.work_cache import WorkCache
from beamxp.core.xml_cache import xml_cache_digest
from mesh_segmentation_transform.glyph_evidence_cache import _digest

PREPARATION_VERSION = 1


class _PreparationCache(WorkCache):
    def prune(self, keep):
        # 2026-11-07: Metadata and pixel files share the locked unit eviction
        # below; the generic cache must not evict an active manifest alone.
        pass


def preparation_cache():
    from beamxp.core.constants import USER_DATA_DIR

    return _PreparationCache(USER_DATA_DIR / "cache" / "prepared_corrections", max_bytes=8 * 1024**3)


@contextmanager
def preparation_lock(directory, key, check=lambda: None, *, blocking=True):
    """2026-11-07: Process death releases the lock; incomplete work is never adopted."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{key}.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        acquired = False
        try:
            while not acquired:
                check()
                stream.seek(0)
                try:
                    if os.name == "nt":
                        import msvcrt

                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                except OSError as exc:
                    if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    if not blocking:
                        yield False
                        return
                    time.sleep(.05)
            yield True
        finally:
            if acquired:
                stream.seek(0)
                if os.name == "nt":
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def preparation_key(archive, loaded, parts, config, mser_config, relief_config,
                    texture_member_scope, force_mirrored_part_keys, texture_parts, uv_flipped_materials):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.correction_work_cache import WORK_VERSION
    from mesh_segmentation_transform.glyph_evidence_cache import CACHE_VERSION

    archives = []
    for path in archive.archive_paths or (archive.path,):
        with zipfile.ZipFile(path) as source:
            archives.append((str(Path(path).resolve()),
                             [(entry.filename, entry.CRC, entry.file_size) for entry in source.infolist()]))
    # 2026-11-07: Encoding and presentation happen after preparation. Everything
    # that affects geometry or corrected pixels, including column surroundings,
    # remains an input. Resolved materials cover in-memory binding changes too.
    ignored = {"texture_job_workers", "write_preview_png", "write_debug_overlays", "bc7_profile",
               "reuse_unchanged_dds_blocks", "enable_glyph_evidence_cache", "enable_decoded_texture_cache",
               "enable_correction_work_cache"}
    settings = {field.name: getattr(config, field.name) for field in dataclasses.fields(config)
                if field.name not in ignored}
    members = set(rhd.texture_bindings_for_parts(archive, loaded, texture_parts))
    if texture_member_scope is not None:
        wanted = {member.lower() for member in texture_member_scope}
        members = {member for member in members if member.lower() in wanted}
    return _digest((PREPARATION_VERSION, WORK_VERSION, CACHE_VERSION, archives,
                    xml_cache_digest(loaded.tree.getroot()), loaded.unit_scale,
                    archive.materials, archive.material_switch_targets, archive.material_switch_states,
                    archive.runtime_material_aliases, parts, texture_parts, sorted(members),
                    sorted(force_mirrored_part_keys or ()), uv_flipped_materials or {},
                    settings, mser_config, relief_config, rhd.DEFAULT_GLYPH_LAB_CONFIG))


def _rebase(value, replacements):
    if isinstance(value, Path):
        return Path(_rebase(str(value), replacements))
    if isinstance(value, str):
        for before, after in replacements:
            value = value.replace(before, after)
        return value
    if dataclasses.is_dataclass(value):
        return dataclasses.replace(value, **{field.name: _rebase(getattr(value, field.name), replacements)
                                             for field in dataclasses.fields(value)})
    if isinstance(value, dict):
        return {_rebase(key, replacements): _rebase(item, replacements) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_rebase(item, replacements) for item in value)
    return value


def _pixel_identity(member, parts, layers):
    return member, tuple(sorted(part.key for part in parts)), tuple(sorted(tuple(layer) for layer in layers))


def _result_identity(result):
    report = result.report
    parts = {str(row["key"]) for row in report.get("selected_parts", ())}
    return result.texture_member, tuple(sorted(parts)), tuple(sorted(tuple(layer)
            for layer in report.get("material_layer_scope", ())))


def _geometry_images(result):
    for exported in result.report.get("dae_exports", ()):
        wiring = exported.get("export_info", {}).get("blender_texture") or {}
        yield from wiring.get("wired_materials", ())


def _pixel_cache(cache, key):
    # 2026-11-07: The containing preparation owns eviction. Individual maps
    # cannot disappear underneath its live reader or completed manifest.
    return WorkCache(cache.directory / key, max_bytes=2**63 - 1)


def _store_pixels(cache, rgba):
    key = _digest(rgba)
    if not cache.store(key, rgba):
        raise OSError("Could not save prepared texture pixels")
    return key


def _load_pixels(cache, key):
    rgba = cache.load(key)
    if rgba is None or _digest(rgba) != key:
        raise ValueError("Missing or damaged prepared texture pixels")
    return rgba


def _restore_pixels(prepared, pixels):
    # 2026-11-07: Migrate earlier inline records without repeating geometry or
    # detection. Subsequent loads hold only one map in memory at a time.
    changed = False
    validated = set()
    for index, (member, scope, layers, value) in enumerate(prepared["pixels"]):
        if isinstance(value, np.ndarray):
            value = _store_pixels(pixels, value)
            prepared["pixels"][index] = member, scope, layers, value
            changed = True
        elif value not in validated:
            _load_pixels(pixels, value)
        validated.add(value)
    return changed


def _prune_preparations(cache, keep):
    # 2026-11-07: Evict complete preparations as a unit, including their pixel
    # maps. A nonblocking key lock protects readers and unfinished writers.
    keys = {path.stem for path in cache.directory.glob("*.npz")}
    keys.update(path.name for path in cache.directory.iterdir() if path.is_dir())
    entries = []
    for key in keys:
        if len(key) != 64 or any(char not in "0123456789abcdef" for char in key):
            continue
        try:
            paths = [path for path in (cache.path(key), *list((cache.directory / key).glob("*.npz")))
                     if path.is_file()]
            stats = [path.stat() for path in paths]
            entries.append((max((stat.st_mtime_ns for stat in stats), default=0), key,
                            sum(stat.st_size for stat in stats)))
        except OSError:
            continue
    total = sum(size for _date, _key, size in entries)
    for _date, key, size in sorted(entries):
        if total <= cache.max_bytes:
            break
        if key == keep:
            continue
        try:
            with preparation_lock(cache.directory, key, blocking=False) as acquired:
                if acquired:
                    cache.path(key).unlink(missing_ok=True)
                    directory = cache.directory / key
                    if directory.is_dir() and directory.resolve().parent == cache.directory.resolve():
                        shutil.rmtree(directory)
                    total -= size
        except OSError:
            continue


def _materialize(prepared, archive, loaded, output, config, pixel_sink, log, check, pixels, prepare_only):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    replacements = []
    for old, new in ((prepared["output"], str(output)), (prepared["workspace"], str(archive.workspace))):
        replacements.extend(((old, new), (Path(old).as_posix(), Path(new).as_posix())))
    result = _rebase(prepared["result"], replacements)
    pixel_records = {_pixel_identity(member, parts, layers): (parts, layers, key)
                     for member, parts, layers, key in prepared["pixels"]}
    for texture in result.textures:
        check()
        report = texture.report
        source = rhd.extract_archive_member(archive, texture.texture_member)
        report["source_texture_path"] = str(source)
        record = pixel_records.get(_result_identity(texture))
        # 2026-11-07: Unchanged maps have no pixel record. A changed layer must
        # have its exact part/material record; never substitute a sibling map.
        if record is not None and not prepare_only:
            parts, layers, key = record
            rgba = _load_pixels(pixels, key)
            if pixel_sink is not None:
                pixel_sink(texture.texture_member, parts, layers, rgba)
            else:
                with rhd.open_cached_texture_image(source, enabled=config.enable_decoded_texture_cache) as image:
                    before = np.asarray(image.convert("RGBA"), dtype=np.uint8)
                stem = rhd._texture_stem(texture.texture_member)
                if report.get("part_group", 0) > 1:
                    stem += f"_{report['part_group']}"
                texture.png_path, texture.dds_path, preview, info = rhd.write_corrected_texture(
                    source, rgba, np.any(rgba != before, axis=2), output, stem,
                    report["layer_kind"], config, log)
                report["encoding"] = info
                report["outputs"] = {"png": str(texture.png_path) if texture.png_path else None,
                                     "dds": str(texture.dds_path) if texture.dds_path else None,
                                     "preview": str(preview) if preview else None}
        stem = rhd._texture_stem(texture.texture_member)
        if report.get("part_group", 0) > 1:
            stem += f"_{report['part_group']}"
        (output / f"{stem}_rhd.plan.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # 2026-11-07: These are finished surgery meshes, not a second export/sweep.
    # Rebase only scratch paths; original image references remain available to
    # Blender while the build's material manifest selects the corrected DDS.
    for name, contents in prepared["geometry"]:
        check()
        (output / name).write_text(_rebase(contents, replacements), encoding="utf-8")
    for member in prepared["extracted"]:
        rhd.extract_archive_member(archive, member)
    if "assets" in prepared:
        for relative, contents in prepared["assets"]:
            target = output / relative
            target.resolve().relative_to(output.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(contents.tobytes())
    else:
        # 2026-11-07: Early records have enough source wiring to reconstruct
        # their DAE's local inspection images without repeating mesh surgery.
        from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
            _copy_or_convert_blender_texture,
        )

        for wiring in _geometry_images(result):
            _copy_or_convert_blender_texture(Path(wiring["source_texture"]), result.dae_path)
    result.script_path = rhd.write_blender_preview(output, result.textures, log)
    result.report["source_dae"] = str(loaded.path)
    result.report["texture_jobs"] = [texture.report for texture in result.textures]
    result.report["config"]["bc7_profile"] = config.bc7_profile
    result.report["outputs"]["script_path"] = str(result.script_path) if result.script_path else None
    result.report_path = output / "rhd_preview.report.json"
    result.report_path.write_text(json.dumps(rhd._json_safe(result.report), indent=2) + "\n", encoding="utf-8")
    return result


def export_prepared_parts(archive, loaded, parts, output_directory, config, mser_config=None, *,
                          bake=False, relief_mser_config=None, log=print, progress=None,
                          texture_member_scope=None, force_mirrored_part_keys=None,
                          texture_part_scope=None, uv_flipped_materials=None, pixel_sink=None,
                          prepare_only=False, check=lambda: None):
    """2026-11-07: Prepare once; preview consumes pixels and Build encodes the same result."""
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.correction_work_cache import record_types

    mser_config = mser_config or rhd.DEFAULT_CONFIG
    relief_mser_config = relief_mser_config or rhd.DEFAULT_RELIEF_DETECTION_CONFIG
    kwargs = {"bake": bake, "relief_mser_config": relief_mser_config, "log": log, "progress": progress,
              "texture_member_scope": texture_member_scope, "force_mirrored_part_keys": force_mirrored_part_keys,
              "texture_part_scope": texture_part_scope, "uv_flipped_materials": uv_flipped_materials}
    # 2026-11-07: Interactive diagnostics require intermediate overlays/bakes;
    # their standalone exporter remains available with its original outputs.
    if bake or config.write_debug_overlays or not config.enable_correction_work_cache:
        return rhd.export_parts_preview(archive, loaded, parts, output_directory, config, mser_config,
                                        pixel_sink=(lambda *_args: None) if prepare_only else pixel_sink, **kwargs)
    started = time.perf_counter()
    # 2026-11-07: Atlas packing is greedy over the caller's part order
    # (group_shareable_jobs); reordering changes compatible material groups.
    # Preserve both ordered scopes in the work and its preparation identity.
    parts = list(parts)
    texture_parts = list(texture_part_scope if texture_part_scope is not None else parts)
    key = preparation_key(archive, loaded, parts, config, mser_config, relief_mser_config,
                          texture_member_scope, force_mirrored_part_keys, texture_parts, uv_flipped_materials)
    cache = preparation_cache()
    pixel_store = _pixel_cache(cache, key)
    check()
    with preparation_lock(cache.directory, key, check):
        prepared = cache.load(key, record_types())
        if prepared is not None:
            try:
                if _restore_pixels(prepared, pixel_store):
                    cache.store(key, prepared)
            except (OSError, ValueError):
                prepared = None
        reused = prepared is not None
        if prepared is None:
            pixels = []

            def capture(member, scope, layers, rgba):
                check()
                pixels.append((member, tuple(scope), tuple(layers), _store_pixels(pixel_store, rgba)))

            result = rhd.export_parts_preview(archive, loaded, parts, Path(output_directory), config, mser_config,
                **{**kwargs, "texture_part_scope": texture_parts}, pixel_sink=capture)
            check()
            prepared = {"result": result, "pixels": pixels, "output": str(output_directory),
                        "workspace": str(archive.workspace),
                        "geometry": [(path.name, path.read_text(encoding="utf-8")) for path in result.dae_paths],
                        "extracted": [member for member in archive.members
                                      if (archive.workspace / member).is_file()]}
            local_images = {Path(wiring["output_texture"]) for wiring in _geometry_images(result)}
            prepared["assets"] = [(str(path.resolve().relative_to(Path(output_directory).resolve())),
                                    np.frombuffer(path.read_bytes(), dtype=np.uint8))
                                   for path in sorted(local_images)]
            identities = {_pixel_identity(member, scope, layers) for member, scope, layers, _rgba in pixels}
            used = {_result_identity(texture) for texture in result.textures}
            if identities - used:
                if not result.texture_failures:
                    raise ValueError("Prepared texture pixels do not match their material/part reports")
                # 2026-11-07: A failed layer may have emitted pixels before
                # reporting its error. Preserve the exporter's partial-failure
                # report and consume only layers that actually completed.
                prepared["pixels"] = [record for record in pixels
                                      if _pixel_identity(*record[:3]) in used]
            if preparation_key(archive, loaded, parts, config, mser_config, relief_mser_config,
                               texture_member_scope, force_mirrored_part_keys, texture_parts,
                               uv_flipped_materials) != key:
                raise RuntimeError("Texture sources changed during preparation")
            if not result.texture_failures and not result.failed_parts and not any(t.companions for t in result.textures):
                cache.store(key, prepared)
        else:
            log("Reusing prepared texture geometry and corrected pixels")
            if progress:
                progress({"phase": "prepared_correction", "message": "Reusing prepared texture correction"})
        check()
        result = _materialize(prepared, archive, loaded, output_directory, config,
                              pixel_sink, log, check, pixel_store, prepare_only)
    _prune_preparations(cache, key)
    result.report["preparation"] = {"key": key, "reused": reused, "seconds": result.seconds}
    result.seconds = time.perf_counter() - started
    result.report["seconds"] = result.seconds
    result.report_path.write_text(json.dumps(rhd._json_safe(result.report), indent=2) + "\n", encoding="utf-8")
    return result
