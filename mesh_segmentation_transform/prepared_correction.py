"""2026-11-07: One prepared geometry/pixel result for preview and packaged builds."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import time
import zipfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.work_cache import WorkCache
from beamxp.core.xml_cache import xml_cache_digest
from mesh_segmentation_transform.glyph_evidence_cache import _digest

# 2026-11-18: Separate-mesh adoption changes geometry, prop placement and pixels.
PREPARATION_VERSION = 11  # 2026-12-10: Rebuild glyph corrections in the surface's reading frame.


class _PreparationCache(WorkCache):
    def prune(self, keep):
        # 2026-11-07: Metadata and pixel files share the locked unit eviction
        # below; the generic cache must not evict an active manifest alone.
        pass


def preparation_cache():
    from beamxp.core.constants import USER_DATA_DIR

    return _PreparationCache(USER_DATA_DIR / "cache" / "prepared_corrections", max_bytes=8 * 1024**3)


def _extracted_members(archive, check):
    # 2026-12-01: The virtual mount can contain every installed vehicle.
    # Enumerate the files that exist locally once, retaining mount order and
    # the workspace filesystem's case sensitivity when replaying the assets.
    files = set()
    for directory, _subdirectories, names in os.walk(archive.workspace):
        check()
        parent = Path(directory).relative_to(archive.workspace)
        for name in names:
            files.add(os.path.normcase((parent / name).as_posix()))
    return [member for member in archive.members if os.path.normcase(member) in files]


def preparation_key(archive, loaded, parts, config, mser_config, relief_config,
                    texture_member_scope, force_mirrored_part_keys, texture_parts, uv_flipped_materials,
                    *, geometry_scope=False, source_digest=None):
    from beamxp.core.racing_texture_sources import racing_checksums, stock_name
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.correction_work_cache import WORK_VERSION
    from mesh_segmentation_transform.glyph_evidence_cache import CACHE_VERSION

    archives = []
    for path in archive.archive_paths or (archive.path,):
        with zipfile.ZipFile(path) as source:
            entries = source.infolist()
            racing = racing_checksums(path, source=source) if any(stock_name(e.filename) for e in entries) else {}
            archives.append((str(Path(path).resolve()), racing,
                             [(entry.filename, entry.CRC, entry.file_size) for entry in entries]))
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
    prefix = (PREPARATION_VERSION, WORK_VERSION, CACHE_VERSION, archives,
                    source_digest or xml_cache_digest(loaded.tree.getroot()), loaded.unit_scale,
                    archive.materials, archive.material_switch_targets, archive.material_switch_states,
                    archive.runtime_material_aliases)
    if exclusions := getattr(archive, 'preview_skin_exclusions', None):
        # 2026-12-01: Explicit bindings can retain the same physical map on
        # a second mesh. Its per-slot evidence scope also identifies the pixels.
        prefix += (('fitted skin bindings', exclusions),)
    domains = (texture_parts, sorted(members), sorted(force_mirrored_part_keys or ()), uv_flipped_materials or {})
    detectors = (mser_config, relief_config, rhd.DEFAULT_GLYPH_LAB_CONFIG)
    key = _digest((*prefix, parts, *domains, settings, *detectors))
    if not geometry_scope:
        return key
    # 2026-11-24: Unchecked atlas neighbours contribute geometry. The ordered
    # pixel inputs and the source geometry for every possible neighbour stay exact.
    scope_settings = dict(settings)
    # 2026-11-24: mesh_adoption.propose consults the prop exception only for
    # forced children. Toggling an unmarked prop elsewhere cannot alter pixels.
    scope_settings['adoptable_prop_meshes'] = sorted(set(config.adoptable_prop_meshes) & set(force_mirrored_part_keys or ()))
    return key, _digest((*prefix, ('geometry scope v1', loaded.parts), *domains, scope_settings, *detectors))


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
    from mesh_segmentation_transform.mirror_texture_for_rhd import pixel_layer_bindings

    report = result.report
    parts = {str(row["key"]) for row in report.get("selected_parts", ())}
    return result.texture_member, tuple(sorted(parts)), pixel_layer_bindings(report)


def _geometry_images(result):
    for exported in result.report.get("dae_exports", ()):
        wiring = exported.get("export_info", {}).get("blender_texture") or {}
        yield from wiring.get("wired_materials", ())


def _pixel_cache(cache, key):
    # 2026-11-07: The containing preparation owns eviction. Individual maps
    # cannot disappear underneath its live reader or completed manifest.
    from mesh_segmentation_transform.prepared_pixels import PreparedPixelCache

    return PreparedPixelCache(cache.directory / key, max_bytes=2**63 - 1)


def _store_pixels(cache, rgba, *, descriptions=None):
    from mesh_segmentation_transform.prepared_pixels import describe

    if descriptions is None:
        key = _digest(rgba)
    else:
        key, description = describe(rgba)
    if (descriptions is None or key not in descriptions) and not cache.store(key, rgba):
        raise OSError("Could not save prepared texture pixels")
    if descriptions is not None:
        descriptions[key] = description
    return key


def _load_pixels(cache, key, *, descriptions=None):
    from mesh_segmentation_transform.prepared_pixels import describe

    rgba = cache.load(key)
    if rgba is None:
        raise ValueError("Missing or damaged prepared texture pixels")
    if descriptions is None:
        actual = _digest(rgba)
    else:
        actual, description = describe(rgba)
    if actual != key:
        raise ValueError("Missing or damaged prepared texture pixels")
    if descriptions is not None:
        descriptions[key] = description
    return rgba


def _restore_pixels(prepared, pixels, finished=(), *, references=False):
    # 2026-11-07: Migrate earlier inline records without repeating geometry or
    # detection. Subsequent loads hold only one map in memory at a time.
    changed = False
    validated = set()
    descriptions = {} if references else None
    for index, (member, scope, layers, value) in enumerate(prepared["pixels"]):
        if isinstance(value, np.ndarray):
            rgba = value
            value = _store_pixels(pixels, value, descriptions=descriptions)
            prepared["pixels"][index] = member, scope, layers, value
            changed = True
        elif value not in validated and _pixel_identity(member, scope, layers) not in finished:
            rgba = _load_pixels(pixels, value, descriptions=descriptions)
        else:
            continue
        validated.add(value)
        # 2026-11-12: Older array records remain valid; migrate their
        # container once so both readers can consume the same bytes.
        if references and not pixels.preview_readable(value) and not pixels.store(value, rgba):
            raise OSError("Could not retain prepared preview pixels")
    if references:
        changed |= prepared.get("pixel_descriptions") != descriptions
        prepared["pixel_descriptions"] = descriptions
    return changed


def _texture_stem(texture):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    stem = texture.report.get("output_stem") or rhd._texture_stem(texture.texture_member)
    if texture.report.get("part_group", 0) > 1:
        stem += f"_{texture.report['part_group']}"
    return stem


def _restore_finished(prepared, pixels, output, config, check):
    from mesh_segmentation_transform.correction_work_cache import (
        encoded_reference,
        restore_encoded_dds,
    )

    records = {_pixel_identity(member, parts, layers): key
               for member, parts, layers, key in prepared["pixels"]}
    finished = {}
    for texture in prepared["result"].textures:
        check()
        identity = _result_identity(texture)
        key = records.get(identity)
        if not isinstance(key, str):
            continue
        reference = encoded_reference(pixels.directory.name, key, identity, config)
        path = Path(output) / f"{_texture_stem(texture)}_rhd.dds"
        info = restore_encoded_dds(path, reference)
        if info is not None:
            finished[identity] = path, info
    return finished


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


def _materialize(prepared, archive, loaded, output, config, pixel_sink, log, check, pixels, prepare_only,
                 finished, *, fresh=False, pixel_reference_sink=None):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.correction_work_cache import encoded_reference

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
            identity = _result_identity(texture)
            restored = finished.get(identity)
            if restored is not None:
                texture.dds_path, info = restored
                texture.png_path = preview = None
                log(f"  reused {texture.dds_path.name}")
            elif pixel_reference_sink is not None:
                from beamxp.core.texture_cache import PixelReference

                description = prepared["pixel_descriptions"][key]
                pixel_reference_sink(texture.texture_member, parts, layers,
                                     PixelReference(description["key"], pixels.path(key)), description)
            elif pixel_sink is not None:
                rgba = _load_pixels(pixels, key)
                pixel_sink(texture.texture_member, parts, layers, rgba)
            else:
                rgba = _load_pixels(pixels, key)
                with rhd.open_cached_texture_image(source, enabled=config.enable_decoded_texture_cache) as image:
                    before = np.asarray(image.convert("RGBA"), dtype=np.uint8)
                texture.png_path, texture.dds_path, preview, info = rhd.write_corrected_texture(
                    source, rgba, np.any(rgba != before, axis=2), output, _texture_stem(texture),
                    report["layer_kind"], config, log,
                    encoded_reference=encoded_reference(pixels.directory.name, key, identity, config))
            if pixel_sink is None:
                report["encoding"] = info
                report["outputs"] = {"png": str(texture.png_path) if texture.png_path else None,
                                     "dds": str(texture.dds_path) if texture.dds_path else None,
                                     "preview": str(preview) if preview else None}
        stem = _texture_stem(texture)
        (output / f"{stem}_rhd.plan.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # 2026-11-07: These are finished surgery meshes, not a second export/sweep.
    # Rebase only scratch paths; original image references remain available to
    # Blender while the build's material manifest selects the corrected DDS.
    # 2026-11-12: A cold preparation just wrote these exact files in this
    # output/workspace. Replays must restore them; fresh work already has them.
    for name, contents in (() if fresh else prepared["geometry"]):
        check()
        (output / name).write_text(_rebase(contents, replacements), encoding="utf-8")
    for member in (() if fresh else prepared["extracted"]):
        rhd.extract_archive_member(archive, member)
    if fresh:
        pass
    elif "assets" in prepared:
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
                          prepare_only=False, check=lambda: None, pixel_reference_sink=None):
    """2026-11-07: Prepare once; preview consumes pixels and Build encodes the same result."""
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.correction_work_cache import record_types

    if pixel_reference_sink is not None and pixel_sink is None:
        raise ValueError("A prepared reference sink requires a fallback pixel sink")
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
    source_parts = {id(part) for part in getattr(loaded, 'parts', ())}
    scoped = texture_part_scope is not None and all(id(part) in source_parts for part in parts)

    source_digest = xml_cache_digest(loaded.tree.getroot())

    def revision(selected, *, geometry_scope=False, verify=False):
        return preparation_key(archive, loaded, selected, config, mser_config, relief_mser_config,
                               texture_member_scope, force_mirrored_part_keys, texture_parts, uv_flipped_materials,
                               geometry_scope=geometry_scope, source_digest=None if verify else source_digest)

    keys = revision(parts, geometry_scope=scoped)
    key, scope = keys if scoped else (keys, None)
    cache = preparation_cache()
    pixel_store = _pixel_cache(cache, key)
    check()
    with ExitStack() as locks:
        if scoped:
            siblings = WorkCache(cache.directory / 'geometry_scopes', max_bytes=8 * 1024**2)
            locks.enter_context(preparation_lock(siblings.directory, scope, check))
        locks.enter_context(preparation_lock(cache.directory, key, check))
        prepared = cache.load(key, record_types())
        derived = False
        if prepared is None and scoped:
            from mesh_segmentation_transform.prepared_geometry_edits import (
                adapt_geometry,
            )

            previous = siblings.load(scope)
            if (isinstance(previous, str) and len(previous) == 64 and previous != key
                    and all(c in '0123456789abcdef' for c in previous)
                    and locks.enter_context(preparation_lock(cache.directory, previous, check, blocking=False))):
                prior = cache.load(previous, record_types())
                if prior is not None:
                    try:
                        valid_scope = prior.get('geometry_scope') == scope
                        if 'geometry_scope' not in prior:
                            # 2026-11-24: Existing preparations retain their exact
                            # keys. Verify an older record with its own ordered parts.
                            by_key = {part.key: part for part in loaded.parts}
                            old_parts = [by_key[row['key']] for row in prior['result'].report['selected_parts']]
                            valid_scope = previous == revision(old_parts)
                        if valid_scope:
                            prepared = adapt_geometry(prior, archive, loaded, parts, texture_parts, config,
                                                      force_mirrored_part_keys, check, log, source_digest)
                    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
                        # 2026-11-24: An evicted or incomplete neighbour is a miss.
                        prepared = None
                    if prepared is not None:
                        if revision(parts, verify=True) != key:
                            raise RuntimeError("Texture sources changed during preparation")
                        derived = True
                        pixel_store = _pixel_cache(cache, previous)
        finished = {}
        if prepared is not None:
            try:
                # 2026-11-09: Stage verified finished bytes before pixel validation.
                # Eviction after this point cannot remove the build's own copy.
                # Preview/inspection still validate and consume their pixel maps.
                if not prepare_only and pixel_sink is None and not config.write_preview_png:
                    finished = _restore_finished(prepared, pixel_store, output_directory, config, check)
                if _restore_pixels(prepared, pixel_store, finished, references=pixel_reference_sink is not None) and not derived:
                    cache.store(key, prepared)
            except (OSError, ValueError):
                prepared = None
                derived = False
                pixel_store = _pixel_cache(cache, key)
                finished = {}
        reused = prepared is not None
        if prepared is None:
            pixels = []
            descriptions = {} if pixel_reference_sink is not None else None

            def capture(member, scope, layers, rgba):
                check()
                pixels.append((member, tuple(scope), tuple(layers),
                               _store_pixels(pixel_store, rgba, descriptions=descriptions)))

            result = rhd.export_parts_preview(archive, loaded, parts, Path(output_directory), config, mser_config,
                **{**kwargs, "texture_part_scope": texture_parts}, pixel_sink=capture, source_digest=source_digest)
            check()
            persistence_started = time.perf_counter()
            prepared = {"result": result, "pixels": pixels, "output": str(output_directory),
                        "workspace": str(archive.workspace),
                        "geometry": [(path.name, path.read_text(encoding="utf-8")) for path in result.dae_paths],
                        "extracted": _extracted_members(archive, check)}
            if scoped:
                prepared['geometry_scope'] = scope
            if descriptions is not None:
                prepared["pixel_descriptions"] = descriptions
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
            if revision(parts, verify=True) != key:
                raise RuntimeError("Texture sources changed during preparation")
            if not result.texture_failures and not result.failed_parts and not any(t.companions for t in result.textures):
                cache.store(key, prepared)
            log(f"  saved correction preparation in {time.perf_counter() - persistence_started:.2f}s")
        else:
            log("Reusing prepared texture geometry and corrected pixels")
            if progress:
                progress({"phase": "prepared_correction", "message": "Reusing prepared texture correction"})
        check()
        materialize_started = time.perf_counter()
        result = _materialize(prepared, archive, loaded, output_directory, config,
                              pixel_sink, log, check, pixel_store, prepare_only, finished, fresh=not reused,
                              pixel_reference_sink=pixel_reference_sink)
        if scoped and not derived and not result.failed_parts and not result.texture_failures and cache.path(key).is_file():
            siblings.store(scope, key)
        log(f"  materialized correction outputs in {time.perf_counter() - materialize_started:.2f}s")
    _prune_preparations(cache, pixel_store.directory.name)
    result.report["preparation"] = {"key": key, "reused": reused, "seconds": result.seconds}
    if derived:
        result.report["preparation"]["geometry_edit"] = True
        result.report["preparation"]["pixel_source_key"] = pixel_store.directory.name
    result.seconds = time.perf_counter() - started
    result.report["seconds"] = result.seconds
    result.report_path.write_text(json.dumps(rhd._json_safe(result.report), indent=2) + "\n", encoding="utf-8")
    return result
