"""2026-10-27: Live corrections from the production exporter, without DDS encoding."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
import tempfile
import time
import zipfile
from collections import OrderedDict
from concurrent.futures import CancelledError
from dataclasses import asdict
from functools import cache as memoize
from pathlib import Path
from threading import Lock

import numpy as np

from beamxp.core.texture_cache import (
    PixelReference,
    decoded_texture_cache,
    retain_pixel_file,
)
from beamxp.preview_material_cache import MATERIAL_VERSION
from beamxp.preview_materials import prepare_materials
from beamxp.texture_preparation import TextureSource, prepare_preview_textures

PREVIEW_VERSION = 12  # 2026-12-01: Resolve control placement with JBeam declarations.
CACHE_BYTES = 8 * 1024**3  # 2026-10-29: Retain completed config corrections.
_SOURCE_RESULT = None
_VALIDATED_BUNDLES = OrderedDict()
_BUNDLE_CACHE_LOCK = Lock()


def archive_identity(path, cancelled=None):
    """2026-10-27: ZIP member CRCs cover replacements with preserved dates."""
    from beamxp.core.racing_texture_sources import racing_checksums, stock_name

    if cancelled is not None:
        check_cancelled(cancelled)
    digest = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        racing = None
        for entry in archive.infolist():
            digest.update(entry.filename.encode("utf-8") + b"\0")
            digest.update(entry.CRC.to_bytes(4, "little"))
            digest.update(entry.file_size.to_bytes(8, "little"))
            if stock_name(entry.filename):
                if racing is None:
                    racing = racing_checksums(path, source=archive)
                digest.update(racing[entry.filename].encode("ascii"))
    return str(Path(path).resolve()), digest.hexdigest()


def request_jobs(scene):
    """2026-10-27: Use resolved source nodes, including shared-atlas mirrors."""
    from beamxp.preview_appearance import fitted_skin_suffixes

    jobs = _scene_jobs(scene)
    appearance = scene.texture_payload.get('appearance') or {}
    if 'skins' in appearance:
        # 2026-12-01: Only the converted surface receives corrected pixels.
        # Stock keeps its own material even when its fitted skin differs.
        skins = fitted_skin_suffixes(appearance['skins'])
        jobs = [{**job, 'preview_skins': skins} for job in jobs]
    return jobs


def _scene_jobs(scene):
    payload = scene.texture_payload
    if 'texture_correction_jobs' in payload:
        jobs = payload['texture_correction_jobs']
        if not jobs:
            return []
        if "instances" in payload:
            from beamxp import hand_drive_core as core
            from beamxp.texture_preparation import sources_from_payload
            # 2026-12-01: A stock comparison or factory opposite-hand panel can
            # reference an entire atlas used by generated meshes on other trims.
            # Only a fitted reflected row can consume its correction bundle.
            sources = sources_from_payload({
                "dae_files": payload["dae_files"],
                "instances": (row for row in payload["instances"] if row.get("view") != "stock"
                              and row.get("mode") in core.TEXTURE_CORRECTION_MODES),
            })
        else:
            sources = scene.texture_sources
        visible = {(s.source_zip, s.dae_member): set(s.nodes) for s in sources}
        return [job for job in jobs
                if set(job['source']['nodes']).intersection(
                    visible.get((job['source']['source_zip'], job['source']['dae_member']), ()))]
    jobs = []
    for source in scene.texture_sources:
        if not source.glyph_nodes:
            continue
        forced, dependencies, props, flex = set(), set(), set(), set()
        for instance in payload.get("instances", ()):
            if instance.get("view") == "stock":
                continue
            entry = payload["dae_files"][instance["dae"]]
            if (str(entry.get("zip")), str(entry.get("dae_path"))) != (source.source_zip, source.dae_member):
                continue
            names = set(instance.get("node_names") or (instance.get("node"),)) - {None, ""}
            mode = instance.get("mode")
            if mode == "mirror":
                dependencies.update(names)
            if mode == "mirrorStructural":
                forced.update(names)
            if mode == "mirror":
                (props if instance.get("kind") == "prop" else flex).update(names)
        adoptable_props = props - flex - forced
        forced.update(props - flex)
        jobs.append({"source": asdict(source), "forced": sorted(forced), "dependencies": sorted(dependencies),
                     "adoptable_props": sorted(adoptable_props),
                     **({"steering_columns": payload["steering_columns"]} if payload.get("steering_columns") else {}),
                     "uv_flipped": {key: sorted(value) for key, value in scene.texture_uv_scope.items()}})
    return jobs


def _selected(loaded, names):
    names = set(names)
    return [part for part in loaded.parts if names.intersection((part.key, part.node_id, part.node_name))]


def build_bundle(job, assets, destination, progress=lambda _event: None):
    """2026-10-27: A private process owns extraction, surgery and corrected pixels."""
    from dataclasses import replace

    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.prepared_correction import export_prepared_parts

    if 'build' in job:
        from beamxp.build_correction_preview import (
            build_bundle as build_prepared_bundle,
        )
        return build_prepared_bundle(job, assets, destination, progress)

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    source = TextureSource(**job["source"])
    cache = decoded_texture_cache()
    source_misses = cache.misses
    with tempfile.TemporaryDirectory(prefix="work_", dir=destination) as temporary:
        workspace = Path(temporary)
        archive = rhd.scan_vehicle_archive(Path(source.source_zip), workspace / "source", assets,
                                           include_surface_materials=True)
        loaded = rhd.load_dae(rhd.extract_archive_member(archive, source.dae_member, private_shape=True))
        parts = _selected(loaded, source.glyph_nodes)
        if 'preview_skins' in job:
            from mesh_segmentation_transform.preview_skin_materials import (
                fitted_skin_archive,
            )
            archive = fitted_skin_archive(archive, loaded, _selected(loaded, source.nodes), job['preview_skins'])
        texture_parts = list(parts)
        members = set(rhd.texture_bindings_for_parts(archive, loaded, parts))
        selected_keys = {part.key for part in parts}
        forced = {part.key for part in _selected(loaded, job["forced"])}
        # 2026-10-27: Match export_texture_correction_artifacts' shared-atlas
        # dependency rules. Ordinary mirror neighbours get geometry; forced
        # neighbours contribute mirrored texture domains and retain whole meshes.
        for part in _selected(loaded, job["dependencies"]):
            if part.key in selected_keys or not members.intersection(rhd.texture_bindings_for_parts(archive, loaded, [part])):
                continue
            if part.key in forced:
                texture_parts.append(part)
            else:
                parts.append(part)
            selected_keys.add(part.key)
        pixel_overrides = {}
        captured, maps = [], []
        retained_keys = set()
        visible_members = set(rhd.texture_bindings_for_parts(archive, loaded, texture_parts))

        def pixels(member, scope, layers, rgba):
            # 2026-10-28: Keep every corrected companion, including normals,
            # roughness/AO and emissive; lighting must follow the same surgery.
            captured.append({"member": member, "parts": sorted(part.key for part in scope),
                             "layers": layers, "sha256": hashlib.sha256(rgba.tobytes()).hexdigest()})
            if member not in visible_members:
                return
            key = cache.store_pixels(rgba)
            maps.append({"member": member, "parts": sorted(part.key for part in scope), "layers": layers, "key": key})
            path = destination / f"{key}.npz"
            if key not in retained_keys:
                np.savez(path, rgba=rgba)
                retained_keys.add(key)
            # 2026-11-12: Material preparation consumes the existing identity
            # and durable bundle copy, without a second raw array/hash/store.
            reference = PixelReference(key, path)
            for part in scope:
                for layer in layers:
                    pixel_overrides[(part.key, *layer, member)] = reference

        def prepared_pixels(member, scope, layers, reference, description):
            # 2026-11-12: Preparation verified these exact bytes in this
            # request. Preserve their keys and copy the existing NPZ directly.
            captured.append({"member": member, "parts": sorted(part.key for part in scope),
                             "layers": layers, "sha256": description["sha256"]})
            if member not in visible_members:
                return
            key = reference.key
            maps.append({"member": member, "parts": sorted(part.key for part in scope), "layers": layers, "key": key})
            path = destination / f"{key}.npz"
            if key not in retained_keys:
                retain_pixel_file(reference.path, path)
                cache.retain_reference(reference)
                retained_keys.add(key)
            retained = PixelReference(key, path)
            for part in scope:
                for layer in layers:
                    pixel_overrides[(part.key, *layer, member)] = retained

        lines = []
        config = replace(rhd.DEFAULT_RHD_CONFIG, detect_on_normal_map=True, texture_job_workers=0,
                         write_preview_png=False, write_debug_overlays=False,
                         adoptable_prop_meshes=tuple(p.key for p in _selected(loaded, job.get('adoptable_props', ()))),
                         steering_columns=tuple(job.get("steering_columns", ())))
        result = export_prepared_parts(
            archive, loaded, parts, workspace / "export", config, bake=False,
            texture_part_scope=texture_parts, force_mirrored_part_keys=forced,
            uv_flipped_materials={key: frozenset(value) for key, value in job["uv_flipped"].items()},
            pixel_sink=pixels, pixel_reference_sink=prepared_pixels, log=lines.append, progress=progress)
        if result.texture_failures or result.failed_parts:
            raise RuntimeError(f"Correction failed: {result.texture_failures or result.failed_parts}")
        errors = []
        material_parts = list({part.key: part for part in [*parts, *texture_parts]}.values())
        material_started = time.perf_counter()
        materials = prepare_materials(archive, loaded, material_parts, source, cache, lambda: None, errors,
                                      pixel_overrides=pixel_overrides, workers=4)
        lines.append(f"  composed preview materials in {time.perf_counter() - material_started:.2f}s")
        if errors:
            raise RuntimeError("; ".join(errors))
        geometry = []
        publication_started = time.perf_counter()
        from beamxp.trigger_follow import correction_regions
        for index, exported in enumerate(result.report["dae_exports"]):
            part = exported["source_part"]
            name = f"{index}.dae"
            shutil.copyfile(exported["dae_path"], destination / name)
            geometry.append({"names": [part["key"], part["node_id"], part["node_name"]], "path": name,
                             "sha256": hashlib.sha256((destination / name).read_bytes()).hexdigest(),
                             "nodes": [row["node_id"] for row in exported["generated_flexbody_rows"]],
                             "mesh_adoption": exported.get("mesh_adoption"),
                             "glyph_free": exported.get("glyph_free", False),
                             "follow_regions": correction_regions(exported.get('export_info', {}))})
        # 2026-10-27: Keep display pixels with the bundle so LRU eviction from
        # the shared decoded cache cannot strand an otherwise valid preview.
        for key in {material["key"] for material in materials}:
            if key in retained_keys:
                continue
            rgba = cache.cached_pixels(key)
            if rgba is None:
                raise RuntimeError("Prepared display pixels were evicted before publication")
            np.savez(destination / f"{key}.npz", rgba=rgba)
        plans = [{key: value for key, value in texture.report.items()
                  if key.endswith(("_flips", "_regions")) or key in {"texture", "part_scope", "layer_bindings", "recipe", "source_sha256"}}
                 for texture in result.textures]
        lines.append(f"  published preview geometry and pixels in {time.perf_counter() - publication_started:.2f}s")
        manifest = {"version": PREVIEW_VERSION, "source": asdict(source), "job": job, "materials": materials,
                    "geometry": geometry, "pixels": captured, "maps": maps, "plans": plans, "log": lines,
                    "source_pixel_misses": cache.misses - source_misses}
        (destination / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def _worker(job, assets, destination, connection):
    from beamxp.core.temporary_work import report_temporary_work
    from beamxp.texture_workers import remote_texture_pools

    try:
        def progress(event):
            # 2026-10-27: Preserve phase counts for the preview's filling bar.
            connection.send(("progress", event))
        # 2026-11-12: The app owns the bounded child pools, including when
        # this disposable preview process is a daemon. Layer groups retain
        # their ordered evidence/plan processing inside each worker.
        with remote_texture_pools(connection), report_temporary_work(connection):
            build_bundle(job, assets, destination, progress)
        connection.send(("done", None))
    except Exception as exc:
        connection.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


def _restore_bundle_pixels(directory, key, cache):
    if cache.cached_pixels(key) is None:
        with np.load(directory / f"{key}.npz", allow_pickle=False) as data:
            if cache.store_pixels(data["rgba"]) != key:
                raise ValueError("damaged corrected texture")


def _load_bundle(directory):
    cache = decoded_texture_cache()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != PREVIEW_VERSION:
        raise ValueError("obsolete corrected preview")
    for entry in manifest["geometry"]:
        path = directory / entry["path"]
        if path.resolve().parent != directory.resolve() or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("damaged corrected geometry")
    for key in {entry["key"] for entry in [*manifest["materials"], *manifest.get("maps", ())]}:
        _restore_bundle_pixels(directory, key, cache)
    manifest["directory"] = str(directory)
    return manifest


def _validated_bundle(directory):
    from beamxp.preview_reuse import archive_stamps

    cache = decoded_texture_cache()
    def pixel_stamp(key):
        return archive_stamps((cache.directory / f'{key}.npz',))

    # 2026-11-25: The directory key covers the complete build recipe and
    # mounted asset contents. Different trim geometry can use the same bundle.
    with _BUNDLE_CACHE_LOCK:
        known = _VALIDATED_BUNDLES.get(directory)
        if known is not None:
            _VALIDATED_BUNDLES.move_to_end(directory)
    if known is not None:
        bundle, stamps, pixels = known
        if stamps == archive_stamps(row[0] for row in stamps):
            for key, previous in pixels.items():
                current = pixel_stamp(key)
                if current != previous or (current is None and not cache.contains(key)):
                    _restore_bundle_pixels(directory, key, cache)
                    pixels[key] = pixel_stamp(key)
            return bundle
    bundle = _load_bundle(directory)
    stamps = archive_stamps([directory / 'manifest.json', *(directory / row['path'] for row in bundle['geometry'])])
    if stamps is not None:
        keys = {row['key'] for row in (*bundle['materials'], *bundle.get('maps', ()))}
        pixels = {key: pixel_stamp(key) for key in keys}
        with _BUNDLE_CACHE_LOCK:
            _VALIDATED_BUNDLES[directory] = bundle, stamps, pixels
            if len(_VALIDATED_BUNDLES) > 32:
                _VALIDATED_BUNDLES.popitem(last=False)
    return bundle


def _prune(directory, keep):
    from mesh_segmentation_transform.prepared_correction import preparation_lock

    entries = []
    for child in directory.iterdir():
        if (len(child.name) == 64 and all(char in "0123456789abcdef" for char in child.name)
                and child.is_dir() and (child / "manifest.json").is_file()):
            entries.append((child.stat().st_mtime, child, sum(p.stat().st_size for p in child.iterdir() if p.is_file())))
    total = sum(size for _date, _path, size in entries)
    for _date, path, size in sorted(entries):
        if total <= CACHE_BYTES:
            break
        # 2026-10-27: Only completed, app-owned cache children may be pruned.
        if path != keep and path.resolve().parent == directory.resolve():
            try:
                # 2026-11-07: A preview/build reader may be restoring this
                # bundle while another key finishes; skip locked records.
                with preparation_lock(directory.parent / "correction_locks", path.name, blocking=False) as acquired:
                    if acquired:
                        shutil.rmtree(path)
                        total -= size
            except OSError:
                pass


def correction_bundle(job, assets, cancelled, progress=lambda _message: None, *, identify=None):
    from beamxp.core.constants import USER_DATA_DIR
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.correction_work_cache import WORK_VERSION
    from mesh_segmentation_transform.glyph_evidence_cache import CACHE_VERSION
    from mesh_segmentation_transform.prepared_correction import PREPARATION_VERSION

    defaults = asdict(rhd.DEFAULT_RHD_CONFIG)
    # 2026-11-02: Jobs without column guidance retain their existing bundles.
    defaults.pop("steering_columns", None)
    if identify is None:
        def identify(path):
            return archive_identity(path, cancelled)
    recipe = [PREVIEW_VERSION, PREPARATION_VERSION, WORK_VERSION, CACHE_VERSION, job, defaults,
              asdict(rhd.DEFAULT_CONFIG), asdict(rhd.DEFAULT_RELIEF_DETECTION_CONFIG),
              asdict(rhd.DEFAULT_GLYPH_LAB_CONFIG),
              [identify(Path(path)) for path in [job["source"]["source_zip"], *assets]]]
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True, default=str).encode()).hexdigest()
    root = USER_DATA_DIR / "cache" / "corrected_preview"
    root.mkdir(parents=True, exist_ok=True)
    destination = root / key
    from mesh_segmentation_transform.prepared_correction import preparation_lock

    with preparation_lock(root.parent / "correction_locks", key, lambda: check_cancelled(cancelled)):
        check_cancelled(cancelled)
        return _correction_bundle_locked(job, assets, cancelled, progress, root, destination)


def _correction_bundle_locked(job, assets, cancelled, progress, root, destination):
    from beamxp.core.temporary_work import clean
    from beamxp.texture_workers import clean_texture_directories, run_texture_batch

    try:
        result = _validated_bundle(destination)
        destination.touch()
        return result
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        pass
    check_cancelled(cancelled)
    # 2026-10-27: Long symmetry checks run in a disposable process. A newer
    # selection can stop them promptly without waiting for a native call.
    with tempfile.TemporaryDirectory(prefix="pending_", dir=root) as temporary:
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_worker, args=(job, assets, temporary, child), daemon=True)
        process.start()
        child.close()
        completed = False
        texture_directories = set()
        temporary_directories = set()

        def remember_temporary(value):
            path = Path(value).resolve()
            temporary_directories.add((path, path.parent))

        def check():
            check_cancelled(cancelled)
            if not process.is_alive():
                raise RuntimeError(f"Correction worker stopped ({process.exitcode})")

        try:
            while True:
                check_cancelled(cancelled)
                try:
                    if parent.poll(.1):
                        kind, value = parent.recv()
                    elif not process.is_alive():
                        break
                    else:
                        continue
                except (EOFError, OSError):
                    break
                if kind == "error":
                    raise RuntimeError(value)
                if kind == "done":
                    completed = True
                    break
                if kind == 'temporary_directory':
                    remember_temporary(value)
                    continue
                if kind == "texture_batch":
                    if directory := value[0].get("temporary_directory"):
                        texture_directories.add(directory)
                    try:
                        run_texture_batch(value, parent, check=check, progress=progress,
                                          register_temporary=remember_temporary)
                    except CancelledError:
                        raise
                    except Exception as exc:
                        # 2026-11-12: Settle the remote futures so the existing
                        # per-group serial retry can handle a failed pool.
                        parent.send(("texture_error", str(exc)))
                    continue
                progress(value)
            process.join(timeout=3)
            check_cancelled(cancelled)
            if not completed or process.exitcode != 0:
                raise RuntimeError(f"Correction worker stopped ({process.exitcode})")
        finally:
            if process.is_alive():
                process.terminate()
                process.join(timeout=3)
            parent.close()
            process.close()
            clean_texture_directories(texture_directories)
            clean(temporary_directories)
        # 2026-10-27: Incomplete directories never become reusable cache hits.
        if destination.exists():
            if destination.resolve().parent != root.resolve():
                raise ValueError("invalid preview cache destination")
            shutil.rmtree(destination)
        os.replace(temporary, destination)
    _prune(root, destination)
    return _validated_bundle(destination)


def check_cancelled(cancelled):
    if cancelled.is_set():
        raise CancelledError()


def prepare_textured_scene(context, scene, cancelled, *, on_materials=None, on_racing_materials=None,
                           on_correction_progress=None):
    if getattr(scene, 'plate_edit', None):
        from beamxp.preview_plate_updates import prepare_plate_edit

        return prepare_plate_edit(context, scene, cancelled)
    source_only = getattr(scene, 'source_material_identity', None) is not None and getattr(scene, 'source_preview', False)
    if not source_only and scene.texture_payload.get('texture_correction_pending'):
        return {'pending': True, 'errors': (), 'correction_status': 'Preparing build corrections'}
    if error := scene.texture_payload.get('texture_correction_error'):
        raise RuntimeError(error)
    from beamxp import hand_drive_core as core
    from beamxp.preview_appearance import resolve_appearance
    from beamxp.preview_bindings import material_override_requests
    from beamxp.preview_plates import plate_archives
    from beamxp.preview_reuse import (
        archive_stamps,
        job_signature,
        load_source_preparation,
        materials_available,
        ready_preview,
        remember_preview,
        save_source_preparation,
    )

    global _SOURCE_RESULT
    ready = None if source_only else ready_preview(context, scene)
    if ready is None and not source_only:
        from beamxp.preview_plate_updates import update_plate_preview

        updated = update_plate_preview(context, scene, cancelled, on_materials=on_materials)
        if updated is not None:
            return updated
    correction_assets = core.texture_correction_asset_archives(context)
    assets = [*plate_archives((scene.texture_payload.get("appearance") or {}).get("plates", {})), *correction_assets]
    sources = scene.texture_sources
    stamps = archive_stamps(dict.fromkeys([*(s.source_zip for s in sources), *assets]))
    material_overrides = material_override_requests(scene.texture_payload)
    jobs = [] if source_only else request_jobs(scene)
    preparation_end = .35 if jobs else .9

    @memoize
    def identify(path):
        return archive_identity(path, cancelled)

    def progress(fraction):
        if on_materials:
            on_materials({"progress_only": True, "pending": True, "errors": (), "progress_fraction": fraction})

    cache = decoded_texture_cache()
    if ready is not None:
        result = ready.prepared
    else:
        appearance = resolve_appearance(scene.texture_payload.get("appearance"), [context.source_zip, *assets],
                                        lambda: check_cancelled(cancelled)) if scene.texture_payload.get("appearance") else {}
        identity = (MATERIAL_VERSION, tuple((s.source_zip, s.dae_member, s.nodes) for s in sources),
                    tuple(identify(Path(path)) for path in dict.fromkeys([*(s.source_zip for s in sources), *assets])),
                    json.dumps(appearance, sort_keys=True), material_overrides)
        racing = None
        if (on_racing_materials and getattr(scene, 'source_material_pending', None)
                and any(s.glyph_nodes for s in sources)):
            from beamxp.preview_racing import RacingPreview

            racing = RacingPreview(scene, identity, appearance, cache, lambda: check_cancelled(cancelled), on_racing_materials)
        cached = _SOURCE_RESULT
        if cached is not None and cached[0] == identity and materials_available(cached[1]["render_materials"]):
            result = cached[1]
        else:
            result = load_source_preparation(identity)
            if result is None:
                result = prepare_preview_textures(context, sources, cancelled, asset_archives=assets,
                                                  on_materials=on_materials, prepare_glyphs=False, appearance=appearance,
                                                  on_progress=lambda fraction: progress(preparation_end * fraction),
                                                  material_overrides=material_overrides, archive_identity=identify,
                                                  warm_correction_maps=False,
                                                  **({'racing_preview': racing} if racing else {}))
                racing = None
                if not result["errors"]:
                    save_source_preparation(identity, result)
            if not result["errors"]:
                _SOURCE_RESULT = (identity, result)
        if racing is not None:
            racing.from_prepared(sources, result, assets)
    check_cancelled(cancelled)
    if source_only:
        # 2026-11-24: Only the source cache is complete. A later corrected
        # scene can adopt its materials with the normal exact source key.
        return {'render_materials': result['render_materials'], 'source_material_pending': scene.source_material_pending,
                'source_material_identity': scene.source_material_identity, 'errors': result['errors']}
    progress(preparation_end)
    prepared = result
    result = {**result, "pending": bool(jobs), "correction_status": "Preparing corrections" if jobs else "No texture corrections selected"}
    # 2026-10-27: Keep the current corrected GPU maps resident while an edit
    # prepares its replacement. Publishing originals here evicted every fix.
    if on_materials and ready is None:
        on_materials(result)
    bundles = []
    for job_index, job in enumerate(jobs):
        last_phase, last_report = None, 0.

        def correction_progress(event, job_index=job_index):
            nonlocal last_phase, last_report
            publish = on_correction_progress or on_materials
            if publish:
                event = event if isinstance(event, dict) else {"message": str(event)}
                now = time.monotonic()
                phase = event.get("phase")
                # 2026-12-01: A warm group can emit per-map notifications much
                # faster than Tk can paint. Always show the next phase promptly.
                if on_correction_progress and phase == last_phase and now - last_report < .2:
                    return
                last_phase, last_report = phase, now
                publish({"progress_only": True, "pending": True, "errors": (),
                         "correction_status": event.get("message") or phase or "Preparing corrections",
                         "correction_progress": event, "correction_job": job_index, "correction_jobs": len(jobs)})

        correction_progress({"phase": "prepare_bundle", "message": "Checking cached texture corrections"})
        bundle = ready.bundles.get(job_signature(job, prepared)) if ready is not None else None
        if bundle is None and ready is not None:
            from beamxp.preview_texture_dependencies import reusable_bundle

            bundle = reusable_bundle(job, ready.bundles.values())
        if bundle is not None and (
                not all(cache.contains(row["key"]) for row in bundle.get("maps", ()))
                or not all((Path(bundle["directory"]) / row["path"]).is_file() for row in bundle["geometry"])):
            bundle = None
        bundles.append(bundle if bundle is not None else correction_bundle(
            job, correction_assets, cancelled, correction_progress, identify=identify))
        progress(.35 + .5 * (job_index + 1) / len(jobs))
    check_cancelled(cancelled)
    # 2026-11-15: Turning the last correction off may still be displaying
    # retained pieces. Publish the raw geometry again with its source maps.
    if bundles or getattr(scene, 'corrected_geometry_meshes', ()):
        from beamxp.corrected_preview_scene import apply_corrections

        if on_correction_progress:
            on_correction_progress({"progress_only": True, "correction_progress": {
                "phase": "apply_corrections", "message": "Applying corrected preview geometry and materials"}})
        corrected, materials = apply_corrections(scene, result["render_materials"], bundles)
        result = {**result, "scene": corrected, "render_materials": materials}
    result = {**result, "pending": False, "progress_fraction": .9,
              "correction_status": "Texture corrections ready" if jobs else "No texture corrections selected"}
    check_cancelled(cancelled)
    remember_preview(context, scene, stamps, prepared, result, jobs, bundles)
    return result
