"""2026-10-27: Live corrections from the production exporter, without DDS encoding."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
import tempfile
import zipfile
from concurrent.futures import CancelledError
from dataclasses import asdict
from pathlib import Path

import numpy as np

from beamxp.core.texture_cache import decoded_texture_cache
from beamxp.preview_materials import prepare_materials
from beamxp.texture_preparation import TextureSource, prepare_preview_textures

PREVIEW_VERSION = 7  # 2026-11-07: Shared preparation preserves authored atlas grouping order.
CACHE_BYTES = 8 * 1024**3  # 2026-10-29: Retain completed config corrections.
_SOURCE_RESULT = None


def archive_identity(path, cancelled=None):
    """2026-10-27: ZIP member CRCs cover replacements with preserved dates."""
    if cancelled is not None:
        check_cancelled(cancelled)
    digest = hashlib.sha256()
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            digest.update(entry.filename.encode("utf-8") + b"\0")
            digest.update(entry.CRC.to_bytes(4, "little"))
            digest.update(entry.file_size.to_bytes(8, "little"))
    return str(Path(path).resolve()), digest.hexdigest()


def request_jobs(scene):
    """2026-10-27: Use resolved source nodes, including shared-atlas mirrors."""
    payload = scene.texture_payload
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
        forced.update(props - flex)
        jobs.append({"source": asdict(source), "forced": sorted(forced), "dependencies": sorted(dependencies),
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

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    source = TextureSource(**job["source"])
    cache = decoded_texture_cache()
    source_misses = cache.misses
    with tempfile.TemporaryDirectory(prefix="work_", dir=destination) as temporary:
        workspace = Path(temporary)
        archive = rhd.scan_vehicle_archive(Path(source.source_zip), workspace / "source", assets,
                                           include_surface_materials=True)
        loaded = rhd.load_dae(rhd.extract_archive_member(archive, source.dae_member))
        parts = _selected(loaded, source.glyph_nodes)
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
        raw_dir = workspace / "pixels"
        raw_dir.mkdir()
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
            np.savez(destination / f"{key}.npz", rgba=rgba)
            path = raw_dir / f"{len(captured)}.npy"
            np.save(path, rgba, allow_pickle=False)
            for part in scope:
                for materials_member, material_key in layers:
                    pixel_overrides[(part.key, materials_member, material_key, member)] = path

        lines = []
        config = replace(rhd.DEFAULT_RHD_CONFIG, detect_on_normal_map=True, texture_job_workers=1,
                         write_preview_png=False, write_debug_overlays=False,
                         steering_columns=tuple(job.get("steering_columns", ())))
        result = export_prepared_parts(
            archive, loaded, parts, workspace / "export", config, bake=False,
            texture_part_scope=texture_parts, force_mirrored_part_keys=forced,
            uv_flipped_materials={key: frozenset(value) for key, value in job["uv_flipped"].items()},
            pixel_sink=pixels, log=lines.append, progress=progress)
        if result.texture_failures or result.failed_parts:
            raise RuntimeError(f"Correction failed: {result.texture_failures or result.failed_parts}")
        errors = []
        material_parts = list({part.key: part for part in [*parts, *texture_parts]}.values())
        materials = prepare_materials(archive, loaded, material_parts, source, cache, lambda: None, errors,
                                      pixel_overrides=pixel_overrides)
        if errors:
            raise RuntimeError("; ".join(errors))
        geometry = []
        for index, exported in enumerate(result.report["dae_exports"]):
            part = exported["source_part"]
            name = f"{index}.dae"
            shutil.copyfile(exported["dae_path"], destination / name)
            geometry.append({"names": [part["key"], part["node_id"], part["node_name"]], "path": name,
                             "sha256": hashlib.sha256((destination / name).read_bytes()).hexdigest(),
                             "nodes": [row["node_id"] for row in exported["generated_flexbody_rows"]]})
        # 2026-10-27: Keep display pixels with the bundle so LRU eviction from
        # the shared decoded cache cannot strand an otherwise valid preview.
        for key in {material["key"] for material in materials}:
            rgba = cache.cached_pixels(key)
            if rgba is None:
                raise RuntimeError("Prepared display pixels were evicted before publication")
            np.savez(destination / f"{key}.npz", rgba=rgba)
        plans = [{key: value for key, value in texture.report.items()
                  if key.endswith(("_flips", "_regions")) or key in {"texture", "part_scope", "layer_bindings"}}
                 for texture in result.textures]
        manifest = {"version": PREVIEW_VERSION, "source": asdict(source), "materials": materials,
                    "geometry": geometry, "pixels": captured, "maps": maps, "plans": plans, "log": lines,
                    "source_pixel_misses": cache.misses - source_misses}
        (destination / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def _worker(job, assets, destination, connection):
    try:
        def progress(event):
            # 2026-10-27: Preserve phase counts for the preview's filling bar.
            connection.send(("progress", event))
        build_bundle(job, assets, destination, progress)
        connection.send(("done", None))
    except Exception as exc:
        connection.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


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
        if cache.cached_pixels(key) is None:
            with np.load(directory / f"{key}.npz", allow_pickle=False) as data:
                if cache.store_pixels(data["rgba"]) != key:
                    raise ValueError("damaged corrected texture")
    manifest["directory"] = str(directory)
    return manifest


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


def correction_bundle(job, assets, cancelled, progress=lambda _message: None):
    from beamxp.core.constants import USER_DATA_DIR
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.correction_work_cache import WORK_VERSION
    from mesh_segmentation_transform.glyph_evidence_cache import CACHE_VERSION

    defaults = asdict(rhd.DEFAULT_RHD_CONFIG)
    # 2026-11-02: Jobs without column guidance retain their existing bundles.
    defaults.pop("steering_columns", None)
    recipe = [PREVIEW_VERSION, WORK_VERSION, CACHE_VERSION, job, defaults,
              asdict(rhd.DEFAULT_CONFIG), asdict(rhd.DEFAULT_RELIEF_DETECTION_CONFIG),
              [archive_identity(path, cancelled) for path in [job["source"]["source_zip"], *assets]]]
    key = hashlib.sha256(json.dumps(recipe, sort_keys=True, default=str).encode()).hexdigest()
    root = USER_DATA_DIR / "cache" / "corrected_preview"
    root.mkdir(parents=True, exist_ok=True)
    destination = root / key
    from mesh_segmentation_transform.prepared_correction import preparation_lock

    with preparation_lock(root.parent / "correction_locks", key, lambda: check_cancelled(cancelled)):
        return _correction_bundle_locked(job, assets, cancelled, progress, root, destination)


def _correction_bundle_locked(job, assets, cancelled, progress, root, destination):
    try:
        result = _load_bundle(destination)
        destination.touch()
        return result
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        pass
    check_cancelled(cancelled)
    # 2026-10-27: Long symmetry checks run in a disposable process. A newer
    # selection can stop them promptly without waiting for a native call.
    with tempfile.TemporaryDirectory(prefix="pending_", dir=root) as temporary:
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_worker, args=(job, assets, temporary, child), daemon=True)
        process.start()
        child.close()
        completed = False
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
        # 2026-10-27: Incomplete directories never become reusable cache hits.
        if destination.exists():
            if destination.resolve().parent != root.resolve():
                raise ValueError("invalid preview cache destination")
            shutil.rmtree(destination)
        os.replace(temporary, destination)
    _prune(root, destination)
    return _load_bundle(destination)


def check_cancelled(cancelled):
    if cancelled.is_set():
        raise CancelledError()


def prepare_textured_scene(context, scene, cancelled, *, on_materials=None):
    from beamxp import hand_drive_core as core
    from beamxp.preview_appearance import resolve_appearance
    from beamxp.preview_bindings import material_override_requests
    from beamxp.preview_plates import plate_archives
    from beamxp.preview_reuse import (
        archive_stamps,
        job_signature,
        materials_available,
        ready_preview,
        remember_preview,
    )

    global _SOURCE_RESULT
    ready = ready_preview(context, scene)
    if ready is None:
        from beamxp.preview_plate_updates import update_plate_preview

        updated = update_plate_preview(context, scene, cancelled, on_materials=on_materials)
        if updated is not None:
            return updated
    correction_assets = core.texture_correction_asset_archives(context)
    assets = [*plate_archives((scene.texture_payload.get("appearance") or {}).get("plates", {})), *correction_assets]
    sources = scene.texture_sources
    stamps = archive_stamps(dict.fromkeys([*(s.source_zip for s in sources), *assets]))
    material_overrides = material_override_requests(scene.texture_payload)
    jobs = request_jobs(scene)
    preparation_end = .35 if jobs else .9

    def progress(fraction):
        if on_materials:
            on_materials({"progress_only": True, "pending": True, "errors": (), "progress_fraction": fraction})

    cache = decoded_texture_cache()
    if ready is not None:
        result = ready.prepared
    else:
        appearance = resolve_appearance(scene.texture_payload.get("appearance"), [context.source_zip, *assets],
                                        lambda: check_cancelled(cancelled)) if scene.texture_payload.get("appearance") else {}
        identity = (PREVIEW_VERSION, tuple((s.source_zip, s.dae_member, s.nodes) for s in sources),
                    tuple(archive_identity(path, cancelled) for path in dict.fromkeys([*(s.source_zip for s in sources), *assets])),
                    json.dumps(appearance, sort_keys=True), material_overrides)
    if ready is None:
        from beamxp.preview_reuse import load_source_preparation

        persisted = load_source_preparation(identity)
        if persisted is not None:
            _SOURCE_RESULT = (identity, persisted)
    if ready is None and (_SOURCE_RESULT is not None and _SOURCE_RESULT[0] == identity
            and materials_available(_SOURCE_RESULT[1]["render_materials"])):
        result = _SOURCE_RESULT[1]
    elif ready is None:
        result = prepare_preview_textures(context, sources, cancelled, asset_archives=assets,
                                          on_materials=on_materials, prepare_glyphs=False, appearance=appearance,
                                          on_progress=lambda fraction: progress(preparation_end * fraction),
                                          material_overrides=material_overrides)
        if not result["errors"]:
            _SOURCE_RESULT = (identity, result)
            from beamxp.preview_reuse import save_source_preparation

            save_source_preparation(identity, result)
    check_cancelled(cancelled)
    progress(preparation_end)
    prepared = result
    result = {**result, "pending": bool(jobs), "correction_status": "Preparing corrections" if jobs else "No texture corrections selected"}
    # 2026-10-27: Keep the current corrected GPU maps resident while an edit
    # prepares its replacement. Publishing originals here evicted every fix.
    if on_materials and ready is None:
        on_materials(result)
    bundles = []
    for job_index, job in enumerate(jobs):
        def correction_progress(event, job_index=job_index):
            if on_materials:
                event = event if isinstance(event, dict) else {"message": str(event)}
                on_materials({"progress_only": True, "pending": True, "errors": (),
                              "correction_status": event.get("message") or event.get("phase", "Preparing corrections"),
                              "correction_progress": event, "correction_job": job_index, "correction_jobs": len(jobs)})
        bundle = ready.bundles.get(job_signature(job, prepared)) if ready is not None else None
        if bundle is not None and (
                not all(cache.contains(row["key"]) for row in bundle.get("maps", ()))
                or not all((Path(bundle["directory"]) / row["path"]).is_file() for row in bundle["geometry"])):
            bundle = None
        bundles.append(bundle if bundle is not None else correction_bundle(job, correction_assets, cancelled, correction_progress))
        progress(.35 + .5 * (job_index + 1) / len(jobs))
    check_cancelled(cancelled)
    if bundles:
        from beamxp.corrected_preview_scene import apply_corrections

        corrected, materials = apply_corrections(scene, result["render_materials"], bundles)
        result = {**result, "scene": corrected, "render_materials": materials}
    result = {**result, "pending": False, "progress_fraction": .9,
              "correction_status": "Texture corrections ready" if jobs else "No texture corrections selected"}
    check_cancelled(cancelled)
    remember_preview(context, scene, stamps, prepared, result, jobs, bundles)
    return result
