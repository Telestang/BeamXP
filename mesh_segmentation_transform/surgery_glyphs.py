"""2026-09-20: Share one material detection between mesh surgery and correction."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from threading import Lock

import numpy as np

from beamxp.core.texture_image import open_texture_image
from mesh_segmentation_transform.glyph_evidence_cache import cache_for_context


def evidence_key(member, material, layer_scope):
    return member.lower(), material, tuple(layer_scope)


def evidence_detection(evidence, domain, config):
    """2026-09-20: Restrict saved glyph texels to the final correction domain."""
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    detection = rhd.RegionDetection(
        source="shared_surgery_detection", detected=len(evidence.regions),
        regions=list(evidence.regions),
        rotations=list(evidence.rotations) + [None] * (len(evidence.regions) - len(evidence.rotations)),
        masks=rhd._padded_masks(evidence.masks, len(evidence.regions)),
    )
    height, width = domain.shape
    detection = rhd._scale_detection_to_texture(detection, evidence.size, (width, height))
    kept = [
        index for index, (bounds, mask) in enumerate(zip(
            detection.regions, rhd._padded_masks(detection.masks, len(detection.regions))
        ))
        if glyph_overlap(bounds, mask, domain) >= config.min_region_mirror_overlap
    ]
    return replace(
        detection,
        regions=[detection.regions[i] for i in kept],
        rotations=[detection.rotations[i] for i in kept],
        masks=[detection.masks[i] for i in kept],
    )


def glyph_overlap(bounds, mask, domain, origin=(0, 0)):
    """2026-09-20: Measure glyph ink, not empty space in its fitted rectangle."""
    x, y, w, h = bounds
    ox, oy = origin
    x0, y0 = max(x, ox), max(y, oy)
    x1, y1 = min(x + w, ox + domain.shape[1]), min(y + h, oy + domain.shape[0])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    covered = domain[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    if mask is None:
        return float(np.count_nonzero(covered)) / max(w * h, 1)
    ink = np.asarray(mask, dtype=bool)
    return float(np.count_nonzero(covered & ink[y0 - y:y1 - y, x0 - x:x1 - x])) / max(
        np.count_nonzero(ink), 1
    )


def evidence_for_domain(evidence, domain, config):
    """2026-09-20: Scope donations without downsampling fine opacity evidence."""
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    native_domain = rhd._resize_bool_mask(domain, evidence.size)
    detected = evidence_detection(evidence, native_domain, config)
    return replace(evidence, regions=tuple(detected.regions),
                   rotations=tuple(detected.rotations), masks=tuple(detected.masks))


def _detect_group(tasks, output_directory, context, *, log=None):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    ledger = rhd.SharedLayerRegionLedger()
    results = []

    def detect(task, opacity_fallback):
        rhd.build_rhd_texture(
            context["archive"], context["loaded"], task.member, output_directory,
            context["config"], context["mser_config"], context["relief_mser_config"],
            part_scope=list(task.part_scope), material_scope=(task.material,),
            material_layer_scope=(task.material_layer_scope,), masks=task.masks,
            detection_session=context["session"], detection_size=task.detection_size,
            shared_layer_regions=ledger, detect_only=True, require_glyph_detection=True,
            opacity_fallback=opacity_fallback, log=lambda _line: None,
        )

    sources = [task for task in tasks if task.detect]
    completed = []
    for task in sources:
        if check := context.get("cancel_check"):
            check()
        try:
            detect(task, False)
        except Exception as exc:
            if log is None:
                raise
            # 2026-09-20: failed detection supplies no surgery evidence. The
            # ordinary correction task retains its existing retry/report path.
            log(f"  ! no surgery glyph evidence for {task.member}: {type(exc).__name__}: {exc}")
            continue
        completed.append(task)

    # 2026-10-22: opacity is a fallback for this material and exact part scope,
    # never an additional donor alongside resolved ordinary glyphs. A failed
    # ordinary check is not evidence of absence and must not enable fallback.
    if len(completed) == len(sources) and not any(e.regions for e in ledger.layers.values()):
        for task in completed:
            if check := context.get("cancel_check"):
                check()
            if not ledger.layers[task.member.lower()].opacity_sources:
                continue
            try:
                detect(task, True)
            except Exception as exc:
                if log is None:
                    raise
                ledger.layers.pop(task.member.lower(), None)
                log(f"  ! no opacity fallback evidence for {task.member}: {type(exc).__name__}: {exc}")
    for task in completed:
        if task.member.lower() not in ledger.layers:
            continue
        results.append((
            evidence_key(task.member, task.material, task.material_layer_scope),
            ledger.layers[task.member.lower()],
        ))
    return results


def _detect_group_worker(tasks, output_directory):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    rhd.TIMINGS.clear()
    results = _detect_group(tasks, output_directory, rhd._TEXTURE_WORKER)
    return results, rhd.TIMINGS.snapshot()


def _note_detection_done(group_index, report, future):
    # 2026-10-22: failed workers count only after their serial retry finishes.
    if not future.cancelled() and future.exception() is None:
        report(group_index)


def prepare_surgery_glyphs(bindings, context, output_directory, sweep_cache, log, progress=None,
                           *, qualify_surgery=True, cancel_check=None):
    """2026-09-20: Detect every source once, before choosing any rigid faces.

    Detection covers all selected uses of each material, including faces that
    geometry alone proposes to rotate. Compact evidence crosses the process
    boundary; correction never needs to recreate a worker's detector cache.
    """
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    archive, loaded, config = context["archive"], context["loaded"], context["config"]
    tasks = []
    sizes = {}
    mask_cache = {}
    for texture_index, (member, entries) in enumerate(bindings.items(), 1):
        if cancel_check is not None:
            cancel_check()
        rhd.emit_progress(
            progress, "begin", "prepare_surgery_masks",
            f"Preparing glyph detection masks for {member}",
            current=texture_index - 1, total=len(bindings),
        )
        grouped = {}
        for job in rhd.correction_jobs_for_texture(loaded, entries):
            grouped.setdefault((job.material, job.materials_member, job.material_key), []).append(job)
        for (material, materials_member, material_key), jobs in grouped.items():
            stages = {
                getattr(binding, "stage_key", "baseColorMap") for _part, binding in entries
                if rhd._normalise_material_alias(binding.dae_material) == material
                and (binding.materials_member, binding.material_key) == (materials_member, material_key)
            }
            if not rhd.stage_keys_allow_detection(stages) or not rhd.stage_keys_allow_correction(stages):
                continue
            if member not in sizes:
                try:
                    with open_texture_image(rhd.extract_archive_member(archive, member)) as image:
                        sizes[member] = image.size
                except Exception as exc:
                    log(f"  ! cannot read surgery glyph source {member}: {exc}")
                    continue
            parts = list({job.part.key: job.part for job in jobs}.values())
            symbols = set().union(*(job.symbols for job in jobs))
            key = (frozenset(symbols), sizes[member], tuple(sorted(p.key for p in parts)))
            if key not in mask_cache:
                mask_cache[key] = rhd.build_domain_masks(
                    loaded, parts, symbols, sizes[member], config, sweep_cache,
                    lambda _line: None, {p.key for p in parts},
                )
            tasks.append(rhd.TextureCorrectionTask(
                member, material, tuple(parts), mask_cache[key], 0,
                (materials_member, material_key), symbols=frozenset(symbols),
            ))
        rhd.emit_progress(
            progress, "end", "prepare_surgery_masks",
            f"Prepared glyph detection masks for {texture_index}/{len(bindings)} atlas files",
            current=texture_index, total=len(bindings),
        )
    rhd.assign_group_detection_size(tasks, sizes.get)
    groups = rhd.shared_layer_task_groups(tasks)
    workers = rhd.texture_correction_worker_count(config, len(groups))
    with rhd.timed("glyph evidence key"):
        cache, recipe = cache_for_context(context, log) if groups else (None, None)
    cache_keys = {}
    evidence = {}
    completed = set()
    completed_lock = Lock()

    def report_completed(index):
        # 2026-10-22: callbacks report completion immediately while evidence
        # stays in submission order. Keep counts and events ordered together.
        with completed_lock:
            if index in completed:
                return
            completed.add(index)
            rhd.emit_progress(
                progress, "progress", "detect_surgery_glyphs",
                f"Checked glyphs for {len(completed)}/{len(groups)} material groups",
                current=len(completed), total=len(groups), workers=workers,
            )

    def record(values, index):
        evidence.update(values)
        # 2026-10-26: A failed source is not an empty detection. Persist only
        # complete groups so retries and ordinary-first opacity rules survive.
        expected = {evidence_key(t.member, t.material, t.material_layer_scope)
                    for _, t in groups[index - 1] if t.detect}
        if cache is not None and index in cache_keys and {key for key, _ in values} == expected:
            try:
                with rhd.timed("save glyph evidence"):
                    cache.save(cache_keys[index], values)
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                log(f"  glyph evidence cache could not save group {index}: {exc}")
        report_completed(index)

    log(f"Detecting glyphs for mesh surgery and texture correction ({len(groups)} material groups)")
    rhd.emit_progress(
        progress, "begin", "detect_surgery_glyphs",
        f"Checking glyphs for {len(groups)} material groups on {workers} worker(s)",
        current=0, total=len(groups), workers=workers,
    )
    pending = []
    for index, group in enumerate(groups, 1):
        if cancel_check is not None:
            cancel_check()
        values = None
        if recipe is not None:
            try:
                with rhd.timed("glyph evidence key"):
                    key = recipe.key(tuple(t for _, t in group))
                cache_keys[index] = key
                with rhd.timed("load glyph evidence"):
                    values = cache.load(key)
                expected = {evidence_key(t.member, t.material, t.material_layer_scope)
                            for _, t in group if t.detect}
                if values is not None and {k for k, _ in values} != expected:
                    values = None
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                log(f"  glyph evidence cache unavailable for group {index}: {exc}")
        if values is None:
            pending.append((index, group))
        else:
            evidence.update(values)
            report_completed(index)
    if cache is not None:
        log(f"  glyph evidence cache: {len(groups) - len(pending)}/{len(groups)} material groups reused")
    if workers > 1 and pending:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=rhd._texture_worker_init,
            initargs=(archive, str(loaded.path), config, context["mser_config"], context["relief_mser_config"]),
        ) as pool:
            futures = [(index, pool.submit(_detect_group_worker, tuple(t for _, t in group), output_directory))
                       for index, group in pending]
            for index, future in futures:
                future.add_done_callback(partial(_note_detection_done, index, report_completed))
            failed = []
            for index, future in futures:
                try:
                    values, timings = future.result()
                except Exception as exc:
                    log(f"  ! glyph detection worker failed: {exc}; retrying in process")
                    failed.append(index)
                    continue
                rhd.TIMINGS.absorb(timings)
                record(values, index)
        # 2026-09-20: release worker GPU contexts before a serial retry.
        for index in failed:
            group = groups[index - 1]
            record(_detect_group(tuple(t for _, t in group), output_directory, context, log=log), index)
    else:
        for index, group in pending:
            if cancel_check is not None:
                cancel_check()
            record(_detect_group(tuple(t for _, t in group), output_directory, context, log=log), index)
    rhd.emit_progress(
        progress, "end", "detect_surgery_glyphs",
        f"Checked glyphs for {len(completed)}/{len(groups)} material groups",
        current=len(completed), total=len(groups), workers=workers,
    )
    # 2026-10-26: Load-time preparation records original-face evidence only.
    # The build still qualifies its own freshly analysed surgery candidates.
    if not qualify_surgery:
        return evidence
    rhd.emit_progress(
        progress, "begin", "qualify_surgery",
        "Matching detected glyphs to mesh faces", current=0, total=1,
    )
    gate_surgery_candidates(loaded, tasks, evidence, sweep_cache, config, log)
    rhd.emit_progress(
        progress, "end", "qualify_surgery",
        "Matched detected glyphs to mesh faces", current=1, total=1,
    )
    return evidence


def gate_surgery_candidates(loaded, tasks, evidence, sweep_cache, config, log):
    """2026-09-20: Require at least one glyph on a candidate before its surgery.

    The gate exists to stop frivolous stitches: a symmetric group carrying no
    glyph gains nothing from a rigid copy. Rejected faces return to the
    mirrored carrier; every existing geometric safety check stays intact.

    2026-10-22: a glyph anywhere on the candidate qualifies it, adopted
    children included. The Percheron prints its dial scales, radio button
    labels and AC legends on decal quads (``percheron_gauges_decals``) that
    the sweep adopts onto each host; requiring the glyph on the host's own
    faces rejected 24 of its 27 dashboard candidates, so those labels were
    flipped one by one in place and came out in reversed order.
    """
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    accepted = {}
    uv_cache = {}
    crop_cache = {}
    for task in tasks:
        marks = evidence.get(evidence_key(task.member, task.material, task.material_layer_scope))
        if marks is None or not marks.regions:
            continue
        symbols = task.symbols
        for part in task.part_scope:
            sweep = sweep_cache.get(part.key)
            if sweep is None:
                continue
            keep = accepted.setdefault(part.key, set())
            uv_key = (part.key, frozenset(symbols))
            if uv_key not in uv_cache:
                uv_cache[uv_key] = rhd.uv_triangles_by_source(loaded, part, symbols)
            uvs = uv_cache[uv_key]
            for candidate in sweep.candidates:
                if candidate.candidate_id in keep:
                    continue
                key = (uv_key, candidate.candidate_id, marks.size)
                if key not in crop_cache:
                    triangles = []
                    for face in candidate.faces:
                        ref = sweep.topology.source_faces[face]
                        uv = uvs.get((ref.instance_index, ref.primitive_index, ref.triangle_index))
                        if uv is not None:
                            triangles.append(uv)
                    crop_cache[key] = rhd.rasterise_uv_triangles_crop(
                        triangles, np.broadcast_to(True, (marks.size[1], marks.size[0]))
                    )
                crop = crop_cache[key]
                if crop is not None and any(
                    glyph_overlap(bounds, mask, crop.mask, crop.bounds[:2])
                    >= max(config.min_region_mirror_overlap, np.finfo(float).eps)
                    for bounds, mask in zip(marks.regions, rhd._padded_masks(marks.masks, len(marks.regions)))
                ):
                    keep.add(candidate.candidate_id)
    for part_key, sweep in list(sweep_cache.items()):
        keep = accepted.get(part_key, set())
        # 2026-11-02: A steering-guided column preserves control sockets and
        # embedded stalk placement even without a printed label. It has passed
        # host symmetry and assembly clearance; fasciae still require glyphs.
        keep = keep | {c.candidate_id for c in sweep.candidates
                       if getattr(c, "qualification", "perimeter") == "steering_reference"}
        candidates = [c for c in sweep.candidates if c.candidate_id in keep]
        rigid_faces = {face for c in candidates for face in c.faces}
        sweep_cache[part_key] = replace(
            sweep, candidates=candidates,
            remaining_faces=tuple(i for i in range(len(sweep.topology.triangles)) if i not in rigid_faces),
        )
        log(f"  {sweep.part.label}: {len(candidates)}/{len(sweep.candidates)} symmetric groups contain glyphs")
