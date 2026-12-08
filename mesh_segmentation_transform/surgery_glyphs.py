"""2026-09-20: Share one material detection between mesh surgery and correction."""

from __future__ import annotations

import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import zip_longest
from pathlib import Path
from threading import Lock

import numpy as np

from beamxp.core.cache_management import texture_worker_directory
from beamxp.core.texture_image import open_texture_image
from beamxp.texture_workers import texture_executor
from mesh_segmentation_transform.glyph_evidence_cache import cache_for_context
from mesh_segmentation_transform.uv_topology import shared_uv_topology


def evidence_key(member, material, layer_scope):
    return member.lower(), material, tuple(layer_scope)


def evidence_for_part(evidence, member, material, layer_scope, part_key):
    key = evidence_key(member, material, layer_scope)
    return evidence.get((*key, part_key), evidence.get(key))


def evidence_for_scope(evidence, member, material, layer_scope, parts):
    # 2026-11-22: Opacity detection keeps each mesh's UV ownership. A final
    # shared atlas needs the evidence of every mesh it contains, not just one.
    if not parts:
        return evidence.get(evidence_key(member, material, layer_scope))
    values = {id(value): value for part in parts
              if (value := evidence_for_part(evidence, member, material, layer_scope, part.key)) is not None}
    if not values:
        return None
    first = next(iter(values.values()))
    if len(values) == 1:
        return first
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    ledger = rhd.SharedLayerRegionLedger()
    for index, value in enumerate(values.values()):
        # 2026-11-30: Compatible meshes share a policy. Union their local ink
        # here before the ledger distinguishes ordinary and decal donors.
        ledger.record_evidence(str(index), replace(
            value, target_stage_keys=None, independent_opacity=False,
            opacity_fallback=value.opacity_fallback or value.independent_opacity,
        ))
    regions, rotations, _sources, _added, masks = ledger.combined(
        '0', first.size, list(first.regions), list(first.rotations), list(first.masks),
    )
    return replace(first, regions=tuple(regions), rotations=tuple(rotations), masks=tuple(masks),
                   cacheable=all(value.cacheable for value in values.values()))


def independent_opacity_evidence(context, output, member, parts, material, layer_scope, masks, ordinary):
    """2026-11-30: Reserve ordinary correction rectangles before accepting decal ink."""
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    ledger = rhd.SharedLayerRegionLedger()
    rhd.build_rhd_texture(
        context["archive"], context["loaded"], member, output, context["config"],
        context["mser_config"], context["relief_mser_config"], part_scope=parts,
        material_scope=(material,), material_layer_scope=(layer_scope,), masks=masks,
        detection_session=context["session"], shared_layer_regions=ledger,
        detect_only=True, require_glyph_detection=True, opacity_fallback=True,
        decal_visibility=True, log=lambda _line: None,
    )
    marks = ledger.layers[member.lower()]
    reserved = {rhd._scale_detection_box(box, layer.size, marks.size)
                for layer in ordinary for box in layer.regions}
    keep = [i for i, (box, ink) in enumerate(zip(marks.regions, marks.masks))
            if ink is not None and ink.any() and not any(
                rhd._rectangles_overlap(box, other) for other in reserved)]
    return replace(marks, regions=tuple(marks.regions[i] for i in keep),
                   rotations=tuple(marks.rotations[i] for i in keep),
                   masks=tuple(marks.masks[i] for i in keep),
                   opacity_fallback=False, independent_opacity=True)


def _part_opacity_evidence(tasks, ledger, context, output_directory):
    """2026-11-30: Resolve empty meshes and independent decal marks in their own UVs."""
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.glyph_visibility import decal_opacity_member

    sources = [task for task in tasks if ledger.layers[task.member.lower()].opacity_sources]
    if not sources or any(e.opacity_fallback for e in ledger.layers.values()):
        return []
    config, loaded = context["config"], context["loaded"]
    parts = {part.key: part for task in sources for part in task.part_scope}
    first = sources[0]
    member = decal_opacity_member(context["archive"], first.material_layer_scope)
    decal = next((task for task in sources if task.member == member
                  and ledger.layers[task.member.lower()].opacity_sources == (member,)), None)
    if len(parts) < 2 and decal is None:
        return []
    domains = {}

    def masks_for(task, scope):
        if len(task.part_scope) == 1:
            return task.masks
        size = task.masks.mirror.shape[::-1]
        key = (tuple(p.key for p in scope), task.symbols, size)
        if key not in domains:
            domains[key] = rhd.build_domain_masks(
                loaded, scope, set(task.symbols), size, config, {},
                lambda _line: None, {p.key for p in scope},
            )
        return domains[key]

    results = []
    for part in parts.values():
        if check := context.get("cancel_check"):
            check()
        # 2026-11-18: Inspect every ordinary layer before allowing opacity;
        # accepted ink on this mesh retains the existing ordinary-first rule.
        ordinary = []
        for task in tasks:
            if part.key not in {p.key for p in task.part_scope}:
                continue
            evidence = ledger.layers[task.member.lower()]
            if not evidence.regions:
                continue
            domain = masks_for(task, [part]).mirror
            if decal is None:
                if evidence_detection(evidence, domain, config).regions:
                    ordinary.append(evidence)
                    break
            else:
                scoped = evidence_for_domain(evidence, domain, config)
                if scoped.regions:
                    ordinary.append(scoped)
        if ordinary:
            if decal is not None and part in decal.part_scope:
                marks = independent_opacity_evidence(
                    context, output_directory, member, [part], decal.material,
                    decal.material_layer_scope, masks_for(decal, [part]), ordinary)
                if marks.regions or not marks.cacheable:
                    key = evidence_key(member, decal.material, decal.material_layer_scope)
                    results.append(((*key, part.key), marks))
            domains.clear()
            continue
        # 2026-11-22: Combining unrelated atlas users changes the coalesced
        # charts and can discard whole label groups. Keep mesh domains intact;
        # the existing detection session reuses identical pixels/UV domains.
        fallback = rhd.SharedLayerRegionLedger()
        for task in sources:
            if part.key not in {p.key for p in task.part_scope}:
                continue
            if check := context.get("cancel_check"):
                check()
            rhd.build_rhd_texture(
                context["archive"], loaded, task.member, output_directory,
                config, context["mser_config"], context["relief_mser_config"],
                part_scope=[part], material_scope=(task.material,),
                material_layer_scope=(task.material_layer_scope,), masks=masks_for(task, [part]),
                detection_session=context["session"], detection_size=task.detection_size,
                shared_layer_regions=fallback, detect_only=True, require_glyph_detection=True,
                opacity_fallback=True, log=lambda _line: None,
            )
            results.append(((*evidence_key(task.member, task.material, task.material_layer_scope), part.key),
                            fallback.layers[task.member.lower()]))
        domains.clear()
    return results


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


def glyph_free_parts(loaded, tasks, evidence, config, *, unknown=()):
    """2026-11-18: Prove source-domain absence, including opacity and sibling maps."""
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    checked, blocked = set(), set(unknown)
    for task in tasks:
        for part in task.part_scope:
            if part.key in blocked:
                continue
            marks = evidence_for_part(evidence, task.member, task.material, task.material_layer_scope, part.key)
            if marks is None or not getattr(marks, 'cacheable', False):
                blocked.add(part.key)
                continue
            checked.add(part.key)
            if not marks.regions:
                continue
            triangles = list(rhd.uv_triangles_by_source(loaded, part, task.symbols).values())
            crop = rhd.rasterise_uv_triangles_crop(triangles, np.broadcast_to(True, marks.size[::-1]))
            if crop is None or any(glyph_overlap(bounds, mask, crop.mask, crop.bounds[:2]) > 0.
                    for bounds, mask in zip(marks.regions, rhd._padded_masks(marks.masks, len(marks.regions)))):
                blocked.add(part.key)
    return checked - blocked


def evidence_for_domain(evidence, domain, config):
    """2026-09-20: Scope donations without downsampling fine opacity evidence."""
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    native_domain = rhd._resize_bool_mask(domain, evidence.size)
    detected = evidence_detection(evidence, native_domain, config)
    return replace(evidence, regions=tuple(detected.regions),
                   rotations=tuple(detected.rotations), masks=tuple(detected.masks))


@shared_uv_topology()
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

    # 2026-11-30: An empty material uses the original opacity fallback. Mixed
    # visibility decals can supplement only independent, separately owned marks.
    part_keys = {part.key for task in sources for part in task.part_scope}
    if (len(part_keys) <= 1 and len(completed) == len(sources)
            and not any(e.regions for e in ledger.layers.values())):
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
    if (len(completed) == len(sources)
            and all(task.member.lower() in ledger.layers for task in completed)
            and all(e.cacheable for e in ledger.layers.values())):
        results.extend(_part_opacity_evidence(completed, ledger, context, output_directory))
    return results


def _detect_group_worker(tasks, output_directory):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    rhd.TIMINGS.clear()
    results = _detect_group(tasks, output_directory, rhd._TEXTURE_WORKER)
    return results, rhd.TIMINGS.snapshot()


def _note_detection_done(group_index, finish, future):
    # 2026-12-01: Persist completed source evidence while other meshes
    # still sweep. A cancelled preview can reuse every completed group.
    if not future.cancelled() and future.exception() is None:
        values, _timings = future.result()
        finish(group_index, values)


def _mixed_init(snapshot, archive, config, mser_config, relief_config, workspace, source_digest=None):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform import symmetry_workers

    symmetry_workers._initialise(snapshot, config, source_digest)
    loaded = symmetry_workers._SOURCE[0]
    rhd._texture_worker_init(archive, str(loaded.path), config, mser_config, relief_config,
                             workspace, loaded=loaded, source_digest=source_digest)


def _mixed_detection(batch, pending, context, output, workers, merge, finish, log):
    """2026-11-12: One bounded pool overlaps independent geometry and source marks."""
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform import symmetry_workers

    failed_sweeps, failed_groups = [], []
    def cost(item):
        try:
            return sum(len(rhd.parse_geometry(context["loaded"], instance.geometry_id).triangles)
                       for instance in item[1].instances)
        except (AttributeError, KeyError, ValueError):
            return 0

    # 2026-11-12: Start larger meshes early so a long sweep does not sit
    # behind many glyph groups. Triangle count affects scheduling only.
    ordered_sweeps = sorted(batch.pending, key=cost, reverse=True)
    with texture_worker_directory() as workspace:
        snapshot = Path(workspace) / "source.pickle"
        with snapshot.open("wb") as stream:
            pickle.dump(context["loaded"], stream, protocol=5)
        with texture_executor(ProcessPoolExecutor, temporary_directory=workspace,
                              max_workers=workers, initializer=_mixed_init,
                              initargs=(snapshot, context["archive"], context["config"],
                                        context["mser_config"], context["relief_mser_config"], workspace,
                                        batch.source_digest)) as pool:
            sweeps, groups = [], []
            # 2026-11-12: Interleave submissions so neither independent phase
            # waits behind the other's entire queue. Merge each in source order.
            for sweep, group in zip_longest(ordered_sweeps, pending):
                if sweep is not None:
                    index, part = sweep
                    future = pool.submit(symmetry_workers._sweep, part)
                    future.add_done_callback(partial(symmetry_workers._done, index, batch.report))
                    sweeps.append((index, part, future))
                if group is not None:
                    index, tasks = group
                    future = pool.submit(_detect_group_worker, tuple(t for _, t in tasks), output)
                    future.add_done_callback(partial(_note_detection_done, index, finish))
                    groups.append((index, tasks, future))
            for index, part, future in sorted(sweeps, key=lambda item: item[0]):
                try:
                    result, timings = future.result()
                except Exception as exc:
                    log(f"  ! symmetry worker failed for {part.label}: {exc}; retrying in process")
                    failed_sweeps.append((index, part))
                else:
                    batch.cache[part.key] = result
                    rhd.TIMINGS.absorb(timings)
            for index, tasks, future in groups:
                try:
                    values, timings = future.result()
                except Exception as exc:
                    log(f"  ! glyph detection worker failed: {exc}; retrying in process")
                    failed_groups.append((index, tasks))
                else:
                    rhd.TIMINGS.absorb(timings)
                    merge(values)
    # 2026-11-12: Pool resources are released before serial retries; the gate
    # runs only after every sweep and every successful detection is available.
    for index, part in failed_sweeps:
        rhd.sweep_part(context["loaded"], part, context["config"], batch.cache)
        batch.report(index)
    for index, tasks in failed_groups:
        values = _detect_group(tuple(t for _, t in tasks), output, context, log=log)
        finish(index, values)
        merge(values)


def prepare_surgery_glyphs(bindings, context, output_directory, sweep_cache, log, progress=None,
                           *, qualify_surgery=True, cancel_check=None, sweep_parts=None):
    """2026-09-20: Detect every source once, before choosing any rigid faces.

    Detection covers all selected uses of each material, including faces that
    geometry alone proposes to rotate. Compact evidence crosses the process
    boundary; correction never needs to recreate a worker's detector cache.
    """
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    archive, loaded, config = context["archive"], context["loaded"], context["config"]
    batch = None
    if sweep_parts is not None:
        from mesh_segmentation_transform.preparation_progress import (
            combined_preparation_progress,
        )
        from mesh_segmentation_transform.symmetry_workers import (
            SweepBatch,
            prepare_sweeps,
        )

        progress = combined_preparation_progress(progress)
        if rhd.texture_correction_worker_count(config, len(sweep_parts)) > 1:
            batch = SweepBatch(loaded, sweep_parts, config, sweep_cache, progress)
        else:
            prepare_sweeps(loaded, sweep_parts, config, sweep_cache, log, progress)
    tasks = []
    unknown_parts = set()
    sizes = {}
    mask_requests = {}
    task_mask_keys = []
    rhd.emit_progress(progress, "begin", "prepare_surgery_masks", "Reading glyph detection sources",
                      current=0, total=len(bindings))
    for member, entries in bindings.items():
        if cancel_check is not None:
            cancel_check()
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
                    unknown_parts.update(job.part.key for job in jobs)
                    continue
            parts = list({job.part.key: job.part for job in jobs}.values())
            symbols = set().union(*(job.symbols for job in jobs))
            key = (frozenset(symbols), sizes[member], tuple(sorted(p.key for p in parts)))
            mask_requests.setdefault(key, (parts, symbols, sizes[member]))
            task_mask_keys.append(key)
            tasks.append(rhd.TextureCorrectionTask(
                member, material, tuple(parts), None, 0,
                (materials_member, material_key), symbols=frozenset(symbols),
            ))
    from mesh_segmentation_transform.mask_workers import source_masks

    rhd.assign_group_detection_size(tasks, sizes.get)
    groups = rhd.shared_layer_task_groups(tasks)
    workers = rhd.texture_correction_worker_count(config, len(groups) + (len(batch.pending) if batch else 0))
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

    def finish(index, values):
        # 2026-10-26: A failed source is not an empty detection. Persist only
        # complete groups so retries and ordinary-first opacity rules survive.
        expected = {evidence_key(t.member, t.material, t.material_layer_scope)
                    for _, t in groups[index - 1] if t.detect}
        if (cache is not None and index in cache_keys
                and {key for key, _ in values if len(key) == 3} == expected
                and all(t.masks.parts_analysed == len(t.part_scope) for _, t in groups[index - 1])):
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
                    domains = [
                        (task_mask_keys[i][1], tuple(mask_requests[task_mask_keys[i]][0]))
                        for i, _ in group
                    ]
                    key = recipe.key(tuple(t for _, t in group), source_domains=domains)
                cache_keys[index] = key
                with rhd.timed("load glyph evidence"):
                    values = cache.load(key)
                expected = {evidence_key(t.member, t.material, t.material_layer_scope)
                            for _, t in group if t.detect}
                if values is not None and {k for k, _ in values if len(k) == 3} != expected:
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
    # 2026-12-01: Cached evidence is matched to faces from the original UVs.
    # Only groups entering the detector need their full-resolution source masks.
    needed = {task_mask_keys[i] for _, group in pending for i, _ in group}
    if needed:
        masks = source_masks({key: value for key, value in mask_requests.items() if key in needed},
                             loaded, config, sweep_cache, progress, cancel_check)
        for _, group in pending:
            for i, task in group:
                task.masks = masks[task_mask_keys[i]]
    else:
        rhd.emit_progress(progress, "end", "prepare_surgery_masks", "No glyph detection masks required",
                          current=0, total=0)
    if batch is not None and (pending or batch.pending):
        _mixed_detection(batch, pending, context, output_directory, workers, evidence.update, finish, log)
    elif workers > 1 and pending:
        with texture_worker_directory() as workspace, texture_executor(ProcessPoolExecutor,
            temporary_directory=workspace,
            max_workers=workers, initializer=rhd._texture_worker_init,
            initargs=(archive, str(loaded.path), config, context["mser_config"], context["relief_mser_config"], workspace),
        ) as pool:
            futures = [(index, pool.submit(_detect_group_worker, tuple(t for _, t in group), output_directory))
                       for index, group in pending]
            for index, future in futures:
                future.add_done_callback(partial(_note_detection_done, index, finish))
            failed = []
            for index, future in futures:
                try:
                    values, timings = future.result()
                except Exception as exc:
                    log(f"  ! glyph detection worker failed: {exc}; retrying in process")
                    failed.append(index)
                    continue
                rhd.TIMINGS.absorb(timings)
                evidence.update(values)
        # 2026-09-20: release worker GPU contexts before a serial retry.
        for index in failed:
            group = groups[index - 1]
            values = _detect_group(tuple(t for _, t in group), output_directory, context, log=log)
            finish(index, values)
            evidence.update(values)
    else:
        for index, group in pending:
            if cancel_check is not None:
                cancel_check()
            values = _detect_group(tuple(t for _, t in group), output_directory, context, log=log)
            finish(index, values)
            evidence.update(values)
    rhd.emit_progress(
        progress, "end", "detect_surgery_glyphs",
        f"Checked glyphs for {len(completed)}/{len(groups)} material groups",
        current=len(completed), total=len(groups), workers=workers,
    )
    context['glyph_free_parts'] = glyph_free_parts(loaded, tasks, evidence, config, unknown=unknown_parts)
    # 2026-10-26: Load-time preparation records original-face evidence only.
    # The build still qualifies its own freshly analysed surgery candidates.
    if not qualify_surgery:
        return evidence
    rhd.emit_progress(
        progress, "begin", "qualify_surgery",
        "Matching detected glyphs to mesh faces", current=0, total=1,
    )
    protected = context.get("recipe_material_symbols")
    if protected:
        from mesh_segmentation_transform.racing_texture_export import protect_faces
        protect_faces(loaded, sweep_cache, protected)
    dependent = gate_surgery_candidates(loaded, tasks, evidence, sweep_cache, config, log,
                                       forced=context.get("force_mirrored_part_keys", ()),
                                       **({"mirrored_children": protected} if protected else {}))
    context['glyph_free_parts'] -= dependent
    rhd.emit_progress(
        progress, "end", "qualify_surgery",
        "Matched detected glyphs to mesh faces", current=1, total=1,
    )
    return evidence


def gate_surgery_candidates(loaded, tasks, evidence, sweep_cache, config, log, *, forced=(), mirrored_children=()):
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
    from mesh_segmentation_transform import mesh_adoption
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    proposals = mesh_adoption.propose(sweep_cache, forced or (), config.adoptable_prop_meshes, mirrored_children,
                                      mesh_part_owners=config.mesh_part_owners, mesh_owner_slots=config.mesh_owner_slots)
    # 2026-11-18: A currently rejected host can affect a later adoption choice.
    # Only blank meshes outside all proposed geometry relationships are inert.
    dependent = {key for key, sweep in sweep_cache.items() if sweep.candidates}
    dependent.update(proposals)
    dependent.update(host for host, _candidate, _transform in proposals.values())
    originals = mesh_adoption.stage(sweep_cache, proposals)

    accepted = {}
    uv_cache = {}
    crop_cache = {}
    for task in tasks:
        symbols = task.symbols
        for part in task.part_scope:
            marks = evidence_for_part(evidence, task.member, task.material, task.material_layer_scope, part.key)
            if marks is None or not marks.regions:
                continue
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
    if proposals:
        mesh_adoption.qualify(accepted, sweep_cache, proposals, originals, loaded.unit_scale)
    retain_qualified_sweeps(sweep_cache, accepted, log)
    return dependent


def retain_qualified_sweeps(sweep_cache, accepted, log):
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
