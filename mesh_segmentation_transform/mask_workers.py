"""2026-11-12: Bounded mask preparation with shared, immutable array results."""

import time
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock

import numpy as np


class MaskMemo:
    def __init__(self):
        self.pending = {}
        self.lock = Lock()

    def build(self, key, loaded, parts, symbols, size, config, sweeps, log, forced):
        from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

        with self.lock:
            owner = key not in self.pending
            if owner:
                self.pending[key] = Future()
            future = self.pending[key]
        if owner:
            try:
                future.set_result(rhd.build_domain_masks(loaded, parts, symbols, size,
                                                         config, sweeps, log, forced))
            except Exception as exc:
                future.set_exception(exc)
                with self.lock:
                    # 2026-11-12: Failed work is not a reusable mask. Later
                    # layers retain their own attempt at a transient failure.
                    self.pending.pop(key, None)
        return future.result()


def ordered_map(function, items, config):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    workers = rhd.texture_correction_worker_count(config, len(items))
    if workers <= 1:
        return [function(item) for item in items]
    # 2026-11-12: Numpy rasterisation releases the GIL. Threads retain shared
    # masks in memory instead of copying full-resolution arrays through IPC.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, items))


def source_masks(requests, loaded, config, sweeps, progress, check=None):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    # 2026-11-12: Populate lazy topology/geometry caches before sharing the
    # immutable source across mask threads. Individual bad parts retain the
    # ordinary build_domain_masks skip/report behaviour.
    seen = set()
    for parts, _, _ in requests.values():
        for part in parts:
            if part.key not in seen:
                seen.add(part.key)
                try:
                    rhd.topology_for_part(loaded, part)
                except Exception:
                    pass
    completed, lock = 0, Lock()
    rhd.emit_progress(progress, "begin", "prepare_surgery_masks", "Preparing glyph detection masks",
                      current=0, total=len(requests))

    def build(item):
        nonlocal completed
        parts, symbols, size = item
        if check is not None:
            check()
        masks = rhd.build_domain_masks(loaded, parts, symbols, size, config, sweeps,
                                      lambda _line: None, {p.key for p in parts})
        with lock:
            completed += 1
            rhd.emit_progress(progress, "end", "prepare_surgery_masks",
                              f"Prepared glyph detection masks for {completed}/{len(requests)} domains",
                              current=completed, total=len(requests))
        return masks

    return dict(zip(requests, ordered_map(build, list(requests.values()), config)))


def measure_domains(jobs, member, size, loaded, config, sweep_cache, memo,
                    compatibility_cache, force_mirrored_part_keys, log, fallback_parts=frozenset(),
                    decal_parts=frozenset()):
    """2026-11-12: Measure each mesh/material before greedy sharing.

    Pooling unrelated uses first lets a rigid surface erase another mesh's
    mirrored UVs. Compatible groups retain their full geometry-derived axes.
    """
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    detection_skips = []
    # 2026-11-12: Measure per mesh, then retain the original greedy group order.
    measured: list[tuple[rhd.TextureCorrectionJob, rhd.DomainMasks]] = []
    for job in jobs:
        mask_key = (frozenset(job.symbols), size, job.part.key)
        masks = memo.build(mask_key, loaded, [job.part], set(job.symbols), size,
                           config, sweep_cache, log, force_mirrored_part_keys)
        if not bool(masks.mirror.any()):
            log(f"  {job.label}: nothing mirrored; keeping the original")
            detection_skips.append(
                {
                    "texture": member,
                    "reason": f"no mirrored UV domain for {job.label}",
                }
            )
            continue
        measured.append((job, masks))

    merged: list[
        tuple[str, tuple[str, str], list[rhd.DaePart], rhd.DomainMasks]
    ] = []
    # 2026-11-18: Different detection policies need separate atlas outputs,
    # even when their UVs could otherwise share a correction safely.
    policies = {}
    for job, masks in measured:
        key = (job.material, (job.materials_member, job.material_key), job.part.key)
        policies.setdefault((key in fallback_parts, key in decal_parts), []).append((job, masks))
    groups = [group for policy in policies.values()
              for group in rhd.group_shareable_jobs(policy, compatibility_cache)]
    for group in groups:
        material = group[0][0].material
        material_layer_scope = (
            group[0][0].materials_member,
            group[0][0].material_key,
        )
        group_parts = [job.part for job, _masks in group]
        first = group[0][1]
        if len(group) == 1:
            merged.append((
                material, material_layer_scope, group_parts, first,
            ))
            continue
        same_domain = all(
            np.array_equal(masks.mirror, first.mirror)
            and np.array_equal(masks.rigid, first.rigid)
            for _job, masks in group[1:]
        )
        if same_domain:
            # 2026-11-12: One unwrap measured several times over. Nothing to
            # rebuild: the domain the correction will be planned over
            # is the one already in hand.
            for job, _masks in group[1:]:
                log(f"  {job.label}: same UV domain as an earlier mesh "
                    f"here; sharing one correction")
            merged.append((
                material, material_layer_scope, group_parts, first,
            ))
            continue
        log(
            f"  {', '.join(job.part.label for job, _m in group)}: "
            f"domains do not meet on this atlas; sharing one correction"
        )
        # 2026-11-12: Rebuilt over the whole group rather than composed from the
        # members' masks: the axis map, the skew frames and the
        # mirrored triangle list all have to describe the domain the
        # correction is actually planned over.
        symbols: set[str] = set()
        for job, _masks in group:
            symbols |= set(job.symbols)
        group_key = (
            frozenset(symbols),
            size,
            tuple(sorted(part.key for part in group_parts)),
        )
        group_masks = memo.build(group_key, loaded, group_parts, symbols, size,
                                 config, sweep_cache, log, force_mirrored_part_keys)
        merged.append((
            material, material_layer_scope, group_parts, group_masks,
        ))
    return merged, detection_skips


def prepare_domains(bindings, archive, loaded, config, sweeps, forced, progress, *, evidence=None):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    memo, compatibility = MaskMemo(), {}
    fallback_parts = {key[1:] for key, value in (evidence or {}).items() if len(key) == 4 and value.opacity_fallback}
    decal_parts = {key[1:] for key, value in (evidence or {}).items() if len(key) == 4 and value.independent_opacity}
    inputs = []
    for member, entries in bindings.items():
        jobs, size, error = [], None, None
        try:
            jobs = rhd.correction_jobs_for_texture(loaded, entries)
            if jobs:
                with rhd.open_texture_image(rhd.extract_archive_member(archive, member)) as image:
                    size = image.size
        except Exception as exc:
            error = exc
        inputs.append((member, jobs, size, error))
    completed = 0
    lock = Lock()
    rhd.emit_progress(progress, "begin", "build_domain_masks", "Building UV masks",
                      current=0, total=len(inputs), texture_total=len(inputs))

    def prepare(item):
        nonlocal completed
        member, jobs, size, error = item
        lines, merged, skips = [], [], []
        started = time.perf_counter()
        if error is None and jobs:
            try:
                merged, skips = measure_domains(jobs, member, size, loaded, config,
                                                sweeps, memo, compatibility, forced, lines.append, fallback_parts, decal_parts)
            except Exception as exc:
                error = exc
        with lock:
            completed += 1
            rhd.emit_progress(progress, "end", "build_domain_masks",
                              f"Built UV masks for {completed}/{len(inputs)} atlas files",
                              current=completed, total=len(inputs), texture_index=completed,
                              texture_total=len(inputs), texture=member)
        return jobs, merged, skips, lines, error, time.perf_counter() - started

    return dict(zip(bindings, ordered_map(prepare, inputs, config)))
