"""2026-11-13: GPU clearance queries with a bounded CPU fallback."""

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import pairwise

import numpy as np

_query_workers = ContextVar("clearance_query_workers", default=None)
_gpu_unavailable = False
_log = logging.getLogger(__name__)


@contextmanager
def clearance_query_workers():
    """2026-11-13: Lazily share CPU/GPU resources within a nested mesh sweep."""
    if _query_workers.get() is not None:
        yield
        return
    state = {"use_gpu": os.environ.get("BEAMXP_CLEARANCE_COMPUTE", "auto").lower() != "cpu"}
    token = _query_workers.set(state)
    try:
        yield
    finally:
        _query_workers.reset(token)
        try:
            if "pool" in state:
                state["pool"].shutdown(wait=True, cancel_futures=True)
        finally:
            _close_gpu(state)


def _close_gpu(state):
    gpu = state.pop("gpu", None)
    if gpu is not None:
        try:
            gpu.close()
        except Exception:
            _log.debug("Could not release clearance GPU resources", exc_info=True)


def _gpu_distances(points, triangles, nearest, band=None):
    global _gpu_unavailable
    state = _query_workers.get()
    if (state is None or not state["use_gpu"] or _gpu_unavailable
            or len(points) < 8192 or not len(triangles)):
        return None
    try:
        if "gpu" not in state:
            from mesh_segmentation_transform.gpu_clearance import GpuClearance
            state["gpu"] = GpuClearance()
        return state["gpu"].distances(points, triangles, nearest, band=band)
    except Exception:
        # 2026-11-13: Device/import/dispatch failures retry the complete query
        # on the CPU and suppress further GPU attempts in this worker process.
        _gpu_unavailable = True
        _close_gpu(state)
        nearest.fill(0)
        _log.warning("GPU clearance unavailable; using CPU clearance in this worker", exc_info=True)
        return None


def _parallel_distances(function, block, triangles, chunk, nearest):
    state = _query_workers.get()
    workers = min(4, os.cpu_count() or 1)
    # 2026-11-13: Small queries retain the serial path. Larger queries split
    # only after candidate filtering, on the original kernel's chunk boundaries:
    # every point keeps its arithmetic, candidate order and nearest-face tie.
    if state is None or workers < 2 or len(block) < 100_000:
        return function(block, triangles, chunk=chunk, nearest=nearest)
    if "pool" not in state:
        state["pool"] = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="beamxp-clearance")
    step = ((len(block) + workers - 1) // workers + chunk - 1) // chunk * chunk

    def calculate(start):
        return function(block[start:start + step], triangles, chunk=chunk,
                        nearest=nearest[start:start + step])

    return np.concatenate(list(state["pool"].map(calculate, range(0, len(block), step))))


def _axis_overlap(low, high, box_low, box_high):
    # 2026-11-13: The same inclusive bounds without an N-by-3 temporary and
    # row reduction. Preserve candidate order for nearest-triangle ties.
    return ((high[:, 0] >= box_low[0]) & (low[:, 0] <= box_high[0])
            & (high[:, 1] >= box_low[1]) & (low[:, 1] <= box_high[1])
            & (high[:, 2] >= box_low[2]) & (low[:, 2] <= box_high[2]))


def signed_clearances(points, triangles, normals, tri_low, tri_high, band, cell_candidates, nearest_distances):
    values = np.full(len(points), np.nan, dtype=float)
    if not len(points):
        return values
    if 0 < len(triangles) <= 256 and len(points) >= 8192:
        # 2026-11-13: The gpu2 path filters small complete triangle sets on
        # the device, avoiding CPU cell sorting/grouping before dispatch.
        nearest = np.zeros(len(points), dtype=np.int64)
        distance = _gpu_distances(points, triangles, nearest, band=band)
        if distance is not None:
            side = np.einsum("ij,ij->i", points - triangles[nearest, 0], normals[nearest])
            return np.where(distance <= band, np.where(side < 0.0, -distance, distance), np.nan)
    cells = np.floor(points / band).astype(np.int64)
    order = np.lexsort((cells[:, 2], cells[:, 1], cells[:, 0]))
    ordered = points[order]
    ordered_cells = cells[order]
    boundaries = np.r_[0, np.flatnonzero(np.any(np.diff(ordered_cells, axis=0), axis=1)) + 1, len(points)]
    starts = boundaries[:-1]
    lows = np.minimum.reduceat(ordered, starts, axis=0) - band
    highs = np.maximum.reduceat(ordered, starts, axis=0) + band
    cell_lows = ordered_cells[starts] * band - band
    cell_highs = (ordered_cells[starts] + 1) * band + band
    groups, identities = [], {}
    group_ids = np.full(len(points), -1, dtype=np.int64)

    for index, (start, stop) in enumerate(pairwise(boundaries)):
        key = tuple(ordered_cells[start])
        candidates = cell_candidates.get(key)
        if candidates is None:
            candidates = np.flatnonzero(_axis_overlap(
                tri_low, tri_high, cell_lows[index], cell_highs[index]))
            cell_candidates[key] = candidates
        if len(candidates) == 0:
            continue
        candidates = candidates[_axis_overlap(
            tri_low[candidates], tri_high[candidates], lows[index], highs[index])]
        if len(candidates) == 0:
            continue
        # 2026-11-12: Keep the exact cell/block filters and ascending triangle
        # order. Only queries with identical candidate lists share a batch, so
        # nearest-triangle ties and the signed distance retain their meaning.
        identity = candidates.tobytes()
        group = identities.get(identity)
        if group is None:
            group = identities[identity] = len(groups)
            groups.append(candidates)
        group_ids[start:stop] = group

    selected = np.flatnonzero(group_ids >= 0)
    if not len(selected):
        return values
    selected = selected[np.argsort(group_ids[selected], kind="stable")]
    boundaries = np.r_[0, np.flatnonzero(np.diff(group_ids[selected])) + 1, len(selected)]
    for start, stop in pairwise(boundaries):
        indices = selected[start:stop]
        block = ordered[indices]
        candidates = groups[group_ids[indices[0]]]
        nearest = np.zeros(len(block), dtype=np.int64)
        chunk = max(256, min(8192, 65536 // len(candidates)))
        candidate_triangles = triangles[candidates]
        distance = _gpu_distances(block, candidate_triangles, nearest)
        if distance is None:
            distance = _parallel_distances(nearest_distances, block, candidate_triangles, chunk, nearest)
        nearest = candidates[nearest]
        side = np.einsum("ij,ij->i", block - triangles[nearest, 0], normals[nearest])
        values[order[indices]] = np.where(
            distance <= band, np.where(side < 0.0, -distance, distance), np.nan)
    return values
