"""Shared GPU preparation and caching for production texture detection.

This module deliberately owns scheduling only.  The caller retains its domain
masks, per-source detector functions, report formatting, and final region
merge policy.  Keeping that policy out of the scheduler makes this a safe
handoff seam: the two jobs can be tuned or re-ordered without changing the
texture flip plan.

GPU work is intentionally *not* made parallel here.  ModernGL owns one shared
worker/context, so local-contrast and normal-edge requests queue on that one
context.  Normal-edge responses are cached here because every independently
processed material layer can use the same normal map as a grouping barrier.
"""

from __future__ import annotations

import hashlib
import time
import weakref
from collections.abc import Callable, Hashable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Lock
from typing import Generic, TypeVar

import cv2
import numpy as np

from mesh_segmentation_transform.relief_from_normals import (
    MODE_SLOPE,
    ReliefConfig,
    render_relief,
)
from mesh_segmentation_transform.texture_local_contrast_gpu import (
    compute_edge_response,
    prewarm_gpu,
)

ColourResult = TypeVar("ColourResult")
ReliefResult = TypeVar("ReliefResult")
DetectionResult = TypeVar("DetectionResult")


def _array_fingerprint(value: np.ndarray | None) -> tuple[object, ...] | None:
    """Return a stable, compact identity for one detector input array."""
    if value is None:
        return None
    contiguous = np.ascontiguousarray(value)
    digest = hashlib.blake2b(contiguous.view(np.uint8), digest_size=16).digest()
    return (contiguous.shape, contiguous.dtype.str, digest)


class ProductionDetectionSession(Generic[DetectionResult]):
    """Shared warm-up and exact-result cache for one multi-layer export.

    Material files frequently reference the same atlas more than once, and
    mods also ship byte-identical copies under different names.  The cache is
    keyed by pixels, domains and detector configuration rather than filename,
    so those duplicates pay for detection once without allowing evidence from
    one genuinely different layer to leak into another layer's result.
    """

    def __init__(self, *, seam_source=None) -> None:
        self.seam_source = seam_source
        self._results: dict[tuple[Hashable, ...], DetectionResult] = {}
        self._normal_edges: dict[tuple[Hashable, ...], NormalGpuEdgeData] = {}
        # 2026-09-02: the glyph_lab equivalents of ``_normal_edges``, and there
        # for the same reason.  A material's colour, scalar and normal maps are
        # separate texture jobs sharing one companion normal and one UV
        # topology, so without these each layer repeats a full-atlas gradient
        # pass, a windowed filter per domain, and a DAE topology walk that
        # cannot differ between them.
        self._flat_ground: dict[tuple[Hashable, ...], np.ndarray] = {}
        self._steepness: dict[tuple[Hashable, ...], np.ndarray] = {}
        self._mesh_seams: dict[tuple[Hashable, ...], np.ndarray | None] = {}
        # 2026-11-13: Size-independent edges survive across resolutions in
        # this export session; failed preparation remains retryable.
        self._mesh_seam_geometry: dict[Hashable, Future] = {}
        # 2026-09-05: sibling skin maps commonly differ in one upholstery or
        # trim chart while the controls on other charts are byte-identical.
        # The glyph_lab front end runs one domain at a time, so retain exact
        # domain results as well as the whole-layer cache above.
        self._glyph_domains: dict[tuple[Hashable, ...], object] = {}
        self._lock = Lock()
        self._fingerprints = {}
        self.hits = 0
        self.misses = 0
        self.normal_edge_hits = 0
        self.normal_edge_misses = 0
        self.normal_evidence_hits = 0
        self.normal_evidence_misses = 0
        self.mesh_seam_hits = 0
        self.mesh_seam_misses = 0
        self.glyph_domain_hits = 0
        self.glyph_domain_misses = 0

    def prewarm_gpu(self) -> None:
        """Start creation of the one shared ModernGL context asynchronously."""
        prewarm_gpu()

    def array_fingerprint(self, value: np.ndarray | None) -> tuple[object, ...] | None:
        """2026-11-14: Reuse hashes only for views backed by immutable bytes."""
        if value is None:
            return None
        owner = value
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        # 2026-11-14: A read-only ndarray can still have a writable alias.
        # Pillow's bytes-backed arrays cannot change through any such alias.
        if not isinstance(owner.base, bytes) or value.dtype.hasobject:
            return _array_fingerprint(value)
        key = (id(owner), value.__array_interface__["data"][0],
               value.shape, value.strides, value.dtype.str)
        with self._lock:
            cached = self._fingerprints.get(key)
            if cached is not None and cached[0]() is owner:
                return cached[1]
        result = _array_fingerprint(value)
        session_ref = weakref.ref(self)

        def discard(reference):
            session = session_ref()
            if session is not None:
                with session._lock:
                    cached = session._fingerprints.get(key)
                    if cached is not None and cached[0] is reference:
                        session._fingerprints.pop(key)

        # 2026-11-14: The memo holds no pixel buffers alive and expires when
        # their owner dies, so it cannot grow with disposed texture layers.
        reference = weakref.ref(owner, discard)
        with self._lock:
            self._fingerprints[key] = (reference, result)
        return result

    def key(
        self,
        image: np.ndarray,
        mirror_mask: np.ndarray,
        domain_mask: np.ndarray,
        detector_config: Hashable,
        *,
        island_masks: tuple[np.ndarray, ...] = (),
        relief_bridge_response: np.ndarray | None = None,
        policy: Hashable = "",
    ) -> tuple[Hashable, ...]:
        from mesh_segmentation_transform.export_timings import timed

        # Hashing a 4k atlas is not free, and this runs for every layer of
        # every job; it is worth seeing in the breakdown rather than hiding
        # inside whatever called it.
        with timed("detection cache key"):
            return (
                self.array_fingerprint(image),
                self.array_fingerprint(mirror_mask),
                self.array_fingerprint(domain_mask),
                tuple(self.array_fingerprint(mask) for mask in island_masks),
                self.array_fingerprint(relief_bridge_response),
                detector_config,
                policy,
            )

    def get(self, key: tuple[Hashable, ...]) -> DetectionResult | None:
        with self._lock:
            value = self._results.get(key)
            if value is None:
                self.misses += 1
            else:
                self.hits += 1
            return value

    def put(self, key: tuple[Hashable, ...], value: DetectionResult) -> None:
        with self._lock:
            self._results.setdefault(key, value)

    def normal_edge_data(
        self,
        normal_rgb: np.ndarray,
        relief_config: ReliefConfig,
        edge_operator: str = "scharr",
        edge_kernel_px: int = 3,
        edge_blur_sigma: float = 0.0,
    ) -> tuple[NormalGpuEdgeData, bool]:
        """Return one exact normal-map edge response and whether it was reused."""
        slope_config = replace(relief_config, mode=MODE_SLOPE)
        key = (
            self.array_fingerprint(normal_rgb),
            slope_config,
            edge_operator,
            int(edge_kernel_px),
            float(edge_blur_sigma),
        )
        with self._lock:
            cached = self._normal_edges.get(key)
            if cached is not None:
                self.normal_edge_hits += 1
                return cached, True
            self.normal_edge_misses += 1

        prepared = prepare_normal_gpu_edge_data(
            normal_rgb,
            slope_config,
            edge_operator,
            edge_kernel_px,
            edge_blur_sigma,
        )
        with self._lock:
            existing = self._normal_edges.setdefault(key, prepared)
        return existing, existing is not prepared


    # -- glyph_lab shared evidence ---------------------------------------
    #
    # Each of these takes a ``produce`` callable rather than the arrays it
    # needs, so this module keeps owning scheduling only and never grows a
    # dependency on the detector.  The keys are pixels and parameters, not
    # filenames, matching how ``key`` identifies a detection: mods ship
    # byte-identical maps under different names, and two genuinely different
    # normals must not share an answer.

    def normal_steepness(
        self,
        normal_rgb: np.ndarray,
        domains: np.ndarray,
        produce: Callable[[], np.ndarray],
    ) -> tuple[np.ndarray, bool]:
        """One normal map's edge-steepness image, derived once per export."""
        key = (self.array_fingerprint(normal_rgb), self.array_fingerprint(domains))
        return self._shared(self._steepness, key, produce, "normal_evidence")

    def normal_flat_ground(
        self,
        normal_rgb: np.ndarray,
        domains: np.ndarray,
        config: Hashable,
        produce: Callable[[], np.ndarray],
    ) -> tuple[np.ndarray, bool]:
        """The slope-free field every layer of one material groups against."""
        key = (
            self.array_fingerprint(normal_rgb), self.array_fingerprint(domains), config,
        )
        return self._shared(self._flat_ground, key, produce, "normal_evidence")

    def mesh_seam_geometry(self, identity: Hashable, produce: Callable[[], object]) -> object:
        """2026-11-13: Join identical preparation without serialising other meshes."""
        with self._lock:
            owner = identity not in self._mesh_seam_geometry
            if owner:
                self._mesh_seam_geometry[identity] = Future()
            future = self._mesh_seam_geometry[identity]
        if owner:
            try:
                future.set_result(produce())
            except BaseException as exc:
                future.set_exception(exc)
                with self._lock:
                    self._mesh_seam_geometry.pop(identity, None)
        return future.result()

    def mesh_seam_extents(
        self,
        identity: Hashable,
        produce: Callable[[], np.ndarray | None],
    ) -> tuple[np.ndarray | None, bool]:
        """One material's mesh discontinuities, walked once per export.

        Keyed by the caller's identity -- the DAE, the COLLADA symbols and the
        atlas size -- because the input is a parsed XML tree that has no cheap
        fingerprint and does not change within an export.
        """
        with self._lock:
            if identity in self._mesh_seams:
                self.mesh_seam_hits += 1
                return self._mesh_seams[identity], True
            self.mesh_seam_misses += 1
        produced = produce()
        with self._lock:
            existing = self._mesh_seams.setdefault(identity, produced)
        return existing, existing is not produced

    def discard_mesh_seam_extents(self, identity: Hashable) -> None:
        """2026-10-26: Retry a failed seam walk instead of caching its fallback."""
        with self._lock:
            self._mesh_seams.pop(identity, None)

    def get_glyph_domain(self, key: tuple[Hashable, ...]) -> object | None:
        """Return one exact glyph_lab UV-domain result, if this export has it."""
        with self._lock:
            cached = self._glyph_domains.get(key)
            if cached is None:
                self.glyph_domain_misses += 1
            else:
                self.glyph_domain_hits += 1
            return cached

    def put_glyph_domain(self, key: tuple[Hashable, ...], value: object) -> None:
        """Keep the first exact result; concurrent equivalents agree."""
        with self._lock:
            self._glyph_domains.setdefault(key, value)

    def _shared(
        self,
        store: dict,
        key: tuple[Hashable, ...],
        produce: Callable[[], np.ndarray],
        counter: str,
    ) -> tuple[np.ndarray, bool]:
        with self._lock:
            cached = store.get(key)
            if cached is not None:
                setattr(self, f"{counter}_hits", getattr(self, f"{counter}_hits") + 1)
                return cached, True
            setattr(self, f"{counter}_misses", getattr(self, f"{counter}_misses") + 1)
        # Produced outside the lock: these are whole-atlas passes, and holding
        # the lock across one would serialise the colour/relief job pair that
        # ``run_colour_and_relief_jobs`` exists to overlap.  A concurrent
        # duplicate wastes one derivation and then agrees, which is cheaper
        # than making every other layer wait.
        produced = produce()
        with self._lock:
            existing = store.setdefault(key, produced)
        return existing, existing is not produced


@dataclass(frozen=True, slots=True)
class DetectionJobResult(Generic[ColourResult]):
    """A completed production detection job and its wall-clock duration."""

    value: ColourResult
    seconds: float


@dataclass(frozen=True, slots=True)
class ColourReliefDetectionJobs(Generic[ColourResult, ReliefResult]):
    """Results of the two independent detector sources.

    ``wall_seconds`` is the elapsed critical path, while the per-job timings
    expose how much CPU/GPU work was overlapped on a cold export.
    """

    colour: DetectionJobResult[ColourResult]
    relief: DetectionJobResult[ReliefResult] | None
    wall_seconds: float


@dataclass(frozen=True, slots=True)
class NormalGpuEdgeData:
    """One normal-map render and its shared-context GPU edge response.

    The response is deliberately kept as a full atlas.  The production
    detector slices/repacks it alongside its colour and UV views, so every
    layer sharing that normal consumes identical grouping evidence without a
    second GPU edge dispatch.
    """

    relief_bgr: np.ndarray
    edge_response: np.ndarray
    render_seconds: float
    edge_seconds: float


def prepare_normal_gpu_edge_data(
    normal_rgb: np.ndarray,
    relief_config: ReliefConfig,
    edge_operator: str,
    edge_kernel_px: int,
    edge_blur_sigma: float,
) -> NormalGpuEdgeData:
    """Render slope relief once and calculate its GPU edge signal once."""
    render_started = time.perf_counter()
    relief_bgr = render_relief(normal_rgb, replace(relief_config, mode=MODE_SLOPE))
    render_seconds = time.perf_counter() - render_started

    edge_started = time.perf_counter()
    grey = cv2.cvtColor(relief_bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
    response = compute_edge_response(
        np.ascontiguousarray(grey),
        edge_operator,
        edge_kernel_px,
        edge_blur_sigma,
    )
    return NormalGpuEdgeData(
        relief_bgr=relief_bgr,
        edge_response=response,
        render_seconds=render_seconds,
        edge_seconds=time.perf_counter() - edge_started,
    )


def _timed(job: Callable[[], ColourResult]) -> DetectionJobResult[ColourResult]:
    started = time.perf_counter()
    return DetectionJobResult(job(), time.perf_counter() - started)


def run_colour_and_relief_jobs(
    colour_job: Callable[[], ColourResult],
    relief_job: Callable[[], ReliefResult] | None = None,
) -> ColourReliefDetectionJobs[ColourResult, ReliefResult]:
    """Run independent production colour/relief jobs on the cold path.

    Normal-map extraction and render preparation can overlap colour detection.
    If either job calls ModernGL, its requests remain correctly serialised by
    the GPU service's shared worker; no duplicate context or fallback path is
    introduced here.  Exceptions retain normal future semantics and propagate
    to the export caller.
    """
    started = time.perf_counter()
    if relief_job is None:
        colour = _timed(colour_job)
        return ColourReliefDetectionJobs(
            colour=colour,
            relief=None,
            wall_seconds=time.perf_counter() - started,
        )

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="beamxp-production-detect") as executor:
        colour_future = executor.submit(_timed, colour_job)
        relief_future = executor.submit(_timed, relief_job)
        colour = colour_future.result()
        relief = relief_future.result()
    return ColourReliefDetectionJobs(
        colour=colour,
        relief=relief,
        wall_seconds=time.perf_counter() - started,
    )
