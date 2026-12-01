"""2026-10-29: Preview/export share completed symmetry and material-group work."""

import dataclasses
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.work_cache import WorkCache
from beamxp.core.xml_cache import xml_cache_digest
from mesh_segmentation_transform.glyph_evidence_cache import EvidenceRecipe, _digest

# 2026-11-01: Namespace-independent XML hashing retains standard app keys;
# symmetry, correction and encoding algorithms are unchanged.
WORK_VERSION = 1


def work_cache(name):
    from beamxp.core.constants import USER_DATA_DIR

    budget = {"symmetry_work": 2 * 1024**3, "encoded_texture_references": 16 * 1024**2,
              "mesh_seam_extents": 256 * 1024**2}.get(name, 8 * 1024**3)
    return WorkCache(USER_DATA_DIR / "cache" / name, max_bytes=budget)


def cached_seam_extents(source_digest, symbol, geometry_ids, size, produce):
    """2026-12-01: Reuse the full authored chart boundaries across material scopes and edits."""
    from PIL import __version__ as pillow_version

    cache = work_cache("mesh_seam_extents")
    key = _digest(("uv-seam-extents-v1", source_digest, symbol, geometry_ids, size, pillow_version))
    with ExitStack() as guard:
        try:
            # 2026-12-01: A shared miss can take seconds. Join another worker's
            # calculation, using bounded lock filenames even after cache eviction.
            guard.enter_context(preparation_lock(cache.directory, key[:3]))
        except OSError:
            return produce()
        extents = cache.load(key)
        if isinstance(extents, np.ndarray) and extents.dtype == np.uint16 and extents.shape == tuple(reversed(size)):
            return extents
        extents = produce()
        cache.store(key, extents, compressed=True)
        return extents


def encoded_reference(preparation, pixels, scope, config):
    """2026-11-09: Preparation pins sources/pixels; encoding policy pins the DDS."""
    import ispc_texcomp

    return _digest(("prepared-dds-v1", WORK_VERSION, preparation, pixels, scope,
                    config.bc7_profile, config.reuse_unchanged_dds_blocks, ispc_texcomp.__version__))


def restore_encoded_dds(path, reference):
    """2026-11-09: Resolve finished bytes without opening or hashing RGBA maps."""
    key = work_cache("encoded_texture_references").load(reference)
    if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        return None
    stored = work_cache("encoded_textures").load(key)
    if stored is None:
        return None
    info, data = stored
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())
    return info


def encode_dds(path, rgba, codec, config, source, changed, encode, reference=None):
    if not config.enable_correction_work_cache:
        return encode(path, rgba, codec, config.bc7_profile, source=source, changed=changed)
    import ispc_texcomp

    identity = (_digest((WORK_VERSION, rgba, changed, codec, config.bc7_profile, ispc_texcomp.__version__)),
                hashlib.sha256(source.read_bytes()).hexdigest() if source is not None else None)
    key = _digest(identity)
    cache = work_cache("encoded_textures")
    stored = cache.load(key)
    if stored is not None:
        info, data = stored
        path.write_bytes(data.tobytes())
        if reference is not None:
            work_cache("encoded_texture_references").store(reference, key)
        return info
    info = encode(path, rgba, codec, config.bc7_profile, source=source, changed=changed)
    if path.is_file():
        stored = cache.store(key, (info, np.frombuffer(path.read_bytes(), dtype=np.uint8)))
        if stored and reference is not None:
            work_cache("encoded_texture_references").store(reference, key)
    return info


def record_types():
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as geometry
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    return tuple(value for module in (geometry, rhd) for value in vars(module).values()
                 if isinstance(value, type) and dataclasses.is_dataclass(value))


class SweepCache(dict):
    """2026-11-10: One immutable export source, shared by its per-part sweeps."""

    def __init__(self, loaded, source_digest=None):
        super().__init__()
        self.loaded = loaded
        self._source_digest = source_digest

    def source_digest(self):
        if self._source_digest is None:
            self._source_digest = xml_cache_digest(self.loaded.tree.getroot())
        return self._source_digest


def sweep_record(loaded, part, config, source_digest=None):
    if not config.enable_correction_work_cache:
        return None, None, None
    # 2026-10-29: Surrounding surfaces participate in clearance, so the whole
    # parsed DAE belongs in the key, including any in-memory edits.
    parameters = (config.crease_max, config.crease_min, config.threshold_steps,
                  config.min_region_faces, config.max_pseudo_aspect_ratio,
                  config.max_candidate_depth_ratio, config.symmetry_tolerance_metres,
                  config.direct_symmetry_tolerance_metres, config.sample_spacing_metres,
                  config.rigid_clipping_tolerance_metres)
    key = _digest((WORK_VERSION, "vertical-hull-symmetry-v4", source_digest or xml_cache_digest(loaded.tree.getroot()),
                   loaded.unit_scale, part, parameters))
    # 2026-11-08: sweep_part only augments the references matching this part.
    # Preserve every matching record's clearance neighbours, but unrelated
    # column records cannot affect this sweep or invalidate ordinary fascia.
    columns = tuple(reference for reference in config.steering_columns
                    if reference[0] in (part.key, part.node_id, part.node_name))
    if columns:
        key = _digest((key, "steering-columns-v2", columns))
    cache = work_cache("symmetry_work")
    return cache, key, cache.load(key, record_types())


def group_key(tasks, context):
    # 2026-10-29: Encoding quality and worker/display choices do not change the
    # corrected pixels. All detection, domain and sibling evidence still do.
    config = dataclasses.replace(context["config"], bc7_profile="basic",
                                 reuse_unchanged_dds_blocks=True, enable_correction_work_cache=True)
    recipe = context.get("correction_recipe")
    if recipe is None:
        recipe = EvidenceRecipe({**context, "config": config})
        context["correction_recipe"] = recipe
    return _digest((WORK_VERSION, "chart-preserving-flips-v1", recipe.key(tasks),
                    [(t.part_group_index, t.prepared_evidence, t.masks.parts_analysed,
                      t.masks.mirrored_triangles, t.masks.rigid_triangles) for t in tasks]))


def materialize(tasks, outcomes, pixels, output, context, *, hit):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for task, outcome, rgba in zip(tasks, outcomes, pixels):
        result = outcome.result
        if result is None:
            continue
        source = rhd.extract_archive_member(context["archive"], task.member)
        report = result.report
        if hit:
            outcome.log_lines = [f"  correction work cache: reused {task.member}"]
        report["source_texture_path"] = str(source)
        stem = rhd._texture_stem(task.member)
        if task.part_group_index > 1:
            stem += f"_{task.part_group_index}"
        preview = None
        result.png_path = result.dds_path = None
        if rgba is not None:
            sink = context.get("pixel_sink")
            if sink is not None:
                sink(task.member, task.part_scope, rhd.pixel_layer_bindings(report, (task.material_layer_scope,)), rgba)
            else:
                with rhd.open_cached_texture_image(source, enabled=context["config"].enable_decoded_texture_cache) as image:
                    before = np.asarray(image.convert("RGBA"), dtype=np.uint8)
                changed = np.any(rgba != before, axis=2)
                result.png_path, result.dds_path, preview, _info = rhd.write_corrected_texture(
                    source, rgba, changed, output, stem, report["layer_kind"], context["config"],
                    outcome.log_lines.append)
        report["outputs"] = {"png": str(result.png_path) if result.png_path else None,
                             "dds": str(result.dds_path) if result.dds_path else None,
                             "preview": str(preview) if preview else None}
        # 2026-10-29: Paths/timings describe this invocation, not the preview's
        # deleted temporary workspace. Correction plans remain unchanged.
        if hit:
            report["phase_timings"] = []
            report["seconds"] = result.seconds = 0.0
        (output / f"{stem}_rhd.plan.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return outcomes


def run_group(tasks, output, context, compute):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    config = context["config"]
    # 2026-10-29: Debug overlays need intermediate fields, so explicit debug
    # runs retain the normal path. Production and live preview disable them.
    if not tasks or not config.enable_correction_work_cache or config.write_debug_overlays:
        return compute(tasks, output, context)
    try:
        key = group_key(tasks, context)
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return compute(tasks, output, context)
    cache = work_cache("correction_work")
    stored = cache.load(key, record_types())
    if stored is not None:
        outcomes, pixels = stored
        if len(outcomes) == len(pixels) == len(tasks):
            return materialize(tasks, outcomes, pixels, output, context, hit=True)
    captured = {}

    def capture(member, parts, layers, rgba):
        captured[(member, tuple(p.key for p in parts), tuple(layers))] = rgba.copy()

    outcomes = compute(tasks, output, {**context, "pixel_sink": capture})
    pixels = []
    for task, outcome in zip(tasks, outcomes, strict=True):
        layers = rhd.pixel_layer_bindings(outcome.result.report, (task.material_layer_scope,)) if outcome.result else ()
        pixels.append(captured.get((task.member, tuple(p.key for p in task.part_scope), layers)))
    if (all(o.result is not None and not o.error and not o.result.companions
            and not any("failed" in line or "unavailable" in line for line in o.log_lines) for o in outcomes)
            and all(getattr(getattr(t, "prepared_evidence", None), "cacheable", True) for t in tasks)):
        # 2026-10-29: Persist before encoding mutates reports/paths. A cancelled
        # export may reuse completed groups; partial groups are never published.
        cache.store(key, (outcomes, pixels))
    return materialize(tasks, outcomes, pixels, output, context, hit=False)
