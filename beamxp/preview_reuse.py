"""2026-10-27: Reuse completed texture work independently of mesh placement."""

import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

from beamxp.core.texture_cache import decoded_texture_cache
from beamxp.preview_bindings import material_override_requests
from beamxp.preview_layers import material_keys


def source_signature(scene):
    return (tuple((s.source_zip, s.dae_member, s.nodes) for s in scene.texture_sources),
            json.dumps(scene.texture_payload.get("appearance"), sort_keys=True),
            material_override_requests(scene.texture_payload))


def correction_settings():
    from beamxp.corrected_preview import PREVIEW_VERSION
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.correction_work_cache import WORK_VERSION
    from mesh_segmentation_transform.glyph_evidence_cache import CACHE_VERSION

    return json.dumps([PREVIEW_VERSION, WORK_VERSION, CACHE_VERSION, asdict(rhd.DEFAULT_RHD_CONFIG),
                       asdict(rhd.DEFAULT_CONFIG), asdict(rhd.DEFAULT_RELIEF_DETECTION_CONFIG)], sort_keys=True)


def archive_stamps(paths):
    # 2026-10-27: This is an in-session reuse guard, not the persistent cache
    # identity. Changed/replaced archives go through the full ZIP CRC key again.
    try:
        return tuple((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
                     for path in paths for stat in (Path(path).stat(),))
    except OSError:
        return None


def job_signature(job, prepared):
    """2026-10-27: Mirror build_bundle's authoritative shared-member rule."""
    source = job["source"]
    rows = [row for row in prepared.get("part_textures", ())
            if (row["source_zip"], row["dae_member"]) == (source["source_zip"], source["dae_member"])]
    aliases = {}
    for row in rows:
        for name in set(row["names"]) - {None, ""}:
            aliases.setdefault(name, []).append(row)
    requested = set(source["glyph_nodes"]) | set(job["dependencies"]) | set(job["forced"])
    if not rows or not requested.issubset(aliases):
        # 2026-10-27: Missing binding metadata must conservatively retain every
        # dependency, including older preparation results and unresolved nodes.
        return json.dumps(job, sort_keys=True)
    glyphs = {row["names"][0] for name in source["glyph_nodes"] for row in aliases[name]}
    members = {member for name in source["glyph_nodes"] for row in aliases[name] for member in row["members"]}
    dependencies = {row["names"][0] for name in job["dependencies"] for row in aliases[name]
                    if members.intersection(row["members"])} - glyphs
    forced = {row["names"][0] for name in job["forced"] for row in aliases[name]} & (glyphs | dependencies)
    return json.dumps([source["source_zip"], source["dae_member"], sorted(glyphs),
                       sorted(dependencies), sorted(forced), job["uv_flipped"]], sort_keys=True)


def materials_available(materials):
    cache = decoded_texture_cache()
    keys = {key.removeprefix("linear:") for material in materials for stock in (False, True)
            for key in material_keys(material, stock)}
    return all(cache.contains(key) for key in keys)


@dataclass(frozen=True)
class PreparedPreview:
    context: object
    source: tuple
    stamps: tuple
    settings: str
    geometry_stamps: tuple
    prepared: dict
    result: dict
    bundles: dict


_READY = None
_HISTORY = OrderedDict()
_SOURCES = OrderedDict()


def metadata_cache():
    from beamxp.core.constants import USER_DATA_DIR
    from beamxp.core.work_cache import WorkCache

    return WorkCache(USER_DATA_DIR / "cache" / "preview_metadata", max_bytes=512 * 1024**2)


def metadata_key(kind, identity):
    return hashlib.sha256(json.dumps([1, kind, identity], sort_keys=True).encode()).hexdigest()


def load_source_preparation(identity):
    key = metadata_key("sources", identity)
    result = _SOURCES.get(key)
    if result is None:
        result = metadata_cache().load(key)
    if result is not None and materials_available(result["render_materials"]):
        _remember(_SOURCES, key, result)
        return result
    return None


def save_source_preparation(identity, result):
    key = metadata_key("sources", identity)
    _remember(_SOURCES, key, result)
    metadata_cache().store(key, result)


def _remember(cache, key, value):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > 32:
        cache.popitem(last=False)


def _persistent_identity(context, source):
    # 2026-10-29: No process object IDs in disk keys. Actual sources, resolved
    # appearance and material bindings distinguish projects/configs.
    return (str(context.source_zip), source) if hasattr(context, "source_zip") else None


def ready_preview(context, scene, *, ignore_plates=False):
    source = source_signature(scene)

    def comparable(value):
        if not ignore_plates:
            return value
        appearance = json.loads(value[1])
        if isinstance(appearance, dict):
            appearance.pop("plates", None)
        return (value[0], json.dumps(appearance, sort_keys=True), value[2])

    def valid(ready):
        return (ready is not None and ready.context is context and comparable(ready.source) == comparable(source)
            and ready.settings == correction_settings()
            and ready.stamps == archive_stamps(row[0] for row in ready.stamps)
            and ready.geometry_stamps == archive_stamps(row[0] for row in ready.geometry_stamps)
            and materials_available(ready.result["render_materials"]))

    for ready in [_READY, *reversed(_HISTORY.values())]:
        if valid(ready):
            return ready
    identity = _persistent_identity(context, source)
    if identity is not None and not ignore_plates:
        stored = metadata_cache().load(metadata_key("ready", identity))
        if stored is not None:
            try:
                ready = PreparedPreview(context=context, **stored)
                if valid(ready):
                    _remember(_HISTORY, (id(context), source), ready)
                    return ready
            except (KeyError, TypeError, ValueError):
                pass
    return None


def remember_preview(context, scene, stamps, prepared, result, jobs, bundles):
    global _READY
    geometry_stamps = archive_stamps(Path(bundle["directory"]) / row["path"]
                                     for bundle in bundles for row in bundle.get("geometry", ()))
    if stamps is not None and geometry_stamps is not None and not result["errors"]:
        _READY = PreparedPreview(context, source_signature(scene), stamps, correction_settings(), geometry_stamps, prepared,
                                 {key: value for key, value in result.items() if key != "scene"},
                                 {job_signature(job, prepared): bundle for job, bundle in zip(jobs, bundles)})
        _remember(_HISTORY, (id(context), source_signature(scene)), _READY)
        identity = _persistent_identity(context, _READY.source)
        if identity is not None:
            metadata_cache().store(metadata_key("ready", identity),
                                   {key: value for key, value in vars(_READY).items() if key != "context"})


def reuse_textured_scene(context, scene):
    """2026-10-27: Run on the geometry worker; never read or recompose pixels."""
    from beamxp.corrected_preview import request_jobs
    from beamxp.corrected_preview_scene import apply_corrections

    ready = ready_preview(context, scene)
    if ready is None:
        return scene
    signatures = [job_signature(job, ready.prepared) for job in request_jobs(scene)]
    if set(signatures) != set(ready.bundles):
        return scene
    if signatures:
        scene, _materials = apply_corrections(scene, ready.prepared["render_materials"],
                                             [ready.bundles[key] for key in signatures],
                                             prepared_materials=ready.result["render_materials"])
    scene.prepared_texture_result = ready.result
    return scene
