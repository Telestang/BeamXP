"""2026-10-27: Reuse completed texture work independently of mesh placement."""

import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from beamxp.core.texture_cache import decoded_texture_cache
from beamxp.preview_bindings import material_override_requests
from beamxp.preview_layers import material_keys


def source_signature(scene):
    return (tuple((s.source_zip, s.dae_member, s.nodes) for s in scene.texture_sources),
            json.dumps(scene.texture_payload.get("appearance"), sort_keys=True),
            material_override_requests(scene.texture_payload))


def texture_work_identity(scene, prepared=None):
    """2026-11-08: Only resolved texture inputs coalesce pending correction work."""
    from beamxp.corrected_preview import request_jobs

    jobs = request_jobs(scene)
    if prepared is not None:
        jobs = [job_signature(job, prepared) for job in jobs]
    return (source_signature(scene), json.dumps(jobs, sort_keys=True), correction_settings(),
            scene.texture_payload.get('texture_correction_pending'), scene.texture_payload.get('texture_correction_error'),
            archive_stamps(source.source_zip for source in scene.texture_sources))


def correction_settings():
    from beamxp.corrected_preview import PREVIEW_VERSION
    from beamxp.preview_material_cache import MATERIAL_VERSION
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.correction_work_cache import WORK_VERSION
    from mesh_segmentation_transform.glyph_evidence_cache import CACHE_VERSION
    from mesh_segmentation_transform.prepared_correction import PREPARATION_VERSION

    return json.dumps([PREVIEW_VERSION, MATERIAL_VERSION, PREPARATION_VERSION, WORK_VERSION, CACHE_VERSION, asdict(rhd.DEFAULT_RHD_CONFIG),
                       asdict(rhd.DEFAULT_CONFIG), asdict(rhd.DEFAULT_RELIEF_DETECTION_CONFIG),
                       asdict(rhd.DEFAULT_GLYPH_LAB_CONFIG)], sort_keys=True)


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
    if 'build' in job:
        # 2026-11-18: Invisible configs still contribute to the build's atlas
        # and geometry decisions. Display metadata must not narrow this recipe.
        return json.dumps(job, sort_keys=True)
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
    identity = [source["source_zip"], source["dae_member"], sorted(glyphs),
                sorted(dependencies), sorted(forced), job["uv_flipped"]]
    # 2026-11-07: Column guidance affects geometry surgery even when source
    # meshes and atlas dependencies remain unchanged.
    if job.get("steering_columns"):
        identity.append(job["steering_columns"])
    if job.get('adoptable_props'):
        identity.append({'adoptable_props': job['adoptable_props']})
    if 'preview_skins' in job:
        identity.append({'preview_skins': job['preview_skins']})
    return json.dumps(identity, sort_keys=True)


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


def metadata_cache(root=None):
    from beamxp.core.constants import USER_DATA_DIR
    from beamxp.core.work_cache import WorkCache

    return WorkCache((root or USER_DATA_DIR / "cache") / "preview_metadata", max_bytes=512 * 1024**2)


def metadata_key(kind, identity):
    # 2026-11-07: Rebuild only preview metadata with WorkCache's shared-object
    # encoding; old expanded manifests cause long GC pauses during loading.
    # Corrected geometry, pixels and detection caches retain their identities.
    return hashlib.sha256(json.dumps([2, kind, identity], sort_keys=True).encode()).hexdigest()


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


def _recipe_key(identity, scene):
    from beamxp.corrected_preview import request_jobs

    return metadata_key("ready_recipe", (identity, request_jobs(scene)))


def _history_key(ready):
    return id(ready.context), ready.source, tuple(sorted(ready.bundles))


def _bundles_key(identity, signatures):
    return metadata_key("ready_bundles", (identity, sorted(signatures)))


def ready_preview(context, scene, *, ignore_plates=False):
    from beamxp.corrected_preview import request_jobs
    from beamxp.preview_texture_dependencies import matching_bundles

    source = source_signature(scene)
    jobs = request_jobs(scene)
    settings = correction_settings()

    def comparable(value):
        if not ignore_plates:
            return value
        appearance = json.loads(value[1])
        if isinstance(appearance, dict):
            appearance.pop("plates", None)
        return (value[0], json.dumps(appearance, sort_keys=True), value[2])

    def valid(ready):
        return (ready is not None and ready.context is context and comparable(ready.source) == comparable(source)
            and ready.settings == settings
            and ready.stamps == archive_stamps(row[0] for row in ready.stamps)
            and ready.geometry_stamps == archive_stamps(row[0] for row in ready.geometry_stamps)
            and materials_available(ready.result["render_materials"]))

    # 2026-11-08: Keep completed correction choices independently. An Off or
    # Move preview shares its original textures with Mirror, but its empty
    # correction bundle must not replace the completed reflected variant.
    fallback, seen = None, set()

    def matching(ready):
        bundles = matching_bundles(ready, jobs, job_signature)
        return replace(ready, bundles=bundles) if bundles is not None else None

    for ready in [_READY, *reversed(_HISTORY.values())]:
        if ready is None or id(ready) in seen:
            continue
        seen.add(id(ready))
        if valid(ready):
            if matched := matching(ready):
                return matched
            if fallback is None:
                fallback = ready
    identity = _persistent_identity(context, source)
    if identity is not None and not ignore_plates:
        cache = metadata_cache()
        source_key = metadata_key("ready", identity)
        keys = [_recipe_key(identity, scene), source_key]
        for key in keys:
            stored = cache.load(key)
            legacy = (key == source_key and isinstance(stored, dict) and "bundles" in stored)
            if isinstance(stored, dict) and isinstance(stored.get("ready_recipe"), str):
                stored = cache.load(stored["ready_recipe"])
            if stored is not None:
                try:
                    ready = PreparedPreview(context=context, **stored)
                    if valid(ready):
                        if legacy:
                            # 2026-11-08: Preserve older completed corrections
                            # before Off replaces their former source-only key.
                            preserved = _bundles_key(identity, ready.bundles)
                            if cache.store(preserved, stored):
                                cache.store(source_key, {"ready_recipe": preserved})
                        _remember(_HISTORY, _history_key(ready), ready)
                        if matched := matching(ready):
                            return matched
                        if fallback is None:
                            fallback = ready
                        preserved = _bundles_key(identity, (job_signature(job, ready.prepared) for job in jobs))
                        if preserved not in keys:
                            keys.append(preserved)
                except (KeyError, TypeError, ValueError):
                    pass
    return fallback


def remember_preview(context, scene, stamps, prepared, result, jobs, bundles):
    global _READY
    geometry_stamps = archive_stamps(Path(bundle["directory"]) / row["path"]
                                     for bundle in bundles for row in bundle.get("geometry", ()))
    if stamps is not None and geometry_stamps is not None and not result["errors"]:
        _READY = PreparedPreview(context, source_signature(scene), stamps, correction_settings(), geometry_stamps, prepared,
                                 {key: value for key, value in result.items() if key != "scene"},
                                 {job_signature(job, prepared): bundle for job, bundle in zip(jobs, bundles)})
        _remember(_HISTORY, _history_key(_READY), _READY)
        identity = _persistent_identity(context, _READY.source)
        if identity is not None:
            cache = metadata_cache()
            key = _recipe_key(identity, scene)
            stored = cache.store(key, {key: value for key, value in vars(_READY).items() if key != "context"})
            # 2026-11-08: A small latest-source pointer retains partial reuse
            # without writing the same large binding/recipe graph twice. The
            # reader still accepts earlier self-contained ready records.
            if stored:
                cache.store(_bundles_key(identity, _READY.bundles), {"ready_recipe": key})
                cache.store(metadata_key("ready", identity), {"ready_recipe": key})


def reuse_textured_scene(context, scene):
    """2026-10-27: Run on the geometry worker; never read or recompose pixels."""
    from beamxp.corrected_preview import request_jobs
    from beamxp.corrected_preview_scene import apply_corrections

    if scene.texture_payload.get('texture_correction_pending') or scene.texture_payload.get('texture_correction_error'):
        scene.texture_work_identity = texture_work_identity(scene)
        return scene
    ready = ready_preview(context, scene)
    identity = texture_work_identity(scene, ready.prepared if ready is not None else None)
    scene.texture_work_identity = identity
    if ready is None:
        return scene
    signatures = [job_signature(job, ready.prepared) for job in request_jobs(scene)]
    if set(signatures) != set(ready.bundles):
        return scene
    if signatures:
        scene, _materials = apply_corrections(scene, ready.prepared["render_materials"],
                                             [ready.bundles[key] for key in signatures],
                                             prepared_materials=ready.result["render_materials"])
    scene.texture_work_identity = identity
    scene.prepared_texture_result = ready.result
    return scene


def build_preview_scene(context, payload, sources, uv_scope, *, assembler=None, cache_dir=None):
    """2026-11-08: Assemble the final cached correction layout exactly once."""
    import weakref
    from types import SimpleNamespace

    from beamxp import mesh_preview
    from beamxp.corrected_preview import request_jobs
    from beamxp.corrected_preview_scene import corrected_payload

    probe = SimpleNamespace(texture_payload=payload, texture_sources=sources, texture_uv_scope=uv_scope)
    if assembler is not None:
        probe._assembly_cache = weakref.ref(assembler)
    ready = ready_preview(context, probe)
    signatures = [job_signature(job, ready.prepared) for job in request_jobs(probe)] if ready is not None else []
    complete = (ready is not None and set(signatures) == set(ready.bundles)
                and not payload.get('texture_correction_pending') and not payload.get('texture_correction_error'))
    # 2026-11-15: Keep completed geometry/UV surgery paired with its maps while
    # changed jobs run. Tk hides edited meshes; unchanged neighbours stay drawn.
    bundles = ([ready.bundles[key] for key in signatures] if complete else list(ready.bundles.values())) if ready else []
    target = corrected_payload(probe, bundles) if bundles else payload
    scene = assembler.build(target, cache_dir) if assembler is not None else mesh_preview.build_scene(target, cache_dir)
    scene.texture_payload, scene.texture_sources, scene.texture_uv_scope = payload, sources, uv_scope
    # 2026-11-19: Keep the rendered layout so rigid nudges can retain stitched
    # pieces/adopted props and distinguish their collapsed stock-only copies.
    scene.pose_instances = target.get('instances', ())
    scene.corrected_geometry_meshes = target.get('corrected_geometry_meshes', ())
    scene.texture_work_identity = texture_work_identity(probe, ready.prepared if ready is not None else None)
    if complete:
        scene.prepared_texture_result = ready.result
    elif ready is not None:
        scene.retained_texture_materials = ready.result['render_materials']
    from beamxp.preview_texture_dependencies import geometry_edit_scope, inert_meshes
    scene.texture_glyph_free_meshes = inert_meshes(payload, bundles)
    identity = scene.texture_work_identity
    if scope := geometry_edit_scope(request_jobs(probe)):
        scene.texture_geometry_edit_key = (identity[0], scope, *identity[2:])
    return scene
