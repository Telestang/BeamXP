"""2026-10-27: Reuse completed texture work independently of mesh placement."""

import json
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
    from mesh_segmentation_transform.glyph_evidence_cache import CACHE_VERSION

    return json.dumps([PREVIEW_VERSION, CACHE_VERSION, asdict(rhd.DEFAULT_RHD_CONFIG),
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


def ready_preview(context, scene):
    ready = _READY
    if (ready is not None and ready.context is context and ready.source == source_signature(scene)
            and ready.settings == correction_settings()
            and ready.stamps == archive_stamps(row[0] for row in ready.stamps)
            and ready.geometry_stamps == archive_stamps(row[0] for row in ready.geometry_stamps)
            and materials_available(ready.result["render_materials"])):
        return ready
    return None


def remember_preview(context, scene, stamps, prepared, result, jobs, bundles):
    global _READY
    geometry_stamps = archive_stamps(Path(bundle["directory"]) / row["path"]
                                     for bundle in bundles for row in bundle.get("geometry", ()))
    if stamps is not None and geometry_stamps is not None and not result["errors"]:
        _READY = PreparedPreview(context, source_signature(scene), stamps, correction_settings(), geometry_stamps, prepared,
                                 {key: value for key, value in result.items() if key != "scene"},
                                 {job_signature(job, prepared): bundle for job, bundle in zip(jobs, bundles)})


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
