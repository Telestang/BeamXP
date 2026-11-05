"""2026-11-04: UI bounds for props whose source origins are corrected."""

from pathlib import Path

import numpy as np

from beamxp import prop_origin_repair


def repaired_meshes(core, context, conversion):
    return set(prop_origin_repair.automatic_repairs(core, context)) | {
        mesh for mesh in conversion.get("parts", {}) if prop_origin_repair.enabled(conversion, mesh)
    }


def preview_identity(core, context, conversion, config):
    pivots = dict(prop_origin_repair.automatic_repairs(core, context))
    for mesh in repaired_meshes(core, context, conversion):
        if mesh not in pivots:
            pivots[mesh] = prop_origin_repair.declared_pivot(core, context, mesh)
    sources = []
    for mesh in sorted(pivots):
        obj = context.objects.get(mesh)
        archive = (obj.dae_source_zip or context.source_zip) if obj is not None else None
        try:
            path = Path(archive)
            stat = path.stat()
            source = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
        except (OSError, TypeError):
            source = (str(archive),)
        sources.append((mesh, pivots[mesh], source, obj.dae_path if obj is not None else ""))
    return id(context), config, tuple(sources)


def scene_entry(scene, names, *, stock):
    vertices = scene.verts_stock if stock else scene.verts_converted
    spans = {tuple(span) for name in names for span in scene.groups.get(name, ())}
    chunks = []
    for first, last, start, end in sorted(spans):
        if end <= start:
            continue
        triangles = scene.triangles[first:last]
        points = vertices[triangles]
        # 2026-11-04: A view-only instance collapses to a point in the other
        # buffer. Its hidden point must not widen the displayed surface bounds.
        visible = np.any(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]) != 0, axis=1)
        if np.any(visible):
            chunks.append(vertices[np.unique(triangles[visible])])
    if not chunks:
        return None
    points = np.concatenate(chunks)
    low, high = points.min(axis=0), points.max(axis=0)
    return {"bounds": (tuple(map(float, low)), tuple(map(float, high))),
            "center": tuple(map(float, (low + high) * .5)),
            "sample_points": points[::max(1, len(points) // 128)].tolist()}


def repaired_entries(core, context, conversion, config, entries, *, scene=None):
    meshes = repaired_meshes(core, context, conversion)
    if not meshes or config not in context.variants:
        return entries
    if scene is None:
        from beamxp import mesh_preview

        # 2026-11-04: The fallback has always shown source layout. Only its
        # source-origin repair changes here; use the same row placement as the
        # GPU without applying user movement, slot swaps, plates or exhaust.
        source_conversion = {"parts": {mesh: {"propOriginRepair": True} for mesh in meshes},
                             "variants": {config: {"build": core.BUILD_ORIGINAL}}}
        payload = core.full_vehicle_preview_payload(
            context, source_conversion, config, context.project_dir / "blender_preview", extra_meshes=meshes,
        )
        instances = [dict(item) for item in payload["instances"] if item["mesh"] in meshes]
        indices = sorted({item["dae"] for item in instances})
        remap = {old: new for new, old in enumerate(indices)}
        for item in instances:
            item["dae"] = remap[item["dae"]]
        payload = {**payload, "instances": instances, "trigger_boxes": [],
                   "dae_files": [payload["dae_files"][index] for index in indices]}
        scene = mesh_preview.build_scene(payload)
    result = dict(entries)
    for mesh in meshes:
        entry = scene_entry(scene, [mesh], stock=True)
        if entry is not None:
            result[mesh] = {**result.get(mesh, {}), **entry}
    return result
