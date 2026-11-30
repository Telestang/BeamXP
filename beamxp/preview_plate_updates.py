"""2026-10-28: Replace plate pixels without resolving vehicle materials again."""

import hashlib
import json
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path

from beamxp.core.texture_cache import decoded_texture_cache
from beamxp.preview_layers import layer_plan
from beamxp.preview_materials import compose_material, corrected_materials
from beamxp.preview_plates import plate_archives, plate_pixels


class PlateArchive:
    """2026-10-28: Lazy native plate asset access; no material/DAE scan."""

    def __init__(self, paths, stack, check):
        self.archive_paths = tuple(dict.fromkeys(Path(path) for path in paths))
        self.stack, self.check, self.opened = stack, check, {}
        self.directory = None

    def asset_path(self, name):
        from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
            _texture_reference_candidates,
        )

        self.check()
        if self.directory is None:
            self.directory = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="bxplate_")))
        for candidate in _texture_reference_candidates(str(name), "vehicles/common/licenseplates/default/design.json"):
            for path in self.archive_paths:
                self.check()
                if path not in self.opened:
                    archive = self.stack.enter_context(zipfile.ZipFile(path))
                    self.opened[path] = (archive, {n.lower(): n for n in archive.namelist()})
                archive, members = self.opened[path]
                member = members.get(candidate.lower())
                if member is None:
                    continue
                target = self.directory / (hashlib.sha256(f"{path}:{member}".encode()).hexdigest() + Path(member).suffix)
                if not target.exists():
                    target.write_bytes(archive.read(member))
                return target
        raise FileNotFoundError(name)


def is_plate(material):
    return any(ref.startswith("@licenseplate-") for ref in material.get("recipe", {}).get("maps", {}))


def refresh_plate_materials(materials, definition, cache, check):
    """2026-10-28: Non-plate descriptors and pixel arrays are left untouched."""
    result, composed = [], {}
    with ExitStack() as stack:
        for material in materials:
            check()
            if not is_plate(material):
                result.append(material)
                continue
            side = material.get("plate_side", "")

            def render(recipe, side=side, material=material):
                identity = json.dumps([recipe, side == "rear", definition], sort_keys=True)
                if identity in composed:
                    return composed[identity]
                paths = recipe.get("plate_archive_paths", [material["source_zip"]])
                # 2026-10-28: Source-vehicle assets retain priority over shared
                # design mods, matching scan_vehicle_archive's search order.
                archive = PlateArchive([material["source_zip"], *plate_archives(definition), *paths], stack, check)
                maps = dict(recipe["maps"])

                def read(reference):
                    if str(reference).startswith("@licenseplate-"):
                        pixels = plate_pixels(reference, side, definition, archive, cache, check)
                        if pixels is not None:
                            maps[reference] = {"member": reference, "key": cache.store_pixels(pixels),
                                               "size": (pixels.shape[1], pixels.shape[0])}
                        return pixels
                    item = maps.get(str(reference))
                    if item is None:
                        return None
                    pixels = cache.cached_pixels(item["key"])
                    if pixels is None:
                        raise ValueError("Plate companion pixels were evicted; refresh the preview")
                    return pixels

                pixels, cutoff, translucent = compose_material(recipe["material"], read, recipe.get("paints") or None)
                recipe = {**recipe, "maps": maps, "plate_archive_paths": [str(path) for path in archive.archive_paths]}
                composed[identity] = {"key": cache.store_pixels(pixels), "size": (pixels.shape[1], pixels.shape[0]),
                                      "cutoff": cutoff, "translucent": translucent, "recipe": recipe, "layers": layer_plan(recipe)}
                return composed[identity]

            converted = render(material["recipe"])
            stock = render(material.get("stock_recipe", material["recipe"]))
            result.append({**material, **converted, "stock_key": stock["key"], "stock_size": stock["size"],
                           "stock_layers": stock["layers"], "stock_recipe": stock["recipe"]})
    return tuple(result)


def prepare_plate_edit(context, scene, cancelled):
    from beamxp.corrected_preview import check_cancelled, prepare_textured_scene
    from beamxp.preview_plates import plate_inputs
    from beamxp.preview_reuse import ready_preview, source_signature

    previous, snapshot = scene.plate_edit
    del scene.plate_edit
    check_cancelled(cancelled)
    settings = json.loads(snapshot)
    payload = previous.texture_payload
    stock = payload['plate_source']
    definition = plate_inputs(context, settings['conversion'], settings['config'], stock, stock)
    scene.texture_payload = {**payload, 'appearance': {**payload['appearance'], 'plates': definition}}
    source = source_signature(scene)
    identity = getattr(previous, 'texture_work_identity', None)
    if identity:
        scene.texture_work_identity = (source, *identity[1:])
    if geometry := getattr(previous, 'texture_geometry_edit_key', None):
        scene.texture_geometry_edit_key = (source, *geometry[1:])
    ready = ready_preview(context, previous)
    if ready is not None:
        result = update_plate_preview(context, scene, cancelled, ready=ready, retain_geometry=True)
        if result is not None:
            return {**result, 'scene': scene, 'plate_edit': True}
    # 2026-11-25: Evicted or changed source assets need normal validation.
    result = prepare_textured_scene(context, scene, cancelled)
    return result if 'scene' in result else {**result, 'scene': scene, 'plate_edit': True}


def update_plate_preview(context, scene, cancelled, *, on_materials=None, ready=None, retain_geometry=False):
    from beamxp.corrected_preview import check_cancelled, request_jobs
    from beamxp.corrected_preview_scene import apply_corrections
    from beamxp.preview_reuse import (
        archive_stamps,
        job_signature,
        ready_preview,
        remember_preview,
        source_signature,
    )

    if ready is None:
        ready = ready_preview(context, scene, ignore_plates=True)
    if ready is None:
        return None
    jobs = request_jobs(scene)
    signatures = [job_signature(job, ready.prepared) for job in jobs]
    if set(signatures) != set(ready.bundles):
        return None
    bundles = [ready.bundles[key] for key in signatures]
    definition = (scene.texture_payload.get("appearance") or {}).get("plates", {})
    check = lambda: check_cancelled(cancelled)
    check()
    if retain_geometry and ready.source == source_signature(scene):
        return ready.result
    if on_materials:
        on_materials({"progress_only": True, "pending": True, "errors": (), "progress_fraction": .2,
                      "correction_status": "Updating registration plates"})
    cache = decoded_texture_cache()
    source_materials = ready.prepared["render_materials"]
    if any(not cache.contains(item["key"]) for m in source_materials if is_plate(m)
           for recipe in (m["recipe"], m.get("stock_recipe", m["recipe"]))
           for ref, item in recipe["maps"].items() if not ref.startswith("@licenseplate-")):
        return None
    refreshed = refresh_plate_materials(source_materials, definition, cache, check)

    def identity(material):
        return (material["source_zip"], material["dae_member"], tuple(sorted(material["nodes"])),
                material["material"], material.get("plate_side", ""), tuple(material.get("states", ())))

    replacements = {identity(m): m for m in refreshed if is_plate(m)}
    corrected = {identity(m): m for m in corrected_materials(list(replacements.values()), bundles, cache)}
    materials = tuple((corrected if "uncorrected_key" in m else replacements).get(identity(m), m)
                      if is_plate(m) else m for m in ready.result["render_materials"])
    prepared = {**ready.prepared, "render_materials": refreshed}
    result = {**ready.result, "render_materials": materials, "pending": False, "progress_fraction": .9}
    if bundles and not retain_geometry:
        result["scene"], _ = apply_corrections(scene, refreshed, bundles, prepared_materials=materials)
    stamps = archive_stamps(dict.fromkeys([*(row[0] for row in ready.stamps), *plate_archives(definition)]))
    check()
    remember_preview(context, scene, stamps, prepared, result, jobs, bundles)
    return result
