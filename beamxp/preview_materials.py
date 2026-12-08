"""2026-10-26: Prepare display pixels from resolved BeamNG material stages."""

from __future__ import annotations

import json
from collections import OrderedDict
from contextlib import closing

import numpy as np
from PIL import Image

from beamxp.core.texture_cache import PixelReference

MAX_PREVIEW_SIZE = 2048
_CORRECTED_COMPOSITES = OrderedDict()


def normalise(value):
    return value.strip().lstrip("#").lower().removesuffix("-material").removesuffix("_material")


def enabled(value):
    return str(value).lower() in {"true", "1", "1.0"}


def stage_setting(stage, name, default):
    value = stage.get(name)
    return default if value is None else value


def colour_factor(value):
    if isinstance(value, str):
        value = value.replace(",", " ").split()
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return (1.0, 1.0, 1.0, 1.0)
    result = tuple(float(v) for v in value[:4])
    return result if len(result) == 4 else (*result, 1.0)


def base_colour_multiplier(stage, pbr):
    factor = colour_factor(stage.get("baseColorFactor") or stage.get("diffuseColor"))
    if not pbr:
        return factor
    # 2026-12-03: BeamNG 0.40.6 bakeShapeMaterialsPBR calibrates authored
    # RGB to linear as x^2.2. A (.25, .5, .75) factor bakes to (61, 128, 193)
    # after the sRGB output transfer in shadergen/permutations.h.hlsl.
    return (*(max(0., channel) ** 2.2 for channel in factor[:3]), factor[3])


def srgb_to_linear(values):
    return np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)


def linear_to_srgb(values):
    values = np.maximum(values, 0)
    return np.where(values <= .0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - .055)


def raster_paints(material, paints):
    from beamxp.preview_map_specs import stages

    # 2026-11-25: Only these stage inputs can tint the composed bitmap.
    # All paint and surface values still go to the current config's shader.
    return paints if any(stage.get("colorPaletteMap") or enabled(stage.get("instanceDiffuse"))
                         for stage in stages(material)) else ()


def compose_material(material, read, paints=None):
    """2026-10-27: Authored layers, palette paints and opacity masks."""
    from beamxp.preview_map_specs import stages as material_stages

    stages = material_stages(material) or [{}]
    layers = [(stage, read(stage.get("baseColorMap") or stage.get("diffuseMap") or stage.get("colorMap")),
               read(stage.get("opacityMap")), read(stage.get("colorPaletteMap"))) for stage in stages]
    maps = [pixels for _stage, *images in layers for pixels in images if pixels is not None]
    height = max((pixels.shape[0] for pixels in maps), default=1)
    width = max((pixels.shape[1] for pixels in maps), default=1)
    scale = min(1.0, MAX_PREVIEW_SIZE / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))

    def resized(pixels):
        image = Image.fromarray(pixels)
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.float32) / 255.0

    # 2026-10-26: shaders/common/material/shadergen/defaultMat.hlsl,
    # processLayers(): PBR colour and factors blend in linear space;
    # opacityMap samples .x independently of baseColorMap's alpha.
    pbr = float(material.get("version") or 0) >= 1.5
    palette_colors = np.array(paints or [(1., 1., 1., 1.)] * 3, np.float32)[:, :3]
    composite = None
    for index, (stage, base, mask, palette) in enumerate(layers):
        if index and not (base is not None or palette is not None or stage.get("baseColorFactor") or stage.get("diffuseColor")
                          or enabled(stage.get("instanceDiffuse", False))):
            continue
        layer = resized(base) if base is not None else np.ones((size[1], size[0], 4), np.float32)
        if pbr:
            layer[:, :, :3] = srgb_to_linear(layer[:, :, :3])
            layer[:, :, 3] = 1
        factor = np.asarray(base_colour_multiplier(stage, pbr), np.float32)
        layer *= np.array([*factor[:3], 1 if pbr else factor[3]], np.float32)
        if palette is not None and (not pbr or enabled(stage_setting(stage, "paletteBaseColor", True))):
            # 2026-10-27: shadergen.h.hlsl/getColorPalette normalises RGB
            # weights, uses alpha as paint coverage, and leaves the rest white.
            # PBR palette colours are sRGB -> linear; alphaDouble affects only A.
            weights = resized(palette)
            weights[:, :, :3] /= weights[:, :, :3].sum(axis=2, keepdims=True) + 1e-10
            colors = srgb_to_linear(palette_colors) if pbr else palette_colors
            tint = (weights[:, :, :3] @ colors) * weights[:, :, 3:] + 1 - weights[:, :, 3:]
            layer[:, :, :3] *= tint
        elif palette is None and enabled(stage.get("instanceDiffuse", False)):
            # 2026-10-27: defaultMat.hlsl/processLayers uses instanceColor0
            # directly for a layer with instanceDiffuse and no palette map.
            layer[:, :, :3] *= palette_colors[0]
        if mask is not None:
            layer[:, :, 3] = resized(mask)[:, :, 0] * (1 if pbr else factor[3])
        layer[:, :, 3] *= float(stage.get("opacityFactor", 1))
        if composite is None:
            composite = layer
        else:
            alpha = np.clip(layer[:, :, 3:], 0, 1)
            composite[:, :, :3] = composite[:, :, :3] * (1 - alpha) + layer[:, :, :3] * alpha
    if pbr:
        composite[:, :, :3] = linear_to_srgb(composite[:, :, :3])
    translucent = enabled(material.get("translucent")) and material.get("translucentBlendOp", "LerpAlpha") != "None"
    alpha_test = enabled(material.get("alphaTest"))
    if not translucent and not alpha_test:
        composite[:, :, 3] = 1
    return (np.clip(composite * 255, 0, 255).astype(np.uint8),
            float(material.get("alphaRef", 128)) / 255 if alpha_test else 0.001,
            translucent)


def prepare_materials(archive, loaded, parts, source, cache, check, errors=None, *, pixel_overrides=None, appearance=None,
                      on_progress=None, material_overrides=(), warnings=None, workers=1, source_cache=None, source_maps=None):
    from concurrent.futures import CancelledError

    from beamxp.material_inputs import MaterialInputs
    from beamxp.material_workers import MaterialBatch
    from beamxp.preview_layers import layer_plan
    from beamxp.preview_map_specs import references, stages
    from beamxp.preview_plates import plate_pixels
    from beamxp.preview_vehicle_state import (
        RENDER_STATES,
        emission_scale,
        switch_target,
    )
    from beamxp.preview_warning_textures import (
        MISSING_NORMAL,
        MISSING_TEXTURE,
        WARNING_MATERIAL,
    )
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

    records_by_alias = assets.archive_materials_by_alias(archive, include_surfaces=True)
    override_scopes = {}
    for key, path in (pixel_overrides or {}).items():
        override_scopes.setdefault(key[:-1], {})[key[-1]] = path
    prepared, descriptors, requests = {}, [], []
    inputs, batch = MaterialInputs(archive, cache), MaterialBatch()
    runtime_refs = {}
    dependencies = [set() for _part in parts]

    def warning_material(_errors, _warnings):
        check()
        item = inputs.warning(WARNING_MATERIAL).metadata
        recipe = {"material": {"diffuseMap": WARNING_MATERIAL}, "maps": {WARNING_MATERIAL: item},
                  "materials_member": "", "material_key": "WarningMaterial", "paints": ()}
        return {"key": item["key"], "size": item["size"], "cutoff": .001, "translucent": False,
                "recipe": recipe, "layers": layer_plan(recipe)}

    for part_index, part in enumerate(parts):
        groups = list(assets._material_alias_groups_for_part(loaded, part, True))
        original_aliases = {normalise(alias) for aliases in groups for alias in aliases}
        for node, original, target in material_overrides:
            if node in {part.key, part.node_id, part.node_name} and normalise(original) in original_aliases:
                groups.append((target,))
        for aliases in dict.fromkeys(groups):
            check()
            alias = normalise(aliases[0])
            # 2026-10-26: common/jbeam/materials.lua process() seeds glowMap
            # switches from gm.off. Never infer that state from a name suffix.
            off = {normalise(state.material) for name in aliases
                   for state in archive.material_switch_states.get(normalise(name), ()) if state.state == "off"}
            keys = off or {key for name in aliases for key in assets._material_alias_lookup_keys(name)}
            candidates = [record for key in keys for record in records_by_alias.get(key, ())]
            # 2026-10-28: The active slot tree can declare a different off
            # binding from other parts in the archive; include all its targets.
            for view in (appearance or {}).values():
                for name in aliases:
                    definition = view.get("glow_maps", {}).get(normalise(name), {})
                    for field in ("off", "on", "on_intense"):
                        candidates.extend(records_by_alias.get(normalise(str(definition.get(field, ""))), ()))

            def record_for(view, state, candidates=candidates, keys=keys, alias=alias, off=off, aliases=aliases):
                choices = candidates
                switch_keys = keys
                scale = 1.
                if "glow_maps" in view:
                    definitions = [view["glow_maps"][normalise(name)] for name in aliases if normalise(name) in view["glow_maps"]]
                    if definitions:
                        values = view.get("state_values", {}).get(state)
                        target, warning = switch_target(definitions[0], state, values)
                        scale = emission_scale(definitions[0], state, values)
                        if warning and warnings is not None:
                            message = f"{alias}: static state ({warning})"
                            if message not in warnings:
                                warnings.append(message)
                        switch_keys = {normalise(str(target))} if target else {normalise(name) for name in aliases}
                    else:
                        switch_keys = {normalise(name) for name in aliases}
                    choices = [record for key in switch_keys for record in records_by_alias.get(key, ())]
                # 2026-10-27: setSkin(slot.name) selects the exact declared
                # <base>.skin[_slot].<name> alias; an absent variant keeps base.
                for suffix in view.get("skins", ()):
                    variants = [record for key in switch_keys for record in records_by_alias.get(key + suffix.lower(), ())]
                    if variants:
                        choices = variants
                if not choices and warnings is not None:
                    message = f"{alias or '(unbound)'}: missing material {', '.join(sorted(switch_keys)) or '(none)'}"
                    if message not in warnings:
                        warnings.append(message)
                return min(choices, default=None, key=lambda record: (
                    assets._material_alias_match_rank(record, alias) if not off else 0,
                    record.archive_index, 0 if normalise(record.map_to) == alias else 1,
                    record.materials_member.count("/"), record.materials_member.lower(), record.key.lower())), scale

            def prepared_view(view, side, state, record_for=record_for, part=part, alias=alias, part_index=part_index):
                record, scale = record_for(view, state)
                if record is None:
                    if WARNING_MATERIAL not in prepared:
                        prepared[WARNING_MATERIAL] = batch.add(warning_material)
                    dependencies[part_index].add(prepared[WARNING_MATERIAL])
                    return prepared[WARNING_MATERIAL]
                colors = tuple(tuple(color) for color in view.get("paints", ()))
                # 2026-11-12: Atlas-sharing parts often consume the very same
                # corrected maps. Reuse their exact material/override recipe;
                # a mesh name alone cannot change the composed display pixels.
                scope = (part.key, record.materials_member, record.key)
                overrides = {**override_scopes.get(scope, {}), **override_scopes.get((*scope, alias), {})}
                override_ids = tuple(sorted((texture, ("pixels", path.key) if isinstance(path, PixelReference)
                                             else ("path", str(path))) for texture, path in overrides.items()))
                if id(record) not in runtime_refs:
                    runtime_refs[id(record)] = tuple(ref for ref in references(record.source_material) if ref.startswith("@"))
                powered = state != "Ignition off"
                display_inputs = {}
                for ref in runtime_refs[id(record)]:
                    if spec := view.get("displays", {}).get(ref.lower()):
                        if powered and spec["controller"] not in ("gauges/analogOdometer", "beamNavigator"):
                            spec = {**spec, "running": True}
                        display_inputs[ref] = spec if powered or spec["controller"] == "gauges/analogOdometer" else None
                identity = (record.archive_index, record.materials_member, record.key, override_ids, colors,
                            json.dumps(view.get("paint_surface"), sort_keys=True),
                            side, scale, json.dumps(view.get("plates"), sort_keys=True),
                            json.dumps(display_inputs, sort_keys=True) if display_inputs else None)
                if identity in prepared:
                    dependencies[part_index].add(prepared[identity])
                    return prepared[identity]
                def rasterize(errors, warnings):
                    maps = {}
                    retained = {}

                    def read(reference):
                        check()
                        if not reference:
                            return None
                        if str(reference) in retained:
                            return retained[str(reference)].read()
                        if str(reference) in maps:
                            cached = cache.cached_pixels(maps[str(reference)]["key"])
                            if cached is not None:
                                return cached
                        if str(reference).startswith("@"):
                            if reference in display_inputs:
                                spec = display_inputs[reference]
                                pixels = None
                                if spec is None:
                                    pixels = np.array([[[0, 0, 0, 255]]], np.uint8)
                                else:
                                    pixels, reason, retry = inputs.display(spec, check)
                                    notices = errors if retry else warnings
                                    if reason and notices is not None:
                                        notices.append(f"{alias}: display {reference} unavailable ({reason})")
                            else:
                                with inputs.runtime_lock:
                                    pixels = plate_pixels(reference, side, view.get("plates", {}), archive, cache, check)
                            if pixels is None and not str(reference).startswith("@licenseplate-"):
                                if warnings is not None and reference not in display_inputs:
                                    message = f"{alias}: game-generated texture unavailable: {reference}"
                                    if message not in warnings:
                                        warnings.append(message)
                                # 2026-11-30: An unavailable runtime colour/emissive
                                # input needs black instead of the neutral white map.
                                color_fields = ("baseColorMap", "diffuseMap", "colorMap", "emissiveMap")
                                if any(stage.get(field) == reference for stage in stages(record.source_material) for field in color_fields):
                                    pixels = np.array([[[0, 0, 0, 255]]], np.uint8)
                            if pixels is not None:
                                maps[str(reference)] = {"member": str(reference), "key": cache.store_pixels(pixels),
                                                        "size": (pixels.shape[1], pixels.shape[0])}
                                if display_inputs.get(reference) and pixels.shape[:2] != (1, 1):
                                    maps[str(reference)]["display"] = True
                            return pixels
                        member = assets.resolve_archive_texture_member(archive, str(reference), record.materials_member)
                        if member is None:
                            warnings.append(f"{alias}: missing texture {reference}")
                            normal = any(stage.get(field) == reference for stage in stages(record.source_material)
                                         for field in ("normalMap", "normalDetailMap", "detailNormalMap"))
                            value = inputs.warning(MISSING_NORMAL if normal else MISSING_TEXTURE)
                        else:
                            value = inputs.get(member, overrides.get(member))
                        retained[str(reference)] = value
                        maps[str(reference)] = value.metadata.copy()
                        return value.read()

                    pixels, cutoff, translucent = compose_material(record.source_material, read, colors or None)
                    for reference in references(record.source_material):
                        try:
                            read(reference)
                        except CancelledError:
                            raise
                        except Exception as exc:
                            if errors is not None:
                                errors.append(f"{alias} / {reference}: {exc}")
                    return {"key": cache.store_pixels(pixels), "cutoff": cutoff, "translucent": translucent,
                            "size": (pixels.shape[1], pixels.shape[0]), "maps": maps}

                def compute(errors, warnings):
                    check()
                    token = None
                    if source_cache is not None and not overrides and not any(
                            ref.startswith('@') for ref in references(record.source_material)):
                        token = json.dumps((record.archive_index, record.materials_member, record.key,
                                            raster_paints(record.source_material, colors)))
                    raster = source_cache.get(token, cache) if token is not None else None
                    if raster is None:
                        raster = rasterize(errors, warnings)
                        if token is not None and not errors and not warnings:
                            source_cache.put(token, raster)
                    maps = raster['maps']
                    if source_maps is not None:
                        source_maps.update((item['member'], item) for item in maps.values())
                    value = {field: raster[field] for field in ('key', 'cutoff', 'translucent', 'size')}
                    value["recipe"] = {"material": record.source_material, "maps": maps, "paints": colors,
                                       "paint_surface": view.get("paint_surface"), "emission_scale": scale,
                                       "materials_member": record.materials_member, "material_key": record.key}
                    value["layers"] = layer_plan(value["recipe"])
                    if any(ref.startswith("@licenseplate-") for ref in maps):
                        value["recipe"]["plate_archive_paths"] = [str(path) for path in archive.archive_paths]
                    return value

                prepared[identity] = batch.add(compute)
                dependencies[part_index].add(prepared[identity])
                return prepared[identity]

            plate = any("@licenseplate-" in json.dumps(record.source_material) for record in candidates)
            for side in (("", "front", "rear") if plate else ("",)):
                views = []
                requests.append((part_index, part, alias, side, plate, views))
                for state in RENDER_STATES[1:]:
                    try:
                        converted = prepared_view((appearance or {}).get("converted", {}), side, state)
                        stock = prepared_view((appearance or {}).get("stock", (appearance or {}).get("converted", {})), side, state)
                    except CancelledError:
                        raise
                    except Exception as exc:
                        if errors is not None:
                            message = f"{alias}: {exc}"
                            if message not in errors:
                                errors.append(message)
                        continue
                    views.append((state, converted, stock))
    finished, reported = set(), 0

    def completed(index):
        nonlocal reported
        if index is not None:
            finished.add(index)
        ready = sum(required <= finished for required in dependencies)
        # 2026-11-12: Report actual completions on the caller's thread, while
        # independent compositions still run. Shared recipes count once.
        if ready > reported and on_progress is not None:
            on_progress(ready / len(parts))
        reported = ready

    completed(None)
    with closing(inputs.readers):
        batch.run(workers, completed)
    for part_index, part, alias, side, plate, views in requests:
        variants = {}
        for state, converted_index, stock_index in views:
            try:
                converted = batch.result(converted_index, errors, warnings)
                stock = batch.result(stock_index, errors, warnings)
            except CancelledError:
                raise
            except Exception as exc:
                if errors is not None:
                    message = f"{alias}: {exc}"
                    if message not in errors:
                        errors.append(message)
                continue
            identity = (id(converted), id(stock))
            if identity in variants:
                variants[identity]["states"].append(state)
                continue
            descriptor = {"source_zip": source.source_zip, "dae_member": source.dae_member,
                            "nodes": tuple({part.key, part.node_id, part.node_name}), "material": alias,
                            "plate_side": side, "states": [state],
                            **converted, "stock_key": stock["key"], "stock_size": stock["size"], "stock_layers": stock["layers"]}
            if plate:
                descriptor["stock_recipe"] = stock["recipe"]
            variants[identity] = descriptor
            descriptors.append(descriptor)

    return descriptors


def corrected_materials(source_materials, bundles, cache):
    """2026-10-27: Recompose config paints/skins without rerunning surgery."""
    from beamxp.core.texture_cache import PILLOW_VERSION, PIXEL_CACHE_VERSION
    from beamxp.preview_layers import layer_plan
    from beamxp.preview_material_cache import MATERIAL_VERSION
    from beamxp.preview_reuse import metadata_cache, metadata_key

    metadata = metadata_cache(cache.directory.parent)
    corrected_maps = {}
    for bundle in bundles:
        source = bundle["source"]
        for correction in bundle.get("maps", ()):
            for node in correction["parts"]:
                for layer in correction["layers"]:
                    scope = (source["source_zip"], source["dae_member"], node, *layer)
                    corrected_maps.setdefault(scope, {})[correction["member"]] = correction["key"]
    if not corrected_maps:
        return []
    result = []
    for material in source_materials:
        recipe = material.get("recipe")
        if not recipe:
            continue
        overrides = {}
        slot = normalise(material.get("material", ""))
        for node in material["nodes"]:
            scope = (material["source_zip"], material["dae_member"], node, recipe["materials_member"], recipe["material_key"])
            overrides.update(corrected_maps.get(scope, ()))
            overrides.update(corrected_maps.get((*scope, slot), ()))
        if not any(item["member"] in overrides for item in recipe["maps"].values()):
            continue

        def read(reference, recipe=recipe, overrides=overrides):
            item = recipe["maps"].get(str(reference))
            if item is None:
                return None
            pixels = cache.cached_pixels(overrides.get(item["member"], item["key"]))
            if pixels is None:
                raise ValueError("Prepared texture pixels were evicted; refresh the preview")
            return pixels

        corrected_recipe = {**recipe, "maps": {reference: {**item, "key": overrides.get(item["member"], item["key"])}
                                               for reference, item in recipe["maps"].items()}}
        raster = {key: value for key, value in corrected_recipe.items() if key not in ('paint_surface', 'emission_scale')}
        raster['paints'] = raster_paints(recipe['material'], recipe['paints'])
        identity = metadata_key('corrected_material_raster', (MATERIAL_VERSION, PIXEL_CACHE_VERSION, PILLOW_VERSION, raster))
        composite = _CORRECTED_COMPOSITES.get(identity)
        if composite is None:
            composite = metadata.load(identity)
        if composite is None or not cache.contains(composite["key"]):
            pixels, cutoff, translucent = compose_material(recipe["material"], read, recipe["paints"] or None)
            composite = {"key": cache.store_pixels(pixels), "cutoff": cutoff, "translucent": translucent}
            # 2026-10-27: Only metadata is retained here; the bounded pixel cache
            # owns the images. Shared materials and unchanged correction maps
            # reuse their composite even when another map in the bundle changes.
            metadata.store(identity, composite)
        _CORRECTED_COMPOSITES[identity] = composite
        _CORRECTED_COMPOSITES.move_to_end(identity)
        while len(_CORRECTED_COMPOSITES) > 256:
            _CORRECTED_COMPOSITES.popitem(last=False)
        result.append({**material, **composite, "layers": layer_plan(corrected_recipe),
                       "stock_key": material.get("stock_key", material["key"]), "uncorrected_key": material["key"],
                       "uncorrected_layers": material.get("layers")})
    return result


def match_surface(surface, materials, state="Ignition off"):
    matches = [material for material in materials
               if material["source_zip"] == surface.source_zip and material["dae_member"] == surface.dae_member
               and surface.node in material["nodes"] and material["material"] == normalise(surface.material)
               and state in material.get("states", [state])]
    side = getattr(surface, "plate_side", "")
    return next((material for material in matches if material.get("plate_side", "") == side),
                next((material for material in matches if not material.get("plate_side")), None))
