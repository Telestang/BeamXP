"""2026-10-26: Prepare display pixels from resolved BeamNG material stages."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict

import numpy as np
from PIL import Image

MAX_PREVIEW_SIZE = 2048
_CORRECTED_COMPOSITES = OrderedDict()


def normalise(value):
    return value.strip().lstrip("#").lower().removesuffix("-material").removesuffix("_material")


def enabled(value):
    return str(value).lower() in {"true", "1", "1.0"}


def colour_factor(value):
    if isinstance(value, str):
        value = value.replace(",", " ").split()
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return (1.0, 1.0, 1.0, 1.0)
    result = tuple(float(v) for v in value[:4])
    return result if len(result) == 4 else (*result, 1.0)


def srgb_to_linear(values):
    return np.where(values <= .04045, values / 12.92, ((values + .055) / 1.055) ** 2.4)


def linear_to_srgb(values):
    values = np.maximum(values, 0)
    return np.where(values <= .0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - .055)


def compose_material(material, read, paints=None):
    """2026-10-27: Authored layers, palette paints and opacity masks."""
    stages = material.get("Stages") or [material]
    stages = [stage for stage in stages if isinstance(stage, dict)]
    active = int(material.get("activeLayers") or len(stages))
    stages = stages[:max(active, 1)]
    if not stages:
        stages = [{}]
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
        factor = np.asarray(colour_factor(stage.get("baseColorFactor") or stage.get("diffuseColor")), np.float32)
        layer *= np.array([*factor[:3], 1 if pbr else factor[3]], np.float32)
        if palette is not None and (not pbr or enabled(stage.get("paletteBaseColor", True))):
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
                      on_progress=None, material_overrides=()):
    from concurrent.futures import CancelledError

    from beamxp.preview_layers import layer_plan
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

    records = getattr(archive, "surface_materials", ()) or archive.materials
    records_by_alias = {}
    for record in records:
        for alias in record.aliases:
            for key in assets._material_alias_lookup_keys(alias):
                records_by_alias.setdefault(key, []).append(record)
    prepared, descriptors = {}, []
    for part_index, part in enumerate(parts):
        groups = list(assets._material_alias_groups_for_part(loaded, part))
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
            if not candidates:
                continue
            def record_for(view, candidates=candidates, keys=keys, alias=alias, off=off):
                choices = candidates
                # 2026-10-27: setSkin(slot.name) selects the exact declared
                # <base>.skin[_slot].<name> alias; an absent variant keeps base.
                for suffix in view.get("skins", ()):
                    variants = [record for key in keys for record in records_by_alias.get(key + suffix.lower(), ())]
                    if variants:
                        choices = variants
                return min(choices, key=lambda record: (
                    assets._material_alias_match_rank(record, alias) if not off else 0,
                    record.archive_index, 0 if normalise(record.map_to) == alias else 1,
                    record.materials_member.count("/"), record.materials_member.lower(), record.key.lower()))

            def prepared_view(view, record_for=record_for, part=part):
                record = record_for(view)
                colors = tuple(tuple(color) for color in view.get("paints", ()))
                identity = (record.materials_member, record.key, part.key if pixel_overrides else "", colors)
                if identity in prepared:
                    return prepared[identity]
                maps = {}

                def read(reference):
                    check()
                    if not reference or str(reference).startswith("@"):
                        return None
                    member = assets.resolve_archive_texture_member(archive, str(reference), record.materials_member)
                    if member is None:
                        raise FileNotFoundError(str(reference))
                    override = (pixel_overrides or {}).get((part.key, record.materials_member, record.key, member))
                    if override is not None:
                        pixels = np.load(override, allow_pickle=False)
                        key = cache.store_pixels(pixels)
                    else:
                        path = assets.extract_archive_member(archive, member)
                        pixels = cache.pixels(path)
                        key = cache.source_key(path)
                    maps[str(reference)] = {"member": member, "key": key, "size": (pixels.shape[1], pixels.shape[0])}
                    return pixels

                pixels, cutoff, translucent = compose_material(record.source_material, read, colors or None)
                prepared[identity] = {"key": cache.store_pixels(pixels), "cutoff": cutoff, "translucent": translucent,
                                      "size": (pixels.shape[1], pixels.shape[0]),
                                      "recipe": {"material": record.source_material, "maps": maps, "paints": colors,
                                                 "materials_member": record.materials_member, "material_key": record.key}}
                prepared[identity]["layers"] = layer_plan(prepared[identity]["recipe"])
                return prepared[identity]

            try:
                converted = prepared_view((appearance or {}).get("converted", {}))
                stock = prepared_view((appearance or {}).get("stock", (appearance or {}).get("converted", {})))
            except CancelledError:
                raise
            except Exception as exc:
                if errors is not None:
                    errors.append(f"{alias}: {exc}")
                continue
            descriptors.append({"source_zip": source.source_zip, "dae_member": source.dae_member,
                                "nodes": tuple({part.key, part.node_id, part.node_name}), "material": alias,
                                **converted, "stock_key": stock["key"], "stock_size": stock["size"], "stock_layers": stock["layers"]})
        if on_progress is not None:
            on_progress((part_index + 1) / len(parts))
    return descriptors


def corrected_materials(source_materials, bundles, cache):
    """2026-10-27: Recompose config paints/skins without rerunning surgery."""
    from beamxp.preview_layers import layer_plan
    result = []
    for material in source_materials:
        recipe = material.get("recipe")
        if not recipe:
            continue
        overrides = {}
        for bundle in bundles:
            source = bundle["source"]
            if (source["source_zip"], source["dae_member"]) != (material["source_zip"], material["dae_member"]):
                continue
            for correction in bundle.get("maps", ()):
                if (set(correction["parts"]).intersection(material["nodes"])
                        and [recipe["materials_member"], recipe["material_key"]] in [list(layer) for layer in correction["layers"]]):
                    overrides[correction["member"]] = correction["key"]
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
        identity = hashlib.sha256(json.dumps(corrected_recipe, sort_keys=True).encode()).hexdigest()
        composite = _CORRECTED_COMPOSITES.get(identity)
        if composite is None or not cache.contains(composite["key"]):
            pixels, cutoff, translucent = compose_material(recipe["material"], read, recipe["paints"] or None)
            composite = {"key": cache.store_pixels(pixels), "cutoff": cutoff, "translucent": translucent,
                         "layers": layer_plan(corrected_recipe)}
            # 2026-10-27: Only metadata is retained here; the bounded pixel cache
            # owns the images. Shared materials and unchanged correction maps
            # reuse their composite even when another map in the bundle changes.
            _CORRECTED_COMPOSITES[identity] = composite
        _CORRECTED_COMPOSITES.move_to_end(identity)
        while len(_CORRECTED_COMPOSITES) > 256:
            _CORRECTED_COMPOSITES.popitem(last=False)
        result.append({**material, **composite,
                       "stock_key": material.get("stock_key", material["key"]), "uncorrected_key": material["key"],
                       "uncorrected_layers": material.get("layers")})
    return result


def match_surface(surface, materials):
    return next((material for material in materials
                 if material["source_zip"] == surface.source_zip and material["dae_member"] == surface.dae_member
                 and surface.node in material["nodes"] and material["material"] == normalise(surface.material)), None)
