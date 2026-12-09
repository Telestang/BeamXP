"""2026-10-28: UV-aware static material layers and bounded sampler binding."""

import hashlib
import json

import numpy as np

from beamxp.preview_lighting import (  # noqa: F401
    LAYER_SHADER,
    LIGHTING_SHADER,
    RESERVED_TEXTURE_UNITS,
    SAMPLERS,
)
from beamxp.preview_map_specs import MAP_SPECS, stages


def _map_array(keys):
    return "array:" + hashlib.sha256(json.dumps(keys).encode()).hexdigest()


def _layer_keys(layers):
    return tuple(dict.fromkeys(key for layer in layers for key in layer["maps"] if key))


def upgrade_sampler_plan(material, samplers=SAMPLERS):
    # 2026-12-09: Prepared descriptors are portable. Choose the binding on
    # the active GPU so cached overflow arrays can also return to individual maps.
    for field in ("layers", "stock_layers", "uncorrected_layers"):
        plan = material.get(field)
        if not plan:
            continue
        keys = plan.get("keys")
        if keys is None:
            keys = _layer_keys(plan["layers"])
        needs_array = len(keys) > samplers
        if bool(plan.get("array")) != needs_array or "keys" not in plan:
            array = _map_array(keys) if needs_array else None
            material = {**material, field: {**plan, "keys": keys, "array": array}}
    return material


def layer_plan(recipe):
    from beamxp.preview_materials import (
        base_colour_multiplier,
        colour_factor,
        enabled,
        stage_setting,
    )

    material = recipe["material"]
    pbr = float(material.get("version") or 0) >= 1.5
    layers, sizes, display_slots = [], {}, []
    for stage in stages(material):
        maps, uv, formats = [], [], []
        for names, selector, linear in MAP_SPECS:
            reference = next((stage[name] for name in names if stage.get(name)), None)
            item = recipe["maps"].get(str(reference))
            key = ("linear:" if linear else "") + item["key"] if item else None
            maps.append(key)
            uv.append(int(stage.get(selector) or 0))
            formats.append(item.get("normal_encoding", 0) if item else 0)
            if item and item.get("display"):
                display_slots.append((len(layers), len(maps) - 1, int(uv[-1] > 0)))
            if key and "size" in item:
                sizes[key] = item["size"]
        if not stage and layers:
            continue
        scale = stage.get("detailScale", [1, 1])
        if isinstance(scale, str):
            scale = scale.replace(",", " ").split()
        scale = [float(v) for v in scale[:2]]
        emissive = colour_factor(stage.get("emissiveFactor", [0, 0, 0]))[:3]
        # 2026-10-28: The editor defines emissiveIntensityNits as physical
        # luminance. Our fixed studio uses 1000 nits per display-linear unit;
        # preserve relative intensity without emulating game auto-exposure.
        if "emissiveIntensityNits" in stage:
            emissive = [value * max(0., float(stage["emissiveIntensityNits"])) / 1000 for value in emissive]
        # 2026-12-03: Material.getField in BeamNG 0.40.6 returns these PBR
        # defaults with or without a map. Maps multiply the authored factor.
        metal, rough, coat, coat_rough = (0., 1., 0., 1.) if pbr else (
            float(bool(maps[4])), 1. if maps[5] else .5, float(bool(maps[8])), 1. if maps[9] else .1)
        # 2026-10-28: materialEditor.lua uses the detail*MapStrength names;
        # defaultMat.hlsl calls these baseColorDetailFactor etc internally.
        layers.append({
            "maps": maps, "uv": uv, "formats": [formats[3], formats[11]],
            "factor": base_colour_multiplier(stage, pbr),
            "surface": [float(stage_setting(stage, "metallicFactor", metal)),
                        float(stage_setting(stage, "roughnessFactor", rough)),
                        float(stage.get("ambientOcclusionFactor", 1)), float(stage.get("normalMapStrength", 1))],
            "coat": [float(stage_setting(stage, "clearCoatFactor", coat)),
                     float(stage_setting(stage, "clearCoatRoughnessFactor", coat_rough)),
                     float(stage.get("detailNormalMapStrength", 1)), float(stage.get("specularPower", 32))],
            "emission": [*emissive, float(enabled(stage.get("emissive", False)))],
            "detail": [float(stage.get(name, 1)) for name in
                       ("detailBaseColorMapStrength", "detailMetallicMapStrength", "detailRoughnessMapStrength", "detailAoMapStrength")],
            "misc": [float(stage.get("opacityFactor", 1)), *scale, float(stage.get("detailOpacityMapStrength", 1))],
            # 2026-12-03: Materials v1.5 enables the four paint surface multipliers by
            # default. shadergen.h.hlsl/getColorPalette applies each independently.
            "flags": [float(enabled(stage_setting(stage, name, default))) for name, default in
                      (("paletteBaseColor", True), ("paletteMetallic", pbr), ("paletteRoughness", pbr), ("instanceDiffuse", False))],
            "flags2": [float(enabled(stage_setting(stage, name, default))) for name, default in
                       (("paletteClearCoat", pbr), ("paletteClearCoatRoughness", pbr), ("instanceEmissive", False), ("instanceOpacity", False))],
            "specular": colour_factor(stage.get("specular", [1, 1, 1] if maps[16] else [.04, .04, .04])),
        })
    keys = _layer_keys(layers)
    return {"layers": layers, "sizes": sizes, "pbr": pbr, "keys": keys,
            "array": _map_array(keys) if len(keys) > SAMPLERS else None,
            **({"display_slots": display_slots} if display_slots else {}),
            "emission_scale": recipe.get("emission_scale", 1.),
            "paints": recipe.get("paints") or [[1., 1., 1., 1.]] * 3,
            "paint_surface": recipe.get("paint_surface") or [[.5, 0., 0., .1]] * 3,
            "blend": material.get("translucentBlendOp", "LerpAlpha"),
            "opaque": not enabled(material.get("alphaTest", False)) and
                      not (enabled(material.get("translucent", False)) and material.get("translucentBlendOp", "LerpAlpha") != "None")}


def material_keys(material, stock=False):
    plan = material.get("stock_layers" if stock else "layers")
    if plan:
        return _layer_keys(plan["layers"])
    return (material.get("stock_key", material["key"]) if stock else material["key"],)


def gpu_keys(material, stock=False):
    plan = material.get("stock_layers" if stock else "layers")
    return (plan["array"],) if plan and plan.get("array") else material_keys(material, stock)


def bind_layers(program, plan, resident):
    def value(name, data):
        if name in program:
            program[name].value = data

    def array(name, data, dtype=np.float32):
        if name in program:
            uniform = program[name]
            values = np.asarray(data, dtype).reshape(-1, uniform.dimension)
            values = np.pad(values, ((0, max(0, uniform.array_length - len(values))), (0, 0)))
            uniform.write(values[:uniform.array_length].tobytes())

    value("layer_count", len(plan["layers"]) if plan else 0)
    # 2026-10-28: Different sampler types must have distinct units even when
    # their branch is unused; OpenGL validates all active sampler uniforms.
    value("map_array", SAMPLERS)
    if not plan:
        return
    value("layer_pbr", plan["pbr"])
    value("layer_opaque", plan["opaque"])
    value("use_map_array", bool(plan.get("array")))
    value("emission_scale", plan.get("emission_scale", 1.))
    array("paint_colors", plan["paints"])
    array("paint_surface", plan["paint_surface"])
    keys = material_keys({"layers": plan})
    if plan.get("array"):
        resident[plan["array"]][0].use(location=SAMPLERS)
    else:
        for index, key in enumerate(keys):
            # 2026-12-09: Units 11–15 hold the overflow array and forecourt lighting.
            unit = index if index < SAMPLERS else index + RESERVED_TEXTURE_UNITS
            value("albedo" if index == 0 else f"map{index}", unit)
            resident[key][0].use(location=unit)
    indices = {key: i for i, key in enumerate(keys)}
    array("map_ids", [indices.get(key, -1) for layer in plan["layers"] for key in layer["maps"]], np.int32)
    selectors = [int(channel > 0) for layer in plan["layers"] for channel in layer["uv"]]
    if axes := plan.get("display_reflection"):
        value("display_reflection", tuple(axis or 0. for axis in axes))
        for layer, channel, uv in plan["display_slots"]:
            if axes[uv] is not None:
                selectors[layer * 20 + channel] += 2
    array("map_uvs", selectors, np.int32)
    array("map_srgb", [int(not key.startswith("linear:")) for key in keys], np.int32)
    for name in ("factor", "surface", "coat", "emission", "detail", "misc", "flags", "flags2", "specular", "formats"):
        array(f"layer_{name}", [layer[name] for layer in plan["layers"]], np.int32 if name == "formats" else np.float32)
