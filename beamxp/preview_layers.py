"""2026-10-27: Draw material layers that use different authored UV channels."""

import numpy as np


def layer_plan(recipe):
    from beamxp.preview_materials import colour_factor, enabled

    material = recipe["material"]
    stages = material.get("Stages") or [material]
    stages = stages[:min(4, max(1, int(material.get("activeLayers") or len(stages))))]
    if not any(int(stage.get(field) or 0) for stage in stages
               for field in ("diffuseMapUseUV", "opacityMapUseUV", "colorPaletteMapUseUV")):
        return None
    layers, sizes = [], {}
    for stage in stages:
        def key(reference, linear=False):
            item = recipe["maps"].get(str(reference))
            if item is None:
                return None
            result = ("linear:" if linear else "") + item["key"]
            if "size" in item:
                sizes[result] = item["size"]
            return result

        base = key(stage.get("baseColorMap") or stage.get("diffuseMap") or stage.get("colorMap"))
        opacity = key(stage.get("opacityMap"), True)
        palette = key(stage.get("colorPaletteMap"), True)
        if layers and not (base or palette or stage.get("baseColorFactor") or stage.get("diffuseColor")
                           or enabled(stage.get("instanceDiffuse", False))):
            continue
        pbr = float(material.get("version") or 0) >= 1.5
        layers.append({"maps": [base, opacity, palette],
                       "factor": colour_factor(stage.get("baseColorFactor") or stage.get("diffuseColor")),
                       "options": [float(bool(base)), float(bool(opacity)),
                                   float(bool(palette) and (not pbr or enabled(stage.get("paletteBaseColor", True)))),
                                   float(stage.get("opacityFactor", 1))],
                       "uv": [int(stage.get(field) or 0) for field in ("diffuseMapUseUV", "opacityMapUseUV", "colorPaletteMapUseUV")]
                             + [float(not palette and enabled(stage.get("instanceDiffuse", False)))]})
    return {"layers": layers, "sizes": sizes, "pbr": float(material.get("version") or 0) >= 1.5,
            "paints": recipe.get("paints") or [[1., 1., 1., 1.]] * 3,
            "opaque": not enabled(material.get("alphaTest", False)) and
                      not (enabled(material.get("translucent", False)) and material.get("translucentBlendOp", "LerpAlpha") != "None")}


def material_keys(material, stock=False):
    plan = material.get("stock_layers" if stock else "layers")
    if plan:
        return tuple(key for layer in plan["layers"] for key in layer["maps"] if key)
    return (material.get("stock_key", material["key"]) if stock else material["key"],)


def bind_layers(program, plan, resident):
    def value(name, data):
        if name in program:
            program[name].value = data

    value("layer_count", len(plan["layers"]) if plan else 0)
    if not plan:
        return
    value("layer_pbr", plan["pbr"])
    value("layer_opaque", plan["opaque"])
    if "paint_colors" in program:
        program["paint_colors"].write(np.asarray(plan["paints"], np.float32)[:, :3].copy().tobytes())
    for index, layer in enumerate(plan["layers"]):
        for name in ("factor", "options", "uv"):
            value(f"layer_{name}{index}", tuple(layer[name]))
        for channel, key in enumerate(layer["maps"]):
            unit = index * 3 + channel
            value(f"layer_map{index}_{channel}", unit)
            if key:
                resident[key][0].use(location=unit)


# 2026-10-27: GLSL 330 requires constant sampler indices. Unroll the four
# engine material layers; colour and picking use exactly the same opacity.
LAYER_SHADER = """
uniform int layer_count;
uniform bool layer_pbr;
uniform bool layer_opaque;
uniform vec3 paint_colors[3];
vec3 paint_linear(vec3 value) {
    return mix(pow((value + 0.055) / 1.055, vec3(2.4)), value / 12.92, lessThanEqual(value, vec3(0.04045)));
}
vec3 paint_srgb(vec3 value) {
    return mix(1.055 * pow(max(value, vec3(0)), vec3(1.0 / 2.4)) - 0.055, value * 12.92, lessThanEqual(value, vec3(0.0031308)));
}
vec2 layer_uv(float channel) {
    vec2 uv = channel > 0.5 ? v_uv1 : v_uv;
    return vec2(uv.x, 1.0 - uv.y);
}
vec4 read_layer(sampler2D base, sampler2D opacity, sampler2D palette, vec4 factor, vec4 options, vec4 uv) {
    vec4 rgba = options.x > 0.5 ? texture(base, layer_uv(uv.x)) : vec4(1);
    if (layer_pbr) rgba.a = 1.0;
    else rgba.rgb = paint_srgb(rgba.rgb);
    rgba *= vec4(factor.rgb, layer_pbr ? 1.0 : factor.a);
    if (options.z > 0.5) {
        vec4 mask = texture(palette, layer_uv(uv.z));
        vec3 weights = mask.rgb / (mask.r + mask.g + mask.b + 1e-10);
        vec3 tint = vec3(0);
        for (int i = 0; i < 3; i++) tint += weights[i] * (layer_pbr ? paint_linear(paint_colors[i]) : paint_colors[i]);
        rgba.rgb *= tint * mask.a + (1.0 - mask.a);
    } else if (uv.w > 0.5) rgba.rgb *= paint_colors[0];
    if (options.y > 0.5) rgba.a = texture(opacity, layer_uv(uv.y)).r * (layer_pbr ? 1.0 : factor.a);
    rgba.a *= options.w;
    return rgba;
}
"""
LAYER_SHADER += "\n".join(
    f"uniform vec4 layer_factor{i}, layer_options{i}, layer_uv{i};\n"
    f"uniform sampler2D layer_map{i}_0, layer_map{i}_1, layer_map{i}_2;"
    for i in range(4))
LAYER_SHADER += "\nvec4 material_texel() {\n if (layer_count == 0) return texture(albedo, vec2(v_uv.x, 1.0-v_uv.y));\n vec4 result = vec4(1);\n"
for _index in range(4):
    LAYER_SHADER += (
        f"if (layer_count > {_index}) {{ vec4 layer = read_layer(layer_map{_index}_0, layer_map{_index}_1, layer_map{_index}_2, "
        f"layer_factor{_index}, layer_options{_index}, layer_uv{_index});\n"
        + ("result = layer;" if _index == 0 else "result.rgb = mix(result.rgb, layer.rgb, clamp(layer.a, 0.0, 1.0));") + " }\n")
LAYER_SHADER += "if (!layer_pbr) result.rgb = paint_linear(result.rgb); if (layer_opaque) result.a = 1.0; return result; }\n"
