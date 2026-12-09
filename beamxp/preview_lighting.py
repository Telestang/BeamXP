"""Material sampling and studio or forecourt lighting (GLSL 330)."""

from beamxp.preview_daylight import SHADOW_UNIT
from beamxp.preview_projection_lighting import (
    FITTED_LAMP_SHADER,
    STREET_SHADER,
    VEHICLE_LAMP_UNIT,
)
from beamxp.preview_weather import WEATHER_UNIFORMS

# 2026-12-08: Material maps and their overflow array precede the fitted
# lamp data, cookies, lamp shadows and sun shadows on a 16-sampler GL device.
SAMPLERS = VEHICLE_LAMP_UNIT - 1
RESERVED_TEXTURE_UNITS = SHADOW_UNIT + 1 - SAMPLERS

_LAYER_SHADER = """
uniform int layer_count;
uniform bool layer_pbr, layer_opaque, use_map_array;
uniform float emission_scale;
uniform vec2 display_reflection;
uniform sampler2DArray map_array;
uniform int map_ids[80], map_uvs[80], map_srgb[80];
uniform vec4 paint_colors[3], paint_surface[3];
uniform vec4 layer_factor[4], layer_surface[4], layer_coat[4], layer_emission[4];
uniform vec4 layer_detail[4], layer_misc[4], layer_flags[4], layer_flags2[4], layer_specular[4];
uniform ivec2 layer_formats[4];
vec3 paint_linear(vec3 value) {
    return mix(pow((value + 0.055) / 1.055, vec3(2.4)), value / 12.92, lessThanEqual(value, vec3(0.04045)));
}
vec3 paint_srgb(vec3 value) {
    return mix(1.055 * pow(max(value, vec3(0)), vec3(1.0 / 2.4)) - 0.055, value * 12.92, lessThanEqual(value, vec3(0.0031308)));
}
// MAP_DECLARATIONS
vec4 sample_map(int index, vec2 uv) {
    if (use_map_array) {
        vec4 value = texture(map_array, vec3(uv, float(index)));
        if (map_srgb[index] != 0) value.rgb = paint_linear(value.rgb);
        return value;
    }
    // MAP_LOOKUP
    return vec4(1);
}
vec2 map_uv(int layer, int channel) {
    int selector = map_uvs[layer * 20 + channel];
    bool second = (selector & 1) != 0;
    vec2 uv = second ? v_uv1 : v_uv;
    if (selector >= 2) uv.x = (second ? display_reflection.y : display_reflection.x) - uv.x;
    return uv;
}
vec4 read_map(int layer, int channel, vec4 fallback) {
    int index = map_ids[layer * 20 + channel];
    if (index < 0) return fallback;
    vec2 uv = map_uv(layer, channel);
    if (channel >= 10 && channel <= 15) uv *= layer_misc[layer].yz;
    return sample_map(index, vec2(uv.x, 1.0 - uv.y));
}
bool has_map(int layer, int channel) { return map_ids[layer * 20 + channel] >= 0; }
vec3 detail_blend(vec3 base, vec3 detail, float strength) {
    return clamp(base + (detail * 2.0 - 1.0) * max(strength, 0.0), 0.0, 1.0);
}
float scalar_map(int layer, int base, int detail, float strength) {
    return detail_blend(read_map(layer, base, vec4(1)).rrr, read_map(layer, detail, vec4(.5)).rrr, strength).r;
}
vec4 palette_weights(int layer) {
    vec4 mask = read_map(layer, 2, vec4(0));
    mask.rgb /= dot(mask.rgb, vec3(1)) + 1e-10;
    return vec4(mask.rgb * mask.a, 1.0 - mask.a);
}
vec4 palette_color(int layer) {
    vec4 weights = palette_weights(layer), result = vec4(weights.a);
    for (int i = 0; i < 3; i++) result += weights[i] * vec4(layer_pbr ? paint_linear(paint_colors[i].rgb) : paint_colors[i].rgb, paint_colors[i].a);
    return result;
}
vec4 palette_surface(int layer) {
    vec4 weights = palette_weights(layer), result = vec4(weights.a);
    for (int i = 0; i < 3; i++) result += weights[i] * paint_surface[i];
    return result;
}
vec4 read_layer_color(int layer) {
    vec4 rgba = read_map(layer, 0, vec4(1));
    if (layer_pbr) rgba.a = 1.0;
    else rgba.rgb = paint_srgb(rgba.rgb);
    vec3 detail = read_map(layer, 10, vec4(.5)).rgb;
    if (!layer_pbr && has_map(layer, 10)) detail = paint_srgb(detail);
    if (has_map(layer, 10)) rgba.rgb = detail_blend(rgba.rgb, detail, layer_detail[layer].x);
    rgba *= vec4(layer_factor[layer].rgb, layer_pbr ? 1.0 : layer_factor[layer].a);
    if (!layer_pbr && has_map(layer, 17)) {
        vec4 overlay = read_map(layer, 17, vec4(0));
        rgba.rgb = mix(rgba.rgb, paint_srgb(overlay.rgb), overlay.a);
    }
    if (has_map(layer, 2)) {
        if (!layer_pbr || layer_flags[layer].x > .5) rgba.rgb *= palette_color(layer).rgb;
    } else if (layer_flags[layer].w > .5) rgba.rgb *= paint_colors[0].rgb;
    if (has_map(layer, 1)) {
        float mask = read_map(layer, 1, vec4(1)).r;
        rgba.a = layer_pbr ? mask : rgba.a * mask;
    }
    rgba.a *= layer_misc[layer].x;
    if (has_map(layer, 15)) rgba.a *= detail_blend(vec3(1), read_map(layer, 15, vec4(.5)).rrr, layer_misc[layer].w).r;
    if (layer_flags2[layer].w > .5) rgba.a *= paint_colors[0].a * 2.0;
    return rgba;
}
vec4 material_texel() {
    if (layer_count == 0) return texture(albedo, vec2(v_uv.x, 1.0-v_uv.y));
    vec4 result = vec4(1);
    for (int i = 0; i < 4; i++) {
        if (i >= layer_count) break;
        vec4 layer = read_layer_color(i);
        result = mix(result, layer, i == 0 ? 1.0 : clamp(layer.a, 0.0, 1.0));
    }
    if (!layer_pbr) result.rgb = paint_linear(result.rgb);
    if (layer_opaque) result.a = 1.0;
    return result;
}
"""


def layer_shader(samplers):
    names = ["albedo"] + [f"map{i}" for i in range(1, samplers)]
    declarations = "\n".join(f"uniform sampler2D {name};" for name in names[1:])
    lookups = "\n".join(f"if (index == {i}) return texture({name}, uv);" for i, name in enumerate(names))
    return _LAYER_SHADER.replace("// MAP_DECLARATIONS", declarations).replace("// MAP_LOOKUP", lookups)


LAYER_SHADER = layer_shader(SAMPLERS)


# 2026-10-28: Texture semantics follow defaultMat.hlsl/processLayers and
# shadergen.h.hlsl/decodeNormal.
LIGHTING_SHADER = WEATHER_UNIFORMS + """
uniform vec3 sun_view, up_view;
uniform mat4 view;
""" + FITTED_LAMP_SHADER + STREET_SHADER + """
float daylight_fill(vec3 n) {
    return .27 + .30 * (.5 + .5 * dot(n, up_view));
}
float direct_visibility() {
    if (weather == 1) return 0.;
    vec2 gradient = receiver_gradient();
    return min(sun_visibility(0., gradient), sun_visibility(1., gradient));
}
vec3 outdoor_reflection(vec3 direction, float roughness) {
    float elevation = dot(direction, up_view);
    float sky = smoothstep(-.08 - .5*roughness, .16 + .5*roughness, elevation);
    return sky_power * mix(vec3(.16,.15,.14), vec3(.63,.71,.80), sky);
}
vec3 unit_vector(vec3 value, vec3 fallback) {
    float length2 = dot(value, value);
    return length2 > 1e-12 ? value * inversesqrt(length2) : fallback;
}
vec3 decode_normal(vec4 value, int encoding) {
    vec3 normal;
    if (encoding != 0) {
        vec2 xy = (encoding == 2 ? value.ag : encoding == 3 ? value.gr : value.rg) * 2.0 - 1.0;
        normal = vec3(xy, sqrt(max(0.0, 1.0 - dot(xy, xy))));
    } else normal = value.rgb * 2.0 - 1.0;
    normal.y = -normal.y;
    return unit_vector(normal, vec3(0, 0, 1));
}
vec3 tangent_normal(vec3 map_normal, vec2 uv, vec3 n) {
    vec3 dx = dFdx(v_viewpos), dy = dFdy(v_viewpos);
    vec2 tx = dFdx(uv), ty = dFdy(uv);
    float determinant = tx.x * ty.y - tx.y * ty.x;
    if (abs(determinant) < 1e-12) return n;
    vec3 t = (dx * ty.y - dy * tx.y) / determinant;
    vec3 b = (dy * tx.x - dx * ty.x) / determinant;
    t = unit_vector(t - n * dot(n, t), vec3(1, 0, 0));
    b = unit_vector(b - n * dot(n, b) - t * dot(t, b), cross(n, t));
    return unit_vector(t * map_normal.x + b * map_normal.y + n * map_normal.z, n);
}
vec3 surface_normal(int layer, vec3 geometric) {
    vec3 n = geometric;
    vec3 base_normal = vec3(0, 0, 1);
    if (has_map(layer, 3)) {
        vec3 value = decode_normal(read_map(layer, 3, vec4(.5, .5, 1, 1)), layer_formats[layer].x);
        value.xy *= layer_surface[layer].w;
        base_normal = normalize(value);
        n = tangent_normal(base_normal, map_uv(layer, 3), geometric);
    }
    if (has_map(layer, 11)) {
        vec3 value = decode_normal(read_map(layer, 11, vec4(.5, .5, 1, 1)), layer_formats[layer].y);
        value.xy *= layer_coat[layer].z;
        if (!has_map(layer, 3) || map_uvs[layer * 20 + 3] == map_uvs[layer * 20 + 11]) {
            base_normal.xy += value.xy;
            return tangent_normal(normalize(base_normal), map_uv(layer, 11) * layer_misc[layer].yz, geometric);
        }
        vec3 detail = tangent_normal(normalize(value), map_uv(layer, 11) * layer_misc[layer].yz, geometric);
        n = unit_vector(n + detail - geometric, geometric);
    }
    return n;
}
vec3 fresnel(vec3 f0, float cosine) { return f0 + (1.0 - f0) * pow(1.0 - cosine, 5.0); }
vec3 direct_light(vec3 n, vec3 v, vec3 l, vec3 base, vec3 f0, float roughness, float metal) {
    vec3 h = normalize(v + l);
    float nv = max(dot(n, v), .001), nl = max(dot(n, l), 0.0), nh = max(dot(n, h), 0.0);
    float a = max(roughness * roughness, .0025), a2 = a*a;
    float d = a2 / (3.14159 * pow(nh*nh*(a2-1.0)+1.0, 2.0));
    float k = pow(roughness + 1.0, 2.0) / 8.0;
    float g = nv/(nv*(1.0-k)+k) * nl/(nl*(1.0-k)+k);
    vec3 f = fresnel(f0, max(dot(h, v), 0.0));
    return ((1.0-f)*(1.0-metal)*base + d*g*f/max(4.0*nv*nl, .001)) * nl;
}
vec3 studio(vec3 direction, float roughness) {
    float sky = smoothstep(-.6, .7, direction.y);
    float box = pow(max(dot(direction, normalize(vec3(-.4, .7, 1))), 0.0), mix(100.0, 2.0, roughness));
    return mix(vec3(.12, .13, .15), vec3(.65, .68, .72), sky) + box * .8;
}
vec3 material_lighting(vec3 base, vec3 geometric) {
    vec3 v = unit_vector(-v_viewpos, vec3(0, 0, 1));
    vec3 n = geometric, emission = vec3(0), specular = vec3(.04);
    float metallic = 0.0, roughness = .5, ao = 1.0, coat = 0.0, coat_rough = .1;
    for (int i = 0; i < 4; i++) {
        if (i >= layer_count) break;
        vec4 color = read_layer_color(i);
        float weight = i == 0 ? 1.0 : clamp(color.a, 0.0, 1.0);
        vec4 paint = palette_surface(i);
        float m = layer_surface[i].x * scalar_map(i, 4, 12, layer_detail[i].y);
        float r = layer_surface[i].y * scalar_map(i, 5, 13, layer_detail[i].z);
        float a = layer_surface[i].z * scalar_map(i, 6, 14, layer_detail[i].w);
        float c = layer_coat[i].x * read_map(i, 8, vec4(1)).r;
        float cr = layer_coat[i].y * read_map(i, 9, vec4(1)).r;
        if (has_map(i, 2)) {
            m *= layer_flags[i].y > .5 ? paint.y : 1.0;
            r *= layer_flags[i].z > .5 ? paint.x : 1.0;
            c *= layer_flags2[i].x > .5 ? paint.z : 1.0;
            cr *= layer_flags2[i].y > .5 ? paint.w : 1.0;
        }
        vec3 e = layer_emission[i].rgb * read_map(i, 7, vec4(1)).rgb;
        if (layer_flags2[i].z > .5) e *= has_map(i, 2) ? palette_color(i).rgb : paint_colors[0].rgb;
        if (!layer_pbr && layer_emission[i].w > .5) e = paint_linear(color.rgb);
        if (has_map(i, 19)) e += read_map(i, 19, vec4(0)).rgb * base;
        vec3 s = layer_specular[i].rgb * read_map(i, 16, vec4(1)).rgb;
        if (!layer_pbr && has_map(i, 18)) s = mix(s, vec3(1), read_map(i, 18, vec4(0)).a);
        n = unit_vector(mix(n, surface_normal(i, geometric), weight), geometric);
        metallic = mix(metallic, m, weight); roughness = mix(roughness, r, weight);
        ao = mix(ao, a, weight); coat = mix(coat, c, weight); coat_rough = mix(coat_rough, cr, weight);
        emission = mix(emission, e, weight); specular = mix(specular, s, weight);
    }
    metallic = clamp(metallic, 0.0, 1.0); roughness = clamp(roughness, .045, 1.0);
    ao = clamp(ao, 0.0, 1.0); coat = clamp(coat, 0.0, 1.0);
    vec3 f0 = layer_pbr ? mix(vec3(.04), base, metallic) : specular;
    vec3 reflection = reflect(-v, n);
    if (forecourt_daylight) {
        vec3 sun = direct_power * direct_visibility() * (.43 / dot(sun_view, up_view));
        float nv = clamp(dot(n, v), 0., 1.);
        vec3 color = base * (1.-metallic) * daylight_fill(n) * sky_power * ao;
        if (street_count > 0) color += base * (1.-metallic) * street_fill(n) * ao;
        vec3 world_normal = transpose(mat3(view)) * n;
        for (int i = baked_lamp_count; i < lamp_count; i++) {
            vec3 to_light;
            vec3 radiance = lamp_radiance(i, world_normal, to_light);
            if (any(greaterThan(radiance, vec3(0.))))
                color += direct_light(n, v, mat3(view) * to_light, base, f0, roughness, metallic) * radiance;
        }
        // 2026-12-07: Limit the specular peak to the angular extent of the
        // softened sun when a smooth painted panel passes through its highlight.
        color += direct_light(n, v, sun_view, base, f0, max(.17, roughness), metallic) * sun;
        color += outdoor_reflection(reflection, roughness) * fresnel(f0, nv) * ao * (1.-.5*roughness);
        color *= 1. - .04*coat;
        color += coat * (outdoor_reflection(reflection, coat_rough) * fresnel(vec3(.04), nv) * ao
                      + direct_light(n, v, sun_view, vec3(0.), vec3(.04), max(.17, coat_rough), 0.) * sun);
        return color + emission * emission_scale;
    }
    vec3 color = base * (1.0-metallic) * .32 * ao;
    color += direct_light(n, v, normalize(vec3(-.45, .65, 1)), base, f0, roughness, metallic) * .75;
    color += direct_light(n, v, normalize(vec3(.8, .1, .6)), base, f0, roughness, metallic) * .25;
    color += studio(reflection, roughness) * fresnel(f0, max(dot(n, v), 0.0)) * ao * (1.0 - .5 * roughness);
    color *= 1.0 - .04 * coat;
    color += coat * studio(reflection, clamp(coat_rough, .045, 1.0)) * fresnel(vec3(.04), max(dot(n, v), 0.0));
    return color + emission * emission_scale;
}
"""
