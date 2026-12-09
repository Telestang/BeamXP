"""Forecourt lighting for the vehicle preview's existing lamp presets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ForecourtLighting:
    mode: int
    horizon: tuple
    sky_power: tuple
    direct_power: tuple

    def bind(self, program):
        program["weather"].value = self.mode
        program["sky_power"].value = self.sky_power
        program["direct_power"].value = self.direct_power


# 2026-12-08: Irradiance multipliers are linear; horizon colours are display RGB.
DAYLIGHT = ForecourtLighting(0, (.68, .74, .80), (1., 1., 1.), (1., 1., 1.))
OVERCAST = ForecourtLighting(1, (.50, .53, .55), (.69, .73, .77), (0., 0., 0.))
MOONLIGHT = ForecourtLighting(2, (.105, .133, .183), (.020, .031, .056), (.070, .094, .135))
LAMP_WEATHER = {"Sidelights": OVERCAST, "Headlights": MOONLIGHT, "High beam": MOONLIGHT}

WEATHER_UNIFORMS = """
uniform int weather;
uniform vec3 sky_power, direct_power;
"""

SKY_VERTEX = """
#version 330
uniform mat3 ray_basis;
out vec3 sky_ray;
void main() {
    vec2 clip = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2. - 1.;
    sky_ray = ray_basis * vec3(clip, 1.);
    gl_Position = vec4(clip, .999999, 1.);
}
"""

SKY_FRAGMENT = """
#version 330
uniform int weather;
uniform vec3 horizon, moon_direction;
uniform sampler2D daylight_panorama;
in vec3 sky_ray;
out vec4 frag;

float hash(vec2 p) {
    vec3 q = fract(p.xyx * .1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f*f*(3.-2.*f);
    return mix(mix(hash(i), hash(i+vec2(1,0)), f.x),
               mix(hash(i+vec2(0,1)), hash(i+1.), f.x), f.y);
}
void main() {
    vec3 ray = normalize(sky_ray);
    float height = max(0., ray.z);
    vec3 colour;
    if (weather == 0) {
        float longitude = dot(ray.xy, ray.xy) > 1e-10 ? atan(ray.y, ray.x) : 0.;
        vec2 uv = vec2(.5 + longitude / 6.28318531, 1. - asin(clamp(height, 0., 1.)) / 1.57079633);
        // 2026-12-08: Unwrap the screen-space footprint across the longitude
        // seam so mip filtering sees the same cloud detail on both sides.
        vec2 dx = dFdx(uv), dy = dFdy(uv);
        dx.x -= round(dx.x);
        dy.x -= round(dy.x);
        vec3 sky = textureGrad(daylight_panorama, uv, dx, dy).rgb;
        colour = mix(horizon, sky, smoothstep(0., .13, height));
    } else if (weather == 1) {
        vec2 p = ray.xy / (.18 + height) * 2.2;
        mat2 turn = mat2(1.65, 1.18, -1.18, 1.65);
        float cloud = .54*noise(p);
        p = turn*p + 3.7;
        cloud += .29*noise(p) + .17*noise(turn*p + 1.9);
        vec3 ceiling = mix(vec3(.245,.265,.290), vec3(.51,.535,.555), cloud);
        colour = mix(horizon, ceiling, smoothstep(0., .42, height));
    } else {
        colour = mix(horizon, vec3(.025,.041,.078), smoothstep(0., .65, height));
        float angle = length(ray - moon_direction);
        float aa = max(fwidth(angle), .00015);
        const float moon_radius = radians(.39);
        float disc = 1. - smoothstep(moon_radius-aa*.5, moon_radius+aa*.5, angle);
        colour += vec3(.26,.31,.38)*exp(-32.*angle) + vec3(.070,.083,.10)*exp(-7.*angle);
        colour = mix(colour, vec3(.88,.90,.93), disc);
    }
    frag = vec4(colour, 1.);
}
"""
