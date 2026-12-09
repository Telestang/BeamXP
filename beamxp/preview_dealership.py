"""Perryngton's BeamXP Automotive forecourt for the textured vehicle viewer."""

import io
import json
import time
import weakref
from functools import cache, lru_cache
from pathlib import Path

import moderngl
import numpy as np
from PIL import Image

from beamxp.preview_daylight import INWARD, SHADOW_SHADER, WORLD_SUN, VehicleShadows
from beamxp.preview_projection_lighting import (
    LENS_UV_MIN,
    PROJECTOR_SHADER,
    STREET_COLOUR,
    STREET_LAMP_SURFACE,
    VERTEX_LIGHT_OFFSET,
    ForecourtProjectors,
    diffuser_axes,
)
from beamxp.preview_weather import (
    DAYLIGHT,
    MOONLIGHT,
    SKY_FRAGMENT,
    SKY_VERTEX,
    WEATHER_UNIFORMS,
)

SKY = DAYLIGHT.horizon
GL_SAMPLE_ALPHA_TO_COVERAGE = 0x809E
GL_SAMPLE_ALPHA_TO_ONE = 0x809F
COURTYARD_SURFACE = 1
STREET_SURFACE = 2
FOLIAGE_SURFACE = 3
MARKING_RGB = (222, 220, 213)

VERTEX_SHADER = """
#version 330
#define VERTEX_LIGHT_OFFSET """ + str(VERTEX_LIGHT_OFFSET) + """
uniform mat4 mvp;
uniform mat4 shadow_matrix;
uniform vec3 origin;
uniform vec2 inward;
uniform float setback;
uniform float parking_height;
uniform sampler2D lighting;
in vec3 position;
in vec2 uv;
in float daylight;
in vec2 weather_uv;
out vec2 texcoord;
out vec2 weather_coord;
out vec2 relative_position;
out vec2 yard_xy;
centroid out vec4 light;
centroid out vec2 light_uv;
out vec3 shadow_coord;
out vec3 world_position;
void main() {
    vec2 right = vec2(inward.y, -inward.x);
    relative_position = right * position.x + inward * (position.y + setback);
    yard_xy = position.xy;
    vec4 world = vec4(origin + vec3(relative_position, position.z - parking_height), 1.0);
    gl_Position = mvp * world;
    world_position = world.xyz;
    shadow_coord = (shadow_matrix * world).xyz * .5 + .5;
    texcoord = uv;
    weather_coord = weather_uv;
    // 2026-12-07: Small surfaces carry vertex light. Larger faces index
    // texel centres in a static lightmap using the same vertex attribute.
    ivec2 size = textureSize(lighting, 0);
    int index = daylight < 0. ? int(-daylight) - 1 : int(daylight) - VERTEX_LIGHT_OFFSET;
    ivec2 pixel = ivec2(index % size.x, index / size.x);
    light_uv = daylight < 0. ? (vec2(pixel) + .5) / vec2(size) : vec2(-1.);
    if (daylight >= VERTEX_LIGHT_OFFSET) {
        light = texelFetch(lighting, pixel, 0);
    } else {
        int packed_light = int(max(daylight, 0.));
        vec2 rg = daylight >= 256. ? vec2((packed_light >> 8) - 1, packed_light & 255) / 255. : vec2(daylight);
        light = vec4(rg, 0., 0.);
    }
}
"""

FRAGMENT_SHADER = f"""
#version 330
#define COURTYARD_SURFACE {COURTYARD_SURFACE}
#define STREET_SURFACE {STREET_SURFACE}
#define FOLIAGE_SURFACE {FOLIAGE_SURFACE}
#define STREET_LAMP_SURFACE {STREET_LAMP_SURFACE}
#define LENS_UV_MIN {LENS_UV_MIN}
#define STREET_COLOUR vec3{STREET_COLOUR}
""" + SHADOW_SHADER + WEATHER_UNIFORMS + PROJECTOR_SHADER + """
uniform sampler2D albedo;
uniform sampler2D road_mask;
uniform sampler2D grass;
uniform sampler2D asphalt_grain;
uniform sampler2D weathering;
uniform sampler2D lighting;
uniform vec3 paint_colour;
uniform int surface_mode;
uniform bool occlusion_only;
uniform float shadow_strength;
uniform vec2 half_size;
uniform vec3 horizon;
uniform vec4 bounds_xy;
uniform float corner_radius;
uniform float samples;
in vec2 texcoord;
in vec2 weather_coord;
in vec2 relative_position;
in vec2 yard_xy;
centroid in vec4 light;
centroid in vec2 light_uv;
out vec4 frag;
float vehicle_sun_blocked() {
    if (!forecourt_daylight || weather == 1) return 0.;
    vec2 gradient = receiver_gradient();
    float blocked = 1. - sun_visibility(0., gradient);
    if (blocked == 0.) return 0.;
    return blocked * sun_visibility(1., gradient);
}
vec3 yard_illumination(vec3 normal) {
    vec4 baked = light_uv.x < 0. ? light : texture(lighting, light_uv);
    if (weather == 0) {
        float visibility = 1. - .43 * vehicle_sun_blocked();
        if (lamp_count == 0) return vec3(baked.r * pow(visibility, 1./2.2));
        return pow(vec3(pow(baked.r, 2.2) * visibility) + projected_diffuse(normal), vec3(1./2.2));
    }
    vec2 linear = pow(baked.rg, vec2(2.2));
    vec3 irradiance = sky_power * linear.g;
    if (weather != 1)
        irradiance += direct_power * max(0., linear.r - linear.g) * (1. - vehicle_sun_blocked());
    if (baked_lamp_count > 0) irradiance += STREET_COLOUR * baked_street_energy(baked.ba);
    if (lamp_count > baked_lamp_count) irradiance += projected_diffuse(normal);
    return pow(irradiance, vec3(1./2.2));
}
vec3 dirtyAsphalt(vec3 colour, vec3 aggregate, float paved) {
    if (weather_coord.x <= 0.) return colour;
    vec3 wear = texture(weathering, weather_coord).rgb * paved;
    // 2026-12-07: Low spots stay damp; exposed soil and lighter silt settle
    // between the stones. Keep the fine asphalt aggregate visible through both.
    colour *= 1. - wear.r * vec3(.38, .40, .43);
    vec3 grain = mix(vec3(1.), aggregate, .56);
    colour = mix(colour, vec3(.32, .264, .185)*grain, .78*wear.g);
    return mix(colour, vec3(.51, .46, .37)*grain, .64*wear.b);
}

void main() {
    // 2026-12-09: Take the derivatives before coverage discards neighbouring fragments.
    vec3 normal = vec3(0.);
    if (!occlusion_only && lamp_count > baked_lamp_count) normal = projector_receiver_normal();
    vec2 margin = min(yard_xy - bounds_xy.xy, bounds_xy.zw - yard_xy);
    float edge = min(margin.x, margin.y);
    if (max(margin.x, margin.y) < corner_radius) {
        edge = corner_radius - length(vec2(corner_radius) - margin);
    }
    float fade = 1.0;
    float alpha = 1.0;
    if (edge < 3.0) {
        fade = sqrt(smoothstep(0.0, 3.0, edge));
        float noise = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(.06711056, .00583715))));
        alpha = floor(fade * samples + noise) / samples;
        if (alpha <= 0.0) discard;
    }
    if (surface_mode == FOLIAGE_SURFACE) {
        // 2026-12-07: At a distance a whole spray of needles occupies part
        // of a pixel. Retain its filtered coverage in both colour and depth.
        vec4 leaf = texture(albedo, texcoord);
        if (leaf.a < .002) discard;
        float noise = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy),
                            vec2(.06711056, .00583715)) + fract(float(gl_PrimitiveID) * .618034)));
        float coverage = leaf.a * alpha;
        if (samples <= 1.) {
            if (coverage <= noise) discard;
            alpha = 1.;
        } else {
            float transition = max(.00001, min(1./samples, 2.*min(coverage, 1.-coverage)));
            alpha = clamp((coverage-noise)/transition + .5, 0., 1.);
            if (alpha <= 0.) discard;
        }
        frag = vec4(occlusion_only ? vec3(0.) : mix(horizon, leaf.rgb / leaf.a * yard_illumination(normal), fade), alpha);
        return;
    }
    if (occlusion_only) {
        if (texture(albedo, texcoord).a < 0.5) discard;
        frag = vec4(0.0, 0.0, 0.0, alpha);
        return;
    }
    vec3 rgb;
    if (surface_mode == COURTYARD_SURFACE) {
        vec4 coverage = texture(road_mask, texcoord);
        vec3 aggregate = texture(albedo, yard_xy / 2.0).rgb * 2.0;
        vec3 asphalt = aggregate * coverage.b;
        // 2026-12-06: Grass 004 covers 1.4 metres. Its coarse colour also breaks up
        // the repeat in yard coordinates, so the verge stays fixed when parking changes.
        vec2 turfUV = yard_xy / 1.4;
        vec2 dx = dFdx(turfUV), dy = dFdy(turfUV);
        rgb = asphalt;
        if (coverage.r < 1.0) {
            mat2 turn = mat2(.8, .6, -.6, .8);
            float green = textureLod(grass, yard_xy / 12.0 + vec2(.32, .57), 6.0).g;
            // 2026-12-07: The graded turf's coarse green channel centres on .408.
            float patch = smoothstep(.394, .422, green);
            vec3 turf = textureGrad(grass, turfUV, dx, dy).rgb;
            vec3 crossTurf = textureGrad(grass, turn * turfUV + vec2(.43, .27), turn * dx, turn * dy).rgb;
            vec3 verge = mix(turf, crossTurf, patch)
                       * mix(vec3(1.025, .970, .945), vec3(.970, 1.030, 1.045), patch);
            verge = mix(verge, verge * vec3(.82, .65, .51), coverage.a);
            rgb = mix(verge, asphalt, coverage.r);
        }
        // 2026-12-06: At close range the aggregate breaks through thin paint
        // at a worn edge. Keep ordinary filtered coverage at a distance.
        float paint = coverage.g;
        vec2 footprint = fwidth(texcoord) * vec2(textureSize(road_mask, 0));
        if (paint > 0.0) {
            float edgeDetail = 1.0 - smoothstep(.5, 1.5, max(footprint.x, footprint.y));
            float stone = dot(aggregate, vec3(.299, .587, .114));
            float deposit = smoothstep(.26, .65, paint + .48 * (stone - 1.0));
            paint = mix(paint, deposit * min(1.0, 1.12 * paint), edgeDetail);
            rgb = mix(rgb, paint_colour * mix(vec3(1.0), aggregate, .23), paint);
        }
        if (coverage.r > 0.) rgb = dirtyAsphalt(rgb, aggregate, coverage.r);
        float radius = length(relative_position / half_size);
        rgb *= 1.0 - shadow_strength * (1.0 - smoothstep(0.45, 1.15, radius));
    } else if (surface_mode == STREET_SURFACE) {
        vec3 wearAndPaint = texture(albedo, texcoord).rgb;
        vec3 grain = 2.0 * texture(asphalt_grain, yard_xy / 2.0).rgb;
        float grainStrength = mix(.65, .18, smoothstep(.55, .80, wearAndPaint.r));
        rgb = dirtyAsphalt(wearAndPaint * mix(vec3(1.0), grain, grainStrength), grain, 1.);
    } else {
        vec4 surface = texture(albedo, texcoord);
        if (surface.a < 0.5) discard;
        if (weather == 2 && surface_mode == STREET_LAMP_SURFACE && texcoord.y > LENS_UV_MIN) {
            frag = vec4(mix(horizon, vec3(1., .92, .78) * (.62 + .52 * surface.rgb), fade), alpha);
            return;
        }
        if (weather_coord.x > 0.) {
            // 2026-12-07: Deposit, damp growth and chalking modify the dry
            // albedo before lighting. Their atlas stays fixed to the surface.
            vec3 wear = texture(weathering, weather_coord).rgb;
            surface.rgb *= 1. - wear.r * vec3(.44, .47, .51);
            surface.rgb = mix(surface.rgb, vec3(.22, .235, .155), .57 * wear.g);
            surface.rgb = mix(surface.rgb, vec3(.74, .72, .67), .39 * wear.b);
        }
        rgb = surface.rgb;
    }
    frag = vec4(mix(horizon, rgb * yard_illumination(normal), fade), alpha);
}
"""


@cache
def daylight_panorama():
    path = Path(__file__).resolve().parents[1] / "assets" / "forecourt_materials" / "daylight_sky.jpg"
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


@lru_cache(maxsize=1)
def load_forecourt():
    # 2026-12-08: Decode the panorama on the forecourt loader thread. GL uploads
    # consume these same pixels when they reach the sky in the upload queue.
    daylight_panorama()
    path = Path(__file__).resolve().parents[1] / "assets" / "perryngton_forecourt.npz"
    with np.load(path, allow_pickle=False) as data:
        @cache
        def pixels(name):
            with Image.open(io.BytesIO(data[name].tobytes())) as image:
                return np.asarray(image)
        batches = [(mode, count, pixels(name)) for name, count, mode in json.loads(data["batches"].item())]
        lighting = pixels("lighting") if "lighting" in data else np.full((1, 1), 255, np.uint8)
        return (data["vertices"], batches, pixels("grass"), pixels("road_mask"), pixels("weathering"), lighting,
                data["parking_heights"], data["bounds_xy"], data["corner_radius"].item())


class DealershipRenderer:
    def __init__(self, ctx, asset, *, incremental=False):
        self.ctx = ctx
        self.resources = []
        self.batches = []
        self.occluders = []
        self.scene_ref = None
        self.stock_ref = None
        self.shadows = None
        self.projections = ForecourtProjectors(ctx)
        self.sky_vao = None
        self.parked_ranges = ()
        vertices, batches, grass, mask, weathering, lighting, self.parking_heights, bounds, corner_radius = asset
        self.street_lamps = []
        self.street_diffuser_axes = []
        yard_to_world = np.array([[INWARD[1], -INWARD[0]], INWARD])
        start = 0
        for mode, count, _ in batches:
            if mode == STREET_LAMP_SURFACE:
                fixture = vertices[start:start+count]
                lens = fixture[fixture[:, 4] > LENS_UV_MIN, :3]
                if len(lens):
                    self.street_lamps.append((lens.min(axis=0) + lens.max(axis=0)) * .5)
                    self.street_diffuser_axes.append(diffuser_axes(lens[:, :2] @ yard_to_world))
            start += count
        self.height_range = np.array([vertices[:, 2].min(), vertices[:, 2].max()])
        try:
            self.program = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=FRAGMENT_SHADER)
            self.resources.append(self.program)
            buffer = ctx.buffer(vertices)
            self.resources.append(buffer)
            self.vao = ctx.vertex_array(self.program, [(buffer, "3f 2f 1f 2f", "position", "uv", "daylight", "weather_uv")])
            self.resources.append(self.vao)
            self.program["grass"].value = 1
            self.program["road_mask"].value = 2
            self.program["asphalt_grain"].value = 3
            self.program["weathering"].value = 4
            self.program["lighting"].value = 5
            self.program["lamp_cookies"].value = 7
            self.program["paint_colour"].value = tuple(c / 255. for c in MARKING_RGB)
            self.program["inward"].value = tuple(INWARD)
            self.program["horizon"].value = SKY
            self.program["bounds_xy"].value = tuple(bounds.ravel())
            self.program["corner_radius"].value = corner_radius
            self._pending = self._upload_textures(batches, grass, mask, weathering, lighting)
            if not incremental:
                self.upload_until(float("inf"))
        except Exception:
            self.release()
            raise

    def _upload_textures(self, batches, grass, mask, weathering, lighting):
        first = 0
        textures = {}
        for mode, count, pixels in batches:
            if id(pixels) not in textures:
                textures[id(pixels)] = self._texture(pixels)
            texture = textures[id(pixels)]
            if mode == COURTYARD_SURFACE:
                self.asphalt_grain = texture
            elif mode == STREET_SURFACE:
                texture.repeat_x = texture.repeat_y = False
            self.batches.append((mode, texture, first, count))
            # 2026-12-06: RGB materials are fully opaque. Their consecutive
            # triangles share one depth draw; cutouts keep their own alpha map.
            if pixels.shape[2] == 3 and self.occluders and self.occluders[-1][1].components == 3:
                old_mode, opaque, start, previous_count = self.occluders[-1]
                self.occluders[-1] = old_mode, opaque, start, previous_count + count
            else:
                self.occluders.append((mode, texture, first, count))
            first += count
            yield
        self.grass = self._texture(grass)
        yield
        self.mask = self._texture(mask)
        self.mask.repeat_x = self.mask.repeat_y = False
        yield
        self.weathering = self._texture(weathering)
        self.weathering.repeat_x = self.weathering.repeat_y = False
        yield
        self.daylight_sky = self._texture(daylight_panorama())
        self.daylight_sky.repeat_y = False
        yield
        channels = lighting.shape[2] if lighting.ndim == 3 else 1
        self.lighting = self.ctx.texture(lighting.shape[:2][::-1], channels, lighting, alignment=1)
        self.resources.append(self.lighting)
        if channels == 1:
            self.lighting.swizzle = "RR00"
        elif channels == 2:
            self.lighting.swizzle = "RG00"
        # 2026-12-07: Charts end on texel centres. A mip chain would mix
        # unrelated surfaces at the edges of tightly packed charts.
        self.lighting.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.lighting.repeat_x = self.lighting.repeat_y = False

    def upload_until(self, deadline):
        for _ in self._pending:
            if time.perf_counter() >= deadline:
                return False
        return True

    def _texture(self, pixels):
        height, width, channels = pixels.shape
        texture = self.ctx.texture((width, height), channels, pixels, alignment=1)
        self.resources.append(texture)
        texture.build_mipmaps()
        texture.anisotropy = min(8., self.ctx.max_anisotropy)
        return texture

    def release(self):
        self.projections.release()
        if self.shadows is not None:
            self.shadows.release()
            self.shadows = None
        if getattr(self, "_pending", None) is not None:
            self._pending.close()
        for resource in reversed(self.resources):
            resource.release()
        self.resources.clear()
        self.batches.clear()
        self.occluders.clear()

    def park(self, scene):
        if self.scene_ref is not None and self.scene_ref() is scene:
            return
        from beamxp.mesh_preview import GLRenderer

        # 2026-12-05: Anchor the lot to the fitted vehicle in its stock pose.
        # Filtering, focusing a part or switching layouts keeps it parked.
        names = set(scene.base_groups or scene.groups) - scene.extra - set(scene.trigger_names)
        spans = [span[2:] for name in names for span in scene.groups[name]]
        ranges = GLRenderer._coalesced_ranges(spans, limit=max(1, len(spans)))
        if self.stock_ref is not None and self.stock_ref() is scene.verts_stock and self.parked_ranges == ranges:
            self.scene_ref = weakref.ref(scene)
            return
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for start, end in ranges:
            points = scene.verts_stock[start:end]
            for axis, coordinates in enumerate(points.T):
                lo[axis] = min(lo[axis], coordinates.min())
                hi[axis] = max(hi[axis], coordinates.max())
        if not np.isfinite(lo).all():
            lo, hi = np.zeros(3), np.zeros(3)
        self.stock_bounds = lo, hi
        self.origin = (lo + hi) / 2
        self.origin[2] = lo[2] - .015
        half_size = np.maximum((hi - lo)[:2] / 2, .1)
        self.setback = float(abs(INWARD) @ half_size) + 3.
        self.program["setback"].value = self.setback
        self.parking_height = np.interp(self.setback, np.arange(len(self.parking_heights)), self.parking_heights)
        self.program["parking_height"].value = self.parking_height
        self.program["origin"].value = tuple(self.origin)
        self.program["half_size"].value = tuple(half_size)
        right = np.array([INWARD[1], -INWARD[0]])
        self.street_positions = tuple((*tuple(self.origin[:2] + right*x + INWARD*(y+self.setback)),
                                      self.origin[2] + z - self.parking_height) for x, y, z in self.street_lamps)
        self.stock_ref = weakref.ref(scene.verts_stock)
        self.parked_ranges = ranges
        self.scene_ref = weakref.ref(scene)

    def vehicle_shadows(self, renderer, stock, target):
        if self.shadows is None:
            self.shadows = VehicleShadows(self.ctx)
        self.shadows.prepare(renderer, self, stock, target)
        return self.shadows

    def draw_sky(self, lighting, view, projection):
        if self.sky_vao is None:
            self.sky_program = self.ctx.program(vertex_shader=SKY_VERTEX, fragment_shader=SKY_FRAGMENT)
            self.resources.append(self.sky_program)
            self.sky_vao = self.ctx.vertex_array(self.sky_program, [])
            self.resources.append(self.sky_vao)
            self.sky_program["moon_direction"].value = tuple(WORLD_SUN)
            self.sky_program["daylight_panorama"].value = 0
        # 2026-12-08: The sky follows camera rotation and perspective. Translating
        # the orbit target must not drag the cloud ceiling or moon across the sky.
        basis = view[:3, :3].T * (1./projection[0, 0], 1./projection[1, 1], -1.)
        basis[:, 2] += basis[:, :2] @ projection[:2, 2]
        self.sky_program["ray_basis"].write(basis.T.astype("f4").tobytes())
        self.sky_program["weather"].value = lighting.mode
        self.sky_program["horizon"].value = lighting.horizon
        if lighting is DAYLIGHT:
            self.daylight_sky.use(0)
        target = self.ctx.fbo
        target.depth_mask = False
        try:
            self.sky_vao.render(vertices=3)
        finally:
            target.depth_mask = True

    def draw(self, scene, mvp, visible_fraction=0., *, occlusion_only=False, shadows=None, lighting=DAYLIGHT,
             state="Ignition off", original=False, renderer=None):
        self.park(scene)
        if not occlusion_only:
            street = self.street_positions if lighting is MOONLIGHT else ()
            payload = getattr(scene, 'texture_payload', {}) or {}
            self.projections.prepare(payload.get('projectors'), original, state, street)
            self.projections.prepare_shadows(self, scene, renderer, original)
            self.projections.bind(self.program)
        if shadows is None:
            self.program["forecourt_daylight"].value = False
        else:
            shadows.bind(self.program)
        self.program["occlusion_only"].value = occlusion_only
        self.program["mvp"].write(mvp.T.copy())
        samples = max(1, self.ctx.fbo.samples)
        self.program["samples"].value = samples
        self.ctx.front_face = "ccw"
        self.ctx.cull_face = "back"
        self.ctx.enable(moderngl.CULL_FACE)
        # 2026-12-06: Apply the perimeter coverage to depth as well as colour.
        # Covered samples are opaque so normal blending cannot fade them twice.
        if samples > 1:
            self.ctx.enable_direct(GL_SAMPLE_ALPHA_TO_COVERAGE)
            self.ctx.enable_direct(GL_SAMPLE_ALPHA_TO_ONE)
        try:
            self.lighting.use(5)
            if not occlusion_only:
                lighting.bind(self.program)
                self.program["horizon"].value = lighting.horizon
                self.ctx.clear(*lighting.horizon, 1.)
                self.grass.use(1)
                self.mask.use(2)
                self.asphalt_grain.use(3)
                self.weathering.use(4)
                self.program["shadow_strength"].value = .08 * min(visible_fraction, 1.)
            culling = True
            for mode, texture, first, count in (self.occluders if occlusion_only else self.batches):
                # 2026-12-07: A leaf has colour and depth on both sides of one
                # card. Keep the buildings and tarmac one-sided for inspection.
                one_sided = mode != FOLIAGE_SURFACE
                if culling != one_sided:
                    (self.ctx.enable if one_sided else self.ctx.disable)(moderngl.CULL_FACE)
                    culling = one_sided
                self.program["surface_mode"].value = mode
                texture.use(0)
                self.vao.render(vertices=count, first=first)
        finally:
            if samples > 1:
                self.ctx.disable_direct(GL_SAMPLE_ALPHA_TO_ONE)
                self.ctx.disable_direct(GL_SAMPLE_ALPHA_TO_COVERAGE)
            self.ctx.disable(moderngl.CULL_FACE)
