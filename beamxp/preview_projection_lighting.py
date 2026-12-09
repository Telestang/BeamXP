"""World-space lighting from fitted vehicle lamps and forecourt streetlights."""

import base64
import math
import weakref

import numpy as np

from beamxp.preview_daylight import SHADOW_FILTER, SHADOW_UNIT
from beamxp.preview_vehicle_state import RENDER_STATES

# 2026-12-08: The streetlight bake assigns one batch to each pole. The upper
# quarter of its atlas is the CentrepieceGlass material on the actual diffuser.
STREET_LAMP_SURFACE = 4
LENS_UV_MIN = .75
STREET_COLOUR = (1., .78, .53)
STREET_RANGE = 18.
STREET_OUTER_COS = .24
STREET_INNER_COS = .64
VERTEX_LIGHT_OFFSET = 131072
STREET_POWER = 48.
VEHICLE_EXPOSURE = 75.
VEHICLE_LAMP_UNIT = SHADOW_UNIT - 3

RANGE_SHADER = """
// 2026-12-08: lightingUtils.hlsl/physical_range_fade_term clamps squared
// distance at 1e-6. A plate can sit only centimetres from its fitted LEDs.
float range_fade(float d2, float reach, float min_d2) {
    float ratio = d2 / (reach * reach);
    float edge = max(0., 1. - ratio * ratio);
    return edge * edge / max(d2, min_d2);
}
"""

STREET_SHADER = f"""
uniform int street_count;
uniform vec3 street_view[8];
vec3 street_fill(vec3 n) {{
    float total = 0.;
    for (int i = 0; i < street_count; i++) {{
        vec3 delta = street_view[i] - v_viewpos;
        float d2 = max(dot(delta, delta), .001);
        vec3 direction = delta * inversesqrt(d2);
        float cone = clamp((dot(direction, up_view) - {STREET_OUTER_COS}) / {STREET_INNER_COS-STREET_OUTER_COS}, 0., 1.);
        total += cone * max(dot(n, direction), 0.) * range_fade(d2, {STREET_RANGE}, .09);
    }}
    return vec3{STREET_COLOUR} * ({STREET_POWER} * total);
}}
"""

FITTED_LAMP_SHADER = RANGE_SHADER + SHADOW_FILTER + """
uniform int lamp_count;
uniform int baked_lamp_count;
uniform sampler2D lamp_data;
uniform sampler2DArray lamp_cookies;
uniform sampler2D lamp_shadow_map;
uniform int lamp_shadow_grid;
in vec3 world_position;
vec4 lamp_field(int i, int field) {
    return texelFetch(lamp_data, ivec2(field, i), 0);
}
float spot_visibility(int tile, vec3 delta, vec3 aim, vec3 right, vec4 up, float reach) {
    float z = dot(delta, aim);
    float near = min(.15, .05 * reach);
    if (z <= near) return 1.;
    vec2 uv = .5 + vec2(dot(delta, right), dot(delta, up.xyz)) * up.w / z;
    float depth = reach / (reach - near) * (1. - near / z);
    ivec2 size = textureSize(lamp_shadow_map, 0) / lamp_shadow_grid;
    ivec2 origin = ivec2(tile % lamp_shadow_grid, tile / lamp_shadow_grid) * size;
    return filtered_visibility(lamp_shadow_map, origin, size, uv, depth - .00004, vec2(0.));
}
vec3 lamp_radiance(int i, vec3 normal, out vec3 to_light) {
    vec4 mount = lamp_field(i, 0);
    vec3 ray = world_position - mount.xyz;
    float d2 = dot(ray, ray);
    ray *= inversesqrt(max(d2, 1e-8));
    to_light = -ray;
    if (d2 >= mount.w * mount.w || dot(normal, ray) >= 0.) return vec3(0.);
    float weight = range_fade(d2, mount.w, 1e-6);
    vec4 aim = lamp_field(i, 1);
    vec4 output_light = lamp_field(i, 4);
    if (aim.w > -1.) {
        float facing = dot(ray, aim.xyz);
        if (facing <= aim.w) return vec3(0.);
        vec4 right = lamp_field(i, 2);
        vec4 up = lamp_field(i, 3);
        weight *= min(1., (facing - aim.w) / max(.00001, right.w - aim.w));
        int tile = int(lamp_field(i, 5).x);
        if (tile >= 0) {
            // 2026-12-08: Offset grazing receivers by their footprint
            // in the light map so flat pavement cannot shadow itself.
            float texel = 1. / float(textureSize(lamp_shadow_map, 0).x / lamp_shadow_grid);
            float bias = .012 + sqrt(d2) * facing * texel / up.w;
            vec3 delta = world_position + normal * bias - mount.xyz;
            weight *= spot_visibility(tile, delta, aim.xyz, right.xyz, up, mount.w);
        }
        if (output_light.w >= 0.) {
            vec2 uv = .5 + vec2(dot(ray,right.xyz), -dot(ray,up.xyz)) * up.w / facing;
            vec3 cookie = textureLod(lamp_cookies, vec3(uv, output_light.w), 0.).rgb;
            // 2026-12-08: spotLightP.hlsl modulates RGB by the cookie
            // and attenuates again by its strongest channel.
            output_light.rgb *= cookie * max(max(cookie.r, cookie.g), cookie.b);
        }
    }
    return weight * output_light.rgb;
}
vec3 projected_diffuse(vec3 normal) {
    vec3 sum = vec3(0.);
    for (int i = baked_lamp_count; i < lamp_count; i++) {
        vec3 to_light;
        vec3 radiance = lamp_radiance(i, normal, to_light);
        sum += radiance * max(dot(normal, to_light), 0.);
    }
    return sum;
}
"""

PROJECTOR_SHADER = FITTED_LAMP_SHADER + """
vec3 projector_receiver_normal() {
    vec3 face = cross(dFdx(world_position), dFdy(world_position));
    float area2 = dot(face, face);
    // 2026-12-09: Edge-on fragments can have zero area and receive no diffuse light.
    return area2 > 1e-30 ? face * inversesqrt(area2) : vec3(0.);
}
float street_visibility(int tile, vec3 delta, float reach) {
    vec4 projection = lamp_field(tile, 3);
    vec4 bounds = lamp_field(tile, 4);
    float z = -delta.z, near = min(.15, .05 * reach);
    if (z <= near || projection.z <= 0.) return 1.;
    vec2 full_uv = .5 + delta.xy * projection.w / z;
    if (any(lessThan(full_uv, bounds.xy)) || any(greaterThanEqual(full_uv, bounds.zw))) return 1.;
    vec2 span = bounds.zw - bounds.xy;
    vec2 uv = (full_uv - bounds.xy) / span;
    ivec2 size = textureSize(lamp_shadow_map, 0) / lamp_shadow_grid;
    ivec2 origin = ivec2(tile % lamp_shadow_grid, tile / lamp_shadow_grid) * size;
    float depth = (1. - near / z) / (1. - near / reach) - .000004;
    vec4 axes = lamp_field(tile, 2);
    mat2 emitter = mat2(axes.xy * projection.w / span, axes.zw * projection.w / span);
    // 2026-12-08: In a perspective shadow map a diffuser offset moves the
    // shadow by offset * (1/blockerDistance - 1/receiverDistance).
    const vec2 disk[16] = vec2[16](
        vec2(.18, .07), vec2(-.27, .22), vec2(.11,-.40), vec2(.31, .38),
        vec2(-.53,-.10), vec2(.50,-.34), vec2(-.15, .62), vec2(-.34,-.59),
        vec2(.71, .21), vec2(-.69, .36), vec2(.27,-.76), vec2(.36, .77),
        vec2(-.83,-.32), vec2(.87,-.30), vec2(-.45, .84), vec2(-.27,-.94));
    float inv_z = 1. / z;
    float search = max(0., projection.z - inv_z);
    float sum = 0., count = 0.;
    for (int j = 0; j < 9; j++) {
        vec2 offset = j == 0 ? vec2(0.) : disk[2*j-1];
        ivec2 at = clamp(ivec2((uv + emitter * offset * search) * vec2(size)), ivec2(0), size-1);
        float sample_depth = texelFetch(lamp_shadow_map, origin + at, 0).r;
        if (sample_depth < depth) {
            sum += (1. - sample_depth * (1. - near / reach)) / near;
            count += 1.;
        }
    }
    if (count == 0.) return filtered_visibility(lamp_shadow_map, origin, size, uv, depth, vec2(0.));
    float width = max(0., sum / count - inv_z);
    float visible = 0.;
    for (int j = 0; j < 16; j++)
        visible += filtered_visibility(lamp_shadow_map, origin, size, uv + emitter * disk[j] * width, depth, vec2(0.));
    return visible / 16.;
}
// 2026-12-08: The atlas includes the whole static yard as seen across each
// diffuser. Only a parked vehicle can occlude this already-baked light.
float baked_street_energy(vec2 encoded) {
    float sum = 0.;
    for (int i = 0; i < baked_lamp_count; i++) {
        if (encoded[i] <= 0.) continue;
        vec4 mount = lamp_field(i, 0);
        float root = encoded[i] / max(1. - encoded[i], 1./255.);
        vec3 delta = world_position - mount.xyz;
        sum += root * root * street_visibility(i, delta, mount.w);
    }
    return sum;
}
"""


def _shadow_matrix(row):
    mount, aim, right, up = row[:4]
    view = np.eye(4)
    view[:3, :3] = [right[:3], up[:3], -np.array(aim[:3])]
    view[:3, 3] = -view[:3, :3] @ mount[:3]
    far = mount[3]
    near = min(.15, .05 * far)
    scale = up[3] * 2
    projection = np.array([[scale, 0, 0, 0], [0, scale, 0, 0],
                           [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
                           [0, 0, -1, 0]])
    return (projection @ view).astype('f4')


def diffuser_axes(lens_xy):
    """Return the two horizontal half-axes of the lantern's emitting surface."""
    points = np.unique(lens_xy, axis=0)
    centered = points - points.mean(axis=0)
    _, basis = np.linalg.eigh(centered.T @ centered)
    return (.5 * np.ptp(centered @ basis, axis=0))[:, None] * basis.T


def _street_shadow_crop(row, caster, axes, tile_size):
    """Fit the tile to the caster and the farthest penumbra it can project."""
    lo, hi = caster
    mount = np.asarray(row[0][:3])
    reach = row[0][3]
    near = min(.15, .05 * reach)
    if lo[2] >= mount[2] - near or np.linalg.norm(mount - np.clip(mount, lo, hi)) >= reach:
        return None
    z = np.maximum(near, mount[2] - np.array([lo[2], hi[2]]))
    inv_closest = 1. / z[1]
    scale = row[3][3] / z[:, None]
    lower = .5 + (scale * (lo[:2] - mount[:2])).min(axis=0)
    upper = .5 + (scale * (hi[:2] - mount[:2])).max(axis=0)
    pad = np.linalg.norm(axes, axis=0) * row[3][3] * (inv_closest - 1./reach)
    pad += 2. / tile_size * np.maximum(upper - lower, .001)
    lower = np.maximum(0., lower - pad)
    upper = np.minimum(1., upper + pad)
    if np.any(upper <= lower):
        return None
    return lower, upper, inv_closest


class ForecourtProjectors:
    def __init__(self, ctx):
        self.ctx = ctx
        self.data = None
        self.atlas = None
        self.payload = None
        self.key = None
        self.count = 0
        self.street_positions = ()
        self.shadow_depth = self.shadow_fbo = None
        self.shadow_slots = []
        self.shadow_grid = 0
        self.shadow_key = self.caster_scene = None
        self.caster_generation = 0

    def bind_street(self, program, view):
        count = min(8, len(self.street_positions))
        program['street_count'].value = count
        if count:
            positions = np.zeros((8, 3), 'f4')
            positions[:count] = np.asarray(self.street_positions[:count]) @ view[:3, :3].T + view[:3, 3]
            program['street_view'].write(positions.tobytes())

    def prepare(self, projectors, original, state, street_positions):
        if self.atlas is None or self.payload is not projectors:
            from beamxp.preview_projectors import COOKIE_SIZE

            images = (projectors or {}).get('cookies', {})
            self.layers = {name: i for i, name in enumerate(images)}
            if self.atlas is not None:
                self.atlas.release()
            size = COOKIE_SIZE if images else 1
            pixels = b''.join(base64.b64decode(image) for image in images.values()) if images else b'\xff'*3
            self.atlas = self.ctx.texture_array((size, size, max(1, len(images))), 3, pixels, alignment=1)
            self.atlas.repeat_x = self.atlas.repeat_y = False
            self.payload = projectors
            self.key = None
        key = (original, state, street_positions)
        if self.key != key:
            rows = []
            self.shadow_rows = []

            def add(row, shadow, street=False):
                row.append((len(self.shadow_rows) if shadow else -1, 0, 0, 0))
                if shadow:
                    self.shadow_rows.append((row, street))
                rows.append(row)

            self.street_positions = street_positions
            for pos in street_positions:
                scale = .5 / math.tan(math.acos(STREET_OUTER_COS))
                add([(*pos, STREET_RANGE), (0, 0, -1, STREET_OUTER_COS), (1, 0, 0, STREET_INNER_COS), (0, 1, 0, scale),
                     (1., 1., 0., 0.)], True, street=True)
            index = RENDER_STATES.index(state) - 1
            for lamp in (projectors or {}).get('stock' if original else 'converted', ()):
                level = lamp['levels'][index] if index >= 0 else 0.
                if level <= 0:
                    continue
                right, aim, up = lamp['axes']
                outer = math.radians(lamp['outer'] * .5)
                inner = math.radians(lamp['inner'] * .5)
                rgb = np.array(lamp['colour']) * (lamp['brightness'] * level * VEHICLE_EXPOSURE)
                add([(*lamp['position'], lamp['range']), (*aim, -1. if lamp['point'] else math.cos(outer)),
                     (*right, math.cos(inner)), (*up, .5 / math.tan(outer)), (*rgb, self.layers.get(lamp['cookie'], -1))],
                    lamp.get('shadows') and not lamp['point'])
            if self.data is not None:
                self.data.release()
            self.count = len(rows)
            self.data = self.ctx.texture((6, max(1, self.count)), 4, np.array(rows, 'f4') if rows else None, dtype='f4')
            self.key = key
            self.shadow_key = None

    def prepare_shadows(self, yard, scene, renderer, original):
        if not self.shadow_rows:
            return
        if self.caster_scene is None or self.caster_scene() is not scene:
            self.caster_scene = weakref.ref(scene)
            self.caster_generation += 1
        parked = (tuple(yard.origin), yard.setback, yard.parking_height)
        vehicle = (self.caster_generation, original, renderer.textures.shadow_revision) if renderer else None
        if self.shadow_key == (parked, vehicle):
            return
        grid = math.ceil(math.sqrt(len(self.shadow_rows)))
        if grid > self.shadow_grid:
            import moderngl

            if self.shadow_fbo is not None:
                self.shadow_fbo.release()
                self.shadow_depth.release()
            self.shadow_grid = grid
            self.tile_size = min(384, 2048 // grid)
            side = grid * self.tile_size
            self.shadow_depth = self.ctx.depth_texture((side, side))
            self.shadow_depth.compare_func = ''
            self.shadow_depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.shadow_fbo = self.ctx.framebuffer(depth_attachment=self.shadow_depth)
            self.shadow_slots = [None] * grid**2
        target, viewport = self.ctx.fbo, self.ctx.viewport
        try:
            for i, (row, street) in enumerate(self.shadow_rows):
                crop = None
                if street:
                    axes = yard.street_diffuser_axes[i]
                    if renderer and renderer._index_count and yard.shadows:
                        crop = _street_shadow_crop(row, yard.shadows.caster_bounds, axes, self.tile_size)
                    # 2026-12-08: A street row reuses the spotlight basis fields
                    # for the diffuser axes, inverse nearest depth and cone scale.
                    # Zero inverse depth disables sampling for an empty tile.
                    fields = np.zeros((3, 4), 'f4')
                    if crop is not None:
                        lower, upper, inv_closest = crop
                        fields[0] = axes.ravel()
                        fields[1] = (0., 0., inv_closest, row[3][3])
                        fields[2] = (*lower, *upper)
                    self.data.write(fields, viewport=(2, i, 3, 1))
                key = (parked, *row[:4], vehicle if street else None)
                if key == self.shadow_slots[i]:
                    continue
                # 2026-12-08: Only street lights include the car as a caster.
                # Headlights can be mounted behind their own housing and glass.
                self.shadow_fbo.use()
                yard.lighting.use(8)
                self.ctx.viewport = (i % self.shadow_grid * self.tile_size, i // self.shadow_grid * self.tile_size,
                                     self.tile_size, self.tile_size)
                self.shadow_fbo.clear(depth=1., viewport=self.ctx.viewport)
                if not street:
                    yard.draw(scene, _shadow_matrix(row), occlusion_only=True)
                elif crop is not None:
                    # 2026-12-08: Preserve lamp-space depth while the
                    # vehicle silhouette uses the whole off-centre tile.
                    lower, upper, _ = crop
                    matrix = _shadow_matrix(row)
                    matrix[:2] = (matrix[:2] + (1.-upper-lower)[:, None] * matrix[3]) / (upper-lower)[:, None]
                    renderer.pick_prog['mvp'].write(matrix.T.copy())
                    renderer.textures.render(original, matrix, self.shadow_fbo, picking=True, shadow=True)
                self.shadow_slots[i] = key
            self.shadow_key = parked, vehicle
        finally:
            if self.ctx.fbo is self.shadow_fbo:
                target.use()
                self.ctx.viewport = viewport

    def bind(self, program, first_unit=6):
        program['lamp_count'].value = self.count
        program['baked_lamp_count'].value = len(self.street_positions)
        program['lamp_data'].value = first_unit
        program['lamp_cookies'].value = first_unit + 1
        self.data.use(first_unit)
        self.atlas.use(first_unit + 1)
        program['lamp_shadow_map'].value = first_unit + 2
        program['lamp_shadow_grid'].value = max(1, self.shadow_grid)
        if self.shadow_depth is not None:
            self.shadow_depth.use(first_unit + 2)

    def release(self):
        for texture in (self.data, self.atlas, self.shadow_fbo, self.shadow_depth):
            if texture is not None:
                texture.release()
