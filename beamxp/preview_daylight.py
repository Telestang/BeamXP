"""Sunlight shared by the forecourt bake and its live vehicle preview."""

import math
import weakref

import numpy as np

INWARD = np.array([-math.sin(.56), math.cos(.56)])
# 2026-12-07: In yard coordinates +X runs towards the road and +Y along it.
# The reference warehouse shadow sets the sun elevation to 34 degrees.
YARD_SUN = np.array([-1.25, .79, 1.0])
YARD_SUN /= np.linalg.norm(YARD_SUN)
WORLD_SUN = np.r_[np.array([INWARD[1], -INWARD[0]]) * YARD_SUN[0] + INWARD * YARD_SUN[1], YARD_SUN[2]]
SHADOW_SIZE = 1024
SHADOW_UNIT = 15

SHADOW_FILTER = """
#ifndef BEAMXP_SHADOW_FILTER
#define BEAMXP_SHADOW_FILTER
// 2026-12-08: Compare depth before interpolating visibility, clamping each
// neighbour within its own atlas tile. Sloped receivers pass their depth gradient.
float filtered_visibility(sampler2D atlas, ivec2 origin, ivec2 size, vec2 uv,
                          float depth, vec2 depth_per_texel) {
    vec2 texel = uv * vec2(size) - .5;
    ivec2 base = ivec2(floor(texel));
    vec2 weights = fract(texel);
    float visible = 0.;
    for (int y = 0; y <= 1; y++) for (int x = 0; x <= 1; x++) {
        ivec2 at = clamp(base + ivec2(x,y), ivec2(0), size - 1);
        float receiver = depth + dot(vec2(at) - texel, depth_per_texel);
        visible += step(receiver, texelFetch(atlas, origin + at, 0).r)
                 * (x == 0 ? 1.-weights.x : weights.x) * (y == 0 ? 1.-weights.y : weights.y);
    }
    return visible;
}
#endif
"""

SHADOW_SHADER = SHADOW_FILTER + """
uniform bool forecourt_daylight;
uniform sampler2D shadow_atlas;
uniform vec3 shadow_extent;
in vec3 shadow_coord;
// 2026-12-07: Each atlas half sees the same rays. A separate yard depth
// lets the car receive building shade without darkening baked shadows twice.
float sun_visibility(float half_index, vec2 gradient) {
    vec3 p = shadow_coord;
    if (any(lessThan(p, vec3(0))) || any(greaterThan(p, vec3(1)))) return 1.;
    vec2 size = vec2(textureSize(shadow_atlas, 0)) * vec2(.5, 1.);
    vec2 inset = .5 / size;
    vec2 centre = clamp(p.xy, inset, 1. - inset);
    vec2 atlas_uv = vec2((centre.x + half_index) * .5, centre.y);
    float closest = texture(shadow_atlas, atlas_uv).r;
    // 2026-12-07: Give the vehicle's silhouette a slightly wider transition
    // to match the softened edges in the baked forecourt lightmap.
    float spread = half_index == 0. ? 1.3 : 1.;
    // 2026-12-07: Search across the silhouette so the penumbra also
    // reaches receivers on the sunlit side of an edge.
    const vec2 search[4] = vec2[4](vec2(1,0), vec2(-1,0), vec2(0,1), vec2(0,-1));
    for (int i = 0; i < 4; ++i) {
        vec2 delta = search[i] * (.10 * spread) / shadow_extent.xy;
        vec2 uv = clamp(p.xy + delta, inset, 1. - inset);
        float depth = texture(shadow_atlas, vec2((uv.x + half_index)*.5, uv.y)).r;
        closest = min(closest, depth - dot(gradient, delta));
    }
    // 2026-12-07: A 1.6-degree sun disc broadens the penumbra with
    // blocker height. The small minimum footprint filters contact edges.
    float bias = .0018 / shadow_extent.z + min(.012 / shadow_extent.z, dot(abs(gradient), inset));
    if (p.z - closest <= bias) return 1.;
    float height = (p.z - closest) * shadow_extent.z;
    vec2 radius = max(1.5 / size, spread * min(.32, .050 * height) / shadow_extent.xy);
    const vec2 taps[12] = vec2[12](
        vec2(.10,.19), vec2(-.32,.11), vec2(.13,-.44), vec2(.50,.24),
        vec2(-.45,.42), vec2(-.27,-.62), vec2(.68,-.32), vec2(.02,.79),
        vec2(-.82,-.16), vec2(.61,.67), vec2(.31,-.90), vec2(-.72,.67));
    float lit = 0.;
    for (int i = 0; i < 12; ++i) {
        vec2 delta = taps[i] * radius;
        vec2 uv = clamp(p.xy + delta, inset, 1. - inset);
        float receiver = p.z + dot(gradient, delta) - bias;
        if (half_index == 0.)
            lit += filtered_visibility(shadow_atlas, ivec2(0), ivec2(size), uv, receiver, gradient / size);
        else
            lit += step(receiver, texture(shadow_atlas, vec2((uv.x + half_index)*.5, uv.y)).r);
    }
    return lit / 12.;
}
vec2 receiver_gradient() {
    vec3 dx = dFdx(shadow_coord), dy = dFdy(shadow_coord);
    float det = dx.x * dy.y - dy.x * dx.y;
    if (abs(det) < 1e-12) return vec2(0.);
    return clamp(vec2(dx.z*dy.y-dy.z*dx.y, dx.x*dy.z-dy.x*dx.z)/det, vec2(-4.), vec2(4.));
}
"""


class VehicleShadows:
    def __init__(self, ctx):
        import moderngl

        self.depth = ctx.depth_texture((2 * SHADOW_SIZE, SHADOW_SIZE))
        try:
            self.depth.compare_func = ""
            self.depth.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self.depth.repeat_x = self.depth.repeat_y = False
            self.fbo = ctx.framebuffer(depth_attachment=self.depth)
        except Exception:
            self.depth.release()
            raise
        self.scene_ref = None
        self.revision = None
        self.static_projection = None

    def release(self):
        self.fbo.release()
        self.depth.release()

    def _fit(self, yard, scene, stock):
        lo, hi = yard.stock_bounds
        ranges = list(yard.parked_ranges) if not stock else []
        # 2026-12-07: A temporarily inspected part can extend beyond the
        # fitted car. It may cast a shadow without moving the parking spot.
        for name in scene.extra:
            ranges.extend(span[2:] for span in scene.groups.get(name, ()))
        if ranges:
            lo, hi = lo.copy(), hi.copy()
            vertices = scene.verts_stock if stock else scene.verts_converted
            for start, end in ranges:
                if end <= start:
                    continue
                for axis, column in enumerate(vertices[start:end].T):
                    lo[axis] = min(lo[axis], column.min())
                    hi[axis] = max(hi[axis], column.max())
        self.caster_bounds = lo, hi
        slope = WORLD_SUN[:2] / WORLD_SUN[2]
        shear = np.outer([lo[2], hi[2]], slope)
        lower = lo[:2] - shear.max(axis=0) - .4
        upper = hi[:2] - shear.min(axis=0) + .4
        yard_heights = yard.height_range + yard.origin[2] - yard.parking_height
        bottom, top = min(lo[2], yard_heights[0]) - .5, max(hi[2], yard_heights[1]) + .5
        self.extent = (*(upper - lower), top - bottom)
        matrix = np.eye(4, dtype="f4")
        scale = 2. / (upper - lower)
        matrix[0, 0], matrix[1, 1] = scale
        matrix[:2, 2] = -slope * scale
        matrix[:2, 3] = -(upper + lower) / (upper - lower)
        matrix[2, 2], matrix[2, 3] = -2. / (top - bottom), (top + bottom) / (top - bottom)
        self.matrix = matrix

    def prepare(self, renderer, yard, stock, target):
        ctx, scene, textures = renderer.ctx, renderer.scene, renderer.textures
        yard.park(scene)
        pose_changed = self.scene_ref is None or self.scene_ref() is not scene or self.stock != stock
        if not pose_changed and self.revision == textures.shadow_revision:
            return
        if pose_changed:
            self._fit(yard, scene, stock)
        projection = (self.matrix.tobytes(), tuple(yard.origin), yard.setback, yard.parking_height)
        viewport = ctx.viewport
        try:
            self.fbo.use()
            self.fbo.depth_mask = True
            if projection != self.static_projection:
                yard.lighting.use(SHADOW_UNIT)
                ctx.viewport = (SHADOW_SIZE, 0, SHADOW_SIZE, SHADOW_SIZE)
                self.fbo.clear(depth=1., viewport=ctx.viewport)
                yard.draw(scene, self.matrix, occlusion_only=True)
                self.static_projection = projection
            ctx.viewport = (0, 0, SHADOW_SIZE, SHADOW_SIZE)
            self.fbo.clear(depth=1., viewport=ctx.viewport)
            renderer.pick_prog["mvp"].write(self.matrix.T.copy())
            textures.render(stock, self.matrix, self.fbo, picking=True, shadow=True)
        finally:
            target.use()
            ctx.viewport = viewport
        self.scene_ref = weakref.ref(scene)
        self.stock, self.revision = stock, textures.shadow_revision

    def bind(self, program):
        self.depth.use(SHADOW_UNIT)
        program["shadow_atlas"].value = SHADOW_UNIT
        program["shadow_matrix"].write(self.matrix.T.copy())
        program["shadow_extent"].value = self.extent
        program["forecourt_daylight"].value = True
