"""Soft, screen-space bloom for the textured vehicle preview."""

import math
from contextlib import ExitStack

import moderngl

from beamxp.preview_antialias import ACCUMULATE_VERTEX, frame_target
from beamxp.preview_weather import DAYLIGHT, MOONLIGHT, OVERCAST

# 2026-12-09: Threshold and strength are in the preview's display RGB space.
# A peak-channel threshold also picks up saturated red rear lamps.
_BLOOM_SETTINGS = {DAYLIGHT: (.94, .17), OVERCAST: (.84, .32), MOONLIGHT: (.67, 1.02)}

_EXTRACT = """
#version 330
uniform sampler2D scene;
uniform float threshold;
out vec4 frag;
void main() {
    ivec2 origin = 2 * ivec2(gl_FragCoord.xy);
    ivec2 last = textureSize(scene, 0) - 1;
    vec3 sum = vec3(0);
    for (int y = 0; y < 2; ++y) for (int x = 0; x < 2; ++x) {
        vec3 c = texelFetch(scene, min(origin + ivec2(x,y), last), 0).rgb;
        // 2026-12-09: A non-finite HDR sample would poison every blur level above it.
        if (any(isnan(c)) || any(isinf(c))) continue;
        float peak = max(max(c.r, c.g), c.b);
        // 2026-12-09: Keep overbright projectors distinct from white trim.
        // Cap the energy of extreme material values while preserving their hue.
        sum += c * min(1., 2. / max(peak, .001)) * smoothstep(threshold - .12, threshold + .06, peak);
    }
    frag = vec4(.25 * sum, 1.);
}
"""

_COMPOSITE = """
#version 330
uniform sampler2D highlights;
uniform vec2 lod;
uniform float strength;
out vec4 frag;
vec3 halo(vec2 uv, float level) {
    vec2 d = .65 * exp2(level) / vec2(textureSize(highlights, 0));
    return .25 * (textureLod(highlights, uv + d, level).rgb
                + textureLod(highlights, uv - d, level).rgb
                + textureLod(highlights, uv + vec2(d.x, -d.y), level).rgb
                + textureLod(highlights, uv + vec2(-d.x, d.y), level).rgb);
}
void main() {
    vec2 uv = gl_FragCoord.xy / (2. * vec2(textureSize(highlights, 0)));
    vec3 glow = strength * mix(halo(uv, lod.x), halo(uv, lod.y), .42);
    frag = vec4(glow / max(1., max(max(glow.r, glow.g), glow.b)), 0.);
}
"""


class PreviewBloom:
    def __init__(self, ctx):
        self.ctx = ctx
        self.source = None
        with ExitStack() as owned:
            passes = []
            for shader in (_EXTRACT, _COMPOSITE):
                program = ctx.program(vertex_shader=ACCUMULATE_VERTEX, fragment_shader=shader)
                owned.callback(program.release)
                vao = ctx.vertex_array(program, [])
                owned.callback(vao.release)
                passes.append(vao)
            self.extract, self.composite = passes
            self.resources = owned.pop_all()

    def release(self):
        self.resources.close()

    def draw(self, source, target, frame_resources, lighting):
        if source is not self.source:
            size = tuple((n + 1) // 2 for n in source.size)
            self.highlight_fbo = frame_target(self.ctx, frame_resources, size, texture=True, depth=False, dtype="f2")
            self.highlights = self.highlight_fbo.color_attachments[0]
            self.highlights.repeat_x = self.highlights.repeat_y = False
            # 2026-12-09: Keep the two blur radii proportional to the vertical
            # field of view across an embedded preview, fullscreen and F12.
            lod = tuple(max(0., math.log2(source.height * radius)) for radius in (.0032, .016))
            self.max_level = min(math.ceil(lod[1]), max(size).bit_length() - 1)
            self.composite.program["lod"].value = lod
            self.source = source

        threshold, strength = _BLOOM_SETTINGS[lighting]
        self.ctx.disable(moderngl.DEPTH_TEST | moderngl.BLEND)
        try:
            self.highlight_fbo.use()
            source.color_attachments[0].use(0)
            self.extract.program["threshold"].value = threshold
            self.extract.render(vertices=3)
            target.use()
            self.highlights.build_mipmaps(max_level=self.max_level)
            self.highlights.use(0)
            self.ctx.enable(moderngl.BLEND)
            self.ctx.blend_func = (moderngl.ONE_MINUS_DST_COLOR, moderngl.ONE, moderngl.ZERO, moderngl.ONE)
            self.composite.program["strength"].value = strength
            self.composite.render(vertices=3)
        finally:
            target.use()
            self.ctx.enable(moderngl.DEPTH_TEST | moderngl.BLEND)
            self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
