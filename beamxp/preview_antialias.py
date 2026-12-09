"""Display-resolution subpixel sampling for the offscreen vehicle preview."""

from contextlib import ExitStack

# 2026-12-08: A rotated four-sample grid covers four distinct positions on
# each axis around the centred frame, which contributes the fifth sample.
SUBPIXEL_OFFSETS = ((-.375, -.125), (.125, -.375), (-.125, .375), (.375, .125))

ACCUMULATE_VERTEX = """
#version 330
void main() {
    vec2 uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(2.0 * uv - 1.0, 0.0, 1.0);
}
"""

ACCUMULATE_FRAGMENT = """
#version 330
uniform sampler2D scene;
uniform float weight;
out vec4 frag;
void main() {
    frag = vec4(texelFetch(scene, ivec2(gl_FragCoord.xy), 0).rgb, weight);
}
"""


def frame_target(ctx, resources, size, *, samples=0, texture=False, depth=True, dtype="f1"):
    # 2026-12-08: ModernGL framebuffers reference their attachments. Release
    # all three on resize, including partial allocations on an MSAA retry.
    with ExitStack() as owned:
        color = ctx.texture(size, 4, dtype=dtype) if texture else ctx.renderbuffer(size, samples=samples, dtype=dtype)
        owned.callback(color.release)
        z = ctx.depth_renderbuffer(size, samples=samples) if depth else None
        if z is not None:
            owned.callback(z.release)
        fbo = ctx.framebuffer(color, z)
        owned.callback(fbo.release)
        resources.enter_context(owned.pop_all())
        return fbo
