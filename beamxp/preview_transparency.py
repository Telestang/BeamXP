"""2026-11-15: Order-independent translucent surfaces for JBeam inspection."""

from contextlib import contextmanager

VERTEX_SHADER = """
#version 330
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

FRAGMENT_SHADER = """
#version 330
uniform SAMPLER accumulation;
uniform SAMPLER optical_depth;
out vec4 frag;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    frag = vec4(0.0);
    for (int sample_index = 0; sample_index < SAMPLE_COUNT; ++sample_index) {
        vec4 total = texelFetch(accumulation, p, SAMPLE_INDEX);
        float opacity = 1.0 - exp(-texelFetch(optical_depth, p, SAMPLE_INDEX).r);
        frag += vec4(total.rgb / max(total.a, 0.00001) * opacity, opacity);
    }
    frag /= float(SAMPLE_COUNT);
}
"""


class DiagnosticTransparency:
    def __init__(self, renderer):
        self.renderer = renderer
        self.target = None
        self.resources = []

    def release(self):
        for resource in reversed(self.resources):
            resource.release()
        self.resources = []
        self.target = None

    def ensure(self, target):
        if self.target is target:
            return
        self.release()
        ctx = self.renderer.ctx
        try:
            for components in (4, 1):
                self.resources.append(ctx.texture(target.size, components, samples=target.samples, dtype='f2'))
            self.accumulation, self.optical_depth = self.resources
            self.fbo = ctx.framebuffer(self.resources, depth_attachment=target.depth_attachment)
            self.resources.append(self.fbo)
            shader = (FRAGMENT_SHADER.replace('SAMPLER', 'sampler2DMS' if target.samples else 'sampler2D')
                      .replace('SAMPLE_COUNT', str(target.samples or 1))
                      .replace('SAMPLE_INDEX', 'sample_index' if target.samples else '0'))
            self.program = ctx.program(vertex_shader=VERTEX_SHADER, fragment_shader=shader)
            self.resources.append(self.program)
            self.program['accumulation'].value = 0
            self.program['optical_depth'].value = 1
            self.vao = ctx.vertex_array(self.program, [])
            self.resources.append(self.vao)
            self.target = target
        except Exception:
            self.release()
            raise

    @contextmanager
    def surfaces(self, target, distance):
        # 2026-11-15: Weighted blended OIT (McGuire/Bavoil, JCGT 2(2), 2013).
        # Sum -log(1-alpha) instead of multiplying revealage so both render
        # targets use additive blending on GL 3.3. The shared depth buffer keeps
        # the floor grid's occlusion, while translucent surfaces never write it.
        self.ensure(target)
        renderer = self.renderer
        ctx, gl, program = renderer.ctx, renderer._moderngl, renderer.prog
        try:
            self.fbo.use()
            self.fbo.depth_mask = False
            self.fbo.clear(0, 0, 0, 0)
            ctx.blend_func = gl.ONE, gl.ONE
            program['diagnostic_transparency'].value = True
            program['transparency_distance'].value = max(float(distance), .01)
            program['alpha_scale'].value = .18
            yield self.fbo
            target.use()
            target.depth_mask = False
            ctx.disable(gl.DEPTH_TEST)
            ctx.blend_func = gl.ONE, gl.ONE_MINUS_SRC_ALPHA
            self.accumulation.use(location=0)
            self.optical_depth.use(location=1)
            self.vao.render(mode=gl.TRIANGLES, vertices=3)
        finally:
            program['diagnostic_transparency'].value = False
            program['alpha_scale'].value = 1.0
            target.use()
            target.depth_mask = True
            ctx.enable(gl.DEPTH_TEST)
            ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
