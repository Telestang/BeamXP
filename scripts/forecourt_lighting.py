"""Bake static sunlight and diffuse sky visibility in dealership-local metres."""

import io

import moderngl
import numpy as np
from PIL import Image

from beamxp.preview_daylight import YARD_SUN as SUN

# 2026-12-07: In the reference plan +X runs down towards the road and +Y
# runs right along it. At 34 degrees the warehouse eaves and ridge cast
# the stepped silhouette along the two marked edges of the car park.
TEXELS_PER_METRE = 20
ATLAS_WIDTH = 2048
SHADOW_SIZE = 2048


def light_directions():
    """Sample a softened sun disc and a diffuse upper hemisphere."""
    golden_angle = np.pi * (3. - np.sqrt(5.))
    across = np.cross(SUN, [0., 0., 1.])
    across /= np.linalg.norm(across)
    up = np.cross(SUN, across)
    for i in range(20):
        radius = np.tan(np.deg2rad(1.6)) * np.sqrt((i + .5) / 20)
        offset = across * np.cos(i * golden_angle) + up * np.sin(i * golden_angle)
        direction = SUN + radius * offset
        yield direction / np.linalg.norm(direction), .43 / (SUN[2] * 20)
    for i in range(12):
        z = (i + .5) / 12
        r = np.sqrt(1. - z*z)
        yield np.array([r*np.cos(i*golden_angle), r*np.sin(i*golden_angle), z]), .60 / 12


def lighting_receivers(vertices, two_sided):
    """Lay out large faces in texel-centred charts and sample small detail at its vertices."""
    faces = vertices[:, :3].reshape(-1, 3, 3)
    edges = np.roll(faces, -1, axis=1) - faces
    cross = np.cross(edges[:, 0], edges[:, 1])
    twice_area = np.linalg.norm(cross, axis=1)
    normal = cross / np.maximum(twice_area[:, None], 1e-12)
    lengths = np.linalg.norm(edges, axis=2)
    first = lengths.argmax(axis=1)
    longest = lengths.max(axis=1)
    large = np.flatnonzero((longest > .55) & (twice_area > .008))
    small = np.flatnonzero((longest <= .55) | (twice_area <= .008))

    # 2026-12-07: Integer atlas addresses fit exactly in the existing float
    # daylight attribute. Negative values address charts; positive values are
    # baked vertex irradiance. Both paths use the existing geometry buffer.
    order = (first[large, None] + np.arange(3)) % 3
    a, b, c = faces[large[:, None], order].transpose(1, 0, 2)
    length = longest[large]
    width = np.maximum(1, np.ceil(length * TEXELS_PER_METRE)).astype(int)
    height = np.maximum(1, np.ceil(twice_area[large] / length * TEXELS_PER_METRE)).astype(int)
    tip = np.rint(np.sum((b-a)*(c-a), axis=1) / length**2 * width).astype(int).clip(0, width)
    if np.any(width + 1 > ATLAS_WIDTH):
        raise ValueError("Forecourt face exceeds the lighting atlas width")
    origins = np.empty((len(large), 2), dtype=int)
    x, y, row_height = 1, 0, 1
    for i in np.argsort(-height, kind="stable"):
        if x + width[i] + 1 > ATLAS_WIDTH:
            x, y, row_height = 0, y + row_height, 0
        origins[i] = x, y
        x += width[i] + 1
        row_height = max(row_height, height[i] + 1)
    chart_pixels = (y + row_height) * ATLAS_WIDTH
    if chart_pixels > 2**24:
        raise ValueError("Forecourt lighting atlas exceeds exact float32 texel addressing")
    size = chart_pixels + 3 * len(small)
    points = np.zeros((size, 3), np.float32)
    normals = np.zeros((size, 3), np.float32)
    leaves = np.zeros(size, bool)
    daylight = vertices[:, 5].reshape(-1, 3)
    for i, face in enumerate(large):
        u, v = np.meshgrid(np.arange(width[i]+1), np.arange(height[i]+1))
        indices = ((origins[i, 1] + v) * ATLAS_WIDTH + origins[i, 0] + u).ravel()
        v = v.ravel().astype(np.float32) / height[i]
        u = np.clip((u.ravel() - v*tip[i]) / width[i], 0., 1.-v)
        # 2026-12-07: Clamp unused texels to the triangle's edge for bilinear
        # filtering where two independently oriented charts meet.
        points[indices] = a[i] + u[:, None]*(b[i]-a[i]) + v[:, None]*(c[i]-a[i])
        normals[indices] = normal[face]
        leaves[indices] = two_sided[face]
        base = origins[i, 1]*ATLAS_WIDTH + origins[i, 0]
        daylight[face, order[i]] = -(base + 1 + np.array([0, width[i], height[i]*ATLAS_WIDTH + tip[i]]))
    points[chart_pixels:] = faces[small].reshape(-1, 3)
    normals[chart_pixels:] = np.repeat(normal[small], 3, axis=0)
    leaves[chart_pixels:] = np.repeat(two_sided[small], 3)
    return points, normals, leaves, chart_pixels, small


DEPTH_VERTEX = """
#version 330
in vec3 position;
in vec2 uv;
uniform vec2 slope;
uniform vec2 lower;
uniform vec2 extent;
uniform vec2 z_range;
out vec2 texcoord;
void main() {
    vec2 projected = (position.xy - position.z * slope - lower) / extent;
    float depth = (z_range.y - position.z) / (z_range.y - z_range.x);
    gl_Position = vec4(2. * projected - 1., 2. * depth - 1., 1.);
    texcoord = uv;
}
"""

DEPTH_FRAGMENT = """
#version 330
uniform sampler2D opacity;
uniform bool masked;
in vec2 texcoord;
void main() {
    if (masked) {
        // 2026-12-07: A filtered texel can cover a fraction of a spray of
        // needles. Integrate that coverage across the directional samples.
        float coverage = texture(opacity, texcoord).r;
        float noise = fract(52.9829189 * fract(dot(floor(gl_FragCoord.xy), vec2(.06711056, .00583715))
                            + fract(float(gl_PrimitiveID) * .618034)));
        if (coverage <= noise) discard;
    }
}
"""


def bake_lighting(vertices, batches, images):
    """Render directional depth offline and integrate the light at every receiver."""
    ctx = moderngl.create_standalone_context()
    try:
        program = ctx.program(vertex_shader=DEPTH_VERTEX, fragment_shader=DEPTH_FRAGMENT)
        buffer = ctx.buffer(np.ascontiguousarray(vertices[:, :5]))
        vao = ctx.vertex_array(program, [(buffer, "3f 2f", "position", "uv")])
        depth = ctx.depth_texture((SHADOW_SIZE, SHADOW_SIZE))
        fbo = ctx.framebuffer(depth_attachment=depth)
        fbo.use()
        ctx.enable_only(moderngl.DEPTH_TEST)
        draws = []
        first = 0
        two_sided = np.zeros(len(vertices)//3, bool)
        for slot, count, _mode in batches:
            alpha = None
            with Image.open(io.BytesIO(images[slot])) as image:
                if "A" in image.getbands():
                    alpha = ctx.texture(image.size, 1, image.getchannel("A").tobytes(), alignment=1)
                    alpha.build_mipmaps()
                    two_sided[first//3:(first+count)//3] = True
            draws.append((first, count, alpha))
            first += count

        points, normals, leaves, chart_pixels, small = lighting_receivers(vertices, two_sided)
        lo = vertices[:, :3].min(axis=0) - .15
        hi = vertices[:, :3].max(axis=0) + .15
        program["z_range"].value = (lo[2], hi[2])
        program["opacity"].value = 0
        light = np.full(len(points), .27, np.float32)
        for direction, power in light_directions():
            slope = direction[:2] / direction[2]
            lower = lo[:2] - np.maximum(lo[2]*slope, hi[2]*slope)
            extent = hi[:2] - np.minimum(lo[2]*slope, hi[2]*slope) - lower
            program["slope"].value = tuple(slope)
            program["lower"].value = tuple(lower)
            program["extent"].value = tuple(extent)
            fbo.clear(depth=1.)
            for first, count, alpha in draws:
                program["masked"].value = alpha is not None
                if alpha is not None:
                    alpha.use(0)
                vao.render(first=first, vertices=count)
            blocker = np.frombuffer(depth.read(), np.float32).reshape(SHADOW_SIZE, SHADOW_SIZE)
            scale = SHADOW_SIZE / extent
            for start in range(0, len(points), 131072):
                part = slice(start, start + 131072)
                p, n = points[part], normals[part]
                cosine = n[:, 0]*direction[0] + n[:, 1]*direction[1] + n[:, 2]*direction[2]
                # 2026-12-07: Bias towards the lit side of thin leaves, and
                # use their broad translucent response on both sides.
                bias = np.where(leaves[part] & (cosine < 0), -.021, .021)
                z = p[:, 2] + n[:, 2]*bias
                x = ((p[:, 0] + n[:, 0]*bias - z*slope[0] - lower[0])*scale[0]).astype(int)
                y = ((p[:, 1] + n[:, 1]*bias - z*slope[1] - lower[1])*scale[1]).astype(int)
                visible = (hi[2] - z - .012) <= blocker[y.clip(0, SHADOW_SIZE-1), x.clip(0, SHADOW_SIZE-1)] * (hi[2]-lo[2])
                diffuse = np.where(leaves[part], .32 + .68*abs(cosine), np.maximum(cosine, 0.))
                light[part] += power * diffuse * visible
        # 2026-12-07: Albedo is displayed in sRGB. Store the display-space
        # multiplier once so orbiting the preview only samples the baked result.
        encoded = np.rint(255 * np.minimum(light, 1.)**(1/2.2)).astype(np.uint8)
        vertices[:, 5].reshape(-1, 3)[small] = encoded[chart_pixels:].reshape(-1, 3) / 255.
        encoded[0] = 255
        return encoded[:chart_pixels].reshape(-1, ATLAS_WIDTH)
    finally:
        ctx.release()
