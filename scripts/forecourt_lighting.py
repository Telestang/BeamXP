"""Bake sunlight, diffuse sky and the street lanterns in dealership-local metres."""

import io

import moderngl
import numpy as np
from PIL import Image

from beamxp.preview_daylight import YARD_SUN as SUN
from beamxp.preview_projection_lighting import (
    LENS_UV_MIN,
    STREET_INNER_COS,
    STREET_LAMP_SURFACE,
    STREET_OUTER_COS,
    STREET_POWER,
    STREET_RANGE,
    VERTEX_LIGHT_OFFSET,
)

# 2026-12-07: In the reference plan +X runs down towards the road and +Y
# runs right along it. At 34 degrees the warehouse eaves and ridge cast
# the stepped silhouette along the two marked edges of the car park.
TEXELS_PER_METRE = 20
ATLAS_WIDTH = 2048
SHADOW_SIZE = 2048
DIFFUSER_SAMPLES = 128
LIGHT_CHANNELS = ["combined daylight", "diffuse skylight", "street lamp 1", "street lamp 2"]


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
        yield direction / np.linalg.norm(direction), .43 / (SUN[2] * 20), False
    for i in range(12):
        z = (i + .5) / 12
        r = np.sqrt(1. - z*z)
        yield np.array([r*np.cos(i*golden_angle), r*np.sin(i*golden_angle), z]), .60 / 12, True


def lighting_receivers(vertices, two_sided, *, street=False):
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
    street_points = np.zeros_like(points) if street else None
    normals = np.zeros((size, 3), np.float32)
    leaves = np.zeros(size, bool)
    daylight = vertices[:, 5].reshape(-1, 3)
    for i, face in enumerate(large):
        u, v = np.meshgrid(np.arange(width[i]+1), np.arange(height[i]+1))
        indices = ((origins[i, 1] + v) * ATLAS_WIDTH + origins[i, 0] + u).ravel()
        v = v.ravel().astype(np.float32) / height[i]
        u = (u.ravel() - v*tip[i]) / width[i]
        # 2026-12-07: Clamp unused texels to the triangle's edge for bilinear
        # filtering where two independently oriented charts meet.
        points[indices] = a[i] + np.clip(u, 0., 1.-v)[:, None]*(b[i]-a[i]) + v[:, None]*(c[i]-a[i])
        if street:
            # 2026-12-08: A thin triangle can span metres along one atlas
            # row. Extend the nearest physical edge into its filter gutter;
            # clamping along the row can pull the bright lantern end of a
            # column or wall into a sample metres away.
            positions = a[i] + u[:, None]*(b[i]-a[i]) + v[:, None]*(c[i]-a[i])
            for outside, end in ((u < 0, a[i]), (u > 1.-v, b[i])):
                edge = c[i] - end
                distance = np.sum((positions[outside] - end)*edge, axis=1) / np.dot(edge, edge)
                positions[outside] = end + np.clip(distance, 0., 1.)[:, None]*edge
            street_points[indices] = positions
        normals[indices] = normal[face]
        leaves[indices] = two_sided[face]
        base = origins[i, 1]*ATLAS_WIDTH + origins[i, 0]
        daylight[face, order[i]] = -(base + 1 + np.array([0, width[i], height[i]*ATLAS_WIDTH + tip[i]]))
    points[chart_pixels:] = faces[small].reshape(-1, 3)
    if street:
        street_points[chart_pixels:] = points[chart_pixels:]
    normals[chart_pixels:] = np.repeat(normal[small], 3, axis=0)
    leaves[chart_pixels:] = np.repeat(two_sided[small], 3)
    return points, normals, leaves, chart_pixels, small, street_points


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


def diffuser_samples(fixture):
    triangles = fixture.reshape(-1, 3, fixture.shape[1])
    glass = triangles[(triangles[:, :, 4] > LENS_UV_MIN).all(axis=1), :, :3]
    area = -.5 * np.cross(glass[:, 1] - glass[:, 0], glass[:, 2] - glass[:, 0])[:, 2]
    glass, area = glass[area > 0], area[area > 0].astype(float)
    if not len(area):
        raise ValueError("Streetlight has no downward-facing diffuser")
    # 2026-12-08: Stratify by projected glass area, then distribute each
    # stratum over its triangle with a second, low-discrepancy coordinate.
    cumulative = np.r_[0., np.cumsum(area)]
    i = np.arange(DIFFUSER_SAMPLES)
    target = (i + .5) * cumulative[-1] / DIFFUSER_SAMPLES
    face = np.searchsorted(cumulative[1:], target, side="right")
    radius = np.sqrt((target - cumulative[face]) / area[face])
    v = ((i + .5) * ((np.sqrt(5.) - 1.) / 2.)) % 1.
    a, b, c = glass[face].transpose(1, 0, 2)
    return a + (radius * (1.-v))[:, None]*(b-a) + (radius*v)[:, None]*(c-a)


LAMP_DEPTH_VERTEX = """
#version 330
in vec3 position;
in vec2 uv;
out vec2 texcoord;
uniform vec3 source;
uniform vec3 projection;
void main() {
    vec3 d = position - source;
    gl_Position = vec4(projection.x * d.xy, projection.y * -d.z - projection.z, -d.z);
    texcoord = uv;
}
"""

INTEGRATE_VERTEX = """
#version 330
void main() {
    vec2 corner = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(2. * corner - 1., 0., 1.);
}
"""

INTEGRATE_FRAGMENT = f"""
#version 330
uniform sampler2D receivers;
uniform sampler2D normals;
uniform sampler2DShadow blockers;
uniform vec3 source;
uniform vec3 projection;
out float contribution;
void main() {{
    ivec2 texel = ivec2(gl_FragCoord.xy);
    vec3 to_light = source - texelFetch(receivers, texel, 0).xyz;
    float d2 = dot(to_light, to_light);
    vec3 direction = to_light * inversesqrt(max(d2, 1e-8));
    if (d2 >= {STREET_RANGE**2} || direction.z <= {STREET_OUTER_COS}) discard;
    vec4 surface = texelFetch(normals, texel, 0);
    float incidence = dot(surface.xyz, direction);
    if (surface.w > 0. && incidence < 0.) {{ incidence = -incidence; surface.xyz *= -1.; }}
    if (incidence <= 0.) discard;
    vec3 d = -to_light + surface.xyz * .015;
    float visibility = 1.;
    if (-d.z > .025) {{
        vec3 shadow = vec3(projection.x * d.xy, projection.y * -d.z - projection.z) / -d.z;
        visibility = texture(blockers, shadow * .5 + .5 - vec3(0., 0., .000004));
    }}
    float cone = clamp((direction.z - {STREET_OUTER_COS}) / {STREET_INNER_COS-STREET_OUTER_COS}, 0., 1.);
    float edge = 1. - pow(d2 / {STREET_RANGE**2}, 2.);
    contribution = visibility * cone * incidence * edge * edge / max(d2, .09);
}}
"""


def draw_casters(vao, program, draws):
    for first, count, alpha in draws:
        program["masked"].value = alpha is not None
        if alpha is not None:
            alpha.use(0)
        vao.render(first=first, vertices=count)


def street_irradiance(ctx, buffer, draws, fixtures, fbo, depth, points, normals, leaves):
    width = ATLAS_WIDTH
    height = (len(points) + width - 1) // width
    padding = width * height - len(points)
    pos = ctx.texture((width, height), 3, np.pad(points, ((0, padding), (0, 0))), dtype="f4")
    normal_texels = np.zeros((height * width, 4), np.float32)
    normal_texels[:len(normals), :3] = normals
    normal_texels[:len(normals), 3] = leaves
    norm = ctx.texture((width, height), 4, normal_texels, dtype="f4")
    cast = ctx.program(vertex_shader=LAMP_DEPTH_VERTEX, fragment_shader=DEPTH_FRAGMENT)
    casters = ctx.vertex_array(cast, [(buffer, "3f 2f", "position", "uv")])
    integrate = ctx.program(vertex_shader=INTEGRATE_VERTEX, fragment_shader=INTEGRATE_FRAGMENT)
    screen = ctx.vertex_array(integrate, [])
    total = ctx.framebuffer([ctx.texture((width, height), 1, dtype="f4")])
    near, far = .025, STREET_RANGE
    projection = (STREET_OUTER_COS / np.sqrt(1.-STREET_OUTER_COS**2),
                  (far+near)/(far-near), 2.*far*near/(far-near))
    cast["projection"].value = integrate["projection"].value = projection
    integrate["receivers"].value, integrate["normals"].value, integrate["blockers"].value = 1, 2, 3
    pos.use(1)
    norm.use(2)
    depth.compare_func = "<="
    depth.filter = (moderngl.LINEAR, moderngl.LINEAR)
    depth.repeat_x = depth.repeat_y = False
    ctx.blend_func = moderngl.ONE, moderngl.ONE
    channels = np.zeros((len(points), 2), np.uint8)
    for channel, fixture in enumerate(fixtures):
        total.clear()
        sources = diffuser_samples(fixture)
        for source in sources:
            fbo.use()
            ctx.enable_only(moderngl.DEPTH_TEST)
            fbo.clear(depth=1.)
            cast["source"].value = tuple(source)
            draw_casters(casters, cast, draws)
            total.use()
            ctx.enable_only(moderngl.BLEND)
            depth.use(3)
            integrate["source"].value = tuple(source)
            screen.render(vertices=3)
        energy = np.frombuffer(total.read(components=1, dtype="f4"), np.float32)[:len(points)]
        root = np.sqrt(energy * (STREET_POWER / len(sources)))
        channels[:, channel] = np.rint(255 * root / (1. + root)).astype(np.uint8)
    return channels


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
        fixtures = []
        first = 0
        two_sided = np.zeros(len(vertices)//3, bool)
        for slot, count, mode in batches:
            if mode == STREET_LAMP_SURFACE:
                fixtures.append(vertices[first:first+count])
            alpha = None
            with Image.open(io.BytesIO(images[slot])) as image:
                if "A" in image.getbands():
                    alpha = ctx.texture(image.size, 1, image.getchannel("A").tobytes(), alignment=1)
                    alpha.build_mipmaps()
                    two_sided[first//3:(first+count)//3] = True
            draws.append((first, count, alpha))
            first += count

        points, normals, leaves, chart_pixels, small, street_points = lighting_receivers(vertices, two_sided, street=bool(fixtures))
        lo = vertices[:, :3].min(axis=0) - .15
        hi = vertices[:, :3].max(axis=0) + .15
        program["z_range"].value = (lo[2], hi[2])
        program["opacity"].value = 0
        light = np.full(len(points), .27, np.float32)
        skylight = light.copy()
        for direction, power, diffuse_sky in light_directions():
            slope = direction[:2] / direction[2]
            lower = lo[:2] - np.maximum(lo[2]*slope, hi[2]*slope)
            extent = hi[:2] - np.minimum(lo[2]*slope, hi[2]*slope) - lower
            program["slope"].value = tuple(slope)
            program["lower"].value = tuple(lower)
            program["extent"].value = tuple(extent)
            fbo.clear(depth=1.)
            draw_casters(vao, program, draws)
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
                contribution = power * diffuse * visible
                light[part] += contribution
                if diffuse_sky:
                    skylight[part] += contribution
        # 2026-12-07: Albedo is displayed in sRGB. Store the display-space
        # multiplier once so orbiting the preview only samples the baked result.
        encoded = np.rint(255 * np.minimum(light, 1.)**(1/2.2)).astype(np.uint8)
        sky = np.rint(255 * skylight**(1/2.2)).astype(np.uint8)
        encoded[0] = sky[0] = 255
        if fixtures:
            if len(fixtures) > 2 or len(points) + VERTEX_LIGHT_OFFSET >= 2**24:
                raise ValueError("Streetlight bake exceeds the RGBA atlas or exact vertex addressing")
            lamps = street_irradiance(ctx, buffer, draws, fixtures, fbo, depth, street_points, normals, leaves)
            rows = (len(points) + ATLAS_WIDTH - 1) // ATLAS_WIDTH
            atlas = np.zeros((rows * ATLAS_WIDTH, 4), np.uint8)
            atlas[:len(points)] = np.column_stack((encoded, sky, lamps))
            indices = np.arange(chart_pixels, len(points)) + VERTEX_LIGHT_OFFSET
            vertices[:, 5].reshape(-1, 3)[small] = indices.reshape(-1, 3)
            return atlas.reshape(rows, ATLAS_WIDTH, 4)
        # 2026-12-08: Negative values still address charts. Pack the two
        # vertex samples into one exact float32 integer, above the legacy 0..1 range.
        packed = (encoded[chart_pixels:].astype(np.int32) + 1) * 256 + sky[chart_pixels:]
        vertices[:, 5].reshape(-1, 3)[small] = packed.reshape(-1, 3)
        return np.stack((encoded[:chart_pixels], sky[:chart_pixels]), axis=-1).reshape(-1, ATLAS_WIDTH, 2)
    finally:
        ctx.release()
