import base64
import io
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from test_direct_dipped_beams import HEADER, NODES
from test_preview_lighting import material
from test_textured_preview import CAMERA
from test_textured_preview import textured_renderer as _textured_renderer

from beamxp import hand_drive_core as core
from beamxp.preview_bloom import PreviewBloom
from beamxp.preview_projection_lighting import PROJECTOR_SHADER, ForecourtProjectors
from beamxp.preview_projectors import (
    COOKIE_SIZE,
    cookie_images,
    fitted_projectors,
    projector_signals,
)

textured_renderer = _textured_renderer


def test_fitted_bulbs_resolve_independent_circuits_and_handed_cookie():
    fields = {"baseTranslationGlobal": {"x": .75, "y": -1.5, "z": .4}, "baseRotationGlobal": {"z": 180},
              "lightColor": "#80FF00FF", "lightIntensityCd": 2500}
    def bulb(channel, kind, **options):
        return [channel, kind, "a", "b", "c", {}, {}, {}, options]

    props = [HEADER, fields,
             bulb("lowhighbeam", "SPOTLIGHT", cookieName="$= $lightPattern == 'RHD' and 'right.dds' or 'left.dds'"),
             bulb("lowhighbeam", "POINTLIGHT", lightIntensityLm=100, cookieName="unused"),
             bulb("customDRL", "SPOTLIGHT", lightScaling={"brightnessMaxInput": 2}),
             bulb("reverse", "SPOTLIGHT"), bulb("highbeam", "SPOTLIGHT", disable=True)]
    part = json.dumps({"unit": {"props": props}})
    ctx = SimpleNamespace(part_array_cache={}, part_body_index={"unit": (part, "car.jbeam")},
                          jbeam_texts={}, part_mesh_names_cache={"unit": {"lens"}}, objects={})
    selected = {"parts": {"unit"}}
    signals = projector_signals([{"electricsName": "customDRL", "electricsFunction": "electrics.engineRunning"}])
    hosts = set()
    before = fitted_projectors(core, ctx, selected, NODES, signals, hosts)
    after = fitted_projectors(core, ctx, selected, NODES, signals, hosts, bake=SimpleNamespace(target_hand="RHD"))
    assert hosts == {"lens"} and len(before) == len(after) == 3
    assert before[0]["cookie"] == "left.dds" and after[0]["cookie"] == "right.dds"
    assert after[0]["levels"] == [0, 0, 0, 1, 1] and after[1]["levels"] == [0, 0, 1, 1, 1]
    assert after[1]["point"] and after[1]["cookie"] == ""
    assert after[2]["levels"] == [0, .5, .5, .5, .5]
    assert after[0]["position"] == (.75, -1.5, .4) and after[0]["brightness"] == .5
    np.testing.assert_allclose(after[0]["axes"][1], [0, -1, 0], atol=1e-7)
    np.testing.assert_allclose(after[0]["colour"], [128 / 255, 1, 0])
    selected["part_instances"] = [
        {"part_id": "unit", "slot_path": "/installed/"},
        {"part_id": "unit", "slot_path": "/replaced/"},
    ]
    assert fitted_projectors(core, ctx, selected, NODES, signals, hosts, skip_roots=('/replaced/',)) == before
    relocated = fitted_projectors(core, ctx, selected, NODES, signals, hosts,
                                  only_roots=('/installed/',), relocated_hand="RHD")
    assert len(relocated) == 3 and relocated[0]["position"] == (-.75, -1.5, .4)
    assert relocated[0]["cookie"] == "right.dds"


def test_projection_image_lookup_uses_mod_override_and_compiled_game_cookie(tmp_path, monkeypatch):
    from beamxp.core import files
    common = tmp_path / 'content/vehicles/common.zip'
    common.parent.mkdir(parents=True)
    source = tmp_path / 'mod.zip'
    def swatch(colour, fmt):
        stream = io.BytesIO()
        Image.new('RGB', (4, 4), colour).save(stream, format=fmt)
        return stream.getvalue()

    with zipfile.ZipFile(source, 'w') as archive:
        archive.writestr('Art/Lamp.color.png', swatch((128, 0, 0), 'PNG'))
    with zipfile.ZipFile(common, 'w'):
        pass
    with zipfile.ZipFile(tmp_path / 'gameengine.zip', 'w') as archive:
        archive.writestr('art/lamp.color.dds', swatch((0, 0, 255), 'DDS'))
        archive.writestr('art/second.color.dds', swatch((0, 255, 0), 'DDS'))
    monkeypatch.setattr(files, 'beamng_game_common_zips', lambda: [common])
    images = cookie_images(SimpleNamespace(source_zip=source), {'art/lamp.color.png', 'art/second.color.png', 'absent'})
    assert {key: tuple(base64.b64decode(data)[:3]) for key, data in images.items()} == {
        'art/lamp.color.png': (55, 0, 0), 'art/second.color.png': (0, 255, 0)}


def test_gpu_projects_oriented_cookie_on_only_the_powered_layout(textured_renderer):
    renderer, _ = textured_renderer
    ctx = renderer.ctx
    program = ctx.program(vertex_shader="""#version 330
        out vec3 world_position;
        void main() {
            vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2. - 1.;
            gl_Position = vec4(p, 0., 1.);
            world_position = vec3(p, 0.);
        }""", fragment_shader="#version 330\n" + PROJECTOR_SHADER + """
        out vec4 frag;
        void main() { frag = vec4(projected_diffuse(projector_receiver_normal()), 1.); }""")
    vao = ctx.vertex_array(program, [])
    fbo = ctx.simple_framebuffer((64, 64))
    lights = ForecourtProjectors(ctx)
    # 2026-12-08: A red upper-left quadrant exposes either axis being flipped.
    image = np.zeros((COOKIE_SIZE, COOKIE_SIZE, 3), 'u1')
    image[:COOKIE_SIZE // 2, :COOKIE_SIZE // 2, 0] = 255
    lamp = {'position': (0, 0, 1), 'axes': [(1, 0, 0), (0, 0, -1), (0, 1, 0)],
            'colour': (1, 1, 1), 'brightness': .01, 'range': 4, 'inner': 89, 'outer': 90,
            'point': False, 'cookie': 'pattern', 'levels': [0, 0, 0, 1, 0]}
    payload = {'converted': [lamp], 'stock': [dict(lamp, position=(.5, 0, 1))],
               'cookies': {'pattern': base64.b64encode(image).decode()}}

    def frame(state, stock=False):
        fbo.use()
        fbo.clear()
        lights.prepare(payload, stock, state, ())
        lights.bind(program)
        vao.render(vertices=3)
        return np.frombuffer(fbo.read(components=3), 'u1').reshape(64, 64, 3)

    try:
        assert not frame('Sidelights').any()
        converted = frame('Headlights')
        assert converted[40, 24, 0] > 80
        assert not converted[24, 24].any() and not converted[40, 40].any()
        assert not converted[63, 0].any() and not converted[..., 1:].any()
        resident = lights.atlas
        assert frame('Headlights', stock=True)[40, 40, 0] > 80
        assert not frame('High beam').any()
        assert lights.atlas is resident and ctx.error == 'GL_NO_ERROR'
    finally:
        lights.release()
        vao.release()
        fbo.release()
        program.release()


@pytest.mark.parametrize("layered", [False, True])
def test_fitted_light_reaches_vehicle_surface_in_each_layout(textured_renderer, layered, monkeypatch):
    renderer, upload = textured_renderer
    # 2026-12-09: Measure the projector channels before bloom mixes neighbouring surface colours.
    monkeypatch.setattr(PreviewBloom, "draw", lambda self, source, target, *args: target.use())
    if layered:
        descriptor = material({"baseColorMap": "paint"}, {"paint": [180, 180, 180, 255]})
        for key in renderer.textures.set_materials([descriptor]):
            assert renderer.textures.upload(key)
        renderer.textures.rebuild()
    else:
        upload(np.full((16, 16, 4), [180, 180, 180, 255], "u1"))

    green = bytes([0, 255, 0]) * COOKIE_SIZE**2
    spot = {"position": (-.25, -.08, 1), "axes": [(1, 0, 0), (0, 1, 0), (0, 0, 1)],
            "colour": (1, 1, 1), "brightness": .00006, "range": 1, "inner": 90, "outer": 110,
            "point": False, "cookie": "green", "levels": [0, 0, 1, 1, 0]}
    point = dict(spot, position=(.25, -.08, 1), colour=(1, 0, 0), range=.15, point=True, cookie="")
    renderer.scene.texture_payload = {"projectors": {
        "converted": [spot, point],
        "stock": [dict(spot, position=point["position"]), dict(point, position=spot["position"])],
        "cookies": {"green": base64.b64encode(green).decode("ascii")},
    }}
    def frame(state, stock):
        renderer.textures.state = state
        return np.asarray(renderer.render(200, 200, **CAMERA, show_stock=stock, show_textures=True)).astype(int)

    for stock in (True, False):
        # 2026-12-08: Both states use the same moonlight and streetlights.
        change = frame("Headlights", stock) - frame("High beam", stock)
        left, right = change[100, 70], change[100, 130]
        red_delta, green_delta = (left, right) if stock else (right, left)
        assert red_delta[0] > 30 and green_delta[1] > 30
        assert max(abs(red_delta[1:])) <= 1 and max(abs(green_delta[[0, 2]])) <= 1
        assert max(abs(change[100, 100])) <= 1
        assert renderer.ctx.error == "GL_NO_ERROR"

    close = frame("Headlights", False)
    payload = renderer.scene.texture_payload["projectors"]
    renderer.scene.texture_payload["projectors"] = {
        **payload, "converted": [dict(spot, position=(-.25, -.16, 1)), point]}
    farther = frame("Headlights", False)
    assert close[100, 70, 1] > farther[100, 70, 1] + 20


def test_headlights_looking_across_forecourt_keep_hdr_edges_finite(textured_renderer):
    renderer, _ = textured_renderer
    lamp = {"position": (0., -1.9, .68), "axes": [(1, 0, 0), (0, -1, 0), (0, 0, 1)],
            "colour": (1., 1., 1.), "brightness": 4.8, "range": 150., "inner": 60., "outer": 100.,
            "levels": [0, 0, 0, 1, 1], "point": False, "shadows": True, "cookie": ""}
    renderer.scene.texture_payload = {"projectors": {"converted": [lamp]}}
    renderer.textures.state = "Headlights"
    renderer.render(640, 360, target=(0., 0., .72), yaw=np.pi, pitch=.18, distance=6.8, show_textures=True)
    hdr = np.frombuffer(renderer._fbo.read(components=3, dtype="f2"), "f2")
    assert np.isfinite(hdr).all()


def test_moonlit_streetlights_emit_at_each_lens_and_light_the_pavement(textured_renderer, monkeypatch):
    from beamxp.preview_projection_lighting import STREET_LAMP_SURFACE

    renderer, _ = textured_renderer
    yard = renderer._view_dealership(True, True)
    yard.park(renderer.scene)
    positions = yard.street_positions
    assert len(positions) == 2
    assert np.linalg.norm(np.subtract(*positions)) > 20
    # 2026-12-08: The night bake owns the static casters. Preparing either
    # lamp's vehicle-shadow tile must never submit a forecourt draw.
    prepare = yard.projections.prepare_shadows
    def check_casters(*args):
        def unexpected_draw(*args, **kwargs):
            raise AssertionError("Streetlight resubmitted the static yard")
        with monkeypatch.context() as patch:
            patch.setattr(yard, "draw", unexpected_draw)
            prepare(*args)
    monkeypatch.setattr(yard.projections, "prepare_shadows", check_casters)

    def frame(state, camera):
        renderer.textures.state = state
        return np.asarray(renderer.render(240, 180, **camera, show_textures=True)).astype(int)

    for pos in positions:
        camera = {'target': pos, 'distance': 2., 'yaw': 2.1, 'pitch': -.65}
        lens = frame('Headlights', camera)
        saved = yard.batches
        yard.batches = [(0 if mode == STREET_LAMP_SURFACE else mode, *rest) for mode, *rest in saved]
        housing = frame('High beam', camera)
        yard.batches = saved
        assert (lens[75:105, 105:135] - housing[75:105, 105:135]).max() > 110
        assert np.array_equal(lens[:12], housing[:12])
    camera = {'target': np.array(positions[-1]) - (0, 0, 3.), 'distance': 11., 'yaw': 2.1, 'pitch': .15}
    street = frame('Headlights', camera)
    atlas = yard.projections.shadow_depth
    assert atlas is not None and yard.projections.count == 2
    np.testing.assert_allclose(street, frame('High beam', camera), rtol=0, atol=1)
    assert yard.projections.shadow_depth is atlas
    depth = np.frombuffer(atlas.read(), "f4").reshape(atlas.size[::-1])
    records = np.frombuffer(yard.projections.data.read(), "f4").reshape(2, 6, 4)
    size = yard.projections.tile_size
    assert (depth[:size] < 1.).any()
    for i, record in enumerate(records):
        tile = depth[:size, i*size:(i+1)*size]
        if record[3, 2] == 0.:
            assert (tile == 1.).all()
            continue
        bounds = record[4]
        assert np.all(bounds[2:] > bounds[:2])
        # 2026-12-08: Resolve the silhouette inside its cropped tile.
        y, x = np.where(tile < 1.)
        assert np.ptp(x) > size / 3 and np.ptp(y) > size / 3
    renderer.set_visible(set())
    frame('Headlights', camera)
    empty = np.frombuffer(atlas.read(), "f4").reshape(atlas.size[::-1])
    assert (empty[:size] == 1.).all()
    renderer.set_visible(None)
    yard.street_positions = ()
    dark = frame('Headlights', camera)
    assert (street[90:] - dark[90:]).mean() > 8
    yard.street_positions = positions
    frame('Sidelights', camera)
    assert not yard.projections.street_positions and renderer.ctx.error == "GL_NO_ERROR"


def test_street_shadow_edge_widens_with_caster_height(textured_renderer):
    import moderngl

    from beamxp.mesh_preview import SceneData

    renderer, _ = textured_renderer
    ctx = renderer.ctx
    # 2026-12-08: At y=0 the centre ray through the right edge intersects the
    # pavement at x=.45+(.45-1.2)*height/(5-height).
    low = np.array([[-.45, -.3, .04], [.45, -.3, .04], [.45, .3, .04], [-.45, .3, .04]], 'f4')
    high = low.copy()
    high[:, 2] = 1.5
    scene = SceneData(high, low, np.array([[0, 1, 2], [0, 2, 3]], 'i4'), np.zeros(4, 'f4'),
                      {'panel': [(0, 2, 0, 4)]}, {})
    renderer.upload_scene(scene)
    renderer.set_visible(None)
    lights = ForecourtProjectors(ctx)
    yard = SimpleNamespace(origin=(0, 0, 0), setback=0, parking_height=0, lighting=ctx.texture((1, 1), 1),
                           street_diffuser_axes=[np.diag([.24, .10])], shadows=SimpleNamespace())
    fbo = ctx.simple_framebuffer((900, 2))
    program = ctx.program(vertex_shader="""#version 330
        out vec3 world_position;
        void main() {
            vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2. - 1.;
            gl_Position = vec4(p, 0., 1.);
            world_position = vec3(1.5*p.x, 0., 0.);
        }""", fragment_shader="#version 330\n" + PROJECTOR_SHADER + """
        out vec4 frag;
        void main() {
            vec4 lamp = lamp_field(0, 0);
            frag = vec4(vec3(street_visibility(0, world_position - lamp.xyz, lamp.w)), 1.);
        }""")
    vao = ctx.vertex_array(program, [])
    try:
        ctx.enable(moderngl.DEPTH_TEST)
        for stock, vertices in ((True, low), (False, high)):
            fbo.use()
            fbo.clear()
            yard.shadows.caster_bounds = vertices.min(0), vertices.max(0)
            lights.prepare(None, stock, 'Headlights', ((1.2, 0., 5.),))
            lights.prepare_shadows(yard, scene, renderer, stock)
            lights.data.use(6)
            lights.shadow_depth.use(8)
            program['lamp_data'].value = 6
            program['lamp_shadow_map'].value = 8
            program['lamp_shadow_grid'].value = lights.shadow_grid
            vao.render(vertices=3)
            profile = np.frombuffer(fbo.read(components=1), 'u1')[:900]
            height = vertices[0, 2]
            edge = .45 + (.45 - 1.2) * height / (5. - height)
            x = (np.arange(900) + .5) / 300. - 1.5
            profile = profile[abs(x - edge) < .18]
            assert profile[0] == 0 and profile[-1] == 255
            assert abs(np.count_nonzero(profile < 128) - len(profile)/2) < 5
            transition = np.count_nonzero((profile > 12) & (profile < 243))
            if stock:
                assert transition <= 4
            else:
                assert transition > 35 and len(np.unique(profile)) > 12
        assert ctx.error == 'GL_NO_ERROR'
    finally:
        vao.release()
        program.release()
        fbo.release()
        yard.lighting.release()
        lights.release()
