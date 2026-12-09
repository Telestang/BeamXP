import numpy as np
from test_textured_preview import textured_renderer as _textured_renderer

from beamxp.mesh_preview import SceneData
from beamxp.preview_daylight import INWARD, WORLD_SUN
from beamxp.preview_dealership import COURTYARD_SURFACE, DealershipRenderer
from beamxp.preview_layers import SAMPLERS, layer_plan, upgrade_sampler_plan
from beamxp.preview_surfaces import Surface

textured_renderer = _textured_renderer


def test_saved_material_can_use_all_maps_alongside_the_shadow_atlas():
    plan = {"keys": [str(i) for i in range(SAMPLERS + 1)], "array": None}
    material = {"layers": plan, "stock_layers": plan, "uncorrected_layers": plan}
    upgraded = upgrade_sampler_plan(material)
    assert len({p["array"] for p in upgraded.values()}) == 1
    assert upgraded["layers"]["array"].startswith("array:")
    assert plan["array"] is None
    assert upgrade_sampler_plan(upgraded) is upgraded
    direct = upgrade_sampler_plan(upgraded, len(plan["keys"]))
    assert direct == material
    assert upgrade_sampler_plan(direct, len(plan["keys"])) is direct
    assert upgrade_sampler_plan(direct) == upgraded


def test_vehicle_receives_and_casts_forecourt_shadows(textured_renderer, monkeypatch):
    renderer, upload = textured_renderer
    vertices = np.array([[-.7, -.7, 1], [.7, -.7, 1], [.7, .7, 1], [-.7, .7, 1], [0, 0, 0]], "f4")
    triangles = np.array([[0, 1, 2], [0, 2, 3]], "i4")
    scene = SceneData(vertices + np.array([1., 0., 0.], "f4"), vertices, triangles, np.zeros(5, "f4"),
                      {"panel": [(0, 2, 0, 5)]}, {"panel": "mirror"},
                      uvs=np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], "f4"),
                      surfaces=(Surface("car.zip", "car.dae", "panel", "paint", "paint", 0, 2, "panel"),))
    renderer.upload_scene(scene)
    renderer.set_visible(None)
    upload(np.full((16, 16, 4), [180, 180, 180, 255], "u1"))
    camera = {"target": (0, 0, 1), "yaw": 0, "pitch": np.pi/2, "distance": 5., "show_stock": True}

    def draw(**options):
        return np.asarray(renderer.render(280, 280, **(camera | options))).astype(int)

    plain = draw()
    studio = draw(show_textures=True, show_dealership=False)
    assert renderer.dealership is None

    # 2026-12-07: An overhang a metre above the panel shadows its left
    # half. Its own mesh is outside the top-down camera's view of the panel.
    axes = np.array([[INWARD[1], -INWARD[0]], INWARD])
    setback = abs(INWARD).sum() * .7 + 3.
    def quad(x0, y0, x1, y1, z):
        xy = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        if z > 1:
            xy += WORLD_SUN[:2] / WORLD_SUN[2]
        result = np.zeros((4, 8), "f4")
        result[:, :2] = xy @ axes.T - [0, setback]
        result[:, 2] = z + .015
        result[:, 5] = 1.
        return result[triangles.ravel()]

    geometry = np.vstack([quad(-12., -12., 12., 12., 0.), quad(-.85, -1., 0., 1., 2.)])
    colour = np.full((2, 2, 3), 180, "u1")
    mask = np.full((2, 2, 4), [255, 0, 255, 0], "u1")
    batches = [(COURTYARD_SURFACE, 6, colour // 2), (0, 6, colour)]
    asset = (geometry, batches, colour, mask, colour, mask[:, :, 0].copy(), [0.] * 20,
             np.array([[-20, -20], [20, 20]]), 0.)
    yard = renderer.dealership = DealershipRenderer(renderer.ctx, asset)
    casts = []
    render_materials = renderer.textures.render
    def count_shadow(*args, **kwargs):
        if kwargs.get("shadow"):
            casts.append(True)
        return render_materials(*args, **kwargs)
    monkeypatch.setattr(renderer.textures, "render", count_shadow)
    try:
        lit = draw(show_textures=True)
        assert lit[140, 161].mean() > lit[140, 118].mean() + 20
        draw(show_textures=True, yaw=.7)
        assert len(casts) == 1
        np.testing.assert_array_equal(plain, draw())
        np.testing.assert_array_equal(studio, draw(show_textures=True, show_dealership=False))
        renderer.set_visible(set())
        empty = draw(show_textures=True)
        assert empty[140, 230].mean() > lit[140, 230].mean() + 20
        renderer.set_visible(None)
        moved = draw(show_textures=True, show_stock=False)
        assert moved[140, 230].mean() > lit[140, 230].mean() + 10
        descriptor, = renderer.textures.materials
        plan = layer_plan({"material": {"version": 1.5, "Stages": [{"baseColorMap": "grey"}]},
                           "maps": {"grey": {"key": descriptor["key"]}}})
        renderer.textures.set_materials([{**descriptor, "layers": plan, "stock_layers": plan}])
        assert renderer.textures.fallback_count == 0
        painted = draw(show_textures=True)
        assert painted[140, 161].mean() > painted[140, 118].mean() + 20
        # 2026-12-07: A cutout casts its covered half, while blended
        # glass lets direct light through the whole sheet.
        pixels = np.full((16, 16, 4), 255, "u1")
        pixels[:, :8, 3] = 0
        upload(pixels)
        draw(show_textures=True)
        atlas = yard.shadows.depth
        def covered():
            width, height = atlas.size
            depth = np.frombuffer(atlas.read(), "f4").reshape(height, width)
            return (depth[:, :width//2] < 1.).sum()
        half = covered()
        upload(np.full_like(pixels, 255))
        draw(show_textures=True)
        assert .46 < half/covered() < .54
        pixels[:, :, 3] = 50
        upload(pixels)
        descriptor, = renderer.textures.materials
        renderer.textures.set_materials([{**descriptor, "translucent": True}])
        draw(show_textures=True)
        assert covered() == 0
        assert renderer.ctx.error == "GL_NO_ERROR"
    finally:
        yard.release()
