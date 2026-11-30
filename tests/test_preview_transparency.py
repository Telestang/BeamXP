"""2026-11-15: Diagnostic transparency must not depend on triangle order."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_textured_preview import textured_renderer as _textured_renderer

from beamxp import mesh_preview

textured_renderer = _textured_renderer

CAMERA = {'target': (0, 0, 1), 'yaw': 0, 'pitch': 0, 'distance': 3.2}


@pytest.fixture
def renderer():
    r = mesh_preview.create_renderer()
    r.structures.model = SimpleNamespace()
    r.structures.draw = lambda *a: None
    yield r
    r.transparency.release()
    r.ctx.release()


def upload(r):
    # 2026-11-15: Intersecting sheets have opposite front/back order on each
    # half of the image; sorting whole meshes cannot render this correctly.
    front = [[-.8, -.2, .3], [.8, .2, .3], [.8, .2, 1.7], [-.8, -.2, 1.7]]
    back = [[-.8, .2, .3], [.8, -.2, .3], [.8, -.2, 1.7], [-.8, .2, 1.7]]
    points = np.array(front + back, np.float32)
    triangles = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], np.int32)
    scene = mesh_preview.SceneData(points, points + np.array([.3, 0, 0], np.float32), triangles,
                                  np.array([0]*4 + [1]*4, np.float32), {'sheets': [(0, 4, 0, 8)]},
                                  {'sheets': 'mirror'}, pick_names=['sheets'])
    r.upload_scene(scene)
    r.set_visible(None)
    return scene


@pytest.mark.parametrize('samples', [0, 4])
def test_intersections_are_order_independent_and_normal_preview_is_unchanged(renderer, samples):
    renderer.samples = samples
    scene = upload(renderer)
    opaque = np.asarray(renderer.render(240, 180, **CAMERA))
    before = np.asarray(renderer.render(240, 180, show_structures=True, **CAMERA))
    renderer._ibo.write(scene.triangles[::-1].copy().tobytes())
    after = np.asarray(renderer.render(240, 180, show_structures=True, **CAMERA))
    assert np.abs(before.astype(int) - after.astype(int)).max() <= 1
    assert not np.array_equal(before, opaque)
    renderer._ibo.write(scene.triangles.tobytes())
    normal = np.asarray(renderer.render(240, 180, **CAMERA))
    np.testing.assert_array_equal(opaque, normal)
    assert renderer.pick(120, 90, width=240, height=180, **CAMERA) == 'sheets'


def test_stock_visibility_resize_and_buffer_reuse(renderer):
    upload(renderer)
    image = np.asarray(renderer.render(240, 180, show_structures=True, **CAMERA))
    resources = tuple(renderer.transparency.resources)
    stock = np.asarray(renderer.render(240, 180, show_structures=True, show_stock=True, **CAMERA))
    assert not np.array_equal(image, stock)
    assert tuple(renderer.transparency.resources) == resources
    renderer.render(300, 200, show_structures=True, **CAMERA)
    assert renderer.transparency.target.size == (300, 200)
    assert all(resource not in renderer.transparency.resources for resource in resources)
    renderer.set_visible(set())
    hidden = np.asarray(renderer.render(300, 200, show_structures=True, **CAMERA))
    normal = np.asarray(renderer.render(300, 200, **CAMERA))
    np.testing.assert_array_equal(hidden, normal)


def test_failed_draw_restores_normal_render_state(renderer):
    upload(renderer)
    opaque = np.asarray(renderer.render(240, 180, **CAMERA))
    target = renderer._fbo_ms or renderer._fbo
    with pytest.raises(RuntimeError, match='draw failed'), renderer.transparency.surfaces(target, CAMERA['distance']):
        raise RuntimeError('draw failed')
    assert not renderer.prog['diagnostic_transparency'].value
    assert target.depth_mask
    np.testing.assert_array_equal(opaque, np.asarray(renderer.render(240, 180, **CAMERA)))


def test_textured_diagnostics_keep_alpha_holes_and_restore_material_rendering(textured_renderer):
    r, upload_pixels = textured_renderer
    pixels = np.full((32, 32, 4), (255, 30, 20, 255), np.uint8)
    pixels[:16, :16, 3] = 0
    upload_pixels(pixels)
    r.structures.model = SimpleNamespace()
    r.structures.draw = lambda *a: None
    camera = {'target': (0, 0, 1), 'yaw': 0, 'pitch': 0, 'distance': 2}
    opaque = np.asarray(r.render(200, 200, show_stock=True, show_textures=True, **camera))
    diagnostic = np.asarray(r.render(200, 200, show_structures=True, show_stock=True, show_textures=True, **camera))
    np.testing.assert_array_equal(diagnostic[75, 75], opaque[75, 75])
    assert diagnostic[75, 125, 0] < opaque[75, 125, 0]
    assert diagnostic[75, 125, 0] > diagnostic[75, 125, 1] + 20
    assert r.pick(75, 75, width=200, height=200, show_stock=True, show_textures=True, **camera) is None
    np.testing.assert_array_equal(opaque, np.asarray(r.render(200, 200, show_stock=True, show_textures=True, **camera)))
    r.transparency.release()
