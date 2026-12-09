from contextlib import ExitStack

import moderngl
import numpy as np
from test_textured_preview import CAMERA
from test_textured_preview import textured_renderer as _textured_renderer

from beamxp.preview_antialias import frame_target
from beamxp.preview_bloom import PreviewBloom
from beamxp.preview_weather import DAYLIGHT, MOONLIGHT

textured_renderer = _textured_renderer


def test_bloom_spreads_visible_lamp_colour_and_resets_between_frames():
    ctx = moderngl.create_standalone_context()
    with ExitStack() as resources:
        resources.callback(ctx.release)
        bloom = PreviewBloom(ctx)
        resources.callback(bloom.release)
        size = (321, 181)
        scene = frame_target(ctx, resources, size, texture=True, depth=False)
        pixels = np.full((size[1], size[0], 4), 25, np.uint8)
        pixels[:, :, 3] = 255
        pixels[75:105, 140:154, :3] = (255, 25, 25)
        pixels[:, -4:, :3] = 255

        def render(lighting):
            scene.color_attachments[0].write(pixels)
            bloom.draw(scene, scene, resources, lighting)
            return np.frombuffer(scene.read(components=3, alignment=1), np.uint8).reshape(*pixels.shape[:2], 3)

        day, night = render(DAYLIGHT), render(MOONLIGHT)
        assert night[90, 154, 0] > day[90, 154, 0] > 25
        assert night[90, 154, 0] > night[90, 156, 0] > night[90, 159, 0]
        assert max(night[90, 154, 1:]) < night[90, 154, 0]
        np.testing.assert_array_equal(night[:, :5], pixels[:, :5, :3])
        pixels[:, :, :3] = 25
        np.testing.assert_array_equal(render(MOONLIGHT), pixels[:, :, :3])
        assert ctx.error == "GL_NO_ERROR"


def test_selection_outline_does_not_emit_bloom(textured_renderer, monkeypatch):
    renderer, upload = textured_renderer
    upload(np.full((8, 8, 4), (30, 40, 50, 255), np.uint8))
    renderer.set_selection({"panel"})
    options = dict(CAMERA, show_textures=True, show_dealership=False)
    selected = np.asarray(renderer.render(240, 161, **options))
    assert (selected[:, :, 2] > 240).any()
    renderer.render(240, 161, **CAMERA)
    assert renderer._fbo.color_attachments[0].dtype == "f1"
    np.testing.assert_array_equal(renderer.render(240, 161, **options), selected)
    assert renderer._fbo.color_attachments[0].dtype == "f2"
    monkeypatch.setattr(renderer.bloom, "draw", lambda source, target, *args: target.use())
    np.testing.assert_array_equal(renderer.render(240, 161, **options), selected)
    assert renderer.ctx.error == "GL_NO_ERROR"


def test_overbright_lamp_casts_stronger_halo_than_display_white():
    ctx = moderngl.create_standalone_context()
    with ExitStack() as resources:
        resources.callback(ctx.release)
        bloom = PreviewBloom(ctx)
        resources.callback(bloom.release)
        size = (256, 192)
        scene = frame_target(ctx, resources, size, texture=True, depth=False, dtype="f2")
        pixels = np.zeros((size[1], size[0], 4), "f2")
        pixels[80:112, 64:68, :3] = 1
        pixels[80:112, 192:196, :3] = 3
        scene.color_attachments[0].write(pixels)
        bloom.draw(scene, scene, resources, MOONLIGHT)
        image = np.frombuffer(scene.read(components=3), np.uint8).reshape(size[1], size[0], 3)
        assert image[96, 65, 0] == image[96, 193, 0] == 255
        assert image[96, 197, 0] > 1.5 * image[96, 69, 0] > 0


def test_invalid_hdr_highlights_do_not_spread_to_neighbouring_pixels():
    ctx = moderngl.create_standalone_context()
    with ExitStack() as resources:
        resources.callback(ctx.release)
        bloom = PreviewBloom(ctx)
        resources.callback(bloom.release)
        size = (321, 181)
        source = frame_target(ctx, resources, size, texture=True, depth=False, dtype="f2")
        target = frame_target(ctx, resources, size, texture=True, depth=False, dtype="f2")
        pixels = np.zeros((size[1], size[0], 4), "f2")
        pixels[70:110, 152:156, :3] = 2.

        def glow():
            source.color_attachments[0].write(pixels)
            target.clear(.1, .1, .1, 1.)
            bloom.draw(source, target, resources, MOONLIGHT)
            return np.frombuffer(target.read(components=3, dtype="f2"), "f2").reshape(size[1], size[0], 3)

        expected = glow()
        assert expected[90, 156, 0] > .1
        pixels[90, 157, :3] = (np.nan, 1., 0.)
        pixels[90, 158, :3] = (0., np.inf, 0.)
        np.testing.assert_array_equal(glow(), expected)
