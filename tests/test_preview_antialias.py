from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image, ImageTk
from test_textured_preview import CAMERA
from test_textured_preview import textured_renderer as _textured_renderer

from beamxp.mesh_preview import MeshPreview
from beamxp.preview_antialias import SUBPIXEL_OFFSETS

textured_renderer = _textured_renderer


def resolved_image(renderer):
    fbo = renderer._fbo
    return Image.frombytes("RGB", fbo.size, fbo.read(components=3), "raw", "RGB", 0, -1)


@pytest.mark.parametrize("samples", [0, 4])
def test_diagonal_alpha_cutout_approaches_supersampled_coverage(textured_renderer, samples):
    renderer, upload = textured_renderer
    renderer.samples = samples
    y, x = np.indices((256, 256))
    pixels = np.full((256, 256, 4), 255, np.uint8)
    pixels[:, :, 3] = np.where(x > .46 * y + 65, 255, 0)
    upload(pixels)
    camera = dict(CAMERA, show_stock=True, show_textures=True, show_dealership=False)
    size = (181, 157)
    renderer.render(*(4 * n for n in size), **camera)
    reference = resolved_image(renderer).resize(size, Image.Resampling.BOX)
    renderer.render(*size, **camera)
    before = resolved_image(renderer)
    subsamples = [np.asarray(before)]
    for sample in range(1, len(SUBPIXEL_OFFSETS) + 1):
        image = renderer.render(*size, **camera, refinement_sample=sample)
        subsamples.append(np.asarray(resolved_image(renderer)))
    np.testing.assert_allclose(np.asarray(image), np.mean(subsamples, axis=0), atol=1.5)

    # 2026-12-08: Measure only the diagonal inside the panel, away from its
    # outer silhouette and the floor grid. The alpha test runs after MSAA coverage.
    crop = (54, 49, 127, 108)
    target, raw, filtered = (np.asarray(im.crop(crop), dtype=float) for im in (reference, before, image))
    assert np.mean((filtered - target) ** 2) < .8 * np.mean((raw - target) ** 2)
    np.testing.assert_array_equal(filtered[:, (0, -1)], raw[:, (0, -1)])
    assert renderer.pick(62, 78, width=size[0], height=size[1], **camera) is None
    assert renderer.pick(118, 78, width=size[0], height=size[1], **camera) == "panel"


def test_resize_after_refinement_recreates_targets_without_driver_errors(textured_renderer):
    renderer, _ = textured_renderer
    for sample in range(len(SUBPIXEL_OFFSETS) + 1):
        renderer.render(117, 93, **CAMERA, refinement_sample=sample)
    old = renderer._display_fbo.color_attachments[0]
    renderer.render(129, 107, **CAMERA)
    assert renderer._display_fbo is None
    renderer.render(129, 107, **CAMERA, refinement_sample=1)
    assert renderer._display_fbo.color_attachments[0] is not old
    assert renderer.ctx.error == "GL_NO_ERROR"


def test_jbeam_hover_uses_the_centred_camera_across_samples(textured_renderer):
    renderer, _ = textured_renderer
    model = Mock()
    model.drawing.return_value = {
        "points": np.array([[0., 0., 1., 1., 0., 0.]], np.float32),
        "lines": np.empty((0, 6), np.float32),
        "point_reasons": [""],
    }
    renderer.structures.set_model(model)
    renderer.render(180, 160, **CAMERA, show_structures=True)
    centre = renderer.structures.screen
    np.testing.assert_allclose(centre, [[90., 80.]])
    for sample in range(1, len(SUBPIXEL_OFFSETS) + 1):
        renderer.render(180, 160, **CAMERA, show_structures=True, refinement_sample=sample)
        assert renderer.structures.screen is centre


def test_camera_edit_discards_partial_refinement(monkeypatch):
    viewer = MeshPreview.__new__(MeshPreview)
    viewer.canvas = Mock()
    viewer.canvas.winfo_width.return_value, viewer.canvas.winfo_height.return_value = 180, 160
    viewer.frame = Mock()
    viewer.frame.after.return_value = "refinement timer"
    viewer.renderer = Mock(size=(180, 160))
    viewer.scene = object()
    viewer._image_item, viewer._message_item = 1, 2
    viewer._render_timer = None
    viewer._render_pending = viewer._texture_uploading = False
    viewer.show_stock = viewer.show_textures = viewer.show_structures = viewer.show_proposals = False
    viewer.target, viewer.yaw, viewer.pitch, viewer.distance = (0, 0, 1), 0., 0., 2.
    viewer.renderer.render.side_effect = lambda *args, refinement_sample, **kw: (
        Image.new("RGB", (180, 160)) if refinement_sample in (0, len(SUBPIXEL_OFFSETS)) else None)
    monkeypatch.setattr(ImageTk, "PhotoImage", lambda image: image)

    viewer.request_render()
    viewer.frame.after_idle.call_args.args[0]()
    _, callback, sample = viewer.frame.after.call_args.args
    callback(sample)
    assert viewer.canvas.itemconfigure.call_count == 1
    viewer.yaw = .5
    viewer.request_render()
    viewer.frame.after_cancel.assert_called_once_with("refinement timer")
    viewer.frame.after_idle.call_args.args[0]()
    for _ in SUBPIXEL_OFFSETS:
        _, callback, sample = viewer.frame.after.call_args.args
        callback(sample)
    assert [call.kwargs["refinement_sample"] for call in viewer.renderer.render.call_args_list] == [0, 1, 0, 1, 2, 3, 4]
    assert viewer.canvas.itemconfigure.call_count == 3
    assert viewer._render_timer is None
