import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from beamxp.display_layout_geometry import screen_offset


def quad(x, z, width, height, depth=0.):
    return np.array([[x + dx, depth, z + dz] for dx in (-width / 2, width / 2)
                     for dz in (-height / 2, height / 2)])


@pytest.mark.parametrize("angles", [(0., 0., 0.), (13., 8., 19.)])
@pytest.mark.parametrize("left", [-1., 1.])
def test_overlay_keeps_its_corner_and_glass_clearance_when_the_panel_is_reflected(angles, left):
    rotation = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    centre = np.array([-.032, .15, .75])
    carrier = quad(0, 0, .16, .09) @ rotation.T + centre
    layer = quad(left * .064, .035, .025, .02, .0006) @ rotation.T + centre
    reflected = np.array([-1, 1, 1])
    delta = screen_offset(carrier, layer)
    assert delta is not None
    # 2026-12-02: Relative to the reflected host's basis, height and depth
    # retain their sign, and the now-reversed horizontal axis takes the opposite sign.
    converted_centre = layer.mean(axis=0) * reflected + delta
    location = (converted_centre - centre * reflected) @ (reflected[:, None] * rotation)
    np.testing.assert_allclose(location, [-left * .064, .0006, .035], atol=1e-8)
    np.testing.assert_allclose(screen_offset(carrier * reflected, layer * reflected) * reflected, delta, atol=1e-8)


def test_centre_layer_counts_as_a_fit_without_needing_a_shift():
    assert screen_offset(quad(0, 0, .16, .09), quad(0, .02, .025, .02)) == (0., 0., 0.)


@pytest.mark.parametrize("layer", [
    quad(.08, 0, .08, .02), quad(0, 0, .16, .09), quad(.02, 0, .02, .02, .008),
    quad(.03, 0, .02, .02) @ Rotation.from_euler("x", 30., degrees=True).as_matrix(),
    [[0, 0, 0], [0, 0, 1], [0, 0, 2]], [[0, 0, 0], [1, np.nan, 1], [2, 1, 2]],
])
def test_requires_a_smaller_nearby_parallel_face_inside_the_display(layer):
    assert screen_offset(quad(0, 0, .16, .09), layer) is None
