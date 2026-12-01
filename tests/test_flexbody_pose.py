import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from beamxp.core.flexbody_pose import flexbody_bind_frames


@pytest.mark.parametrize("unit", [1, .01])
def test_native_rest_geometry_under_reflected_scaled_parent(unit):
    # 2026-11-30: Expected bounds are BeamNG getInitVertexPos() on the same
    # tetrahedron, once as a bare flexbody and once with an explicit zero pos.
    points = np.array([[.01, .04, .10], [.05, .04, .10], [.01, .09, .10], [.01, .04, .17]])
    parent = np.eye(4)
    parent[:3, :3] = Rotation.from_euler('z', 45, degrees=True).as_matrix() @ np.diag([-1.5, .4, 1.8])
    parent[:3, 3] = np.array([-.13, .18, .21]) / unit
    local = np.eye(4)
    local[:3, :3] = Rotation.from_euler('z', 20, degrees=True).as_matrix()
    local[:3, 3] = np.array([.25, -.31, .12]) / unit
    world = parent @ local
    world_points = points @ world[:3, :3].T + world[:3, 3] * unit
    bounds = [
        [[.0141616, .0254396, -.306], [.0708081, .0572391, -.18]],
        [[-.247025, .2756889, -.09], [-.1971344, .3305249, .036]],
    ]
    for frame, expected in zip(flexbody_bind_frames(local, world, unit), bounds, strict=True):
        matrix = np.array(frame)
        native = world_points @ matrix[:3, :3].T + matrix[:3, 3]
        np.testing.assert_allclose([native.min(0), native.max(0)], expected, atol=4e-5)


def test_initialized_sheared_node_uses_native_quaternion():
    basis = Rotation.from_euler('XYZ', [20, 55, 90], degrees=True).as_matrix()
    matrix = np.eye(4)
    matrix[:3, :3] = basis @ np.array([[.4, .35, .13], [0, .7, .05], [0, 0, 1.1]])
    matrix[:3, 3] = [.2, -.3, .14]
    _, frame = flexbody_bind_frames(matrix, matrix, 1)
    points = np.array([[.01, .04, .10, 1], [.05, .04, .10, 1],
                       [.01, .09, .10, 1], [.01, .04, .17, 1]])
    fitted = (points @ (np.array(frame) @ matrix).T)[:, :3]
    np.testing.assert_allclose(
        [fitted.min(0), fitted.max(0)],
        [[.2541935, .1209756, -.2715192], [.2911687, .1884649, -.2076425]],
        atol=4e-5,
    )
