"""Convert COLLADA scene coordinates to BeamNG flexbody bind coordinates."""

import numpy as np
from scipy.spatial.transform import Rotation


def _unscaled(matrix, unit):
    basis = matrix[:3, :3]
    scales = np.linalg.norm(basis, axis=0)
    if np.any(scales == 0):
        raise np.linalg.LinAlgError("Zero shape scale")
    # 2026-11-30: ColladaAppNode::getNodeTransform transfers a reflected
    # coordinate system's sign to mesh Z before the shape loader strips scale.
    if np.linalg.det(basis) < 0:
        scales[2] *= -1
    result = np.eye(4)
    result[:3, :3] = basis / scales
    result[:3, 3] = matrix[:3, 3] * unit
    return result


def _shape_rotation(matrix):
    # 2026-11-30: Torque QuatF::set(MatrixF) takes the trace (or largest
    # diagonal) quaternion before normalization. A sheared basis gives a
    # different rotation if orthogonalized first.
    diagonal = matrix.diagonal()
    trace = diagonal.sum()
    vector = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0],
                       matrix[1, 0] - matrix[0, 1]])
    if trace > 0:
        quat = [*vector, 1 + trace]
    else:
        i = int(np.argmax(diagonal))
        j, k = (i + 1) % 3, (i + 2) % 3
        quat = np.empty(4)
        quat[i] = 1 + diagonal[i] - diagonal[j] - diagonal[k]
        quat[j] = matrix[i, j] + matrix[j, i]
        quat[k] = matrix[i, k] + matrix[k, i]
        quat[3] = vector[i]
    return Rotation.from_quat(quat).as_matrix()


def flexbody_bind_frames(local_matrix, world_matrix, unit):
    """Return bare and JBeam-initialized transforms from metre-scaled scene space."""
    local = np.asarray(local_matrix, dtype=float)
    world = np.asarray(world_matrix, dtype=float)
    root = np.array_equal(local, world)
    if root and not np.any(local[:3, 3]):
        diagonal = np.diag(local)
        if np.all(diagonal[:3] > 0) and np.array_equal(local, np.diag(diagonal)):
            return None
    try:
        # 2026-11-30: TSShapeLoader::generateDefaultStates strips the world
        # pose before binding vertices. getLocalNodeMatrix resolves the saved
        # node pose relative to its unscaled parent for initialized rows.
        node = _unscaled(world, unit)
        bare = np.linalg.inv(node)
        if not root:
            parent = world @ np.linalg.inv(local)
            node = np.linalg.solve(_unscaled(parent, unit), node)
    except np.linalg.LinAlgError:
        return None
    inverse = np.eye(4)
    inverse[:3, :3] = _shape_rotation(node[:3, :3]).T
    inverse[:3, 3] = -inverse[:3, :3] @ node[:3, 3]
    initialized = inverse @ bare
    return tuple(map(tuple, bare.tolist())), tuple(map(tuple, initialized.tolist()))
