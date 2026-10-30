"""2026-10-30: Indexed surface evidence for structural support comparisons."""
from collections import Counter

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree

EXACT_SURFACE = 1e-6


def surface_vertices(triangles):
    if triangles is None:
        return None
    triangles = np.asarray(triangles, dtype=float)
    if not triangles.size or not np.isfinite(triangles).all():
        return None
    return np.unique(triangles.reshape(-1, 3), axis=0)


def symmetric_surface_order(triangles, points):
    """Return an exact surface symmetry permutation, never just a close cloud."""
    if triangles is None or points is None or len(points) < 3:
        return None
    centre = float((points[:, 0].min() + points[:, 0].max()) / 2)
    reflected = points.copy()
    reflected[:, 0] = 2 * centre - reflected[:, 0]
    distance, order = cKDTree(points).query(reflected)
    if distance.max() > EXACT_SURFACE or len(set(order)) != len(points):
        return None
    indices = cKDTree(points).query(np.asarray(triangles).reshape(-1, 3))[1].reshape(-1, 3)
    original = Counter(tuple(sorted(face)) for face in indices)
    counterpart = Counter(tuple(sorted(order[face])) for face in indices)
    if original != counterpart and not _convex_planar_disk(points, indices):
        return None
    # 2026-10-30: Translating a symmetric surface exchanges spatial edges
    # without changing UV orientation. Connectivity proves equivalence; a
    # filled convex planar panel also permits the opposite triangulation.
    return order, centre


def _convex_planar_disk(points, indices):
    edges = Counter(tuple(sorted((face[i], face[(i + 1) % 3]))) for face in indices for i in range(3))
    if any(a == b or count > 2 for (a, b), count in edges.items()):
        return False
    boundary = [edge for edge, count in edges.items() if count == 1]
    degree = Counter(n for edge in boundary for n in edge)
    if not degree or any(value != 2 for value in degree.values()) or len(points) - len(edges) + len(indices) != 1:
        return False
    centred = points - points.mean(axis=0)
    _, _, basis = np.linalg.svd(centred, full_matrices=False)
    if np.max(np.abs(centred @ basis[-1])) > EXACT_SURFACE:
        return False
    projected = centred @ basis[:2].T
    try:
        hull = ConvexHull(projected)
    except QhullError:
        return False
    faces = projected[indices]
    first, second = faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]
    area = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]).sum() / 2
    if abs(area - hull.volume) > max(1e-12, hull.volume * 1e-8):
        return False
    # 2026-10-30: Each boundary edge must lie on a hull edge; this excludes an interior
    # boundary or a concave notch even if another triangle overlaps its area.
    corners = projected[hull.vertices]
    for a, b in boundary:
        mid = (projected[a] + projected[b]) / 2
        matched = False
        for x, y in zip(corners, np.roll(corners, -1, axis=0)):
            direction = y - x
            fraction = np.dot(mid - x, direction) / np.dot(direction, direction)
            if -1e-9 <= fraction <= 1 + 1e-9 and np.linalg.norm(mid - (x + fraction * direction)) <= EXACT_SURFACE:
                matched = True
                break
        if not matched:
            return False
    return True
