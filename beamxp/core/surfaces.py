"""2026-11-18: Shared filled-triangle distance for attachment decisions."""

import numpy as np


def surface_intersects_box(triangles, centre, axes, half_extents):
    """Check filled triangles against an oriented box, including edge contact."""
    triangles = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
    half_extents = np.asarray(half_extents, dtype=float)
    vertices = (triangles - centre) @ np.asarray(axes).T
    outside = (vertices.min(axis=1) > half_extents) | (vertices.max(axis=1) < -half_extents)
    vertices = vertices[~outside.any(axis=1)]
    if not len(vertices):
        return False

    # 2026-11-29: The three box axes were tested above. The remaining separating
    # axes are the triangle normal and each triangle edge crossed with a box axis.
    edges = np.roll(vertices, -1, axis=1) - vertices
    directions = [np.cross(edges[:, 0], edges[:, 1])]
    directions.extend(np.cross(edge, axis) for edge in edges.transpose(1, 0, 2) for axis in np.eye(3))
    intersects = np.ones(len(vertices), dtype=bool)
    for direction in directions:
        projection = np.einsum('nij,nj->ni', vertices, direction)
        reach = np.abs(direction) @ half_extents
        intersects &= (projection.min(axis=1) <= reach) & (projection.max(axis=1) >= -reach)
        if not intersects.any():
            return False
    return True


def surface_distance(point, triangles):
    """2026-11-18: Exact filled-triangle distance, including degenerate faces."""
    triangles = np.asarray(triangles, dtype=float).reshape((-1, 3, 3))
    if not len(triangles):
        return float("inf")
    point = np.asarray(point, dtype=float)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    normal2 = np.einsum("ij,ij->i", normal, normal)
    signed = np.einsum("ij,ij->i", point - a, normal)
    projection = point - normal * np.divide(signed, normal2, out=np.zeros_like(signed), where=normal2 > 1e-24)[:, None]
    inside = normal2 > 1e-24
    distance2 = np.full(len(a), np.inf)
    for first, second in ((a, b), (b, c), (c, a)):
        edge = second - first
        # 2026-09-14: Scale the edge tolerance by triangle area squared.
        # An absolute tolerance admits distant points on tiny rim triangles.
        inside &= np.einsum("ij,ij->i", np.cross(edge, projection - first), normal) >= -1e-10 * normal2
        length2 = np.einsum("ij,ij->i", edge, edge)
        along = np.einsum("ij,ij->i", point - first, edge)
        t = np.clip(np.divide(along, length2, out=np.zeros_like(along), where=length2 > 1e-24), 0, 1)
        residual = point - first - edge * t[:, None]
        distance2 = np.minimum(distance2, np.einsum("ij,ij->i", residual, residual))
    distance2[inside] = signed[inside] ** 2 / normal2[inside]
    return float(np.sqrt(np.min(distance2)))
