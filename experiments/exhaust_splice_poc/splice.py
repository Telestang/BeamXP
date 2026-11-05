"""2026-11-01: Isolated exhaust-splice experiment; no production imports or hooks.

Triangle corners carry position, normal and two UV sets. Topology is welded
only for analysis; render attributes remain separate at seams/hard edges.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Mesh:
    corners: np.ndarray
    materials: np.ndarray
    regions: np.ndarray

    def subset(self, indices):
        return Mesh(self.corners[indices].copy(), self.materials[indices].copy(), self.regions[indices].copy())

    def mirrored(self):
        result = self.subset(slice(None))
        result.corners[:, :, [0, 3]] *= -1
        result.corners = result.corners[:, [0, 2, 1]]
        result.regions[:] = 1
        return result


def topology(mesh):
    points, inverse = np.unique(np.round(mesh.corners[:, :, :3].reshape(-1, 3), 8), axis=0, return_inverse=True)
    return points, inverse.reshape(-1, 3)


def edges_of(faces):
    return np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])


def components(mesh):
    points, faces = topology(mesh)
    edges = edges_of(faces)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(points), len(points)))
    count, labels = connected_components(graph, directed=False)
    return count, labels[faces[:, 0]]


def clip(mesh, origin, keep_normal, seed, keep_all=False):
    """Keep a half-space, then the connected piece nearest the supplied endpoint."""
    normal = unit(keep_normal)
    triangles, materials, regions = [], [], []
    for triangle, material, region in zip(mesh.corners, mesh.materials, mesh.regions):
        polygon = []
        for a, b in zip(triangle, np.roll(triangle, -1, axis=0)):
            da, db = (a[:3] - origin) @ normal, (b[:3] - origin) @ normal
            if da >= -1e-10:
                polygon.append(a.copy())
            if (da > 1e-10 and db < -1e-10) or (da < -1e-10 and db > 1e-10):
                point = a + (b - a) * (da / (da - db))
                point[:3] -= ((point[:3] - origin) @ normal) * normal
                point[3:6] = unit(point[3:6])
                polygon.append(point)
        for i in range(1, len(polygon) - 1):
            tri = np.asarray([polygon[0], polygon[i], polygon[i + 1]])
            if area(tri[:, :3]) > 1e-13:
                triangles.append(tri)
                materials.append(material)
                regions.append(region)
    if not triangles:
        raise ValueError('Cut removed the complete mesh')
    result = Mesh(np.array(triangles), np.array(materials), np.array(regions))
    count, labels = components(result)
    nearest = np.linalg.norm(result.corners[:, :, :3].mean(axis=1) - seed, axis=1).argmin()
    if not keep_all:
        result = result.subset(labels == labels[nearest])
    return result, {'clipped_components': int(count), 'selected_faces': len(result.corners)}


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    length = np.linalg.norm(vector)
    if length < 1e-12:
        raise ValueError('Zero-length direction')
    return vector / length


def area(triangle):
    return np.linalg.norm(np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])) / 2


def cut_loop(mesh, origin, normal):
    points, faces = topology(mesh)
    directed = edges_of(faces)
    unique, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    del unique
    on_plane = np.abs((points - origin) @ unit(normal)) < 2e-7
    boundary = directed[(counts[inverse] == 1) & on_plane[directed].all(axis=1)]
    if len(boundary) < 3:
        raise ValueError('Cut does not expose a closed ring')
    following = dict(boundary.tolist())
    if len(following) != len(boundary) or set(following) != set(following.values()):
        raise ValueError('Cut boundary is branched or inconsistently wound')
    loop = [int(boundary[0, 0])]
    while following[loop[-1]] != loop[0]:
        loop.append(following[loop[-1]])
        if len(loop) > len(boundary):
            raise ValueError('Open cut boundary')
    if len(loop) != len(boundary):
        raise ValueError('Multiple cut rings: choose a simpler cut location')
    # 2026-11-01: Corner attributes stay authored; seam selection is explicit.
    attrs = {}
    for tri, ids in zip(mesh.corners, faces):
        for corner, ident in zip(tri, ids):
            attrs.setdefault(int(ident), corner)
    return np.array([attrs[i] for i in loop])


def parameters(ring):
    lengths = np.linalg.norm(np.roll(ring[:, :3], -1, axis=0) - ring[:, :3], axis=1)
    return np.r_[0., np.cumsum(lengths)] / lengths.sum()


def sample(ring, values):
    fractions = parameters(ring)
    values = np.asarray(values) % 1
    i = np.clip(np.searchsorted(fractions, values, side='right') - 1, 0, len(ring) - 1)
    t = (values - fractions[i]) / (fractions[i + 1] - fractions[i])
    return ring[i] * (1 - t[:, None]) + ring[(i + 1) % len(ring)] * t[:, None]


def rotate(vectors, start, end):
    a, b = unit(start), unit(end)
    axis = np.cross(a, b)
    sine, cosine = np.linalg.norm(axis), np.clip(a @ b, -1, 1)
    if sine < 1e-10:
        if cosine > 0:
            return vectors.copy()
        basis = np.eye(3)[np.argmin(np.abs(a))]
        axis = unit(np.cross(a, basis))
        return -vectors + 2 * (vectors @ axis)[:, None] * axis
    axis /= sine
    return vectors * cosine + np.cross(axis, vectors) * sine + (vectors @ axis)[:, None] * axis * (1 - cosine)


def join_rings(a, b):
    """Zipper unequal boundary counts without moving/splitting either boundary."""
    pa, pb = parameters(a), parameters(b)
    triangles = []
    i = j = 0
    while i < len(a) or j < len(b):
        av, bv = a[i % len(a)], b[j % len(b)]
        if j == len(b) or (i < len(a) and pa[i + 1] <= pb[j + 1]):
            triangles.append([av, a[(i + 1) % len(a)], bv])
            i += 1
        else:
            triangles.append([av, b[(j + 1) % len(b)], bv])
            j += 1
    return np.array(triangles)


def bridge(a, b, tangent_a, tangent_b, material, segments=12, handle_scale=.7):
    # 2026-11-01: Reverse the first boundary so bridge edges oppose retained
    # faces at BOTH joins; matching directions by proximity alone flips faces.
    a = a[::-1].copy()
    ca, cb = a[:, :3].mean(0), b[:, :3].mean(0)
    ta, tb = unit(tangent_a), unit(tangent_b)
    ts = np.linspace(0, 1, max(len(a), len(b)), endpoint=False)
    aa = sample(a, ts)
    best = None
    for shift in range(len(b)):
        candidate = np.roll(b, shift, axis=0)
        bb = sample(candidate, ts)
        cost = np.sum((rotate(aa[:, :3] - ca, ta, tb) - (bb[:, :3] - cb)) ** 2)
        if best is None or cost < best[0]:
            best = cost, candidate, bb
    _, b, bb = best
    distance = np.linalg.norm(cb - ca)
    va, vb = ta * distance * handle_scale, tb * distance * handle_scale
    rings = [a]
    centers = [ca]
    for t in np.linspace(0, 1, segments + 1)[1:-1]:
        center = (2*t**3 - 3*t*t + 1)*ca + (t**3 - 2*t*t + t)*va + (-2*t**3 + 3*t*t)*cb + (t**3-t*t)*vb
        tangent = unit((6*t*t-6*t)*ca + (3*t*t-4*t+1)*va + (-6*t*t+6*t)*cb + (3*t*t-2*t)*vb)
        ring = aa * (1-t) + bb * t
        offsets = rotate(aa[:, :3]-ca, ta, tangent)*(1-t) + rotate(bb[:, :3]-cb, tb, tangent)*t
        ring[:, :3] = center + offsets
        ring[:, 3:6] = offsets / np.linalg.norm(offsets, axis=1)[:, None]
        rings.append(ring)
        centers.append(center)
    rings.append(b)
    centers.append(cb)
    triangles = np.concatenate([join_rings(first, second) for first, second in pairwise(rings)])
    result = Mesh(triangles, np.full(len(triangles), material), np.full(len(triangles), 2))
    return result, np.asarray(centers)


def combine(*meshes):
    return Mesh(*(np.concatenate([getattr(m, field) for m in meshes]) for field in ('corners', 'materials', 'regions')))


def validation(mesh):
    points, faces = topology(mesh)
    directed = edges_of(faces)
    _, inv, counts = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True)
    sign = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    balance = np.bincount(inv, weights=sign)
    areas = np.linalg.norm(np.cross(mesh.corners[:, 1, :3] - mesh.corners[:, 0, :3],
                                    mesh.corners[:, 2, :3] - mesh.corners[:, 0, :3]), axis=1)/2
    return {'faces': len(faces), 'vertices_welded': len(points), 'components': components(mesh)[0],
            'boundary_edges': int((counts == 1).sum()), 'nonmanifold_edges': int((counts > 2).sum()),
            'inconsistent_winding_edges': int(((counts == 2) & (balance != 0)).sum()),
            'degenerate_faces': int((areas < 1e-12).sum()), 'finite_attributes': bool(np.isfinite(mesh.corners).all())}


def intersection_pairs(first, second, same=False):
    """Proper non-coplanar triangle intersections; shared vertices are excluded."""
    a, b = first.corners[:, :, :3], second.corners[:, :, :3]
    pairs = []
    for i, tri in enumerate(a):
        candidates = np.flatnonzero(((b.max(1) >= tri.min(0)-1e-9) & (b.min(1) <= tri.max(0)+1e-9)).all(1))
        if same:
            candidates = candidates[candidates > i]
        for j in candidates:
            other = b[j]
            if np.min(np.linalg.norm(tri[:, None] - other[None], axis=2)) < 1e-7:
                continue
            hit = False
            for source, target in [(tri, other), (other, tri)]:
                e1, e2 = target[1]-target[0], target[2]-target[0]
                for p, q in zip(source, np.roll(source, -1, axis=0)):
                    direction = q-p
                    h = np.cross(direction, e2)
                    det = e1 @ h
                    if abs(det) < 1e-12:
                        continue
                    s = p-target[0]
                    u = (s @ h)/det
                    cross = np.cross(s, e1)
                    v, t = (direction @ cross)/det, (e2 @ cross)/det
                    if u >= -1e-8 and v >= -1e-8 and u+v <= 1+1e-8 and 1e-7 < t < 1-1e-7:
                        hit = True
            if hit:
                pairs.append((i, int(j)))
    return pairs
