"""2026-11-01: Authored-loop face deletion and rotation-minimising tube sweeps.

The experimental preview and export use this module. Retained source faces and their
corner attributes are never split, resampled, moved or renormalised.
"""

from dataclasses import dataclass
from itertools import combinations, pairwise

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree

from .splice import (
    Mesh,
    combine,
    edges_of,
    intersection_pairs,
    rotate,
    topology,
    unit,
)


@dataclass
class Loop:
    ids: tuple
    center: np.ndarray
    radius: float


def authored_loops(mesh, near_points, reach=.45, check=lambda: None, *,
                   radius_limits=(.008, .09), plane_reach=.22, vertex_limit=40,
                   plane_tolerance=3e-5):
    """Find closed, approximately circular planar cycles of EXISTING edges."""
    points, faces = topology(mesh)
    edges = np.unique(np.sort(edges_of(faces), axis=1), axis=0)
    neighbours = [set() for _ in points]
    for a, b in edges:
        neighbours[a].add(b)
        neighbours[b].add(a)
    nearby = cKDTree(near_points).query(points)[0] < reach
    seen, found = set(), []
    for start in np.flatnonzero(nearby):
        check()
        for a, b in combinations(sorted(neighbours[start]), 2):
            normal = np.cross(points[a]-points[start], points[b]-points[start])
            if np.linalg.norm(normal) < 1e-9:
                continue
            normal = unit(normal)
            # 2026-11-01: This tolerance recognises authoring/float32 noise;
            # it selects existing edges and never projects vertices to a plane.
            on_plane = (np.abs((points-points[start]) @ normal) < plane_tolerance)
            on_plane &= np.linalg.norm(points-points[start], axis=1) < plane_reach
            candidate_edges = edges[on_plane[edges].all(1)]
            adjacency = {}
            for i, j in candidate_edges:
                adjacency.setdefault(i, set()).add(j)
                adjacency.setdefault(j, set()).add(i)
            if start not in adjacency or len(adjacency[start]) != 2:
                continue
            loop, previous, current = [int(start)], None, int(start)
            for _ in range(vertex_limit):
                choices = adjacency.get(current, set()) - {previous}
                if not choices or len(adjacency.get(current, ())) != 2:
                    break
                following = min(choices)
                if following == start:
                    if len(loop) < 6:
                        break
                    key = tuple(sorted(loop))
                    if key in seen:
                        break
                    seen.add(key)
                    vertices = points[loop]
                    center = vertices.mean(0)
                    radii = np.linalg.norm(vertices-center, axis=1)
                    if radii.min()/radii.max() > .75 and radius_limits[0] < radii.mean() < radius_limits[1]:
                        found.append(Loop(tuple(loop), center, float(radii.mean())))
                    break
                loop.append(int(following))
                previous, current = current, int(following)
    return sorted(found, key=lambda loop: tuple(loop.center))


class FaceGraph:
    def __init__(self, mesh):
        self.mesh = mesh
        self.points, self.faces = topology(mesh)
        self.owners = {}
        for index, face in enumerate(self.faces):
            for a, b in zip(face, np.roll(face, -1)):
                self.owners.setdefault(tuple(sorted((int(a), int(b)))), []).append(index)
        self.links = []
        for edge, owners in self.owners.items():
            self.links.extend((a, b, edge) for a, b in combinations(owners, 2))
        count, labels = self.labels(self.links)
        self.face_centers = mesh.corners[:, :, :3].mean(1)
        # 2026-11-01: Mufflers/flanges can be disconnected authored components.
        # A minimum spanning tree of closest source vertices provides selection
        # connectivity only; it never welds or changes exported geometry.
        distances = np.zeros((count, count))
        nearest = {}
        for a, b in combinations(range(count), 2):
            ia, ib = np.flatnonzero(labels == a), np.flatnonzero(labels == b)
            pa, pb = mesh.corners[ia, :, :3].reshape(-1, 3), mesh.corners[ib, :, :3].reshape(-1, 3)
            distance, index = cKDTree(pb).query(pa)
            k = distance.argmin()
            distances[a, b] = distances[b, a] = max(float(distance[k]), 1e-8)
            nearest[a, b] = int(ia[k//3]), int(ib[index[k]//3])
        tree = minimum_spanning_tree(distances).tocoo()
        for a, b in zip(tree.row, tree.col):
            first, second = nearest[tuple(sorted((int(a), int(b))))]
            self.links.append((first, second, None))

    def labels(self, links):
        rows, cols = ([entry[i] for entry in links] for i in (0, 1))
        graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(self.mesh.corners),)*2)
        return connected_components(graph, directed=False)

    def delete_beyond(self, loop, seed):
        boundary = {tuple(sorted((a, b))) for a, b in zip(loop.ids, loop.ids[1:]+loop.ids[:1])}
        count, labels = self.labels([link for link in self.links if link[2] not in boundary])
        if count != 2:
            raise ValueError('Loop does not separate the pipe into two pieces')
        nearest = np.linalg.norm(self.face_centers-seed, axis=1).argmin()
        selected = labels == labels[nearest]
        kept = self.mesh.subset(selected)
        directed = {}
        attrs = {}
        for tri, ids in zip(self.mesh.corners[selected], self.faces[selected]):
            for i in range(3):
                a, b = int(ids[i]), int(ids[(i+1)%3])
                if tuple(sorted((a, b))) in boundary:
                    directed[a] = b
                    attrs[a] = tri[i].copy()
        if len(directed) != len(loop.ids) or set(directed) != set(directed.values()):
            raise ValueError('Selected side does not expose exactly the authored loop')
        ids = [min(directed)]
        while directed[ids[-1]] != ids[0]:
            ids.append(directed[ids[-1]])
        ring = np.asarray([attrs[i] for i in ids])
        return kept, ring, np.flatnonzero(selected)


def normal_of(ring):
    p = ring[:, :3]-ring[:, :3].mean(0)
    return unit(np.cross(p, np.roll(p, -1, axis=0)).sum(0))


def rotation_minimising_frames(tangents, first_axis):
    first = unit(first_axis - tangents[0]*np.dot(first_axis, tangents[0]))
    frames = [np.array([first, np.cross(tangents[0], first), tangents[0]])]
    for before, after in pairwise(tangents):
        axis = rotate(frames[-1][:1], before, after)[0]
        axis = unit(axis-after*(axis @ after))
        frames.append(np.array([axis, np.cross(after, axis), after]))
    return np.asarray(frames)


def angular_profile(ring, center, frame, angles):
    local = (ring[:, :3]-center) @ frame.T
    phase = np.mod(np.arctan2(local[:, 1], local[:, 0]), 2*np.pi)
    phase[np.isclose(phase, 2*np.pi, atol=1e-9)] = 0
    order = np.argsort(phase)
    phase, local, ring = phase[order], local[order], ring[order]
    indices = (np.searchsorted(phase, angles, side='right')-1) % len(ring)
    following = (indices+1)%len(ring)
    p, edge = local[indices, :2], local[following, :2]-local[indices, :2]
    direction = np.column_stack([np.cos(angles), np.sin(angles)])
    cross = lambda a, b: a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
    fraction = np.clip(cross(p, direction)/cross(direction, edge), 0, 1)
    attrs = ring[indices]*(1-fraction[:, None])+ring[following]*fraction[:, None]
    samples = (attrs[:, :3]-center) @ frame.T
    return ring, phase, attrs, samples


def angular_strip(first, second, phases_a, phases_b):
    """Connect cyclic boundaries by angle, including unequal seam start angles."""
    start = int((np.searchsorted(phases_b, phases_a[0], side='right')-1) % len(second))
    order = (np.arange(len(second))+start)%len(second)
    second = second[order]
    pb = np.unwrap(phases_b[order])
    if pb[0] > phases_a[0]+1e-9:
        pb -= 2*np.pi
    pa, pb = np.r_[phases_a, phases_a[0]+2*np.pi], np.r_[pb, pb[0]+2*np.pi]
    triangles = []
    i = j = 0
    while i < len(first) or j < len(second):
        a, b = first[i%len(first)], second[j%len(second)]
        if j == len(second) or (i < len(first) and pa[i+1] <= pb[j+1]):
            triangles.append([a, first[(i+1)%len(first)], b])
            i += 1
        else:
            triangles.append([a, second[(j+1)%len(second)], b])
            j += 1
    return triangles


def sweep(a, b, material, handles=(1.2, 1.2), segments=18):
    a = a[::-1].copy()
    ca, cb = a[:, :3].mean(0), b[:, :3].mean(0)
    ta, tb = normal_of(a), normal_of(b)
    chord = np.linalg.norm(cb-ca)
    if chord < 1e-5:
        raise ValueError('Coincident loops')
    t = np.linspace(0, 1, segments+1)
    va, vb = ta*chord*handles[0], tb*chord*handles[1]
    centers = ((2*t**3-3*t*t+1)[:, None]*ca + (t**3-2*t*t+t)[:, None]*va
               + (-2*t**3+3*t*t)[:, None]*cb + (t**3-t*t)[:, None]*vb)
    d1 = ((6*t*t-6*t)[:, None]*ca + (3*t*t-4*t+1)[:, None]*va
          + (-6*t*t+6*t)[:, None]*cb + (3*t*t-2*t)[:, None]*vb)
    d2 = ((12*t-6)[:, None]*ca + (6*t-4)[:, None]*va
          + (-12*t+6)[:, None]*cb + (6*t-2)[:, None]*vb)
    speed = np.linalg.norm(d1, axis=1)
    if speed.min() < 1e-6:
        raise ValueError('Stationary sweep')
    tangents = d1/speed[:, None]
    frames = rotation_minimising_frames(tangents, a[0, :3]-ca)
    local_a, local_b = (a[:, :3]-ca) @ frames[0].T, (b[:, :3]-cb) @ frames[-1].T
    # 2026-11-01: Use both endpoint angular grids in ONE transported frame.
    # Sample each polygon along fixed rays, varying radius rather than angle.
    # Unequal phase is handled by boundary triangles, not by twisting a sweep.
    angles = np.mod(np.arctan2(np.r_[local_a[:, 1], local_b[:, 1]], np.r_[local_a[:, 0], local_b[:, 0]]), 2*np.pi)
    angles[np.isclose(angles, 2*np.pi, atol=1e-9)] = 0
    angles = np.unique(np.round(angles, 10))
    a, phase_a, aa, local_a = angular_profile(a, ca, frames[0], angles)
    b, phase_b, bb, local_b = angular_profile(b, cb, frames[-1], angles)
    count = len(angles)
    radius_a, radius_b = np.linalg.norm(local_a[:, :2], axis=1), np.linalg.norm(local_b[:, :2], axis=1)
    rings = [a]
    for i, fraction in enumerate(t[1:-1], 1):
        blend = fraction*fraction*(3-2*fraction)
        radii = radius_a*(1-blend)+radius_b*blend
        local = np.column_stack([radii*np.cos(angles), radii*np.sin(angles),
                                  local_a[:, 2]*(1-blend)+local_b[:, 2]*blend])
        ring = aa*(1-fraction)+bb*fraction
        ring[:, :3] = centers[i]+local @ frames[i]
        radial = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(count)])
        ring[:, 3:6] = radial @ frames[i]
        rings.append(ring)
    rings.append(b)
    triangles = []
    for index, (first, second) in enumerate(pairwise(rings)):
        if index not in (0, len(rings)-2):
            # 2026-11-01: Preserve transported vertex correspondence. Re-zipping
            # by changing perimeter fractions creates diagonal wandering.
            for i in range(len(first)):
                j = (i+1)%len(first)
                triangles.extend([[first[i], first[j], second[i]], [first[j], second[j], second[i]]])
        else:
            triangles.extend(angular_strip(first, second, phase_a if index == 0 else angles,
                                            phase_b if index == len(rings)-2 else angles))
    triangles = np.asarray(triangles)
    curvature = np.linalg.norm(np.cross(d1, d2), axis=1)/speed**3
    radius = max(radius_a.max(), radius_b.max())
    length = np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()
    metrics = {'max_curvature_radius': float(curvature.max()*radius),
               'mean_curvature_radius': float(np.mean(curvature)*radius),
               'length': float(length), 'chord': float(chord),
               'phase_adjustment_degrees': 0.,
               'sweep_vertices_per_ring': count,
               'min_radius': float(min(radius_a.min(), radius_b.min())),
               'max_radius': float(radius), 'loop_normals': [ta.tolist(), tb.tolist()],
               'handles': list(handles)}
    return Mesh(triangles, np.full(len(triangles), material), np.full(len(triangles), 2)), centers, metrics


def face_to_face_distance(a, b):
    """2026-11-01: Minimum distance between filled, fitted convex loop faces."""
    polygons = []
    for ring in (a, b):
        center, normal = ring[:, :3].mean(0), normal_of(ring)
        points = ring[:, :3].copy()
        points -= ((points-center) @ normal)[:, None]*normal
        polygons.append((points, normal))

    def inside(point, polygon, normal):
        sides = np.cross(np.roll(polygon, -1, axis=0)-polygon, point-polygon) @ normal
        return bool(np.all(sides >= -1e-10) or np.all(sides <= 1e-10))

    distances = []
    for (first, _), (second, normal) in (polygons, polygons[::-1]):
        signed = (first-second[0]) @ normal
        for point, distance in zip(first, signed):
            if inside(point-distance*normal, second, normal):
                distances.append(abs(float(distance)))
        for i, point in enumerate(first):
            j = (i+1)%len(first)
            if signed[i]*signed[j] < 0:
                crossing = point+(first[j]-point)*signed[i]/(signed[i]-signed[j])
                if inside(crossing, second, normal):
                    return 0.
    first, second = polygons[0][0], polygons[1][0]
    for p, p1 in zip(first, np.roll(first, -1, axis=0)):
        for q, q1 in zip(second, np.roll(second, -1, axis=0)):
            u, v, w = p1-p, q1-q, p-q
            aa, bb, cc, dd, ee = u@u, u@v, v@v, u@w, v@w
            pairs = [(0., np.clip(ee/cc, 0, 1)), (1., np.clip((ee+bb)/cc, 0, 1)),
                     (np.clip(-dd/aa, 0, 1), 0.), (np.clip((bb-dd)/aa, 0, 1), 1.)]
            denominator = aa*cc-bb*bb
            if denominator > 1e-20:
                s, t = (bb*ee-cc*dd)/denominator, (aa*ee-bb*dd)/denominator
                if 0 <= s <= 1 and 0 <= t <= 1:
                    pairs.append((s, t))
            distances.extend(float(np.linalg.norm(w+s*u-t*v)) for s, t in pairs)
    return min(distances)


def pair_geometry(a, b):
    # 2026-11-01: Compare signed flow directions: out of retained inlet and
    # into retained outlet. abs(dot) would wrongly admit an opposing pipe.
    cosine = float((-normal_of(a)) @ normal_of(b))
    return {'normal_angle_degrees': float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))),
            'angle_eligible': cosine > 1e-12, 'face_distance': face_to_face_distance(a, b)}


def selection_key(metrics):
    return metrics['face_distance'], metrics['shape_score']


def select_splice(original, inlet_seed, outlet_seed, progress=print, check=lambda: None):
    mirrored = original.mirrored()
    crossings = intersection_pairs(original, mirrored)
    if not crossings:
        raise ValueError('No crossing found near which to search authored loops')
    near = original.corners[np.unique(np.asarray(crossings)[:, 0]), :, :3].reshape(-1, 3)
    graphs = [FaceGraph(original), FaceGraph(mirrored)]
    pools = []
    for graph, seed in zip(graphs, (inlet_seed, outlet_seed)):
        pool = []
        for loop in authored_loops(graph.mesh, near, check=check):
            check()
            try:
                kept, ring, indices = graph.delete_beyond(loop, seed)
            except ValueError:
                continue
            pool.append((kept, ring, indices, loop))
        pools.append(pool)
    candidates, considered, pair_reports = [], 0, []
    handles = [(a, b) for a in (.8, 1.2, 1.6, 2.) for b in (.8, 1.2, 1.6, 2.)]
    for i, first in enumerate(pools[0]):
        for j, second in enumerate(pools[1]):
            check()
            geometry = pair_geometry(first[1], second[1])
            pair_report = {'inlet_loop': i, 'outlet_loop': j, **geometry, 'safe_sweep_shapes': 0}
            pair_reports.append(pair_report)
            if not geometry['angle_eligible']:
                continue
            pair = []
            for handle in handles:
                considered += 1
                try:
                    transition, centers, metrics = sweep(first[1], second[1], first[0].materials[0], handle)
                except ValueError:
                    continue
                if metrics['max_curvature_radius'] >= .8 or metrics['phase_adjustment_degrees'] > 25:
                    continue
                if metrics['length'] > .9 or metrics['length']/metrics['chord'] > 2:
                    continue
                shape_score = 4*metrics['max_curvature_radius'] + metrics['mean_curvature_radius'] + metrics['length']
                metrics.update(geometry, shape_score=float(shape_score))
                pair.append((selection_key(metrics), i, j, handle, metrics))
            pair_report['safe_sweep_shapes'] = len(pair)
            candidates.extend(pair)
    if not candidates:
        raise ValueError('No safe sweep between loop normals less than 90 degrees apart')
    candidates.sort(key=lambda entry: entry[0])
    progress(f'{len(pools[0])}/{len(pools[1])} authored loops; {considered} sweeps scored; {len(candidates)} safe shapes ordered by face distance', flush=True)
    evaluated, accepted = [], []
    for key, i, j, handle, metrics in candidates:
        check()
        # 2026-11-01: Every pair was measured. Once this gap exceeds a valid
        # gap it cannot win the primary criterion; test all handles/tied pairs
        # at the winning distance, not merely the first non-overlapping sweep.
        if accepted and key[0] > accepted[0][0][0]+1e-12:
            break
        first, second = pools[0][i], pools[1][j]
        transition, centers, _ = sweep(first[1], second[1], first[0].materials[0], handle)
        self_hits = len(intersection_pairs(transition, transition, same=True))
        retained_hits = len(intersection_pairs(transition, combine(first[0], second[0])))
        pieces_hit = len(intersection_pairs(first[0], second[0]))
        entry = {'score': list(key), 'inlet_loop': i, 'outlet_loop': j, **metrics,
                 'self_intersections': self_hits, 'retained_intersections': retained_hits, 'piece_intersections': pieces_hit}
        number = len(evaluated)
        evaluated.append(entry)
        if not (self_hits or retained_hits or pieces_hit):
            accepted.append((key, number, first, second, transition, centers))
        if number % 8 == 7:
            progress(f'Checked {number+1} candidates; {len(accepted)} valid', flush=True)
    if not accepted:
        raise ValueError('Every angle-eligible safe sweep intersects retained geometry')
    _, number, first, second, transition, centers = min(accepted, key=lambda entry: entry[0])
    details = {'crossing_face_pairs': len(crossings), 'loop_candidates': [len(pool) for pool in pools],
               'sweeps_scored': considered, 'pair_geometry': pair_reports,
               'ranking': 'minimum filled-face distance with flow normals <90 degrees; shape quality breaks ties',
               'evaluated': evaluated, 'accepted': len(accepted), 'selected': evaluated[number],
               'inlet_source_faces': first[2].tolist(), 'outlet_source_faces': second[2].tolist(),
               'cut_ring_vertices': [len(first[1]), len(second[1])],
               'inlet_loop': first[1][:, :3].tolist(), 'outlet_loop': second[1][:, :3].tolist(),
               'retained_attributes_bitwise_unchanged': bool(
                   np.array_equal(first[0].corners, original.corners[first[2]])
                   and np.array_equal(second[0].corners, mirrored.corners[second[2]]))}
    return first[0], second[0], transition, centers, details
