"""2026-11-15: Outward-elbow geometry shared by preview and export.

The caller supplies fixed/moving attachment seeds in vehicle coordinates. Neither
mesh names nor guessed exhaust flow determine which end stays put. The pipe
service adds attachment validation, JBeam correction and the strip's UV mapping.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .splice import Mesh, combine, intersection_pairs, join_rings, validation
from .sweep import FaceGraph, authored_loops, normal_of


@dataclass
class PathLoop:
    center: np.ndarray
    radius: float
    ring: np.ndarray
    fixed_faces: np.ndarray


@dataclass(frozen=True)
class OutwardTurn:
    nearest: int
    finish: int
    side: int
    tolerance: float


def outward_turn(centers, radii):
    """2026-11-15: Last nearest-centre point, then the first established lateral run."""
    centers = np.asarray(centers, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if (centers.ndim != 2 or centers.shape[1] != 3 or len(centers) < 4
            or radii.shape != (len(centers),) or not np.isfinite(centers).all()
            or not np.isfinite(radii).all() or np.any(radii <= 0)):
        raise ValueError('Outward rerouting requires a finite ordered pipe centreline')
    scale = float(np.ptp(centers, axis=0).max())
    tolerance = max(scale*1e-6, 1e-8)
    vectors = np.diff(centers, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths <= tolerance):
        raise ValueError('Pipe centreline has duplicate or unresolved points')
    x = centers[:, 0]
    if np.any(x < -tolerance) and np.any(x > tolerance):
        raise ValueError('Pipe crosses the vehicle centre plane; use the crossing-splice case')
    distances = np.abs(x)
    nearest = int(np.flatnonzero(distances <= distances.min()+tolerance)[-1])
    if nearest >= len(centers)-2:
        raise ValueError('No outward elbow follows the last nearest-centre point')
    side = int(np.sign(x[np.argmax(distances)]))
    if not side or distances[-1]-distances[nearest] < radii[nearest]:
        raise ValueError('Pipe has no sustained outward excursion')
    # 2026-11-15: The short source bevels mark the turn; the following run must
    # point laterally outwards and span at least one local pipe radius.
    directions = vectors/lengths[:, None]
    lateral = side*directions[:, 0] >= np.cos(np.deg2rad(15))
    for finish in range(nearest+1, len(centers)-1):
        if np.any(np.diff(distances[nearest:finish+2]) < -tolerance):
            raise ValueError('Pipe turns back inwards before completing the outward elbow')
        if not lateral[finish]:
            continue
        end = finish
        while end+1 < len(lateral) and lateral[end+1]:
            end += 1
        if lengths[finish:end+1].sum() >= radii[finish]:
            return OutwardTurn(nearest, finish, side, tolerance)
    raise ValueError('Outward elbow has no established lateral straight section')


def ordered_loops(mesh, fixed_seed, moving_seed, check=lambda: None):
    """2026-11-15: Nested whole-face cuts establish a route between the supplied attachments."""
    points = mesh.corners[:, :, :3].reshape(-1, 3)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError('Pipe has no finite geometry')
    scale = float(np.ptp(points, axis=0).max())
    if scale <= 1e-8:
        raise ValueError('Pipe geometry is degenerate')
    seeds = np.asarray([fixed_seed, moving_seed], dtype=float)
    if seeds.shape != (2, 3) or not np.isfinite(seeds).all():
        raise ValueError('Pipe needs finite fixed and moving attachment seeds')
    graph = FaceGraph(mesh)
    # 2026-11-15: Scale bounds with this mesh, allowing other diameters without
    # altering the existing exhaust selector's default authored-loop limits.
    loops = authored_loops(mesh, points, check=check, radius_limits=(scale*1e-6, scale*.5),
                           plane_reach=scale, vertex_limit=128, plane_tolerance=scale*1e-5)
    entries = []
    fixed_face, moving_face = [int(np.linalg.norm(graph.face_centers-seed, axis=1).argmin()) for seed in seeds]
    if fixed_face == moving_face:
        raise ValueError('Pipe attachment seeds do not distinguish its ends')
    for loop in loops:
        check()
        try:
            _, ring, indices = graph.delete_beyond(loop, seeds[0])
        except ValueError:
            continue
        if moving_face in indices:
            continue
        entries.append(PathLoop(loop.center, loop.radius, ring, indices))
    entries.sort(key=lambda entry: len(entry.fixed_faces))
    previous = set()
    for entry in entries:
        current = set(entry.fixed_faces)
        if previous and (not previous < current):
            raise ValueError('Authored pipe loops do not form one ordered path')
        previous = current
    if len(entries) < 4:
        raise ValueError('Insufficient separating pipe loops between the two attachments')
    return entries


def _reflect_ring(ring, pivot_x=0.):
    result = ring[::-1].copy()
    result[:, [0, 3]] *= -1
    result[:, 0] += 2*pivot_x
    return result


def _entrance(entries, turn, max_seam_fraction, check):
    pivot_x = float(entries[turn.nearest].center[0])
    if abs(pivot_x) <= turn.tolerance:
        pivot_x = 0.
    for index in range(turn.nearest, -1, -1):
        check()
        entry = entries[index]
        if abs(entry.center[0]-pivot_x) > turn.tolerance:
            break
        reflected = _reflect_ring(entry.ring, pivot_x)
        distances, nearest = cKDTree(entry.ring[:, :3]).query(reflected[:, :3])
        # 2026-11-15: Reflection plus winding reversal must map cyclically
        # onto the original entrance, not just form a nearest-vertex bijection.
        cyclic = np.all((np.roll(nearest, -1)-nearest) % len(nearest) == 1)
        if cyclic and float(distances.max()) <= max_seam_fraction*entry.radius:
            return index, reflected[:, :3], entry.ring[nearest, :3], float(distances.max())
    raise ValueError('No compatible connection loop on the nearest-centre approach')


def construct_outward(mesh, fixed_seed, moving_seed, *, obstacles=None, max_seam_fraction=.03,
                      check=lambda: None):
    """2026-11-15: Retain fixed end, reflect local elbow, bridge to the mirrored cut.

Returns geometry and measured evidence. This does not authorize a physical build;
the attachment seeds and any obstacle scene must come from the resolved vehicle.
"""
    if not 0 <= max_seam_fraction <= .1:
        raise ValueError('Invalid relative entrance-seam adjustment limit')
    entries = ordered_loops(mesh, fixed_seed, moving_seed, check)
    turn = outward_turn([entry.center for entry in entries], [entry.radius for entry in entries])
    start, before, after, seam = _entrance(entries, turn, max_seam_fraction, check)
    first, last = entries[start], entries[turn.finish]
    pivot_x = float(entries[turn.nearest].center[0])
    if abs(pivot_x) <= turn.tolerance:
        pivot_x = 0.
    fixed_ids = first.fixed_faces
    elbow_ids = np.setdiff1d(last.fixed_faces, fixed_ids)
    upper_ids = np.setdiff1d(np.arange(len(mesh.corners)), last.fixed_faces)
    if not len(elbow_ids):
        raise ValueError('Outward elbow has no geometry to reflect')
    fixed, elbow, upper = mesh.subset(fixed_ids), mesh.subset(elbow_ids).mirrored(), mesh.subset(upper_ids).mirrored()
    elbow.corners[:, :, 0] += 2*pivot_x
    elbow.regions[:] = 3
    for source, destination in zip(before, after):
        matching = np.linalg.norm(elbow.corners[:, :, :3]-source, axis=2) <= turn.tolerance
        elbow.corners[:, :, :3][matching] = destination
    # 2026-11-15: The corresponding source ring supplies exact correspondence
    # at both ends of a pure lateral extension, including each polygon's phase.
    a = _reflect_ring(last.ring, pivot_x)[::-1]
    b = _reflect_ring(last.ring)[::-1]
    distance = float(np.linalg.norm(b[:, :3].mean(0)-a[:, :3].mean(0)))
    if distance > turn.tolerance:
        direction = (b[:, :3].mean(0)-a[:, :3].mean(0))/distance
        if float(normal_of(a) @ direction) <= 0:
            raise ValueError('Outward join reverses the pipe direction')
        triangles = join_rings(a, b)
        material = np.unique(mesh.materials[elbow_ids])
        if len(material) != 1:
            raise ValueError('Elbow has ambiguous materials for the new section')
        bridge = Mesh(triangles, np.full(len(triangles), material[0]), np.full(len(triangles), 2))
    else:
        bridge = Mesh(np.empty((0, 3, 10)), np.empty(0, dtype=mesh.materials.dtype), np.empty(0, dtype=int))
    result = combine(fixed, elbow, bridge, upper)
    source_check, result_check = validation(mesh), validation(result)
    for field in ('boundary_edges', 'components', 'nonmanifold_edges'):
        if result_check[field] != source_check[field]:
            raise ValueError(f'Outward join changes {field}')
    if result_check['degenerate_faces'] or result_check['inconsistent_winding_edges'] or not result_check['finite_attributes']:
        raise ValueError('Invalid outward-join topology')
    check()
    source_hits = {tuple(sorted(pair)) for pair in intersection_pairs(mesh, mesh, same=True)}
    source_ids = np.r_[fixed_ids, elbow_ids, np.full(len(bridge.corners), -1), upper_ids]
    for i, j in intersection_pairs(result, result, same=True):
        check()
        # 2026-11-15: Existing collar overlaps survive only inside unchanged
        # or wholly reflected retained pieces; moved/sewn elbow overlaps must pass.
        unchanged = result.regions[i] == result.regions[j] and result.regions[i] in (0, 1)
        if not unchanged or tuple(sorted((int(source_ids[i]), int(source_ids[j])))) not in source_hits:
            raise ValueError('Outward join introduces a self-intersection')
    if obstacles is not None:
        check()
        if intersection_pairs(combine(elbow, bridge), obstacles):
            raise ValueError('Outward join intersects the surrounding vehicle')
    return result, {
        'geometry_only': True, 'side': turn.side,
        'source_path': [entry.center.tolist() for entry in entries],
        'nearest_point': entries[turn.nearest].center.tolist(),
        'reflection_plane_x': pivot_x,
        'entry_loop': first.center.tolist(), 'exit_loop': last.center.tolist(),
        'entry_index': start, 'nearest_index': turn.nearest, 'exit_index': turn.finish,
        'fixed_source_faces': fixed_ids.tolist(), 'elbow_source_faces': elbow_ids.tolist(),
        'mirrored_source_faces': upper_ids.tolist(),
        'straight_source_faces': np.setdiff1d(entries[turn.finish+1].fixed_faces, last.fixed_faces).tolist(),
        'exit_ring': last.ring[:, :3].tolist(),
        'next_ring': entries[turn.finish+1].ring[:, :3].tolist(),
        'bridge_length': distance, 'entrance_adjustment': seam,
        'source': source_check, 'result': result_check,
        'obstacles_checked': obstacles is not None,
        'retained_attributes_unchanged': bool(np.array_equal(fixed.corners, mesh.corners[fixed_ids])
                                             and np.array_equal(upper.corners, mesh.mirrored().corners[upper_ids])),
        'new_section_uv_mapping': 'pending',
    }
