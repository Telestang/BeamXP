"""2026-11-15: Share the authored straight strip's UV span across its extension."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .splice import edges_of, topology


def map_extension(source, result, report):
    """2026-11-15: Extend UV0/UV1 continuously without sampling outside the source atlas strip."""
    if not np.any(result.regions == 2):
        report['new_section_uv_mapping'] = 'No extension required'
        return
    points, faces = topology(source)
    tree = cKDTree(points)
    a = tree.query(np.asarray(report['exit_ring']))[1]
    b = tree.query(np.asarray(report['next_ring']))[1]
    if len(a) != len(b) or len(set(a) | set(b)) != len(a)+len(b):
        raise ValueError('Pipe extension needs two distinct corresponding texture rings')
    donor = np.asarray(report['straight_source_faces'], dtype=int)
    band = faces[donor]
    if len(band) != len(a)*2 or set(band.ravel()) != set(a) | set(b):
        raise ValueError('Pipe texture donor is not a simple authored straight strip')
    ca, cb = points[a].mean(0), points[b].mean(0)
    axis = cb-ca
    length = float(np.linalg.norm(axis))
    if length <= 1e-8:
        raise ValueError('Pipe texture donor has no length')
    axis /= length
    pa, pb = points[a]-ca, points[b]-cb
    pa -= (pa @ axis)[:, None]*axis
    pb -= (pb @ axis)[:, None]*axis
    cost = np.linalg.norm(pa[:, None]-pb[None], axis=2)**2
    edges = {tuple(sorted(edge)) for edge in edges_of(band)}
    allowed = np.array([[tuple(sorted((int(i), int(j)))) in edges for j in b] for i in a])
    cost[~allowed] = np.inf
    ia, ib = linear_sum_assignment(cost)
    if not np.isfinite(cost[ia, ib]).all():
        raise ValueError('Pipe texture rings have no authored correspondence')
    match = dict(zip(a[ia], b[ib]))
    quads, face_quads = {}, {}
    for index, ids in enumerate(band):
        near = [int(i) for i in ids if i in match]
        if len(near) != 2:
            continue
        u, v = near
        quad_ids = {u, v, int(match[u]), int(match[v])}
        members = [i for i, face in enumerate(band) if set(face) <= quad_ids]
        if len(members) != 2:
            raise ValueError('Pipe texture strip has ambiguous longitudinal edges')
        materials = set(source.materials[donor[members]])
        if len(materials) != 1:
            raise ValueError('Pipe texture donor changes material within one strip face')
        attrs = {}
        for member in members:
            for ident, corner in zip(band[member], source.corners[donor[member]]):
                uv = corner[6:10]
                if int(ident) in attrs and not np.allclose(attrs[int(ident)], uv, atol=1e-7, rtol=0):
                    raise ValueError('Pipe texture donor has an internal UV discontinuity')
                attrs[int(ident)] = uv.copy()
        entry = attrs, str(next(iter(materials)))
        quads[frozenset((u, v))] = entry
        for member in members:
            face_quads[int(donor[member])] = entry
    if len(quads) != len(a) or len(face_quads) != len(donor):
        raise ValueError('Pipe texture donor cannot be continued around its circumference')
    fraction = report['bridge_length']/(report['bridge_length']+length)
    pivot = report['reflection_plane_x']
    global_ring = points[a]*[-1, 1, 1]
    local_ring = global_ring.copy(); local_ring[:, 0] += 2*pivot
    both = np.vstack([local_ring, global_ring])
    boundary_tree = cKDTree(both)
    tolerance = max(float(np.ptp(points, axis=0).max())*1e-6, 1e-8)
    for face_index in np.flatnonzero(result.regions == 2):
        corners = result.corners[face_index]
        distances, indices = boundary_tree.query(corners[:, :3])
        if distances.max() > tolerance:
            raise ValueError('Pipe extension contains a vertex outside its matching boundary rings')
        ids = a[indices % len(a)]
        attrs, material = quads[frozenset(ids)]
        result.materials[face_index] = material
        for corner, ident, index in zip(corners, ids, indices):
            t = fraction if index >= len(a) else 0.
            corner[6:10] = attrs[int(ident)]*(1-t)+attrs[int(match[ident])]*t
    first_upper = len(report['fixed_source_faces'])+len(report['elbow_source_faces'])+int(np.sum(result.regions == 2))
    for offset, source_face in enumerate(report['mirrored_source_faces']):
        if source_face not in face_quads:
            continue
        attrs, _ = face_quads[source_face]
        for corner, ident in zip(result.corners[first_upper+offset], faces[source_face][[0, 2, 1]]):
            if ident in match:
                corner[6:10] = attrs[int(ident)]*(1-fraction)+attrs[int(match[ident])]*fraction
    report['new_section_uv_mapping'] = 'Authored straight strip extended continuously in UV0 and UV1'
    report['uv_adjusted_source_faces'] = donor.tolist()
    report['retained_geometry_unchanged'] = report['retained_attributes_unchanged']
    report['retained_attributes_unchanged'] = False
