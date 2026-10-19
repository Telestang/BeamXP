"""2026-09-20: Close surgery cuts against the unchanged rigid-piece perimeter."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


@dataclass
class FacePatch:
    weights: np.ndarray
    positions: np.ndarray
    seam_keys: np.ndarray | None = None


@dataclass
class StitchPlan:
    patches: dict = field(default_factory=dict)
    stitched_candidates: set[int] = field(default_factory=set)
    report: list[dict] = field(default_factory=list)


def _transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def _project(points, loop, closed=True):
    """2026-09-20: Exact segment distance, bounded in memory for dense rims."""
    starts = loop if closed else loop[:-1]
    delta = np.roll(loop, -1, axis=0) - loop if closed else np.diff(loop, axis=0)
    lengths2 = np.einsum("ij,ij->i", delta, delta)
    if np.any(lengths2 <= 1e-24):
        raise ValueError("zero-length cut edge")
    indices, fractions, projected, distances = [], [], [], []
    for start in range(0, len(points), 128):
        batch = points[start:start + 128]
        offsets = batch[:, None, :] - starts[None, :, :]
        t = np.clip(np.einsum("bij,ij->bi", offsets, delta) / lengths2, 0, 1)
        nearest = starts[None, :, :] + t[:, :, None] * delta
        d2 = np.sum((batch[:, None, :] - nearest) ** 2, axis=2)
        edge = d2.argmin(axis=1)
        rows = np.arange(len(batch))
        indices.extend(edge)
        fractions.extend(t[rows, edge])
        projected.extend(nearest[rows, edge])
        distances.extend(np.sqrt(d2[rows, edge]))
    return np.asarray(indices), np.asarray(fractions), np.asarray(projected), np.asarray(distances)


def _edge_key(role, a, b):
    return role, min(a, b), max(a, b)


def _pair_loops(carrier_ids, rigid_ids, carrier, rigid, role, tolerance, closed=True):
    ci, ct, cp, cd = _project(carrier, rigid, closed)
    ri, rt, _rp, rd = _project(rigid, carrier, closed)
    if max(cd.max(), rd.max()) > tolerance:
        raise ValueError("cut perimeters exceed the accepted symmetry tolerance")

    # 2026-09-20: shared anchor IDs prove that both sides produce the same
    # edge chain; a nearest-point match alone can fold back on a narrow rim.
    anchors = [point.copy() for point in rigid]
    carrier_anchors = []
    rigid_insertions = defaultdict(list)
    carrier_insertions = defaultdict(list)
    vertex_distance, nearest_rigid = cKDTree(rigid).query(carrier)
    _distance, nearest_carrier = cKDTree(carrier).query(rigid)
    for vertex, (edge, t, point) in enumerate(zip(ci, ct, cp)):
        # 2026-09-20: reciprocal endpoint matches avoid tiny sliver faces from
        # floating-point differences in otherwise matching tessellation.
        if vertex_distance[vertex] <= tolerance and nearest_carrier[nearest_rigid[vertex]] == vertex:
            anchor = int(nearest_rigid[vertex])
        elif np.linalg.norm(point - rigid[edge]) <= 1e-10:
            anchor = int(edge)
        elif np.linalg.norm(point - rigid[(edge + 1) % len(rigid)]) <= 1e-10:
            anchor = (int(edge) + 1) % len(rigid)
        else:
            anchor = len(anchors)
            anchors.append(point)
            rigid_insertions[int(edge)].append((float(t), anchor))
        carrier_anchors.append(anchor)
    for anchor, (edge, t) in enumerate(zip(ri, rt)):
        if anchor in carrier_anchors:
            continue
        carrier_insertions[int(edge)].append((float(t), anchor))

    def chain(original, insertions):
        values = []
        for index, anchor in enumerate(original):
            values.append(anchor)
            values.extend(a for _t, a in sorted(insertions[index]))
        if len(values) != len(set(values)):
            raise ValueError("cut correspondence collapses a boundary edge")
        following = values[1:] + values[:1] if closed else values[1:]
        return {tuple(sorted((a, b))) for a, b in zip(values, following)}

    if chain(carrier_anchors, carrier_insertions) != chain(list(range(len(rigid))), rigid_insertions):
        raise ValueError("cut correspondence is not a single continuous boundary")
    targets = {(-1, int(v)): anchors[a] for v, a in zip(carrier_ids, carrier_anchors)}
    # 2026-09-20: rigid endpoints are copied into the common export frame too,
    # so both sides serialize exactly the same position after joining.
    targets.update({(role, int(v)): anchors[i] for i, v in enumerate(rigid_ids)})
    cuts = {}
    for side, ids, insertions in ((-1, carrier_ids, carrier_insertions), (role, rigid_ids, rigid_insertions)):
        for edge, entries in insertions.items():
            if not entries:
                continue
            a, b = int(ids[edge]), int(ids[(edge + 1) % len(ids)])
            cuts[_edge_key(side, a, b)] = sorted(
                [((t if a < b else 1 - t), anchors[anchor]) for t, anchor in entries],
                key=lambda entry: entry[0],
            )
    shifts = [np.linalg.norm(point - anchors[a]) for point, a in zip(carrier, carrier_anchors)]
    return targets, cuts, float(max(shifts)), len(anchors)


def _boundary_paths(edges):
    neighbours = defaultdict(set)
    for a, b in edges:
        neighbours[a].add(b)
        neighbours[b].add(a)
    if any(len(adjacent) > 2 for adjacent in neighbours.values()):
        raise ValueError("branched cut boundary")
    remaining = set(neighbours)
    paths = []
    while remaining:
        ends = sorted(v for v in remaining if len(neighbours[v]) == 1)
        start = ends[0] if ends else min(remaining)
        path, previous, vertex = [], None, start
        while vertex in remaining:
            path.append(vertex)
            remaining.remove(vertex)
            following = sorted(neighbours[vertex] - {previous})
            if not following:
                break
            previous, vertex = vertex, following[0]
        paths.append((tuple(path), vertex == start))
    return paths


def _rim_spans(carrier, ids, rim, closed, tolerance):
    """2026-09-20: Clip perimeter arcs at the projected ends of an open cut."""
    edges, fractions, _points, distances = _project(carrier[[0, -1]], rim, closed)
    if distances.max() > tolerance:
        return
    parameters = edges + fractions
    for index, endpoint in enumerate(carrier[[0, -1]]):
        distances = np.linalg.norm(rim - endpoint, axis=1)
        nearest = int(distances.argmin())
        if distances[nearest] <= tolerance:
            parameters[index] = nearest
    if closed:
        parameters %= len(ids)
        intervals = [(parameters[0], parameters[1]), (parameters[1], parameters[0])]
        intervals = [(a, b + len(ids) if b < a else b) for a, b in intervals]
    else:
        intervals = [tuple(sorted(parameters))]
    for start, end in intervals:
        if end - start < 1e-12:
            continue
        params = [start, *range(int(np.floor(start)) + 1, int(np.ceil(end))), end]
        span_ids, points = [], []
        for index, parameter in enumerate(params):
            edge = int(np.floor(parameter))
            fraction = parameter - edge
            a = edge % len(ids)
            if fraction < 1e-12:
                span_ids.append(ids[a])
                points.append(rim[a])
            else:
                span_ids.append(-index - 1)
                points.append(rim[a] * (1 - fraction) + rim[(a + 1) % len(ids)] * fraction)
        yield span_ids, np.asarray(points), params


def _insert_rim_cut(parameter, point, ids, rim, role, targets, cuts):
    edge = int(np.floor(parameter))
    fraction = parameter - edge
    a, b = ids[edge % len(ids)], ids[(edge + 1) % len(ids)]
    targets[role, a] = rim[edge % len(ids)]
    targets[role, b] = rim[(edge + 1) % len(ids)]
    if 1e-12 < fraction < 1 - 1e-12:
        cuts.setdefault(_edge_key(role, a, b), []).append(
            (fraction if a < b else 1 - fraction, point),
        )


def _pair_open_cut(carrier_ids, carrier, boundaries, topology, matrix, role, tolerance):
    """2026-09-20: A cut's mate may be on an originally unshared perimeter."""
    matches = []
    for ids, closed in boundaries:
        rim = _transform(topology.vertices[list(ids)], matrix)
        for span_ids, span, params in _rim_spans(carrier, ids, rim, closed, tolerance):
            try:
                targets, cuts, shift, count = _pair_loops(
                    carrier_ids, span_ids, carrier, span, role, tolerance, False,
                )
            except ValueError:
                continue
            score = max(_project(carrier, span, False)[3].max(), _project(span, carrier, False)[3].max())
            # 2026-09-20: virtual arc endpoints become subdivisions of the real
            # source edge, retaining its corner-attribute interpolation weights.
            mapped = {key: value for key, value in cuts.items() if key[0] == -1}
            targets = {key: value for key, value in targets.items() if key[1] >= 0}

            for index, vertex in enumerate(span_ids):
                if vertex < 0:
                    _insert_rim_cut(params[index], span[index], ids, rim, role, targets, mapped)
            for index, (a, b) in enumerate(pairwise(span_ids)):
                for fraction, point in cuts.get(_edge_key(role, a, b), ()):
                    t = fraction if a < b else 1 - fraction
                    parameter = params[index] * (1 - t) + params[index + 1] * t
                    _insert_rim_cut(parameter, point, ids, rim, role, targets, mapped)
            for entries in mapped.values():
                entries.sort(key=lambda entry: entry[0])
            matches.append((score, targets, mapped, shift, count))
    if not matches:
        raise ValueError("cut perimeters exceed the accepted symmetry tolerance or have no continuous match")
    matches.sort(key=lambda match: match[0])
    if len(matches) > 1 and abs(matches[0][0] - matches[1][0]) < 1e-10:
        raise ValueError("cut matches multiple perimeter arcs ambiguously")
    return matches[0][1:]


def _merge_cuts(destination, additions):
    for key, entries in additions.items():
        combined = sorted(destination.get(key, []) + entries, key=lambda entry: entry[0])
        unique = []
        for fraction, point in combined:
            if unique and abs(unique[-1][0] - fraction) < 1e-12:
                if np.linalg.norm(unique[-1][1] - point) > 1e-10:
                    raise ValueError("cut subdivisions require conflicting positions")
                continue
            unique.append((fraction, point))
        destination[key] = unique


def _patches(topology, labels, matrices, targets, cuts):
    patches = {}
    for face_index, vertices in enumerate(topology.triangles):
        role = int(labels[face_index])
        if not any((role, int(v)) in targets for v in vertices):
            continue
        original = _transform(topology.vertices[vertices], matrices[role])
        positions = np.array([targets.get((role, int(v)), p) for v, p in zip(vertices, original)])
        polygon_weights, polygon_positions, polygon_seams = [], [], []
        for corner in range(3):
            following = (corner + 1) % 3
            a, b = int(vertices[corner]), int(vertices[following])
            weight = np.eye(3)[corner]
            polygon_weights.append(weight)
            polygon_positions.append(positions[corner])
            polygon_seams.append(_seam_key(positions[corner]) if (role, a) in targets else "")
            entries = cuts.get(_edge_key(role, a, b), ())
            for fraction, point in (entries if a < b else reversed(entries)):
                t = fraction if a < b else 1 - fraction
                polygon_weights.append(weight * (1 - t) + np.eye(3)[following] * t)
                polygon_positions.append(point)
                polygon_seams.append(_seam_key(point))
        if len(polygon_weights) == 3:
            weights = np.asarray(polygon_weights)[None, :, :]
            points = np.asarray(polygon_positions)[None, :, :]
            seam_keys = np.asarray(polygon_seams, dtype=object)[None, :]
        else:
            weights = np.asarray([
                [np.full(3, 1 / 3), polygon_weights[i], polygon_weights[(i + 1) % len(polygon_weights)]]
                for i in range(len(polygon_weights))
            ])
            points = np.asarray([
                [positions.mean(axis=0), polygon_positions[i], polygon_positions[(i + 1) % len(polygon_weights)]]
                for i in range(len(polygon_weights))
            ])
            seam_keys = np.asarray([
                ["", polygon_seams[i], polygon_seams[(i + 1) % len(polygon_seams)]]
                for i in range(len(polygon_seams))
            ], dtype=object)
        old_normal = np.cross(original[1] - original[0], original[2] - original[0])
        new_normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        if np.any(new_normals @ old_normal <= np.dot(old_normal, old_normal) * 1e-12):
            raise ValueError("joining would collapse or invert a surface triangle")
        source = topology.source_faces[face_index]
        patches[(role, source.instance_index, source.primitive_index, source.triangle_index)] = FacePatch(weights, points, seam_keys)
    return patches


def _seam_key(point):
    # 2026-09-21: approved anchors carry explicit identity through COLLADA
    # grouping. Coincident but unrelated authored surfaces are not weld targets.
    return ",".join(float(value).hex() for value in point)


def plan_stitches(result):
    """2026-09-20: Join only cuts proved by original shared-edge topology."""
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as sym

    plan = StitchPlan()
    if not result.candidates:
        return plan
    topology = result.topology
    labels = sym._candidate_ids_by_face(result)
    seams, perimeters = defaultdict(list), defaultdict(list)
    for edge, faces in topology.edge_faces.items():
        if len(faces) <= 2:
            edge_roles = [int(labels[f]) for f in faces]
            for role in set(edge_roles):
                if role >= 0 and edge_roles.count(role) == 1:
                    perimeters[role].append(edge)
        if len(faces) != 2:
            continue
        roles = {int(labels[f]) for f in faces}
        if -1 in roles and len(roles) == 2:
            seams[next(role for role in roles if role >= 0)].append(edge)
    matrices = {-1: sym._global_x_reflection()}
    targets, cuts = {}, {}
    for candidate in result.candidates:
        role = candidate.candidate_id
        record = {"candidate_id": role, "cut_edges": len(seams[role])}
        plan.report.append(record)
        if not seams[role]:
            record["status"] = "no shared cut boundary"
            continue
        try:
            paths = _boundary_paths(seams[role])
        except ValueError as exc:
            record["status"] = f"unjoined: {exc}"
            continue
        matrices[role] = sym._candidate_transform_metres(candidate)
        carrier = [_transform(topology.vertices[list(loop)], matrices[-1]) for loop, _closed in paths]
        rigid = [_transform(topology.vertices[list(loop)], matrices[role]) for loop, _closed in paths]
        tolerance = max(result.symmetry_tolerance_metres, candidate.measurement.max_error) + 1e-9
        local_targets, local_cuts = {}, {}
        maximum_shift, anchors, full_perimeter_matches = 0.0, 0, 0
        boundaries = None
        try:
            costs = np.array([[max(_project(a, b, paths[j][1])[3].max(), _project(b, a, paths[i][1])[3].max())
                               if paths[i][1] == paths[j][1] else np.inf
                               for j, b in enumerate(rigid)] for i, a in enumerate(carrier)])
            pairs = zip(*linear_sum_assignment(costs))
            for a, b in pairs:
                if costs[a, b] > tolerance and not paths[a][1]:
                    if boundaries is None:
                        boundaries = _boundary_paths(perimeters[role])
                    moved, inserted, shift, count = _pair_open_cut(
                        paths[a][0], carrier[a], boundaries, topology, matrices[role], role, tolerance,
                    )
                    full_perimeter_matches += 1
                else:
                    moved, inserted, shift, count = _pair_loops(paths[a][0], paths[b][0], carrier[a], rigid[b], role, tolerance, paths[a][1])
                if any(key in local_targets and np.linalg.norm(local_targets[key] - value) > 1e-10
                       for key, value in moved.items()):
                    raise ValueError("cut paths require conflicting husk positions")
                local_targets.update(moved)
                _merge_cuts(local_cuts, inserted)
                maximum_shift = max(maximum_shift, shift)
                anchors += count
            if any(key in targets and np.linalg.norm(targets[key] - value) > 1e-10
                   for key, value in local_targets.items()):
                raise ValueError("adjacent surgery groups require conflicting husk positions")
            combined_targets, combined_cuts = targets | local_targets, cuts | local_cuts
            patches = _patches(topology, labels, matrices, combined_targets, combined_cuts)
        except ValueError as exc:
            record["status"] = f"unjoined: {exc}"
            continue
        targets, cuts = combined_targets, combined_cuts
        plan.patches = patches
        plan.stitched_candidates.add(role)
        record.update(status="stitched", boundary_vertices=anchors,
                      maximum_husk_shift_metres=maximum_shift, paths=len(paths),
                      full_perimeter_matches=full_perimeter_matches)
    return plan
