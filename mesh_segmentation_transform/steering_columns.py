"""2026-11-02: Steering-referenced symmetry hosts for deep column geometry."""

import math
from dataclasses import replace

import numpy as np


def column_candidates(topology, islands, references, tolerance, surroundings=None, clipping_tolerance=math.inf,
                      target_surroundings=None):
    """Find a symmetric host and relocate its connected column details together.

    References are (wheel centre, engine steering axis, wheel radius), in metres.
    2026-11-02: A steering reference supplies the otherwise ambiguous symmetry
    direction of a circular collar. It does not waive host surface symmetry.
    """
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as g

    groups = g._group_edges_by_island(topology, islands)
    points = [topology.vertices[np.unique(topology.triangles[list(fs)])] for fs in islands]
    results = []
    claimed = set()
    for centre, axis, radius in references:
        centre, axis = np.asarray(centre, float), np.asarray(axis, float)
        if (not np.isfinite(np.r_[centre, axis, radius]).all() or radius <= 0
                or np.linalg.norm(axis) < 1e-8):
            continue
        axis = axis / np.linalg.norm(axis)
        # 2026-11-02: Only a lateral relocation is supported here. A wheel
        # substantially yawed across the car needs a full placement transform.
        if abs(axis[0]) > .05:
            continue
        axis = axis if axis[1] >= 0 else -axis
        up = np.cross((1., 0., 0.), axis)
        hosts = []
        for i, pts in enumerate(points):
            delta = pts - centre
            along = delta @ axis
            radial = np.linalg.norm(delta - along[:, None] * axis, axis=1)
            if (len(islands[i]) >= 40 and pts[:, 0].min() < centre[0] < pts[:, 0].max()
                    and (delta @ up).min() < 0 < (delta @ up).max()
                    and along.min() > -2 * radius and along.max() < .3 * radius
                    and along.max() > -.75 * radius and radial.max() < radius
                    and np.ptp(along) > .4 * radius
                    and np.ptp(pts[:, 0]) > .5 * radius):
                hosts.append(i)
        if len(hosts) != 1:
            continue
        host = hosts[0]
        regions, seen = [], set()
        for angle in (120, 90, 60, 45, 30, 20, 15, 10, 5):
            for fs in g._segment_active_faces(set(islands[host]), angle, groups[host], topology.face_areas):
                if len(fs) < 6 or fs in seen:
                    continue
                seen.add(fs)
                pts = topology.vertices[np.unique(topology.triangles[list(fs)])]
                x = float((pts[:, 0].min() + pts[:, 0].max()) / 2)
                if (not pts[:, 0].min() < centre[0] < pts[:, 0].max()
                        or abs(x - centre[0]) > .02 * radius):
                    continue
                rms, _ = g.measure_region_self_reflection(topology, fs, (x, centre[1], centre[2]), (1, 0, 0))
                if rms <= tolerance:
                    regions.append((float(topology.face_areas[list(fs)].sum()), x, fs))
        if not regions:
            continue
        _, x, _ = max(regions)
        pivot = (x, float(centre[1]), float(centre[2]))
        host_faces = set()
        for _, _, fs in regions:
            rms, _ = g.measure_region_self_reflection(topology, fs, pivot, (1, 0, 0))
            if rms <= tolerance:
                host_faces.update(fs)
        host_faces.difference_update(claimed)
        if not host_faces:
            continue
        host_faces = tuple(sorted(host_faces))
        area = float(topology.face_areas[list(host_faces)].sum())
        if area < .2 * radius**2:
            continue
        measurement = g.SymmetryMeasurement(
            pivot, (1., 0., 0.), 0., 0., 0., (1., 0., 0.), 0., 0., 0.,
            0., 0., False, 0, 0, 0, True)
        measurement = g._measurement_survives_self_reflection(
            topology, host_faces, measurement, tolerance)
        if measurement is None:
            continue
        measurement = replace(measurement, rigid_translation_metres=(-2 * float(centre[0]), 0., 0.))
        host_triangles = topology.vertices[topology.triangles[list(islands[host])]]
        all_faces = set(islands[host])
        adoptions = []
        details = tuple(sorted(all_faces - set(host_faces)))
        if details:
            detail_area = float(topology.face_areas[list(details)].sum())
            adoptions.append(g.ChildAdoption(host + 1, details, detail_area, detail_area / area,
                                             0., 1., 0., 0., "steering_column_detail"))
        # 2026-11-02: The connected column moves as an assembly, including
        # asymmetric control sockets. Detached controls need surface contacts;
        # being near the wheel alone does not qualify a vent or binnacle.
        contact_band = .04 * radius
        for i, pts in enumerate(points):
            fs = tuple(islands[i])
            if i == host or claimed.intersection(fs):
                continue
            delta = pts - centre
            along = delta @ axis
            radial = np.linalg.norm(delta - along[:, None] * axis, axis=1)
            if (radial.max() > 1.35 * radius or along.min() < -1.6 * radius
                    or along.max() > .25 * radius or np.ptp(pts, axis=0).max() > 1.5 * radius):
                continue
            gaps = g._nearest_triangle_distances(pts, host_triangles)
            contact = pts[gaps <= contact_band]
            if len(contact) < 3:
                continue
            child_area = float(topology.face_areas[list(fs)].sum())
            adoptions.append(g.ChildAdoption(
                i + 1, fs, child_area, child_area / area, 0., len(contact) / len(pts),
                float(np.median(gaps)), float(np.quantile(gaps, .9)), "steering_control"))
            all_faces.update(fs)
        if surroundings is not None and math.isfinite(clipping_tolerance):
            # 2026-11-02: Include the carrier left behind in this very mesh.
            # Compare against actual source/converted neighbours: a separate
            # moved control is not an obstacle at its whole-mirrored location.
            residual = topology.vertices[topology.triangles[
                [i for i in range(len(topology.triangles)) if i not in all_faces]]]
            source = np.concatenate((surroundings(), residual))
            target = np.concatenate(((target_surroundings or surroundings)(), residual))
            original, _ = g.measure_rigid_copy_clearance(topology, tuple(all_faces), tuple(centre), (1, 0, 0), source)
            _, moved = g.measure_rigid_copy_clearance(topology, tuple(all_faces), tuple(centre), (1, 0, 0), target)
            if moved < min(original, 0.) - clipping_tolerance:
                continue
            measurement = replace(measurement, original_clearance=original, rigid_copy_clearance=moved)
        lookup = {edge: (fs, angle) for edge, fs, angle in groups[host]}
        boundary = g._region_boundary(topology, host_faces, set(islands[host]), 0., lookup)
        results.append(g.AcceptedCandidate(
            (host + 1, 0), 0, host + 1, 0, 0., tuple(sorted(all_faces)), area,
            0., g.measure_region_depth_ratio(topology, host_faces, boundary.loops),
            boundary.edges, boundary.loops, boundary.perimeter, measurement,
            host_faces, tuple(adoptions), "steering_reference"))
        claimed.update(all_faces)
    return results


def augment_sweep(loaded, result, references, config):
    """2026-11-02: Column assembly grouping retains all unrelated fascia candidates."""
    source, target = scene_surroundings(loaded, result.part, references)
    if source is None:
        return result

    candidates = column_candidates(
        result.topology, result.island_faces, [ref[:3] for ref in references],
        config.direct_symmetry_tolerance_metres, lambda: source,
        math.inf if config.rigid_clipping_tolerance_metres is None else config.rigid_clipping_tolerance_metres,
        lambda: target)
    existing = list(result.candidates)
    added = []
    for candidate in candidates:
        scope = set(candidate.faces)
        overlap = [old for old in existing if scope.intersection(old.faces)]
        replacements = {}
        incompatible = False
        for old in overlap:
            if set(old.faces) <= scope:
                continue
            if scope.intersection(old.host_faces) or any(
                    scope.intersection(a.faces) and not set(a.faces) <= scope for a in old.adoptions):
                incompatible = True
                break
            # 2026-11-02: A trim island may have been adopted by a nearby fascia
            # before a steering reference was available. Reparent whole child
            # islands only; preserve that fascia's host and validated transform.
            replacements[old.candidate_id] = replace(
                old, faces=tuple(f for f in old.faces if f not in scope),
                adoptions=tuple(a for a in old.adoptions if not set(a.faces) <= scope))
        if incompatible:
            continue
        candidate = replace(candidate, candidate_id=max((c.candidate_id for c in existing), default=0) + 1)
        removed = {c.candidate_id for c in overlap if c.candidate_id not in replacements}
        existing = [replacements.get(c.candidate_id, c) for c in existing if c.candidate_id not in removed]
        existing.append(candidate)
        added.append(candidate)
    if not added:
        return result
    claimed = {f for candidate in existing for f in candidate.faces}
    surviving = {c.candidate_id for c in existing}
    return replace(result, candidates=existing,
                   remaining_faces=tuple(f for f in range(len(result.topology.triangles)) if f not in claimed),
                   levels=[replace(level,
                                   accepted_this_level=tuple(i for i in level.accepted_this_level if i in surviving),
                                   accepted_cumulative=tuple(i for i in level.accepted_cumulative if i in surviving))
                           for level in result.levels],
                   adopted_child_count=sum(len(c.adoptions) for c in existing),
                   adopted_triangle_count=sum(len(a.faces) for c in existing for a in c.adoptions))


def scene_surroundings(loaded, part, references):
    """2026-11-02: Pose active local-DAE neighbours using the preview's engine frames."""
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as g

    lookup = {name: p for p in loaded.parts for name in (p.key, p.node_id, p.node_name)}
    source, target, seen = [], [], set()
    for *_, entries in references:
        for entry in entries:
            mesh, kind, flat = entry[:3]
            identity = tuple(tuple(v) if isinstance(v, list) else v for v in entry)
            other = lookup.get(mesh)
            if identity in seen or other is None or other.key == part.key:
                continue
            seen.add(identity)
            if len(entry) == 6:
                target_mesh, target_kind, target_flat = entry[3:]
                posed = _posed_triangles(g, loaded, other, kind, flat)
                replacement = lookup.get(target_mesh)
                if replacement is None:
                    # 2026-11-12: A twin outside this DAE is unavailable to the
                    # sweep. Retain the nearby-unknown rejection, never grant
                    # clearance by silently omitting the missing replacement.
                    if _near_reference(posed, references):
                        return None, None
                    continue
                converted = _posed_triangles(g, loaded, replacement, target_kind, target_flat)
                if not len(converted) and _near_reference(posed, references):
                    return None, None
                source.append(posed)
                # 2026-11-12: The sweep measures in the reflected target frame.
                converted[:, :, 0] *= -1
                target.append(converted[:, [0, 2, 1]])
                continue
            scale, delta = entry[3:]
            triangles = g._world_triangles(loaded, other)
            if not len(triangles):
                continue
            rebase = np.eye(4)
            own = np.asarray(other.matrix, float).copy()
            own[:3, 3] *= loaded.unit_scale
            placement_kind = kind.removeprefix("unsupported_")
            if placement_kind == "prop":
                # 2026-11-02: Match mesh_preview.derotated_matrix using NumPy
                # here; headless texture export must not import the UI renderer.
                local = np.diag([*np.linalg.norm(own[:3, :3], axis=0), 1.])
                local[:3, 3] = own[:3, 3]
                rebase = local @ np.linalg.inv(own)
            elif placement_kind == "flex_local":
                rebase[:3, 3] = -own[:3, 3]
            matrix = np.asarray(flat).reshape(4, 4) @ rebase
            posed = triangles @ matrix[:3, :3].T + matrix[:3, 3]
            if kind.startswith("unsupported_"):
                # 2026-11-02: An unknown nearby replacement cannot be treated
                # as a guessed mirror when granting clearance to the column.
                if _near_reference(posed, references):
                    return None, None
                continue
            source.append(posed)
            converted = posed.copy()
            converted[:, :, 0] = -(scale * converted[:, :, 0] + delta)
            # 2026-11-02: A reflection reverses the surface orientation. Keep
            # the signed-clearance normals consistent after G * targetTransform.
            if scale > 0:
                converted = converted[:, [0, 2, 1]]
            target.append(converted)
    empty = np.empty((0, 3, 3), float)
    return (np.concatenate(source) if source else empty, np.concatenate(target) if target else empty)


def _near_reference(triangles, references):
    if not len(triangles):
        return False
    low, high = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    return any(np.linalg.norm(np.maximum(low - centre, np.maximum(np.asarray(centre) - high, 0)))
               < 1.5 * radius for centre, _, radius, _ in references)


def _posed_triangles(geometry, loaded, part, kind, flat):
    """2026-11-12: Apply the renderer's local-geometry rebase to an engine pose."""
    triangles = geometry._world_triangles(loaded, part)
    own = np.asarray(part.matrix, float).copy()
    own[:3, 3] *= loaded.unit_scale
    rebase = np.eye(4)
    if kind == "prop":
        local = np.diag([*np.linalg.norm(own[:3, :3], axis=0), 1.])
        local[:3, 3] = own[:3, 3]
        rebase = local @ np.linalg.inv(own)
    elif kind == "flex_local":
        rebase[:3, 3] = -own[:3, 3]
    matrix = np.asarray(flat).reshape(4, 4) @ rebase
    posed = triangles @ matrix[:3, :3].T + matrix[:3, 3]
    return posed[:, [0, 2, 1]] if np.linalg.det(matrix[:3, :3]) < 0 else posed
