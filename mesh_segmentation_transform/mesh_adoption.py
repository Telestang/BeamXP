"""2026-11-18: Carry separate controls with their perimeter-qualified facade."""

from dataclasses import replace

import numpy as np

from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as geometry


def propose(sweeps, forced=(), prop_keys=(), mirrored_children=(), *, mesh_part_owners=(), mesh_owner_slots=()):
    """2026-11-18: Reuse island support tests, claiming only complete meshes."""
    if len(sweeps) < 2:
        return {}
    forced, prop_keys = set(forced), set(prop_keys)
    owners = {key: frozenset(parts) for key, parts in mesh_part_owners}
    slots = dict(mesh_owner_slots)
    children = {}
    hosts = []
    for key, sweep in sweeps.items():
        faces = tuple(range(len(sweep.topology.triangles)))
        if not faces:
            continue
        if key not in mirrored_children and (key not in forced or key in prop_keys):
            linear = np.asarray(sweep.part.matrix)[:3, :3]
            scales = np.linalg.norm(linear, axis=0)
            if np.all(scales > 1e-12):
                rotation = linear / scales
                if np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6) and np.linalg.det(rotation) > 0:
                    children[key] = geometry._surface_points_and_samples(sweep.topology, faces)
        if key in forced:
            continue
        for candidate in sweep.candidates:
            if getattr(candidate, 'qualification', 'perimeter') != 'perimeter':
                continue
            host_faces = candidate.host_faces or candidate.faces
            hp, _ = geometry._surface_points_and_samples(sweep.topology, host_faces)
            frame = geometry._host_projection_frame(hp)
            if frame is None or frame[-1] > .005:
                continue
            indices = np.asarray(host_faces)
            normal = np.sum(sweep.topology.face_normals[indices] * sweep.topology.face_areas[indices, None], axis=0)
            length = np.linalg.norm(normal)
            if length < .25 * np.sum(sweep.topology.face_areas[indices]):
                continue
            hosts.append((key, sweep, candidate, frame, normal / length))

    proposals = {}
    for key, (points, samples) in children.items():
        matches = []
        for host_key, sweep, candidate, frame, normal in hosts:
            if host_key == key:
                continue
            overlap = geometry._projected_child_overlap(frame, points)
            if overlap < .8:
                continue
            centre, axes, lower, upper, _ = frame
            footprint = np.ptp((points - centre) @ axes, axis=0)
            # 2026-11-18: A separate fascia/alternate cover is not a control.
            # Strict footprint growth also prevents cyclic parentage.
            if np.prod(footprint) >= .6 * np.prod(upper - lower):
                continue
            containment = geometry._extruded_perimeter_sample_ratio(
                sweep.topology, frame, candidate.boundary_loops, samples,
            )
            if containment < .05:
                continue
            distances = (samples - centre) @ normal
            # 2026-11-18: Coplanar decals/alternate skins do not establish a
            # separate mounted control; long handles may extend beyond 5 cm.
            if np.median(distances) <= 0 or np.percentile(distances, 90) < .002:
                continue
            transform = geometry._candidate_rigid_transform(candidate.measurement, 1.)[0]
            matches.append((float(np.prod(upper - lower)), host_key, candidate, transform))
        if not matches:
            continue
        child_owners = owners.get(key)
        child_slot = slots.get(key)
        if len(matches) > 1 and child_slot and child_owners and any(
                child_owners <= owners.get(match[1], frozenset()) for match in matches):
            # 2026-12-01: A qualified host declared alongside the control
            # in every owning part takes precedence over other fits of that
            # slot. Separately mounted brackets and unknown fits still compete.
            matches = [match for match in matches if slots.get(match[1]) != child_slot
                       or not (host_owners := owners.get(match[1])) or not host_owners.isdisjoint(child_owners)]
        matches.sort(key=lambda m: (m[0], m[1], m[2].candidate_id))
        best = matches[0]
        # 2026-11-18: Comparable overlapping hosts must agree on the movement.
        if any(m[0] < best[0] * 1.2 and not np.allclose(m[3], best[3], atol=.001)
               for m in matches[1:]):
            continue
        proposals[key] = best
    # 2026-11-18: One direct generation, as with eager island adoption. A mesh
    # being carried cannot independently carry another mesh on its old plane.
    return {key: (host, candidate, transform) for key, (_, host, candidate, transform) in proposals.items()
            if host not in proposals}


def stage(sweeps, proposals):
    """2026-11-18: A child's glyph can qualify its host, including unlabelled controls."""
    originals = {}
    for key, (host, candidate, transform) in proposals.items():
        sweep = sweeps[key]
        originals[key] = sweep
        faces = tuple(range(len(sweep.topology.triangles)))
        child_id = max((c.candidate_id for c in sweep.candidates), default=0) + 1
        child = replace(candidate, candidate_id=child_id, key=(0, child_id), faces=faces, host_faces=faces,
                        area=float(np.sum(sweep.topology.face_areas)), boundary_edges=(), boundary_loops=(),
                        adoptions=(), qualification='mesh_adoption')
        sweeps[key] = replace(sweep, candidates=[*sweep.candidates, child])
    return originals


def qualify(accepted, sweeps, proposals, originals, unit_scale):
    """2026-11-18: Keep an adoption only when the assembly contains a glyph."""
    for key, (host, candidate, transform) in proposals.items():
        if sweeps[key].candidates[-1].candidate_id in accepted.get(key, ()):
            accepted.setdefault(host, set()).add(candidate.candidate_id)
    for key, (host, candidate, transform) in proposals.items():
        if candidate.candidate_id not in accepted.get(host, ()):
            sweeps[key] = originals[key]
            continue
        child = sweeps[key].candidates[-1]
        accepted[key] = {child.candidate_id}
        frame = np.asarray(sweeps[key].part.matrix, dtype=float).copy()
        frame[:3, :3] /= np.linalg.norm(frame[:3, :3], axis=0)
        frame[:3, 3] *= unit_scale
        reflection = np.diag([-1., 1., 1., 1.])
        local = np.linalg.inv(reflection @ frame @ reflection) @ transform @ frame
        sweeps[key] = replace(sweeps[key], candidates=[child], mesh_adoption={
            'host': host, 'candidate': candidate.candidate_id,
            'transform': transform.tolist(), 'prop_local_transform': local.tolist(),
        })
