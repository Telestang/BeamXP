"""2026-11-16: Display bound structures; localise red evidence to mesh surfaces."""

from dataclasses import replace

import numpy as np


def near_surface(points, triangles, margin):
    """Test filled faces/edges, including coarse triangles and degenerate faces."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    triangles = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
    result = np.zeros(len(points), dtype=bool)
    if not len(triangles):
        return result
    low, high = triangles.min(axis=1), triangles.max(axis=1)
    for i, point in enumerate(points):
        gap = np.maximum(np.maximum(low - point, point - high), 0)
        faces = triangles[np.einsum('ij,ij->i', gap, gap) <= margin ** 2]
        if not len(faces):
            continue
        a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
        normal = np.cross(b - a, c - a)
        normal2 = np.einsum('ij,ij->i', normal, normal)
        signed = np.einsum('ij,ij->i', point - a, normal)
        projection = point - normal * np.divide(signed, normal2, out=np.zeros_like(signed), where=normal2 > 1e-24)[:, None]
        inside = normal2 > 1e-24
        distance2 = np.full(len(faces), np.inf)
        for first, second in ((a, b), (b, c), (c, a)):
            edge = second - first
            inside &= np.einsum('ij,ij->i', np.cross(edge, projection - first), normal) >= -1e-10 * normal2
            length2 = np.einsum('ij,ij->i', edge, edge)
            along = np.einsum('ij,ij->i', point - first, edge)
            t = np.clip(np.divide(along, length2, out=np.zeros_like(along), where=length2 > 1e-24), 0, 1)
            residual = point - first - edge * t[:, None]
            distance2 = np.minimum(distance2, np.einsum('ij,ij->i', residual, residual))
        distance2[inside] = signed[inside] ** 2 / normal2[inside]
        result[i] = bool(np.any(distance2 <= margin ** 2))
    return result


def scope_to_scene(model, scene, check=lambda: None):
    # 2026-11-14: Group membership is a deformation dependency, not a spatial
    # boundary. Use the preview's already placed, indexed geometry so props,
    # DAE units, duplicates and original/converted transforms match the view.
    local, accepted, display, original_display = {}, {}, {}, {}
    physical_display = {}
    proposals = [{} for _ in model.proposals]
    meshes = model.bindings if model.inspected_meshes is None else model.inspected_meshes
    for mesh in meshes:
        check()
        spans = scene.groups.get(mesh, ())
        indices = [scene.triangles[start:end] for start, end, _, _ in spans if end > start]
        if not indices:
            continue
        indices = np.concatenate(indices)
        stock = scene.verts_stock[indices]
        converted = scene.verts_converted[indices]
        if not np.isfinite(stock).all() or not np.isfinite(converted).all():
            continue
        # 2026-11-16: One-layout replacements collapse their absent view to
        # zero-area triangles in build_scene. Those placeholders are not a
        # rendered surface and must neither supply red evidence nor veto the
        # other view's structure.
        stock = stock[np.any(np.cross(stock[:, 1] - stock[:, 0], stock[:, 2] - stock[:, 0]) != 0, axis=1)]
        converted = converted[np.any(np.cross(converted[:, 1] - converted[:, 0], converted[:, 2] - converted[:, 0]) != 0, axis=1)]
        if not len(stock) and not len(converted):
            continue
        # 2026-11-16: This is a rejection-marker envelope, never an acceptance
        # tolerance: 2% of the rendered mesh span, bounded to 1–5 cm. Filled
        # surfaces prevent a broad bound or an unreferenced vertex marking
        # remote chassis nodes or nodes in holes between disconnected pieces red.
        def margin(surface):
            return float(np.clip(np.ptp(surface.reshape(-1, 3), axis=0).max() * .02, .01, .05)) if len(surface) else .01

        names = sorted(model.bindings.get(mesh, set()) & model.source.keys())
        # 2026-11-16: common/jbeam/sections/meshs.lua::processFlexbodies binds
        # every _group_nodes entry; processProps consumes its reference nodes.
        # Support can sit inside
        # or outside the artwork. Keep those actual bindings visible, while the
        # independent surface masks still restrict red rejection evidence.
        display[mesh] = set(names) if len(converted) else set()
        # 2026-12-02: A fitted prop or flexbody can use different nodes after
        # export. Scope its physical cage to the same visible converted mesh.
        if model.converted_bindings is not None:
            physical_display[mesh] = model.converted_bindings.get(mesh, set()) if len(converted) else set()
        # 2026-11-16: These bindings come from the fitted source slot tree.
        # A relocated instance can assign its stock triangles to the opposite
        # UI row, but its original physical binding still exists in that tree.
        original_display[mesh] = set(names)
        mask = near_surface([model.source[n] for n in names], stock, margin(stock))
        local[mesh] = {n for n, keep in zip(names, mask) if keep}
        # 2026-11-16: Accepted support belongs to the visible converted surface;
        # a missing/different original mesh is not evidence against that binding.
        mask = near_surface([model.accepted[n] for n in names], converted, margin(converted))
        accepted[mesh] = {n for n, keep in zip(names, mask) if keep}
        for index, proposal in enumerate(model.proposals):
            if mesh not in proposal['meshes']:
                continue
            candidates = [n for n in names if n in local[mesh] and n in proposal['targets']]
            mask = near_surface([proposal['targets'][n] for n in candidates], converted, margin(converted))
            proposals[index][mesh] = {n for n, keep in zip(candidates, mask) if keep}
    return replace(model, local_nodes=local, accepted_nodes=accepted, proposal_nodes=proposals,
                   display_nodes=display, original_display_nodes=original_display,
                   physical_display_nodes=physical_display if model.converted_bindings is not None else display)
