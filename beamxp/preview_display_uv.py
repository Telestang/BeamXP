"""Match the handedness of a live page to its original display surface."""

from collections import defaultdict

import numpy as np


def display_reflections(scene, matches, cache=None):
    targets = [(s, plan['display_slots']) for s, m in matches
               if (plan := m.get('layers')) and plan.get('display_slots')]
    if not targets:
        return {}
    if cache is None:
        cache = {}
    stock_by_surface = defaultdict(float)
    current = {}
    for surface, slots in targets:
        group = (surface.source_zip, surface.dae_member, surface.node, surface.mesh, surface.material)
        for uv in {slot[2] for slot in slots}:
            key = surface, uv
            if key not in cache:
                texcoords = scene.uvs1 if uv else scene.uvs
                tris = scene.triangles[surface.first:surface.end]
                if texcoords is None or not len(tris):
                    continue
                coords = texcoords[tris]
                a, b = coords[:, 1] - coords[:, 0], coords[:, 2] - coords[:, 0]
                winding = np.sign(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
                # 2026-11-30: Compare UV winding against the actual rendered
                # front normal. A rigidly relocated or already UV-repaired
                # piece keeps its handedness, including after mesh surgery.
                signs = []
                for positions, normals in ((scene.verts_stock, scene.normals_stock),
                                           (scene.verts_converted, scene.normals_converted)):
                    if normals is None:
                        signs.append(0.)
                        continue
                    p = positions[tris]
                    area = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
                    signs.append(float(np.sum(winding * np.einsum('ij,ij->i', area, normals[tris].mean(axis=1)))))
                cache[key] = (*signs, float(coords[:, :, 0].min() + coords[:, :, 0].max()))
            original, converted, axis = cache[key]
            stock_by_surface[group, uv] += original
            current[key] = group, original, converted, axis
    flips = {}
    for (surface, uv), (group, original, converted, axis) in current.items():
        if (original or stock_by_surface[group, uv]) * converted < 0:
            flips.setdefault(surface, [None, None])[uv] = axis
    return {s: tuple(axes) for s, axes in flips.items()}
