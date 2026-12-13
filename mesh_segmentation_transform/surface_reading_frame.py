"""Reflect a detected mark in the reading frame of its mesh surface."""
from __future__ import annotations

import math

import numpy as np


def surface_pixel_frame(
    uv: np.ndarray,
    xyz: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-triangle surface derivatives for image x/y and usability."""
    d1 = uv[:, 1] - uv[:, 0]
    d2 = uv[:, 2] - uv[:, 0]
    determinant = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    usable = np.abs(determinant) > 1e-12
    safe = np.where(usable, determinant, 1.0)

    surface_1 = xyz[:, 1] - xyz[:, 0]
    surface_2 = xyz[:, 2] - xyz[:, 0]
    dxyz_du = (
        surface_1 * d2[:, 1, None] - surface_2 * d1[:, 1, None]
    ) / safe[:, None]
    dxyz_dv = (
        -surface_1 * d2[:, 0, None] + surface_2 * d1[:, 0, None]
    ) / safe[:, None]

    image_x = dxyz_du / max(width, 1)
    image_y = -dxyz_dv / max(height, 1)
    normal = np.cross(image_x, image_y)
    return image_x, image_y, normal, usable


class SurfaceReadingFrames:
    def __init__(self, uv, xyz, width, height):
        triangles = np.asarray(uv, dtype=float).reshape(-1, 3, 2)
        dx, dy, normal, usable = surface_pixel_frame(
            triangles, np.asarray(xyz, dtype=float).reshape(-1, 3, 3), width, height)
        self.metric = np.column_stack(((dx * dx).sum(axis=1), (dx * dy).sum(axis=1), (dy * dy).sum(axis=1)))
        normal_length = np.linalg.norm(normal, axis=1)
        self.has_surface = normal_length > 1e-12
        # 2026-12-12: A level line on the panel has zero world Z derivative.
        # Its perpendicular on the panel is uphill. Their images need not be
        # perpendicular on the atlas, even for a planar printed button.
        lateral = np.column_stack((-normal[:, 1], normal[:, 0], np.zeros(len(normal))))
        along_x = np.einsum('ij,ij->i', dx, lateral)
        along_y = np.einsum('ij,ij->i', dy, lateral)
        across = np.column_stack((-dy[:, 2], dx[:, 2]))
        uphill = np.column_stack((-along_y, along_x))
        self.defined = usable & (np.linalg.norm(lateral, axis=1)
                                 > math.sin(math.radians(1)) * normal_length)
        axes = np.stack((across, uphill), axis=1)
        lengths = np.linalg.norm(axes, axis=2, keepdims=True)
        self.axes = np.divide(axes, lengths, out=np.zeros_like(axes), where=lengths > 0)

        # 2026-12-12: Look up only faces actually sampled by the mark. Atlas
        # neighbours and the curved rim of a button can have overlapping boxes.
        size = (width, height)
        self.tiles = []
        if not usable.any():
            return
        lo = triangles.min(axis=1)
        hi = triangles.max(axis=1)
        occupied = set()
        spans = np.column_stack((np.floor(lo[usable]), np.ceil(hi[usable]))).astype(int)
        for u0, v0, u1, v1 in np.unique(spans, axis=0):
            occupied.update((u, v) for u in range(u0, u1) for v in range(v0, v1))
        for u, v in sorted(occupied):
            ids = np.flatnonzero(usable & (lo[:, 0] < u + 1) & (hi[:, 0] > u)
                                 & (lo[:, 1] < v + 1) & (hi[:, 1] > v))
            local = triangles[ids] - (u, v)
            local[:, :, 1] = 1 - local[:, :, 1]
            local *= size
            local -= 0.5
            inverse = np.linalg.inv(local[:, 1:] - local[:, :1])
            self.tiles.append((ids, local.min(axis=1), local.max(axis=1), local[:, 0], inverse))

    def outline(self, bounds, ink, axis, config, fitted_direction=None):
        """Fit one reflection when the painted texels agree on a surface frame."""
        x, y, w, h = bounds
        ends = np.cumsum(np.count_nonzero(ink, axis=1))
        if not len(ends) or ends[-1] == 0:
            return None
        # 2026-12-12: Bound mesh lookups for large lettering. Sample in ink
        # order so holes and unpainted margins cannot vote for another surface.
        indices = np.linspace(0, ends[-1] - 1, min(64, ends[-1]), dtype=int)
        rows = np.searchsorted(ends, indices, side='right')
        columns = np.empty_like(rows)
        for row in np.unique(rows):
            chosen = rows == row
            start = ends[row - 1] if row else 0
            columns[chosen] = np.flatnonzero(ink[row])[indices[chosen] - start]
        samples = np.column_stack((columns + x, rows + y))
        votes = []
        covered = np.zeros(len(samples), dtype=bool)
        for ids, lo, hi, origins, inverse in self.tiles:
            near = np.flatnonzero((lo <= (x + w, y + h)).all(axis=1) & (hi >= (x, y)).all(axis=1))
            bary = (samples[None] - origins[near, None]) @ inverse[near]
            inside = (bary >= -1e-8).all(axis=2) & (bary.sum(axis=2) <= 1 + 1e-8)
            faces, points = np.nonzero(inside)
            selected = ids[near[faces]]
            covered[points] = True
            if fitted_direction is None:
                if not self.defined[selected].all():
                    return None
                votes.extend(self.axes[selected])
            else:
                # 2026-12-13: Preserve the detected baseline. Its perpendicular
                # on the mesh can be oblique in UV, as on the C-Series badge.
                a, b = fitted_direction
                xx, xy, yy = self.metric[selected].T
                upright = np.column_stack((-(xy*a + yy*b), xx*a + xy*b))
                lengths = np.linalg.norm(upright, axis=1)
                if not self.has_surface[selected].all() or (lengths <= 1e-20).any():
                    return None
                votes.extend(np.stack((np.broadcast_to(fitted_direction, upright.shape),
                                       upright / lengths[:, None]), axis=1))
        if not votes or covered.mean() < config.min_region_axis_agreement:
            return None
        votes = np.asarray(votes)
        # Either sign describes the same axis, including across wound faces.
        votes *= np.where((votes * votes[0]).sum(axis=2) < 0, -1, 1)[:, :, None]
        directions = np.median(votes, axis=0)
        directions /= np.linalg.norm(directions, axis=1)[:, None].clip(min=1e-12)
        if np.linalg.cond(directions) ** 2 > config.skewed_region_max_condition:
            return None
        if np.min((votes * directions).sum(axis=2)) < math.cos(math.radians(5)):
            return None
        if fitted_direction is not None and abs(directions[0] @ directions[1]) <= math.sin(
                math.radians(config.min_rotated_region_angle_degrees)):
            return None
        flat_axis = 0 if axis == 'horizontal' else 1
        if abs(directions[0, flat_axis]) >= math.cos(math.radians(config.min_rotated_region_angle_degrees)):
            return None
        # 2026-12-12: A linear projection has its extrema at row endpoints.
        # A densely painted 4K mask therefore needs only two points per row.
        painted = np.flatnonzero(np.diff(ends, prepend=0))
        left = np.argmax(ink, axis=1)[painted]
        right = w - 1 - np.argmax(ink[:, ::-1], axis=1)[painted]
        endpoints = np.column_stack((np.r_[left, right], np.tile(painted, 2)))
        local = endpoints @ np.linalg.inv(directions)
        lo, hi = local.min(axis=0), local.max(axis=0)
        centre = (lo + hi) / 2 @ directions + (x, y)
        across, uphill = ((hi - lo) / 2 + 1)[:, None] * directions
        corners = np.array((centre - across - uphill, centre + across - uphill,
                            centre + across + uphill, centre - across + uphill))
        longest = np.argmax(np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1))
        return tuple(map(tuple, corners)), ('short' if longest % 2 else 'long')
