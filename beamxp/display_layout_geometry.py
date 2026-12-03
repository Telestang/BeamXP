"""Preserve a live overlay's horizontal position within its reflected display."""

import numpy as np
from scipy.spatial import ConvexHull, QhullError


def _plane(points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        return None
    points = np.unique(points, axis=0)
    if len(points) < 3:
        return None
    origin = points.mean(axis=0)
    _, singular, axes = np.linalg.svd(points - origin, full_matrices=False)
    if singular[1] < 1e-6 or singular[2] > .02 * singular[1]:
        return None
    return points, origin, axes


def screen_offset(carrier_points, overlay_points):
    """Return a vehicle-space translation after X reflection, in metres."""
    carrier = _plane(carrier_points)
    overlay = _plane(overlay_points)
    if carrier is None or overlay is None:
        return None
    points, origin, axes = carrier
    layer, _, layer_axes = overlay
    if abs(axes[2] @ layer_axes[2]) < .99:
        return None
    flat = (points - origin) @ axes[:2].T
    try:
        hull = ConvexHull(flat)
    except QhullError:
        return None
    outline = flat[hull.vertices]
    edges = np.roll(outline, -1, axis=0) - outline
    edges /= np.linalg.norm(edges, axis=1)[:, None]
    perpendicular = np.column_stack((-edges[:, 1], edges[:, 0]))
    # 2026-12-02: Use the panel's edges for tilted or angled screens. The
    # principal axes of sampled vertices depend on how the surface was meshed.
    areas = np.ptp(outline @ edges.T, axis=0) * np.ptp(outline @ perpendicular.T, axis=0)
    i = areas.argmin()
    if hull.volume < .88 * areas[i]:
        return None
    basis = np.array([edges[i], perpendicular[i]]) @ axes[:2]
    horizontal_id = np.abs(basis[:, 0]).argmax()
    horizontal = basis[horizontal_id]
    if abs(horizontal[0]) < .70 or abs(horizontal[2]) > .5:
        return None
    screen = (points - origin) @ basis.T
    extent = np.ptp(screen, axis=0)
    # 2026-12-02: Render layers sit slightly in front of their carrier; the
    # transparent margins of the Sandero's clock extend into the bezel by 2 mm.
    tolerance = min(.004, .05 * min(extent))
    if np.max(np.abs((layer - origin) @ axes[2])) > tolerance:
        return None
    projected = (layer - origin) @ axes[:2].T
    if np.max(projected @ hull.equations[:, :2].T + hull.equations[:, 2]) > tolerance:
        return None
    bounds = (layer - origin) @ basis.T
    if np.prod(np.ptp(bounds, axis=0)) >= .5 * np.prod(extent):
        return None
    h = screen[:, horizontal_id]
    u = bounds[:, horizontal_id]
    twice_offset = (u.min() + u.max()) - (h.min() + h.max())
    if abs(twice_offset) < .0001:
        return (0., 0., 0.)
    # 2026-12-02: In the reflected frame cancel twice the layer's lateral
    # displacement from the panel centre. Its height and face clearance survive.
    return tuple(float(d) for d in -twice_offset * (horizontal * [-1, 1, 1]))
