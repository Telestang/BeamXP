"""Vertical reflection planes proposed by the ordered XY convex hull."""

import math

import numpy as np
from scipy.spatial import ConvexHull, QhullError


def _fits_cluster(points, tolerance):
    low, high = points.min(axis=0), points.max(axis=0)
    if np.any(high - low > 2 * tolerance * (1 + 1e-12)):
        return False
    if np.linalg.norm(points - (low + high) * .5, axis=1).max() <= tolerance:
        return True
    # 2026-11-29: A cluster fits iff the tolerance discs around its points
    # have a common centre. At a fixed x they are vertical intervals. The gap
    # between the highest lower end and lowest upper end is convex in x.
    xy = (points - low) / tolerance
    left, right = xy[:, 0].max() - 1., 1.

    def gap(x):
        dy = np.sqrt(np.maximum(0., 1. - (xy[:, 0] - x)**2))
        return (xy[:, 1] - dy).max() - (xy[:, 1] + dy).min()

    if min(gap(left), gap(right)) <= 1e-12:
        return True
    for _ in range(80):
        a, b = (2 * left + right) / 3, (left + 2 * right) / 3
        ga, gb = gap(a), gap(b)
        if min(ga, gb) <= 1e-12:
            return True
        if ga < gb:
            right = b
        else:
            left = a
    return False


def _cluster_hull(hull, tolerance):
    gaps = np.linalg.norm(hull - np.roll(hull, 1, axis=0), axis=1)
    breaks = np.flatnonzero(gaps > 2 * tolerance * (1 + 1e-12))
    if len(breaks) == len(hull) or tolerance <= 0:
        return hull
    # 2026-11-29: Starting at a gap also groups a corner spanning the end
    # and start of Qhull's array. A long chain of close samples is not a corner.
    start = breaks[0] if len(breaks) else np.argmax(gaps)
    groups = list(reversed(np.split(np.roll(hull, -start, axis=0), breaks[1:] - start)))
    merged = []
    while groups:
        group = groups.pop()
        if len(group) == 1 or _fits_cluster(group, tolerance):
            merged.append(group.mean(axis=0, keepdims=True))
            continue
        # 2026-11-29: Separate dense corners joined by a short bridge at
        # their wider gaps. Uniformly spaced samples do not identify a cluster.
        steps = np.linalg.norm(np.diff(group, axis=0), axis=1)
        epsilon = 1e-12 * steps.max()
        cuts = (steps > steps.min() + epsilon) & (steps >= np.median(steps) - epsilon)
        if np.any(cuts):
            groups.extend(reversed(np.split(group, 1 + np.flatnonzero(cuts))))
        else:
            merged.append(group)
    return np.concatenate(merged)


def _matched_normals(hull, slack):
    edges = np.roll(hull, -1, axis=0) - hull
    previous = np.roll(edges, 1, axis=0)
    cross = previous[:, 0] * edges[:, 1] - previous[:, 1] * edges[:, 0]
    angles = np.arctan2(np.abs(cross), -np.einsum("ij,ij->i", previous, edges))
    lengths = np.linalg.norm(edges, axis=1)
    # 2026-11-29: Short edges give less reliable corner angles. Moving both
    # endpoints by slack changes the edge vector by at most twice that.
    direction_error = np.where(lengths > 2 * slack, np.arcsin(np.minimum(1., 2 * slack / lengths)), np.pi)
    angle_error = direction_error + np.roll(direction_error, 1)
    incoming = np.roll(lengths, 1)
    anchor = int(np.argmax(np.minimum(lengths, incoming)))
    matching = np.abs(angles - angles[anchor]) <= angle_error + angle_error[anchor] + 1e-12
    # 2026-11-29: Reflection exchanges incoming and outgoing edges. Each
    # endpoint can miss its partner by slack, so lengths can differ by 2*slack.
    length_error = 2 * slack + 16 * np.finfo(float).eps * np.ptp(hull, axis=0).max()
    matching &= np.abs(incoming - lengths[anchor]) <= length_error
    matching &= np.abs(lengths - incoming[anchor]) <= length_error
    shifts = (anchor + np.flatnonzero(matching)) % len(hull)
    if not len(shifts):
        return []

    # 2026-11-29: A reflection reverses a hull cycle, pairing i with k-i.
    # In complex XY coordinates reflection in a line at angle a maps z to
    # exp(2ia)*conj(z). Circular convolution fits all pairings in O(n log n):
    # the phase of sum(z[i]*z[k-i]) gives twice the best-fit line angle.
    centred = hull - hull.mean(axis=0)
    z = centred[:, 0] + 1j * centred[:, 1]
    products = np.fft.ifft(np.fft.fft(z)**2)[shifts]
    energy = float(np.vdot(z, z).real)
    roundoff = 32 * np.finfo(float).eps * energy
    squared_error = 2 * (energy - np.abs(products))
    fits = squared_error <= len(hull) * slack**2 + roundoff
    if np.ptp(lengths) > length_error:
        # 2026-11-29: Edge i reflects to edge k-i-1. An RMS fit can hide one
        # wrong edge. Its length error is bounded by the sum of its endpoint
        # residuals, at most sqrt(2 * total squared vertex error).
        needs_check = fits & (2 * (squared_error + roundoff) > length_error**2)
        for i in np.flatnonzero(needs_check):
            reflected_lengths = np.roll(lengths[::-1], shifts[i])
            fits[i] = np.all(np.abs(lengths - reflected_lengths) <= length_error)
    normals = []
    for angle in .5 * np.angle(products[fits]):
        nx, ny = -math.sin(angle), math.cos(angle)
        if abs(nx) <= 1e-14:
            nx, ny = 0., 1.
        elif abs(ny) <= 1e-14:
            nx, ny = 1., 0.
        elif nx < 0:
            nx, ny = -nx, -ny
        normals.append((nx, ny, 0.))
    return normals


def vertical_hull_normals(vertices, tolerance):
    """Return vertical-plane normals in descending alignment of their XY trace with Y."""
    xy = np.asarray(vertices)[:, :2]
    if len(xy) < 3:
        return []
    xy = xy - xy.mean(axis=0)
    try:
        raw = xy[ConvexHull(xy).vertices]
        hull = _cluster_hull(raw, tolerance)
    except QhullError:
        return []
    if len(hull) < 3:
        return []
    # 2026-11-29: Each mean can be up to one cluster diameter from a contributing
    # corner, on both sides of a pair. Only proposal filters use this allowance.
    slack = tolerance if len(raw) == len(hull) else 5 * tolerance
    normals = _matched_normals(hull, slack)
    # 2026-11-29: A tiny offset can give one side of a straight edge an extra
    # hull vertex. Also match the outline without these unresolved turns; the
    # caller still checks every original vertex or the original 3D perimeter.
    before, after = np.roll(hull, 1, axis=0), np.roll(hull, -1, axis=0)
    chord = after - before
    step = hull - before
    height_times_length = np.abs(chord[:, 0] * step[:, 1] - chord[:, 1] * step[:, 0])
    shallow = ((height_times_length <= tolerance * np.linalg.norm(chord, axis=1))
               & (np.einsum("ij,ij->i", step, after - hull) > 0))
    if np.any(shallow) and np.count_nonzero(~shallow) >= 3:
        normals.extend(_matched_normals(hull[~shallow], slack))
    unique = {(round(n[0], 14), round(n[1], 14)): n for n in normals}
    # 2026-11-29: With line direction (-ny, nx), its unsigned dot product with Y is |nx|.
    return [unique[key] for key in sorted(unique, key=lambda k: (-k[0], k[1]))]
