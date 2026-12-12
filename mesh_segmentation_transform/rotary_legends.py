"""Keep radial index marks registered to their knob when correcting its lettering."""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy import ndimage


class IndexStroke(NamedTuple):
    centre: np.ndarray
    direction: np.ndarray
    length: float


@dataclass(slots=True)
class DialFragment:
    components: np.ndarray
    bounds: list[tuple[slice, slice]]
    ticks: dict[int, IndexStroke]
    origin: tuple[int, int]
    stencil: np.ndarray


def dial_fragment(components, bounds, origin, stencil):
    # 2026-12-11: Fit only long strokes relative to the detected graphic. A
    # diagonal tick can have a nearly square bounding box despite being thin.
    min_span = max(12, max(components.shape) / 7)
    ticks = {}
    for label, (ys, xs) in enumerate(bounds, 1):
        if max(xs.stop - xs.start, ys.stop - ys.start) < min_span:
            continue
        rows, cols = np.nonzero(components[ys, xs] == label)
        points = np.column_stack((cols + xs.start, rows + ys.start))
        centre = points.mean(axis=0)
        local = points - centre
        _, vectors = np.linalg.eigh(local.T @ local)
        thickness, length = np.ptp(local @ vectors, axis=0) + 1
        if length >= 5 * thickness:
            ticks[label] = IndexStroke(centre + origin, vectors[:, 1], length)
    if len(ticks) >= 2:
        return DialFragment(components, bounds, ticks, origin, stencil)
    return None


def _hub(ticks):
    centres, directions, lengths = map(np.asarray, zip(*ticks))
    # 2026-12-11: Independent radial ticks point toward the same centre and
    # occupy the same annulus. Parallel dividers cannot establish a pivot.
    normals = directions[:, ::-1] * [1, -1]
    offsets = centres - centres.mean(axis=0)
    hub, _, _, singular = np.linalg.lstsq(normals, (normals * offsets).sum(axis=1), rcond=None)
    if singular[-1] < 0.2 * singular[0] or lengths.max() > 1.8 * lengths.min():
        return None
    radial = offsets - hub
    radii = np.linalg.norm(radial, axis=1)
    scale = np.median(lengths)
    if (np.max(np.abs((radial * normals).sum(axis=1))) > 0.20 * scale
            or np.ptp(radii) > 0.55 * scale or radii.min() < 0.65 * scale
            or radii.max() > 4 * scale):
        return None
    return hub + centres.mean(axis=0)


def _letter_height(boxes):
    # 2026-12-11: End marks without neighbouring letter-height strokes on
    # one baseline (e.g. headlamp pictograms) can follow the mirrored dial.
    for i, (y, x) in enumerate(boxes):
        height = y.stop - y.start
        for other_y, other_x in boxes[i + 1:]:
            other_height = other_y.stop - other_y.start
            em = min(height, other_height)
            gap = max(other_x.start - x.stop, x.start - other_x.stop)
            if (em >= 3 and max(height, other_height) <= 1.4 * em
                    and abs(y.stop - other_y.stop) <= 0.25 * em and 0 <= gap <= 0.8 * em):
                return em
    return 0


def _labels_at_ticks(fragment, hub, vertical):
    centres = np.array([tick.centre for tick in fragment.ticks.values()])
    lengths = np.array([tick.length for tick in fragment.ticks.values()])
    directions = centres - hub
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    tips = centres + 0.5 * lengths[:, None] * directions
    legends = [[] for _ in tips]
    for label, (ys, xs) in enumerate(fragment.bounds, 1):
        if label in fragment.ticks:
            continue
        point = np.array([(xs.start + xs.stop - 1) / 2, (ys.start + ys.stop - 1) / 2]) + fragment.origin
        distances = np.linalg.norm(point - tips, axis=1)
        i = int(np.argmin(distances))
        if distances[i] <= lengths[i] and (point - tips[i]) @ directions[i] >= 0:
            legends[i].append(label)
        elif max(ys.stop - ys.start, xs.stop - xs.start) > lengths[i] / 4:
            return None
    if not all(legends):
        return None
    marks = []
    for labels in legends:
        boxes = [fragment.bounds[i - 1] for i in labels]
        em = _letter_height(boxes)
        if not em:
            continue
        margin = max(1, em // 4)
        rows, cols = zip(*boxes)
        x, y = min(s.start for s in cols), min(s.start for s in rows)
        right, bottom = max(s.stop for s in cols), max(s.stop for s in rows)
        px = min(margin, x, fragment.components.shape[1] - right)
        py = min(margin, y, fragment.components.shape[0] - bottom)
        x, y, right, bottom = x - px, y - py, right + px, bottom + py
        crop = fragment.components[y:bottom, x:right]
        ink = np.isin(crop, labels)
        support = ndimage.binary_dilation(ink, np.ones((3, 3), bool), iterations=margin) & ((crop == 0) | ink)
        support &= fragment.stencil[y:bottom, x:right]
        x0, y0 = fragment.origin
        box = (x0 + x, y0 + y, right - x, bottom - y)
        if vertical:
            a, b, w, h = box
            box, support = (b, a, h, w), support.T
        marks.append((box, None, np.ascontiguousarray(support)))
    return marks


def rotary_replacements(fragments, vertical):
    """Require at least three convergent ticks on the same UV chart."""
    proposals = []
    for i, (index, part) in enumerate(fragments):
        choices = [[(index, part)]] if len(part.ticks) >= 3 else []
        for other_index, other in fragments[i + 1:]:
            if np.linalg.norm(np.subtract(part.origin, other.origin)) <= (
                    max(part.components.shape) + max(other.components.shape)):
                choices.append([(index, part), (other_index, other)])
        for group in choices:
            hub = _hub([tick for _, fragment in group for tick in fragment.ticks.values()])
            if hub is None:
                continue
            pieces = [_labels_at_ticks(fragment, hub, vertical) for _, fragment in group]
            if all(p is not None for p in pieces):
                proposals.append(dict(zip((key for key, _ in group), pieces)))
    # 2026-12-11: Leave ambiguous ownership to the ordinary correction path.
    counts = {}
    for group in proposals:
        for key in group:
            counts[key] = counts.get(key, 0) + 1
    return {key: marks for group in proposals if all(counts[k] == 1 for k in group)
            for key, marks in group.items()}
