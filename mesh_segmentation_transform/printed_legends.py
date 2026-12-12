"""Separate printed control labels which a single detected region encloses."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from mesh_segmentation_transform.rotary_legends import (
    dial_fragment,
    rotary_replacements,
)


def _detach_position_marks(runs, components, strokes, em):
    # 2026-12-10: A selector dot beside or above a word marks a physical
    # position. Keep isolated compact marks outside the text body at their own
    # centres. Dots of letters and punctuation inside a word travel with it.
    small = np.zeros(len(strokes) + 1, dtype=bool)
    for label, (ys, xs) in enumerate(strokes, 1):
        w, h = xs.stop - xs.start, ys.stop - ys.start
        if 0.4 * em <= min(w, h) and max(w, h) < 0.8 * em and abs(w - h) <= 1:
            mark = components[ys, xs] == label
            # 2026-12-10: A compressed C or O can have the same dimensions
            # as a selector dot. A solid dot has no breaks across its chords.
            solid_rows = np.count_nonzero(mark, axis=1) == w - mark.argmax(1) - mark[:, ::-1].argmax(1)
            solid_cols = np.count_nonzero(mark, axis=0) == h - mark.argmax(0) - mark[::-1].argmax(0)
            small[label] = mark[h // 2, w // 2] and solid_rows.all() and solid_cols.all()
    if small.any():
        body = ndimage.find_objects(np.where(small[components], 0, runs))
        next_run = int(runs.max()) + 1
        for label in np.flatnonzero(small):
            ys, xs = strokes[label - 1]
            window = runs[ys, xs]
            component = components[ys, xs] == label
            owner = window[component][0]
            if owner > len(body) or body[owner - 1] is None:
                continue
            line_y, line_x = body[owner - 1]
            if ys.stop - ys.start >= 0.8 * (line_y.stop - line_y.start):
                continue
            margin = max(1, em // 5)
            cx = (xs.start + xs.stop - 1) / 2
            if (cx < line_x.start - margin or cx >= line_x.stop + margin
                    or ys.stop + margin < line_y.start or ys.start > line_y.stop + margin):
                window[component] = next_run
                next_run += 1


def _ink_components(rgb, mask, vertical):
    if vertical:
        rgb = rgb.transpose(1, 0, 2)
        mask = mask.T if mask is not None else None
    height, width = rgb.shape[:2]
    if width < 32 or height < 12:
        return None
    grey = np.rint(rgb[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).astype(np.int16)
    sample = grey[mask] if mask is not None else grey.ravel()
    if not sample.size:
        return None
    background = np.median(sample)
    difference = np.abs(grey - background)
    noise = np.median(np.abs(sample - background))
    ink = difference > max(16, 6 * noise)
    if mask is not None:
        ink &= mask
    count = ink.sum()
    if not 0 < count < sample.size * 0.32:
        return None

    components, _ = ndimage.label(ink, structure=np.ones((3, 3), bool))
    return ink, components, ndimage.find_objects(components)


def printed_legends(rgb, mask, vertical, *, labelled=None):
    """Return local boxes and their ink for independently positioned text runs."""
    if labelled is None:
        labelled = _ink_components(rgb, mask, vertical)
    if labelled is None:
        return []
    ink, components, strokes = labelled
    height, width = ink.shape
    if vertical and mask is not None:
        mask = mask.T

    # 2026-12-10: Measure character height perpendicular to the reading line.
    # A gutter between controls is wide relative to their lettering, whereas a
    # fixed atlas-pixel distance also joins the small print on the DT40L.
    connected = np.ones((3, 3), bool)
    chars = [(i, ys, xs) for i, (ys, xs) in enumerate(strokes, 1)
             if ys.stop - ys.start >= 3 and xs.stop - xs.start >= 2]
    if len(chars) < 6:
        return []
    em = int(np.median([ys.stop - ys.start for _, ys, _ in chars]))
    if width < 6 * em:
        return []
    bridged = ndimage.maximum_filter(ink, size=(max(3, em // 2 + 1), em + 1), mode="constant")
    runs, _ = ndimage.label(bridged, structure=connected)
    runs[~ink] = 0
    _detach_position_marks(runs, components, strokes, em)
    bounds = ndimage.find_objects(runs)
    char_counts = np.zeros(len(bounds) + 1, dtype=int)
    for label, ys, xs in chars:
        if em / 2 <= ys.stop - ys.start <= 2 * em:
            char_counts[runs[ys, xs][components[ys, xs] == label][0]] += 1
    words = [region for i, region in enumerate(bounds, 1) if region is not None
             and char_counts[i] >= 2 and region[1].stop - region[1].start >= 1.5 * em]
    if len(words) < 2 or max(xs.start for _, xs in words) - min(xs.stop for _, xs in words) < em:
        return []
    # 2026-12-10: DDS lettering has a faint fringe outside the contrast
    # threshold. Pad equally about the mark to exchange it with its background.
    # Where padded boxes meet, keep their original extents so the layer ledger
    # cannot union two neighbouring labels and exchange their positions.
    margin = max(1, em // 4)
    coverage = np.zeros(ink.shape, dtype=np.uint8)
    candidates = []
    for run_id, region in enumerate(bounds, 1):
        if region is None:
            continue
        ys, xs = region
        if max(ys.stop - ys.start, xs.stop - xs.start) < em / 2:
            continue
        px = min(margin, xs.start, width - xs.stop)
        py = min(margin, ys.start, height - ys.stop)
        padded = (slice(ys.start - py, ys.stop + py), slice(xs.start - px, xs.stop + px))
        coverage[padded] = np.minimum(2, coverage[padded] + 1)
        candidates.append((run_id, region, padded))

    marks = []
    for run_id, original, padded in candidates:
        region = original if (coverage[padded] > 1).any() else padded
        ys, xs = region
        x, y = xs.start, ys.start
        w, h = xs.stop - x, ys.stop - y
        box = (y, x, h, w) if vertical else (x, y, w, h)
        support = ndimage.binary_dilation(runs[region] == run_id, structure=connected, iterations=margin)
        support &= (runs[region] == 0) | (runs[region] == run_id)
        if mask is not None:
            support &= mask[region]
        marks.append((box, np.ascontiguousarray(support.T if vertical else support)))
    return marks


def _neighbouring(first, second, vertical):
    along, across = (1, 0) if vertical else (0, 1)
    overlap = min(box[along] + box[along + 2] for box in (first, second)) - max(first[along], second[along])
    gap = max(first[across], second[across]) - min(box[across] + box[across + 2] for box in (first, second))
    return overlap > 0 and gap <= max(first[across + 2], second[across + 2])


def separate_printed_legends(rgba, masks, regions, rotations, stencils, padding):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    seeds = {}
    seed_marks = {}
    dials = {}
    labels = None
    for index, (box, rotation, ink) in enumerate(zip(regions, rotations, stencils)):
        x, y, w, h = box
        if (rotation is not None or ink is None or min(w, h) < 12 or max(w, h) < 32
                or x < 0 or y < 0 or x + w > rgba.shape[1] or y + h > rgba.shape[0]):
            continue
        crop = np.s_[y:y + h, x:x + w]
        axis, _ = rhd.region_flip_axis(masks.axis_map, masks.mirror, box)
        vertical = axis == "vertical"
        labelled = _ink_components(rgba[crop], ink, vertical)
        if labelled is None:
            continue
        marks = printed_legends(rgba[crop], ink, vertical, labelled=labelled)
        fragment = dial_fragment(labelled[1], labelled[2], (y, x) if vertical else (x, y),
                                 ink.T if vertical else ink)
        if not marks and fragment is None:
            continue
        if labels is None:
            _, labels, _ = rhd.domain_island_labels(masks, padding)
        owners = np.unique(labels[crop][ink & masks.mirror[crop]])
        if len(owners) == 1 and owners[0] > 0 and owners[0] not in (masks.overlapping_charts or {}):
            key = (int(owners[0]), vertical)
            if marks:
                seeds.setdefault(key, []).append(index)
                seed_marks[index] = marks
            if fragment is not None:
                dials.setdefault(key, []).append((index, fragment))
    replacements = {}
    for (_, vertical), fragments in dials.items():
        replacements.update(rotary_replacements(fragments, vertical))
    if not seeds and not replacements:
        return regions, rotations, stencils

    for (owner, vertical), indices in seeds.items():
        pending = [index for index in indices if index not in replacements]
        while pending:
            group = [pending.pop()]
            for member in group:
                neighbours = [i for i in pending if _neighbouring(regions[member], regions[i], vertical)]
                group.extend(neighbours)
                pending = [i for i in pending if i not in neighbours]
            x0 = min(regions[i][0] for i in group)
            y0 = min(regions[i][1] for i in group)
            x1 = max(regions[i][0] + regions[i][2] for i in group)
            y1 = max(regions[i][1] + regions[i][3] for i in group)
            crop = np.s_[y0:y1, x0:x1]
            # 2026-12-10: The detector's hull can omit labels in the gutter
            # between two rows of switches. Look only inside the same chart
            # and within the extents of the independently detected banks.
            chart = (labels[crop] == owner) & masks.mirror[crop]
            if len(group) == 1 and np.array_equal(chart, stencils[group[0]]):
                pieces = seed_marks[group[0]]
            else:
                pieces = printed_legends(rgba[crop], chart, vertical)
            if pieces:
                for i in group:
                    replacements[i] = []
                replacements[min(group)] = [
                    ((x0 + x, y0 + y, w, h), None, support) for (x, y, w, h), support in pieces
                ]
    rows = [piece for i, row in enumerate(zip(regions, rotations, stencils))
            for piece in replacements.get(i, [row])]
    return tuple(map(list, zip(*rows))) if rows else ([], [], [])
