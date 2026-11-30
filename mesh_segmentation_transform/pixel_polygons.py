"""2026-11-14: Batch in-tile UV rounding; keep wrapped polygons on the tile walk."""

import numpy as np


def prepare_pixel_polygons(triangles, width, height, fallback):
    """2026-11-14: Return each source triangle's pixel polygons in paint order."""
    if not len(triangles):
        return ()
    try:
        uv = np.asarray(triangles, dtype=float)
    except ValueError:
        return tuple(tuple(fallback(triangle, width, height)) for triangle in triangles)
    if uv.shape != (len(triangles), 3, 2):
        return tuple(tuple(fallback(triangle, width, height)) for triangle in triangles)

    # 2026-11-14: A vertex at 1 belongs to the existing tile walk, including
    # its clipped boundary pieces. Ordinary in-tile triangles have one polygon.
    inside = np.all((uv >= 0) & (uv < 1), axis=(1, 2))
    indices = np.flatnonzero(inside)
    local = uv[indices]
    pixels = np.empty(local.shape, dtype=np.int32)
    pixels[:, :, 0] = np.clip(np.rint(local[:, :, 0] * (width - 1)), 0, width - 1)
    pixels[:, :, 1] = np.clip(np.rint((1 - local[:, :, 1]) * (height - 1)), 0, height - 1)
    first = pixels[:, 1].astype(np.int64) - pixels[:, 0]
    second = pixels[:, 2].astype(np.int64) - pixels[:, 0]
    # 2026-11-14: Integer triangle area is either zero or at least half a
    # pixel, so the existing area > 0.01 gate admits exactly nonzero cross products.
    valid = first[:, 0] * second[:, 1] != first[:, 1] * second[:, 0]
    result = [None] * len(triangles)
    for index, polygon, keep in zip(indices, pixels, valid):
        result[index] = (polygon,) if keep else ()
    for index in np.flatnonzero(~inside):
        result[index] = tuple(fallback(triangles[index], width, height))
    return tuple(result)
