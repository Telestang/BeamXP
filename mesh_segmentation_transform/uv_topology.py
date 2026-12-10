"""2026-11-13: Reuse exact chart topology for the lifetime of one layer group."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import numpy as np

_groups = ContextVar("uv_triangle_groups", default=None)


@contextmanager
def shared_uv_topology():
    """2026-11-13: Release geometry keys on success, failure or cancellation."""
    token = _groups.set({})
    try:
        yield
    finally:
        _groups.reset(token)


def _geometry_key(arrays):
    # 2026-11-13: Compare exact bytes, shape, dtype and face/corner order, not
    # quantised weld keys or material names. World XYZ distinguishes surfaces
    # that overlap in UV; selected faces distinguish source and final domains.
    return tuple((array.shape, array.dtype.str, array.tobytes())
                 for value in arrays for array in (np.asarray(value),))


def cache_triangle_groups(function):
    @wraps(function)
    def grouped(triangles, surfaces=()):
        cache = _groups.get()
        if cache is None:
            return function(triangles, surfaces)
        key = (function, _geometry_key(triangles), _geometry_key(surfaces))
        if key not in cache:
            cache[key] = function(triangles, surfaces)
        return cache[key]

    return grouped
