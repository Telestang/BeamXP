"""2026-11-04: Optional vehicle-space Y/Z corrections on Move and Mirror."""

import math

from beamxp.core.constants import MODE_MIRROR, MODE_MIRROR_POSITION, MODE_TRANSLATE


def finite_offset(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def additional_translation(conversion, mesh, mode):
    if mode not in {MODE_TRANSLATE, MODE_MIRROR, MODE_MIRROR_POSITION}:
        return (0.0, 0.0, 0.0)
    settings = conversion.get("parts", {}).get(mesh, {})
    return (0.0, finite_offset(settings.get("translateOffsetY")), finite_offset(settings.get("translateOffsetZ")))


def additional_translations(conversion, modes):
    return {mesh: delta for mesh, mode in modes.items()
            if any(delta := additional_translation(conversion, mesh, mode))}


def offset_vector(delta):
    """2026-11-04: Trigger owners accept legacy X scalars or full XYZ deltas."""
    return tuple(delta) if isinstance(delta, (tuple, list)) else (delta, 0.0, 0.0)


def add_offset(point, delta):
    return tuple(a + b for a, b in zip(point, offset_vector(delta), strict=True))
