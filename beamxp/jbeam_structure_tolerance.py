"""2026-11-10: Scale visual-support allowances to original JBeam bindings."""

import math
from dataclasses import dataclass

from beamxp.jbeam_tolerance_search import current_trial

DEFAULT_TOLERANCE_PERCENT = 10.0


def normalized_symmetry_tolerance_percent(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return DEFAULT_TOLERANCE_PERCENT
    value = float(value)
    return value if math.isfinite(value) and 0 <= value <= 100 else DEFAULT_TOLERANCE_PERCENT


def jbeam_fixes_enabled(conversion):
    return conversion.get("fixJbeamStructures", True) is True


@dataclass(frozen=True)
class StructureTolerance:
    percent: float = DEFAULT_TOLERANCE_PERCENT


def structure_span(nodes, names):
    # 2026-11-10: meshs.lua/processFlexbodies passes all declared group nodes
    # to addNodeBinding. Measure their original positions, never the proposed
    # destination or an entire vehicle/owning file. Missing support gets no
    # relative allowance; a single/zero-span binding remains exact.
    names = frozenset(names)
    trial = current_trial()
    if trial is not None:
        # 2026-12-12: Every replay in a search uses the same trim's original node positions.
        spans = trial.cache.setdefault('sourceSpans', {})
        if names in spans:
            return spans[names]
    if not names or any(name not in nodes for name in names):
        return 0.0
    points = [nodes[name].position for name in names]
    if any(not math.isfinite(v) for point in points for v in point):
        return 0.0
    span = max(max(p[axis] for p in points) - min(p[axis] for p in points) for axis in range(3))
    if trial is not None:
        spans[names] = span
    return span


def node_tolerance(tolerance, nodes, names):
    # 2026-11-10: Numeric metre inputs remain supported for existing direct
    # planner callers; project/UI requests use the explicit percentage type.
    if isinstance(tolerance, StructureTolerance):
        return structure_span(nodes, names) * tolerance.percent / 100
    return tolerance


def row_nodes(core, groups, row):
    if row.section == "props":
        return set(row.refs)
    return {name for group in core.jbeam_group_names(row.effective.get("[group]:"))
            for name in groups.get(group, ())}


def mesh_tolerances(core, tolerance, nodes, rows, groups):
    limits = {}
    for row in rows:
        if row.section not in {"props", "flexbodies"}:
            continue
        mesh = row.effective.get("mesh")
        limit = node_tolerance(tolerance, nodes, row_nodes(core, groups, row))
        limits[mesh] = min(limits.get(mesh, limit), limit)
    return limits


def mount_allowance(tolerance, limits, meshes):
    if not isinstance(tolerance, StructureTolerance) or not meshes:
        return None
    return min(limits.get(mesh, 0.) for mesh in meshes), tolerance.percent


def support_measurement(tolerance, nodes, names, error):
    if isinstance(tolerance, StructureTolerance):
        span = structure_span(nodes, names)
        return {"tolerance": max(span * tolerance.percent / 100, 1e-6),
                "structureSize": span, "tolerancePercent": tolerance.percent,
                "distanceChangePercent": 100 * error / span if span else None}
    return {"tolerance": max(tolerance, 1e-6)}


def support_severity(measurement):
    # 2026-11-10: A smaller instance can fail despite a smaller absolute error.
    # Keep its own denominator when aggregating a mesh across rows/configs.
    error = measurement.get("maxDistanceChange", measurement.get("supportChange", 0.0))
    limit = measurement.get("tolerance", 0.0)
    return (error / limit if limit else (math.inf if error else 0.0), error)
