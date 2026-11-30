"""2026-11-05: Geometric evidence can leave passive cabin fittings in place."""
from __future__ import annotations

import numpy as np

from .recommendation_common import assembly_func_role
from .recommendation_geometry import geometry_for_ids, surface_symmetric
from .recommendation_placement import _SurfaceQuery
from .recommendation_triggers import _DRIVER_ACTIONS, _position_key, _source_index
from .shared import core


def refine_passive_cabin(context, available, config_names, recommendations, evidence, assemblies,
                         center_x=0.0, trigger_boxes=(), *, target_ids=None):
    """Keep geometrically unchanged, nonfunctional cabin candidates stationary.

    2026-11-05: This refines only the generic cabin nomination. Functional
    seeds still pass through the existing surface/UV/material reflection
    checks; asymmetry in upholstery mapping alone does not establish a handed
    driver component. No saved conversion settings participate.
    """
    available = frozenset(available)
    protected = set(evidence.mirror_meshes)
    protected.update(mesh for panel in assemblies.control_panels for mesh in panel.meshes)
    candidates = []
    for row in recommendations:
        mesh = str(row.get("object_id") or "")
        if target_ids is not None and mesh not in target_ids:
            continue
        if (not row.get("cabin_candidate") or row.get("kind") != "single" or row.get("mode") != core.MODE_MIRROR
                or mesh not in available or mesh in protected or mesh in getattr(context, "variant_dependent_meshes", ())
                or row.get("source_id") or row.get("keep_reflection") or row.get("marks")
                or assembly_func_role(evidence, mesh, assemblies.console_mounts_by_powertrain_part)):
            continue
        materials = getattr(context, "preview_by_id", {}).get(mesh, {}).get("materials", ())
        if any(evidence.material_funcs.get(str(material).lower()) for material in materials):
            continue
        candidates.append(row)
    # 2026-11-05: Source triggers can only protect an otherwise eligible
    # passive candidate. Optional wheels/controls need no scan when none exist.
    if not candidates:
        return
    sources = _source_index(context, tuple(config_names), trigger_boxes) if trigger_boxes else {}
    control_points = []
    for box in trigger_boxes:
        records = sources.get(_position_key(box), ())
        drivers = [record for record in records if record.actions & _DRIVER_ACTIONS]
        if not drivers:
            continue
        protected.update(mesh for record in drivers for mesh in record.highlights)
        point = box.get("centre") or box.get("at")
        if point is not None and len(point) == 3:
            control_points.append(np.asarray(point, dtype=float))
    candidates = [row for row in candidates if str(row["object_id"]) not in protected]
    geometry = geometry_for_ids(context, [str(row["object_id"]) for row in candidates]) if candidates else {}
    for row in candidates:
        mesh = str(row["object_id"])
        item = geometry.get(mesh)
        if item is None:
            continue
        triangles = np.asarray(item.get("triangles", ()), dtype=float)
        if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles) or not np.isfinite(triangles).all():
            continue
        points = triangles.reshape((-1, 3))
        low, high = points.min(axis=0), points.max(axis=0)
        bounds = getattr(context, "preview_by_id", {}).get(mesh, {}).get("bounds")
        # 2026-11-05: A representative DAE shifted between repeated placements
        # cannot prove that any actual instance is unchanged by reflection.
        if bounds is None or not np.allclose([low, high], bounds, atol=.001, rtol=0):
            continue
        near = [point for point in control_points
                if np.linalg.norm(np.maximum(np.maximum(low - point, point - high), 0)) <= .04]
        if near:
            query = item.get("passive_control_query")
            if query is None:
                query = item["passive_control_query"] = _SurfaceQuery(triangles)
            if np.any(query.distances(near) <= .04):
                continue
        # 2026-11-05: A generic candidate's strict_shape flag records the
        # earlier 0.1 mm test, not a functional role. This separate passive
        # proof does not change that original filter or its functional hosts.
        # Require every reflected vertex, edge midpoint and face
        # centre to meet a filled source surface within 1 mm. Area samples or
        # percentiles could miss a small but essential handed mounting feature.
        cache = item.setdefault("passive_cabin_symmetry", {})
        key = float(center_x), .001
        if key not in cache:
            cache[key] = surface_symmetric(triangles, center_x, tolerance=.001)
        if cache[key] is not True:
            continue
        row.update(mode=core.MODE_SKIP, confidence="high", passive_cabin=True,
                   reason="passive cabin fitting; all reflected surface checks agree within 1 mm")
        row.pop("trigger_mode", None)
