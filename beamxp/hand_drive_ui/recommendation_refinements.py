"""2026-09-12: Shape-dependent cabin decisions and shifter assembly consistency."""
from __future__ import annotations

from .recommendation_common import (
    CENTRED_SELECTOR_TOLERANCE,
    mesh_center,
    recommendation_matches,
    recommendation_text,
)
from .recommendation_geometry import (
    cached_surface_symmetry,
    geometry_for_ids,
    projected_symmetry,
)
from .shared import core

# 2026-09-12: These accessories have no common engine control channel. Keep
# the fallback specific so a police body, ordinary glass or chassis frame is
# not selected along with its cabin accessory.
NITROUS_BOTTLE_PATTERNS = (r"(?:^|_)n2o_bottle(?:_|$)|(?:^|_)nitrous_bottle(?:_|$)",)
ACCESSORY_PATTERNS = (
    r"taxi_?status|interior_(?:accessories_police|police_radio)|police_console",
    *NITROUS_BOTTLE_PATTERNS,
    r"display_?frame|(?:windshield|windscreen)_bar(?:_|$)",
    r"range_?selector",
)
SHIFT_LIGHT_PATTERNS = (r"(?:^|_)shift_?light(?:_|$)",)
CAGE_PATTERNS = (r"(?:^|_)roll_?cage(?:_|$)",)
KNOB_PATTERNS = (r"shifter.*knob|shift_?knob|gear_?knob|(?:^|_)knob_[am](?:_|$)",)
COLUMN_PATTERNS = (r"steering_?column|(?:^|_)column(?:_|[0-9])",)
TRIM_PATTERNS = (r"shift.*(?:gate|base|boot|housing|details|stick)",)
# 2026-09-13: Mounting stands are separate from the shifter/handbrake they
# support. Neither their position nor their transform controls that assembly.
STAND_PATTERNS = (r"(?:^|_)stand(?:_|$)",)

# 2026-09-12: Knobs use outer XY/XZ silhouettes rather than internal faces.
KNOB_HULL_MIN_IOU = .98


def shifter_centred_on_base(context, evidence, mesh, available, center_x):
    """2026-09-12: The fixed base/gate locates the assembly, never the knob."""
    if evidence is None:
        return None
    parts = evidence.part_ids.get(mesh, ())
    if not parts:
        return None
    verdicts = []
    for part in parts:
        siblings = (evidence.meshes_by_part.get(part, frozenset()) & set(available)) - {mesh}
        supports = []
        for patterns in ((r"shift.*(?:base|gate)",),
                         (r"shift.*(?:housing|panel|boot)",)):
            supports = [other for other in siblings
                        if recommendation_matches(recommendation_text(context, other), patterns)
                        and not recommendation_matches(recommendation_text(context, other), STAND_PATTERNS)]
            if supports:
                break
        if not supports:
            return None
        for support in supports:
            at = mesh_center(context, support)
            if at is None or support in context.variant_dependent_meshes:
                return None
            verdicts.append(abs(at[0] - center_x) < CENTRED_SELECTOR_TOLERANCE)
    return verdicts[0] if verdicts and all(value == verdicts[0] for value in verdicts) else None


def _knob_hull_score(item, axis):
    scores = item.setdefault("outline_scores", {})
    if axis not in scores:
        points = item.get("points")
        if points is None:
            points = [point for triangle in item.get("triangles", ()) for point in triangle]
        scores[axis] = projected_symmetry(points, axis)
    return scores[axis]


def refine_shapes(context, recommendations, center_x, text_by_id, evidence=None):
    """2026-09-12: Use car-centred symmetry for fixed parts, local symmetry for Move."""
    candidates = []
    unknown_cages = set()
    for row in recommendations:
        if row.get("kind") != "single":
            continue
        mesh = str(row["object_id"])
        text = text_by_id[mesh]
        cage = recommendation_matches(text, CAGE_PATTERNS)
        if mesh in context.variant_dependent_meshes:
            if cage:
                unknown_cages.add(mesh)
            continue
        fixed = cage or recommendation_matches(text, (r"console|(?:^|_)seals(?:_|$)",))
        knob = recommendation_matches(text, KNOB_PATTERNS)
        column = recommendation_matches(text, COLUMN_PATTERNS)
        if fixed or knob or column:
            candidates.append((row, fixed, knob, column, cage))
    geometry = geometry_for_ids(context, [str(row["object_id"]) for row, *_ in candidates])
    for row, fixed, knob, column, cage in candidates:
        mesh = str(row["object_id"])
        item = geometry.get(mesh)
        if item is None:
            if cage:
                unknown_cages.add(mesh)
            continue
        if knob:
            center = mesh_center(context, mesh)
            score = _knob_hull_score(item, center_x)
            local = _knob_hull_score(item, center[0]) if center is not None else None
            row["outline_symmetry"] = score
            row["local_outline_symmetry"] = local
            # 2026-09-12: Do not let the older car-centred point-cloud pass
            # override this assembly-base decision later in the pipeline.
            if local is not None:
                row["strict_shape"] = True
            centred = shifter_centred_on_base(context, evidence, mesh, text_by_id, center_x)
            row["shifter_base_centred"] = centred
            if centred is True and local is not None and local >= KNOB_HULL_MIN_IOU:
                row.update(mode=core.MODE_SKIP, strict_shape=True,
                           reason="shifter base is centred and knob has symmetric XY/XZ convex hulls")
            elif row["mode"] == core.MODE_TRANSLATE and local is not None and local < KNOB_HULL_MIN_IOU:
                row.update(mode=core.MODE_MIRROR, strict_shape=True,
                           reason="shifter knob has asymmetric XY/XZ convex hulls",
                           marks="reflected shifter knob carries a gear pattern")
            continue
        symmetric = cached_surface_symmetry(item, center_x)
        if symmetric is None:
            if cage:
                unknown_cages.add(mesh)
            continue
        if fixed:
            row["strict_shape"] = True
            if symmetric:
                row.update(mode=core.MODE_SKIP, reason="mesh surfaces are symmetric about the vehicle centreline")
                continue
        if cage:
            row.update(mode=core.MODE_MIRROR, reason="roll cage has asymmetric internal geometry")
        if column and row["mode"] == core.MODE_TRANSLATE:
            center = mesh_center(context, mesh)
            if center is not None and cached_surface_symmetry(item, center[0]) is False:
                row.update(mode=core.MODE_MIRROR, strict_shape=True,
                           reason="asymmetric about its own X centre; reflection cannot be replaced by translation")
    recommendations[:] = [row for row in recommendations if row["object_id"] not in unknown_cages]


def skip_trim_with_selector(context, evidence, recommendations, *, target_ids=None):
    """2026-09-12: Only trim whose declaring assemblies all have skipped selectors follows Skip."""
    rows = {str(row["object_id"]): row for row in recommendations if row.get("kind") == "single"}
    selectors = {}
    for part, meshes in evidence.meshes_by_part.items():
        # 2026-09-12: A separate knob is the authority for its trim. Animated
        # rods/levers in that same part must not veto the knob's Skip.
        knobs = [mesh for mesh in meshes if recommendation_matches(recommendation_text(context, mesh), KNOB_PATTERNS)]
        controls = knobs or [mesh for mesh in meshes if
                    recommendation_matches(recommendation_text(context, mesh), (r"(?:^|_)shifter_[am]$",))
                    or evidence.funcs(mesh) & {"gearModeIndex", "sequentialLeverX", "sequentialLeverY"}]
        if controls:
            selectors[part] = all(mesh in rows and rows[mesh]["mode"] == core.MODE_SKIP for mesh in controls)
    for mesh, row in rows.items():
        if target_ids is not None and mesh not in target_ids:
            continue
        text = recommendation_text(context, mesh)
        if not recommendation_matches(text, TRIM_PATTERNS) or recommendation_matches(text, KNOB_PATTERNS + STAND_PATTERNS):
            continue
        parts = evidence.part_ids.get(mesh, ())
        if parts and all(selectors.get(part, False) for part in parts):
            row.update(mode=core.MODE_SKIP, reason="shifter trim follows its skipped knob/selector")
            row.pop("offset", None)
            row.pop("trigger_mode", None)
