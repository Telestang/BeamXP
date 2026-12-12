"""2026-11-05: Recommend transforms from control roles and resolved assemblies.

Source electrics, mirror declarations, slots and geometry seed candidate poses.
Resolved JBeam ownership constrains dedicated controls, physical pedalbanks and
steering actuators; bounded filled-surface tests associate passive attachments.
A shared group or prop frame alone never establishes a rigid assembly.

Shape/appearance precision filters and opposite-side conventions remain in
force. Names supply fallback roles when source semantics are absent. Whole
vehicle packaging and clearance choices remain user decisions.

Triggers are attributed within each fitted configuration after the mesh poses
are final, using source highlight links and then local filled-surface distance.
The result is a reviewable list of mesh, pair, texture, reference and trigger
settings; inference never reads the user's saved transform recipe.
"""

from __future__ import annotations

from copy import deepcopy

from beamxp.core.work_cache import WorkCache
from beamxp.optional_preview_cache import FITMENT_VERSION, INVENTORY_VERSION, record_key
from beamxp.recommendation_progress import cancel_check, report

from .recommendation_cache import recommendation_source_key
from .recommendation_common import (
    ASSEMBLY_GAP,
    ASSEMBLY_MESH_LIMIT,
    CABIN_NAME_PATTERNS,
    CABIN_REAR_REACH,
    CENTRED_SELECTOR_TOLERANCE,
    DRIVER_BAND,
    DRIVER_NAME_PATTERNS,
    INERT_NAME_PATTERNS,
    LOW_CONFIDENCE_PATTERNS,
    OFFSET_SIGNIFICANCE,
    RACE_SLOT_TOKENS,
    RIM_WIDTH_SHARE,
    SHIFTER_NAME_PATTERNS,
    SHIFTER_SLOT_TOKENS,
    TEXTURE_GLYPH_PATTERNS,
    WINDOW_NET_PATTERNS,
    WIPER_NAME_PATTERNS,
    _is_seat_mesh_id,
    assembly_func_role,
    cabin_volume,
    in_cabin,
    is_rear_side_slot,
    lone_column_stalk_funcs,
    mesh_bounds_x,
    mesh_center,
    recommendation_matches,
    recommendation_text,
    slot_family,
    slot_role,
)
from .recommendation_controls import (
    driver_footrest,
    pedal_assembly_mesh,
    pedal_offsets,
    steering_mount_meshes,
    trigger_hosts,
)
from .recommendation_evidence import vehicle_evidence
from .recommendation_geometry import (
    appearance_symmetric,
    geometry_for_ids,
    projected_symmetry,
    small_component_symmetric,
    surface_symmetric,
)
from .recommendation_pairing import (
    handed_mesh_ids,
    handed_pair_family,
    primary_card_surface,
    resolve_side_twin,
)
from .recommendation_refinements import (
    ACCESSORY_PATTERNS,
    CAGE_PATTERNS,
    NITROUS_BOTTLE_PATTERNS,
    SHIFT_LIGHT_PATTERNS,
    refine_shapes,
    skip_trim_with_selector,
)
from .shared import core


def _driver_side(context: core.VehicleContext, steering_ids: set[str], center_x: float) -> int:
    """+1 when the wheel sits left of the centreline, -1 when it sits right.

    Decides which member of a pair the modal names first, and which way a
    Move X override points.
    """
    offsets = []
    for object_id in steering_ids:
        if not context.objects[object_id].dae_path:
            continue
        center = mesh_center(context, object_id)
        if center is not None:
            offsets.append(center[0] - center_x)
    offsets = [offset for offset in offsets if abs(offset) > 0.01]
    if not offsets:
        return 1
    return 1 if sum(offsets) >= 0.0 else -1


def _front_wipers(context, evidence, available, center_x, target_ids=None):
    """2026-11-05: Resolve front wiper pairs as a complete parked assembly."""
    import numpy as np

    groups = {}
    for mesh in available:
        slots = {slot_family(s, context.vehicle_id) for s in evidence.slots(mesh)}
        if not slots & {"windshield", "windscreen"}:
            continue
        if not recommendation_matches(recommendation_text(context, mesh), WIPER_NAME_PATTERNS):
            continue
        for part in evidence.part_ids.get(mesh, ()):
            groups.setdefault(part, set()).add(mesh)
    if target_ids is not None:
        groups = {part: meshes for part, meshes in groups.items() if meshes & target_ids}
    geometry = geometry_for_ids(context, {mesh for meshes in groups.values() for mesh in meshes})
    result = set()
    cache = getattr(context, "_recommendation_wiper_symmetry", {})
    for meshes in groups.values():
        if not meshes <= geometry.keys():
            continue
        key = tuple(sorted(meshes)), center_x
        if key not in cache:
            triangles = np.concatenate([geometry[m]["triangles"] for m in sorted(meshes)])
            cache[key] = surface_symmetric(triangles, center_x)
        if cache[key] is False:
            result.update(meshes)
    context._recommendation_wiper_symmetry = cache
    return result


def _steering_meshes(
    context: core.VehicleContext,
    evidence,
    available: list[str],
) -> set[str]:
    """Meshes the engine drives from the ``steering`` channel.

    The name score stays as the fallback for a vehicle whose wheel is a plain
    flexbody, but a props row saying ``steering`` is what the engine reads, so
    it wins where it exists.
    """
    wired = {
        object_id
        for object_id in available
        if "steering" in evidence.funcs(object_id)
    }
    if wired:
        return wired
    return {
        object_id
        for object_id in available
        if core.steering_ref_score(object_id, context.objects[object_id]) >= 15
    }


def _is_shared_library_mesh(context: core.VehicleContext, object_id: str) -> bool:
    """Whether this mesh is authored in BeamNG's shared vehicle library.

    ``vehicles/common`` is where the game keeps the geometry any vehicle can
    fit -- the generic steering wheels, the racing seats, the pedal boxes --
    and it is the directory the loader falls back to when the vehicle's own
    has no match (``jbeamIO``: {vehicleSpecificDir, '/vehicles/common/'}). A
    mesh that comes from there is an option somebody can fit, not the fitment
    the vehicle ships with.

    Read off the DAE, not the part: a vehicle declares its own parts for the
    shared wheels it offers (``ardente_steer_01a`` sits in the vivace's own
    jbeam), so the part file says nothing, while the mesh inside it still
    comes from ``vehicles/common/steeringwheels.DAE``. The mesh name says
    nothing either -- a mod's vehicle id and its mesh prefix routinely
    disagree, the ardente's being "vivace_ardente" against
    "ardente_steeringwheel".
    """
    obj = context.objects.get(object_id)
    if obj is None or not obj.dae_path:
        return False
    return "/vehicles/common/" in f"/{str(obj.dae_path).replace(chr(92), '/').lower()}"


def _steering_reference(
    context: core.VehicleContext,
    steering_ids: set[str],
) -> str:
    """The one steering mesh the conversion should measure its delta from.

    Every mesh in the column is wired to ``steering`` -- the shaft, the
    joints, the paddles, the hub -- and the delta wants the rim, because that
    is the part whose lateral offset IS the driver's offset. The rim is the
    widest of them by a long way: on the ardente the wheel spans 0.36 m and
    the shaft 0.03 m.

    Width alone is not enough to pick between rims, though, because a vehicle
    ships several: the Kia's GT-Line wheel is 4 mm wider than its base one and
    the ardente's two are identical. So everything within a tenth of the
    widest counts as a rim, and among those the base fitment wins -- the
    vehicle's own part over one from the shared library, then the plainest
    name, because a trim option is the base wheel's name with something added
    ("..._gtline", "..._buttons").
    """
    rims: list[tuple[float, str]] = []
    for object_id in steering_ids:
        if not context.objects[object_id].dae_path:
            continue
        bounds = mesh_bounds_x(context, object_id)
        if bounds is not None:
            rims.append((abs(bounds[1] - bounds[0]), object_id))
    if not rims:
        return ""
    widest = max(width for width, _ in rims)
    if widest <= 0.0:
        return ""
    candidates = [
        object_id for width, object_id in rims if width >= widest * RIM_WIDTH_SHARE
    ]
    return min(
        candidates,
        key=lambda object_id: (
            _is_shared_library_mesh(context, object_id),
            len(object_id),
            object_id,
        ),
    )


def _mode_for_cabin_mesh(
    context: core.VehicleContext,
    evidence,
    object_id: str,
    text: str,
    center_x: float,
    side: int,
    lone_stalks: frozenset[str],
    role: str,
) -> tuple[str, str]:
    """Move or Mirror for a mesh in a cabin slot, and why.

    Everything here shares one question: does this move with the driver, or
    does it stay where it is relative to the tunnel and reflect? A prop's func
    answers it outright where there is one. A name answers it for the
    instruments and the console furniture that share a dash slot. What is left
    is answered by where the mesh sits -- the driver's station is a band off
    the centreline, and a mesh inboard of it is console furniture while one
    outboard of it is on the body side.
    """
    if evidence.funcs(object_id) & lone_stalks:
        return core.MODE_MIRROR, "column stalk with no opposite stalk modelled"
    if role == "driver":
        return core.MODE_TRANSLATE, "assembly wired to a driver control"
    if role == "centre":
        return core.MODE_MIRROR, "assembly wired to a centre-console control"
    if recommendation_matches(text, DRIVER_NAME_PATTERNS):
        return core.MODE_TRANSLATE, "driver control or instrument"
    if recommendation_matches(text, CABIN_NAME_PATTERNS):
        return core.MODE_MIRROR, "asymmetric cabin furniture"
    if _is_console_selector(context, evidence, object_id, center_x):
        # Nothing in the assembly is wired to the tunnel, so this is the
        # console selector beside the driver rather than a race gate bolted
        # to it, and it travels with them.
        return core.MODE_TRANSLATE, "console gear selector"
    if recommendation_matches(text, SHIFTER_NAME_PATTERNS):
        return core.MODE_MIRROR, "gear selector fixed to the tunnel"
    center = mesh_center(context, object_id)
    if center is not None:
        offset = (center[0] - center_x) * side
        if DRIVER_BAND[0] <= offset <= DRIVER_BAND[1]:
            return core.MODE_TRANSLATE, "sits at the driver's station"
    return core.MODE_MIRROR, "cabin part off the driver's station"


def _at_driver_station(
    context: core.VehicleContext,
    object_id: str,
    center_x: float,
    side: int,
) -> bool:
    """Whether a mesh really stands where the driver sits.

    A steer slot holds the rack, the tie rods and the steering boots as well
    as the wheel; a pedal slot holds the master cylinder as well as the
    pedals. All of that running gear sits on the centreline or straddles it,
    while every driver control the nine baselines move sits clear of the
    centreline on the driver's side -- the closest is the scintilla's
    throttle pedal at 0.153.
    """
    center = mesh_center(context, object_id)
    if center is None:
        return False
    return (center[0] - center_x) * side >= DRIVER_BAND[0]


def _warning_cluster(context, evidence, object_id, center_x, side):
    """2026-09-10: Multiple diagnostic lamps identify a cluster's overlay mesh."""
    signals = set()
    for material in context.preview_by_id.get(object_id, {}).get("materials", ()):
        signals.update(evidence.material_funcs.get(str(material).lower(), ()))
    warnings = {"abs", "esc", "tcs", "checkengine", "lowfuel", "lowpressure", "oil", "battery"}
    return len(signals & warnings) >= 2 and _at_driver_station(context, object_id, center_x, side)


def _is_console_selector(
    context: core.VehicleContext,
    evidence,
    object_id: str,
    center_x: float,
) -> bool:
    families = [
        slot_family(slot_type, context.vehicle_id)
        for slot_type in evidence.slots(object_id)
    ]
    if families and all(
        any(token in family for token in RACE_SLOT_TOKENS) for family in families
    ):
        return False  # every slot it fills is a race fit-out
    center = mesh_center(context, object_id)
    if center is None or abs(center[0] - center_x) < CENTRED_SELECTOR_TOLERANCE:
        # A selector authored on the centreline goes nowhere either way, so
        # let it fall through to the reflection rather than propose a Move X
        # of zero.
        return False
    return any(
        token in family for family in families for token in SHIFTER_SLOT_TOKENS
    )


def _move_offset(
    context: core.VehicleContext,
    evidence,
    object_id: str,
    moving: set[str],
    center_x: float,
    side: int,
    delta: float,
    *,
    wheel_station: bool = False,
) -> float | None:
    """The Move X this mesh wants, or None to inherit the shared delta.

    The shared delta is how far the *wheel* travels, and everything at the
    driver's station travels with it. A mesh off that axis has its own
    answer: landing it at its mirrored position means travelling twice its
    own offset from the centreline.

    Most of the time the two are close enough that the shared delta is the
    right answer, and saying so is worth more than being exactly right --
    every Move X written here is a number the user then has to check. So an
    override is only proposed when the shared delta is materially wrong for
    this mesh, which is one of two things:

    * it would carry the mesh straight past the centreline and out the far
      side, which is what happens to anything already sitting on the
      passenger's side -- a dead pedal, a footwell extinguisher;
    * it overshoots the mirrored position by more than half the delta, which
      is what happens to a console gear selector: the etkc's sits 0.034 off
      the centreline and wants 0.068, while the shared delta is 0.820.

    Measured per assembly, not per mesh: the meshes one part declares are one
    object and have to travel together. Against the nine baselines this
    proposes 0.067 for the etkc shifter (hand-set 0.068), 0.060 for the
    etk800's (0.061), 0.145 for the Lexus's (0.145), and the two hand-set
    footwell offsets on the passenger side; it proposes nothing for the
    pedals, gauges and columns the baselines leave on the shared delta.
    """
    own = mesh_bounds_x(context, object_id)
    if own is None:
        return None
    # Grow the group out from this mesh through the moving siblings its part
    # declares, taking only the ones it is laterally next to. Co-declaration
    # alone is not enough: the etkc's manual shifter part declares the clutch
    # pedal and the dashboard too, and stretching the group to the pedal put
    # the gear knob's landing point half a metre out.
    low, high = own
    for _pass in range(len(evidence.part_ids.get(object_id, ())) + 2):
        grew = False
        for part_id in evidence.part_ids.get(object_id, ()):
            meshes = evidence.meshes_by_part.get(part_id, ())
            if len(meshes) > ASSEMBLY_MESH_LIMIT:
                continue
            for sibling in meshes:
                if sibling == object_id or sibling not in moving:
                    continue
                bounds = mesh_bounds_x(context, sibling)
                if bounds is None:
                    continue
                if bounds[0] > high + ASSEMBLY_GAP or bounds[1] < low - ASSEMBLY_GAP:
                    continue
                if bounds[0] < low or bounds[1] > high:
                    low = min(low, bounds[0])
                    high = max(high, bounds[1])
                    grew = True
        if not grew:
            break
    low -= center_x
    high -= center_x
    # low + high is twice the assembly's centre, signed in world space; the
    # side flips it into the conversion's own direction.
    # 2026-11-30: A fitted wheel defines its own driver's side. Its travel
    # toward the opposite station is positive in either source layout.
    signed = abs(low + high) if wheel_station else (low + high) * side
    if signed * delta <= 0.0:
        return round(signed, 3)  # the shared delta points the wrong way
    if abs(signed - delta) > max(OFFSET_SIGNIFICANCE, abs(delta) * 0.5):
        return round(signed, 3)
    return None


def _fitted_wheel_station(context, evidence, steering_ids, configs_by_mesh):
    """Steering props sharing their fitted wheel's reference frame in every fitment."""
    by_config = {}
    for mesh in steering_ids:
        if "steering" in evidence.funcs(mesh) and context.objects[mesh].dae_path:
            fitments = configs_by_mesh.get(mesh, ()) if configs_by_mesh is not None else (None,)
            for config in fitments:
                by_config.setdefault(config, set()).add(mesh)
    station, elsewhere = set(), set()
    for fitted in {frozenset(meshes) for meshes in by_config.values()}:
        rim = _steering_reference(context, fitted)
        frames = evidence.prop_frames.get(rim)
        for mesh in fitted:
            if mesh == rim or (frames and frames == evidence.prop_frames.get(mesh)):
                station.add(mesh)
            else:
                elsewhere.add(mesh)
    return station - elsewhere


def build_mode_recommendations(
    context: core.VehicleContext,
    object_ids: list[str],
    config_names: tuple[str, ...] = (),
    trigger_boxes: list[dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    """2026-11-05: Evaluate selected and optional parts in valid source fitments."""
    from beamxp.source_analysis_inputs import source_analysis_inputs

    from .recommendation_archives import source_archive_session, track_shape_reads
    from .recommendation_optional import include_optional_recommendations

    check = cancel_check(context)
    check()
    source = recommendation_source_key(context)
    cache = None
    if source:
        # 2026-12-01: Bump the rule version when the inference changes.
        # Review selections, existing transforms and display labels are read
        # from the live project after the source recommendations return.
        # 2026-12-12: A reciprocal base swap covers the nested seat's review row.
        key = record_key("recommendations", 3, FITMENT_VERSION, INVENTORY_VERSION, source,
                         sorted(set(object_ids)), config_names, trigger_boxes or [])
        cache = WorkCache(context.project_dir / "prepared" / "recommendations", max_bytes=32 * 1024**2)
        previous = getattr(context, "_completed_recommendations", None)
        saved = previous[1] if previous and previous[0] == key else cache.load(key)
        if isinstance(saved, tuple) and len(saved) == 3:
            check()
            rows, context._recommendation_optional_summary, repairs = deepcopy(saved)
            if repairs is not None:
                context._prop_origin_automatic_repairs = repairs
            context._completed_recommendations = key, saved
            return rows
    source_analysis_inputs(context)
    with track_shape_reads() as unreadable, source_archive_session(context):
        rows = include_optional_recommendations(
            core, context, object_ids, config_names, trigger_boxes, _build_fitted_recommendations)
    check()
    if cache is not None and not unreadable and recommendation_source_key(context) == source:
        saved = deepcopy((rows, getattr(context, "_recommendation_optional_summary", {}),
                          getattr(context, "_prop_origin_automatic_repairs", None)))
        cache.store(key, saved)
        context._completed_recommendations = key, saved
    return rows


def _build_fitted_recommendations(
    context: core.VehicleContext,
    object_ids: list[str],
    config_names: tuple[str, ...] = (),
    trigger_boxes: list[dict[str, object]] | None = None,
    *,
    target_ids: set[str] | frozenset[str] | None = None,
    seed_rows: list[dict[str, object]] | None = None,
    trigger_keys: set[tuple] | frozenset[tuple] | None = None,
) -> list[dict[str, object]]:
    """2026-11-05: Seed candidates, solve assembly constraints, then place triggers."""
    from .recommendation_placement import source_context
    check = cancel_check(context)
    check()
    context = source_context(context)
    available = sorted(
        object_id for object_id in set(object_ids) if object_id in context.objects
    )
    if not available:
        return []
    scope = set(available)
    targets = None if target_ids is None else frozenset(target_ids) & scope
    # 2026-11-05: Optional fitments reuse accepted source-layout choices only
    # while their actual meshes coexist. Missing pair halves are never seeds.
    # Copies isolate the active result from per-fitment refinement and caches.
    seeds = []
    if targets is not None:
        for row in seed_rows or ():
            if row.get("kind") not in {"single", "pair", "equivalent"}:
                continue
            members = {str(row[key]) for key in ("object_id", "source_id") if row.get(key)}
            if members and members <= scope and not members & targets:
                seeds.append(deepcopy(row))
        if trigger_keys and trigger_boxes:
            from .recommendation_triggers import _position_key, _source_index
            sources = _source_index(context, tuple(config_names), trigger_boxes)
            established = {str(row[key]) for row in seeds for key in ("object_id", "source_id") if row.get(key)}
            # 2026-11-05: Enabling one option can also expose a trigger on a
            # coexisting control. Resolve its explicit source-highlight host
            # before attribution; absence from the requested targets is not a
            # proof of Skip. The wrapper verifies these host dependencies
            # against the globally accepted result before adding a trigger.
            dependencies = {mesh for box in trigger_boxes if _position_key(box) in trigger_keys
                            for record in sources.get(_position_key(box), ()) for mesh in record.highlights
                            if mesh in scope and (record.fitted_meshes is None or mesh in record.fitted_meshes)}
            targets |= dependencies - established
    candidates = available if targets is None else sorted(targets)
    refinement_options = {} if targets is None else {"target_ids": targets}

    if targets is None:
        report("Checking selected parts and their fitted controls…")
    evidence = vehicle_evidence(context, tuple(config_names))
    configs_by_mesh = None
    if config_names:
        memberships = {mesh: set() for mesh in available}
        for config_name in config_names:
            check()
            for mesh in core.used_meshes_for_config(context, config_name):
                if mesh in memberships:
                    memberships[mesh].add(config_name)
        configs_by_mesh = {
            mesh: frozenset(names)
            for mesh, names in memberships.items()
        }
    text_by_id = {
        object_id: recommendation_text(context, object_id) for object_id in available
    }
    steering_ids = _steering_meshes(context, evidence, available)
    center_x = core.estimated_vehicle_center_x(context, scope, steering_ids)
    side = _driver_side(context, steering_ids, center_x)
    reference = _steering_reference(context, steering_ids)
    wheel_mount = steering_mount_meshes(context, evidence, reference)
    front_wipers = _front_wipers(context, evidence, available, center_x, **refinement_options)
    delta = _delta_for_reference(context, reference, center_x)
    handed = handed_mesh_ids(context, evidence, scope)
    volume = cabin_volume(context, steering_ids)
    # Whether each column stalk has its opposite number modelled beside it,
    # taken once. Read over the meshes these trims actually use, not the whole
    # vehicle: the R8 authors a wiper stalk in its spyder body and none in its
    # hardtop, so which trims are selected really does change the answer, and
    # it should -- the stalk beside it is either there in the cabin or it is
    # not.
    lone_stalks = lone_column_stalk_funcs(
        {func for object_id in scope for func in evidence.funcs(object_id)}
    )

    recommendations: list[dict[str, object]] = []
    claimed = {str(row[key]) for row in seeds for key in ("object_id", "source_id") if row.get(key)}

    def confidence_for(*texts: str) -> str:
        return (
            "low"
            if any(recommendation_matches(text, LOW_CONFIDENCE_PATTERNS) for text in texts)
            else "med"
        )

    # 1. Handed pairs: swap the meshes and record the parts as equivalents.
    for object_id in candidates:
        if object_id in claimed:
            continue
        if object_id not in handed:
            continue
        if is_rear_side_slot(evidence.slots(object_id), context.vehicle_id):
            continue
        twin_id = resolve_side_twin(
            context,
            object_id,
            [candidate for candidate in available if candidate not in claimed],
            center_x,
        )
        if twin_id is None:
            continue
        # Name the driver-side member first so the modal reads naturally.
        first, second = object_id, twin_id
        center_a = mesh_center(context, object_id)
        center_b = mesh_center(context, twin_id)
        if (
            center_a is not None
            and center_b is not None
            and side * (center_b[0] - center_x) > side * (center_a[0] - center_x)
        ):
            first, second = twin_id, object_id
        family, reason = handed_pair_family(context, evidence, first, second)
        wheel_at = mesh_center(context, reference) if reference else None
        # 2026-11-05: FL/FR also label service-box doors on long vehicles.
        # Occupant-door swaps must be beside the actual driver compartment.
        if family == "door" and wheel_at is not None and any(
            not in_cabin(context, mesh, volume)
            or (mesh_center(context, mesh) is not None
                and mesh_center(context, mesh)[1] > wheel_at[1] + CABIN_REAR_REACH)
            for mesh in (first, second)
        ):
            continue
        claimed.update({object_id, twin_id})
        recommendations.append({
            "kind": "pair",
            "object_id": first,
            "source_id": second,
            "mode": core.MODE_MIRROR_STRUCTURAL,
            "reason": reason,
            "confidence": "high",
            "equivalent": True,
            "pair_kind": family,
            "marks": "door card lettering would read backwards"
            if family == "door" and primary_card_surface(context, evidence, first, handed) else "",
        })

    # 2026-11-03: A suspended occupant-bearing seat needs its whole mechanism
    # carried by Swap Mesh. Ordinary seats retain slot-occupancy pairing.
    from beamxp.seat_swaps import meshes, seat_documents, suspension_pair
    seats = seat_documents(core, context, evidence.selected_part_ids)
    seat_meshes = {mesh for document in seats.values() for mesh in meshes(document)}
    for object_id in candidates:
        if object_id in claimed or (object_id not in seat_meshes and not _is_seat_mesh_id(object_id)):
            continue
        if is_rear_side_slot(evidence.slots(object_id), context.vehicle_id):
            continue
        twin_id = resolve_side_twin(
            context,
            object_id,
            [candidate for candidate in available if candidate not in claimed],
            center_x,
        )
        if twin_id is None:
            continue
        claimed.add(object_id)
        claimed.add(twin_id)
        first, second = object_id, twin_id
        center_a = mesh_center(context, object_id)
        center_b = mesh_center(context, twin_id)
        if (
            center_a is not None
            and center_b is not None
            and side * (center_b[0] - center_x) > side * (center_a[0] - center_x)
        ):
            first, second = twin_id, object_id
        suspended = suspension_pair(seats, first, second)
        recommendations.append({
            "kind": "pair" if suspended else "equivalent",
            "object_id": first,
            "source_id": second,
            "mode": core.MODE_MIRROR_STRUCTURAL if suspended else core.MODE_SKIP,
            "reason": "seat assembly; swap meshes and suspension together" if suspended else "front seat pair; swaps by slot occupancy",
            "confidence": "high",
            "equivalent": not suspended,
            "pair_kind": "seat",
        })

    from .recommendation_assemblies import assembly_evidence
    assemblies = assembly_evidence(context, config_names)
    check()
    # 3-5. Single meshes.
    for object_id in candidates:
        if object_id in claimed:
            continue
        text = text_by_id[object_id]
        role = assembly_func_role(evidence, object_id, assemblies.console_mounts_by_powertrain_part)
        slot = slot_role(evidence.slots(object_id), context.vehicle_id)
        inert = recommendation_matches(text, INERT_NAME_PATTERNS)
        cabin = in_cabin(context, object_id, volume)
        footrest = cabin and driver_footrest(
            context,
            evidence,
            object_id,
            available,
            center_x,
            side,
            configs_by_mesh,
        )
        pedal_assembly = cabin and pedal_assembly_mesh(
            context,
            object_id,
        )
        # 2026-09-10: A frame declared by an instrument slot is the cluster's
        # surround; the generic chassis-frame exclusion is too broad there.
        instrument_frame = "frame" in text and any(
            any(token in slot_family(value, context.vehicle_id) for token in ("gauge", "instrument", "digidash"))
            for value in evidence.slots(object_id))
        if instrument_frame:
            inert = False
        # A mesh with an opposite-side twin is half of a pair. Either the pair
        # is handed, in which case rung 1 has already swapped it, or it is a
        # true mirror pair -- a kick plate, a rear door card, a tie rod -- and
        # reflecting one half on its own only moves it onto its own twin.
        twinned = resolve_side_twin(context, object_id, available, center_x) is not None
        marks = ""
        cabin_candidate = False
        # 2026-09-12: A dedicated net slot includes its frame/hardware. For
        # nets bundled into a cage/door part, use the specific mesh name;
        # neither the whole cage nor ordinary glazing follows the net.
        window_net = any(
            recommendation_matches(slot_family(value, context.vehicle_id), WINDOW_NET_PATTERNS)
            for value in evidence.slots(object_id)
        ) or recommendation_matches(text, WINDOW_NET_PATTERNS)
        shift_light = recommendation_matches(text, SHIFT_LIGHT_PATTERNS) or any(
            recommendation_matches(slot_family(value, context.vehicle_id), SHIFT_LIGHT_PATTERNS)
            for value in evidence.slots(object_id))
        if shift_light and cabin and not twinned:
            mode, reason = core.MODE_MIRROR, "shift light reflects with the cabin"
        elif window_net and cabin and not twinned:
            mode, reason = core.MODE_MIRROR, "window net with no opposite-side twin"
        elif cabin and not twinned and recommendation_matches(text, CAGE_PATTERNS):
            mode, reason = core.MODE_MIRROR, "roll cage pending internal symmetry check"
        elif cabin and not twinned and recommendation_matches(text, ACCESSORY_PATTERNS):
            mode, reason = core.MODE_MIRROR, "cabin accessory reflects with the interior"
        elif object_id in wheel_mount and cabin and not twinned:
            mode, reason = core.MODE_TRANSLATE, "bound to the steering wheel's dedicated node mount"
        elif cabin and not inert and not twinned and _warning_cluster(context, evidence, object_id, center_x, side):
            mode, reason = core.MODE_TRANSLATE, "diagnostic indicator materials at the driver's station"
        elif footrest and not twinned:
            mode, reason = core.MODE_TRANSLATE, "driver footrest beside the pedals"
        elif pedal_assembly and not twinned:
            mode, reason = core.MODE_TRANSLATE, "race pedal assembly"
        elif evidence.funcs(object_id) & lone_stalks and cabin and not twinned:
            mode, reason = core.MODE_MIRROR, "column stalk with no opposite stalk modelled"
            marks = "stalk symbols would read backwards"
        elif role == "driver" and cabin and not inert and not twinned:
            # The cabin gate matters here as much as at the slot rung below:
            # a steering column is one prop chain from the rim to the rack,
            # every link of it wired to "steering", and only the part of it
            # the driver sits behind travels with them.
            mode, reason = core.MODE_TRANSLATE, "prop wired to a driver control"
        elif slot == "driver" and cabin and not inert and not twinned:
            if not _at_driver_station(context, object_id, center_x, side):
                continue  # steering rack, tie rods, pedal-box mounts: hardware
            mode, reason = core.MODE_TRANSLATE, "part fills a driver-station slot"
        elif role == "centre" and not twinned:
            mode, reason = core.MODE_MIRROR, "assembly wired to a centre-console control"
        elif object_id in evidence.mirror_meshes and not twinned:
            # A reflector row with no opposite-side twin is the interior
            # rear-view mirror. Its stalk and base are cut for the driver's
            # eye, so it reflects with the rest of the cabin.
            mode, reason = core.MODE_MIRROR, "interior mirror: a mirrors row with no twin"
        elif object_id in front_wipers or (recommendation_matches(text, WIPER_NAME_PATTERNS) and not inert and not twinned):
            mode, reason = core.MODE_MIRROR, "asymmetric parked front wiper assembly" if object_id in front_wipers else "wiper parked on the driver's side"
        elif slot == "cabin" and cabin and not inert:
            mode, reason = _mode_for_cabin_mesh(
                context, evidence, object_id, text, center_x, side, lone_stalks, role
            )
            cabin_candidate = True
            if mode == core.MODE_MIRROR and twinned:
                continue
        else:
            continue
        recommendations.append({
            "kind": "single",
            "object_id": object_id,
            "source_id": "",
            "mode": mode,
            "reason": reason,
            "confidence": confidence_for(text),
            "equivalent": False,
            "pair_kind": "",
            "marks": marks,
            "pedal_companion": footrest,
            "cabin_candidate": cabin_candidate,
            # 2026-09-12: Nitrous bottles explicitly retain Mirror even when
            # their geometry passes a symmetry-based Skip check.
            "keep_reflection": shift_light or recommendation_matches(text, NITROUS_BOTTLE_PATTERNS),
        })

    if targets is None:
        report("Checking mesh shapes and symmetry…")
    refine_shapes(context, recommendations, center_x, text_by_id, evidence)
    check()
    _suppress_symmetric_reflections(context, recommendations, center_x, evidence)
    check()
    recommendations[:0] = seeds
    _add_move_offsets(
        context, evidence, recommendations, center_x, side, delta, configs_by_mesh,
        wheel_station=_fitted_wheel_station(context, evidence, steering_ids, configs_by_mesh),
        **refinement_options,
    )
    skip_trim_with_selector(context, evidence, recommendations, **refinement_options)
    # 2026-11-05: Names/slots nominate candidates; resolved JBeam ownership
    # and source surfaces decide which companions must follow them. Run this
    # before deriving texture and trigger settings so those use the final pose.
    from .recommendation_assemblies import (
        preserve_supported_pedal_placement,
        refine_assembly_recommendations,
        refine_mechanical_steering,
    )
    from .recommendation_dependencies import refine_mechanical_dependencies
    from .recommendation_passive import refine_passive_cabin
    from .recommendation_placement import (
        preserve_pedal_clearance,
        refine_attachments,
        seed_control_panels,
    )
    from .recommendation_station import refine_station_housings
    check()
    if targets is None:
        report("Checking steering assemblies and mesh attachments…")
    refine_assembly_recommendations(context, available, config_names, recommendations, **refinement_options)
    refine_mechanical_steering(context, available, recommendations, assemblies, reference, center_x, **refinement_options)
    refine_mechanical_dependencies(context, available, recommendations, assemblies, reference, center_x, **refinement_options)
    check()
    preserve_supported_pedal_placement(recommendations, assemblies, available, delta, **refinement_options)
    refine_station_housings(context, available, recommendations, assemblies, reference, delta, **refinement_options)
    refine_passive_cabin(context, available, config_names, recommendations, evidence, assemblies, center_x, trigger_boxes or (), **refinement_options)
    check()
    seed_control_panels(context, available, recommendations, assemblies, **refinement_options)
    refine_attachments(context, available, recommendations, assemblies, center_x, evidence, **refinement_options)
    check()
    from .recommendation_cabin import refine_cabin_attachments
    refine_cabin_attachments(context, available, recommendations, assemblies, evidence, center_x, **refinement_options)
    check()
    preserve_pedal_clearance(context, recommendations, evidence, delta, side, configs_by_mesh, center_x, **refinement_options)
    _add_texture_rows(recommendations, text_by_id, **refinement_options)
    _add_steering_row(reference, recommendations)
    if trigger_boxes:
        if targets is None:
            report("Checking trigger positions against fitted meshes…")
        check()
        wheel_y = min(
            (c[1] for c in (mesh_center(context, m) for m in steering_ids) if c is not None),
            default=None,
        )
        from .recommendation_triggers import _position_key, add_trigger_recommendations
        boxes = trigger_boxes if trigger_keys is None else [box for box in trigger_boxes if _position_key(box) in trigger_keys]
        if boxes:
            add_trigger_recommendations(context, available, config_names, recommendations, boxes, volume, wheel_y)

    kind_order = {"pair": 0, "equivalent": 1, "single": 2, "texture": 3, "steering": 4, "trigger": 5}
    mode_order = {
        core.MODE_TRANSLATE: 0,
        core.MODE_MIRROR: 1,
        core.MODE_MIRROR_STRUCTURAL: 2,
        core.MODE_SKIP: 3,
    }
    recommendations.sort(
        key=lambda item: (
            kind_order.get(str(item.get("kind")), 9),
            mode_order.get(str(item.get("mode")), 99),
            str(item.get("object_id", "")).lower(),
            str(item.get("source_id", "")).lower(),
        )
    )
    return recommendations


def _suppress_symmetric_reflections(context, recommendations, center_x, evidence=None):
    """2026-09-10: Check small component shape; require mapped symmetry for panels."""
    candidates = [row for row in recommendations
                  if row.get("kind") == "single" and row.get("mode") == core.MODE_MIRROR
                  and not row.get("strict_shape") and not row.get("keep_reflection")
                  and str(row["object_id"]) not in context.variant_dependent_meshes]
    geometry = geometry_for_ids(context, [str(row["object_id"]) for row in candidates])
    symmetric = []
    for row in candidates:
        mesh = str(row["object_id"])
        item = geometry.get(mesh)
        if item is None:
            continue
        scores = item.setdefault("outline_scores", {})
        if center_x not in scores:
            scores[center_x] = projected_symmetry(item["points"], center_x)
        score = scores[center_x]
        row["outline_symmetry"] = score
        if score is not None and score >= .98 and (evidence is None or mesh not in evidence.mirror_meshes):
            small = item.setdefault("small_component_symmetry", {})
            if center_x not in small:
                small[center_x] = small_component_symmetric(item["points"], center_x)
            if small[center_x]:
                row["mode"] = core.MODE_SKIP
                row["reason"] = "small symmetric component; keeps its existing texture"
                row["shape_only_skip"] = True
                continue
        if score is None or score < .995:
            continue
        symmetric.append(row)
    appearance = geometry_for_ids(context, [str(row["object_id"]) for row in symmetric], appearance=True)
    for row in symmetric:
        item = appearance.get(str(row["object_id"]), {})
        verdicts = item.setdefault("appearance_symmetry", {})
        if center_x not in verdicts:
            verdicts[center_x] = appearance_symmetric(item.get("appearance"), center_x)
        if verdicts[center_x]:
            row["mode"] = core.MODE_SKIP
            # 2026-09-10: Omitting an identical reflected mesh does not make
            # a driver's clickable volume symmetric (e.g. a bonnet release).
            row["trigger_mode"] = core.MODE_MIRROR
            row["reason"] = "reflection preserves mesh surfaces, UV maps and materials"
            row["confidence"] = "high"
        else:
            row["reason"] += "; symmetric outline, internal detail or texture mapping differs"


def _add_move_offsets(
    context: core.VehicleContext,
    evidence,
    recommendations: list[dict[str, object]],
    center_x: float,
    side: int,
    delta: float,
    configs_by_mesh: dict[str, frozenset[str]] | None = None,
    *, target_ids=None, wheel_station=frozenset(),
) -> None:
    """Attach a Move X to the Move rows whose own landing point is not the delta."""
    if delta <= 0.0:
        return
    # 2026-11-30: collect_prop_only_objects draws a fixed-size placeholder
    # when a shape is missing. Only measured meshes can supply distances.
    moving = {
        str(item["object_id"])
        for item in recommendations
        if item.get("mode") == core.MODE_TRANSLATE
        and context.objects[str(item["object_id"])].dae_path
    }

    footrests = []

    for item in recommendations:
        if (
            item.get("object_id") in moving
            and item.get("pedal_companion")
        ):
            mesh = str(item["object_id"])
            center = mesh_center(context, mesh)
            if center is not None:
                footrests.append((mesh, center))

    pedals = pedal_offsets(
        context,
        evidence,
        moving,
        center_x,
        side,
        footrests,
        configs_by_mesh,
    )

    for item in recommendations:
        if item.get("mode") != core.MODE_TRANSLATE or item.get("object_id") not in moving:
            continue
        if target_ids is not None and item.get("object_id") not in target_ids:
            continue
        if item.get("pedal_companion"):
            continue

        object_id = str(item["object_id"])

        if object_id in pedals:
            pedal_offset = pedals[object_id]

            if pedal_offset is None:
                # The nearby transferred footrest defines this footwell. Leave Move X
                # unset so the whole assembly uses the normal shared Auto displacement.
                item["reason"] = (
                    f"{item['reason']}; preserves pedal-to-footrest spacing"
                )
            else:
                item["offset"] = pedal_offset
                item["reason"] = (
                    f"{item['reason']}; "
                    "twice the pedal assembly's mean lateral position"
                )

            continue
        at_wheel = object_id in wheel_station
        # 2026-11-30: Multiple fitted poses share a single saved mesh setting.
        # A representative wheel position cannot establish one fixed distance.
        if (at_wheel and configs_by_mesh and len(configs_by_mesh.get(object_id, ())) > 1
                and object_id in context.variant_dependent_meshes):
            item["wheel_station_auto"] = True
            continue
        offset = _move_offset(context, evidence, object_id, moving, center_x, side, delta, wheel_station=at_wheel)
        if offset is None:
            if at_wheel:
                item["wheel_station_auto"] = True
            continue
        if offset == 0:
            item["mode"] = core.MODE_SKIP
            item["reason"] = f"{item['reason']}; already at its target position"
            continue
        item["offset"] = offset
        item["reason"] = f"{item['reason']}; lands at its mirrored position"


def _add_texture_rows(
    recommendations: list[dict[str, object]],
    text_by_id: dict[str, str],
    *, target_ids=None,
) -> None:
    """Turn on Texture Fix where a reflected mesh carries legible marks.

    Only a reflecting mode reverses a texture, so a Move never wants this --
    the parts table refuses it there for the same reason. Within the
    reflecting rows the question is whether anyone would read what is on the
    surface: switch legends, gauge faces, a gear pattern, a warning label. A
    carpet, a headliner or a shifter housing reflects just as happily with
    its texture untouched.
    """
    reflecting = {core.MODE_MIRROR, core.MODE_MIRROR_STRUCTURAL}
    seen: set[str] = set()
    rows: list[dict[str, object]] = []
    for item in recommendations:
        if item.get("mode") not in reflecting:
            continue
        # Two families qualify whatever they are called, because the ladder
        # has already established what they are and the name table has not:
        # a door card, whose window switches are legible marks by definition,
        # and a column stalk, which carries the wiper and indicator symbols.
        # Both are routinely spelt in ways no name table would catch -- the
        # R8 and the Lexus write "r8_door_L" and "lc500_door_L" for the card,
        # and the R8 writes "r8_signal" for the stalk.
        marked = str(item.get("marks") or "")
        for key in ("object_id", "source_id"):
            object_id = str(item.get(key) or "")
            if not object_id or object_id in seen:
                continue
            if target_ids is not None and object_id not in target_ids:
                continue
            text = text_by_id.get(object_id, object_id.lower())
            if not marked and not recommendation_matches(text, TEXTURE_GLYPH_PATTERNS):
                continue
            seen.add(object_id)
            rows.append({
                "kind": "texture",
                "object_id": object_id,
                "source_id": "",
                "mode": item["mode"],
                "reason": marked or "reflected surface carries legible marks",
                "confidence": "med",
                "equivalent": False,
                "pair_kind": "",
                "texture": True,
            })
    recommendations.extend(rows)


def _delta_for_reference(
    context: core.VehicleContext,
    reference: str,
    center_x: float,
) -> float:
    """How far the conversion will move the driver's station.

    The same number ``auto_delta_magnitude`` produces once the steering
    reference is set -- twice the wheel's offset from the centreline -- but
    measured from the reference this pass just chose rather than from the
    conversion, which has not been told about it yet. Asking the conversion
    here would read whatever reference a previous session left, or nothing at
    all on a fresh project, and every Move X below is judged against it.
    """
    center = mesh_center(context, reference) if reference else None
    if center is None:
        return 0.0
    return abs(center[0] - center_x) * 2.0


def _add_steering_row(
    reference: str,
    recommendations: list[dict[str, object]],
) -> None:
    if not reference:
        return
    recommendations.append({
        "kind": "steering",
        "object_id": reference,
        "source_id": "",
        "mode": core.MODE_TRANSLATE,
        "reason": "widest mesh on the steering channel: the wheel rim",
        "confidence": "high",
        "equivalent": False,
        "pair_kind": "",
        "steering": True,
    })


def _add_trigger_rows(
    recommendations: list[dict[str, object]],
    trigger_boxes: list[dict[str, object]],
    volume: tuple[float, float] | None,
    wheel_y: float | None,
    context=None,
    available=(),
) -> None:
    """2026-09-10: Follow a nearby mesh surface, retaining cabin fallbacks.

    A trigger is a clickable volume, so it ends up wherever the surface it
    sits on ends up. Four kinds, in order:

    * A door's boxes stay put whatever else happens. The door itself is not
      converted, so its exterior handle and its interior release both stay on
      it -- and a twinned pair (door_L and door_R both authored) already has a
      box on each side.
    * Head-lining furniture -- sun visors, sunroof, ceiling and interior
      lamps, a rear table -- spans the cabin symmetrically and stays.
    * A box named for a body panel is on that panel when it *is* out there,
      and is the interior release for it when it is inside the cabin. The
      Lexus authors both under the name "trunk": one on the boot lid at
      y=2.45 and one by the driver's knee at y=-0.15. Position separates them;
      the name cannot.
    * What is left is a cabin control, and reflects with the fascia it is set
      into. Every one of them, including the release levers down by the sill
      at x=0.7 and the switches in the middle of the dash.

    Filled triangles now identify separate switches where their fascia has
    nearer vertices. The mesh recommendation supplies the mode and Move X;
    omitting an identical reflected mesh still carries its clickable controls.
    Without an identified transforming host, retain the cabin/panel rule.
    Game placement: sections/events.lua, processTriggers, consumes the
    reference triad, baseTranslation and translationOffset.
    """
    hosts = trigger_hosts(context, available, trigger_boxes) if context is not None else {}
    mesh_rows = {}
    slot_swapped = set()
    for row in recommendations:
        # 2026-09-13: Equivalent seats move through slot occupancy, so their
        # absence from the per-mesh transform rows is not an implicit Skip.
        if row.get("kind") == "equivalent":
            slot_swapped.update(str(row[key]) for key in ("object_id", "source_id") if row.get(key))
        if row.get("kind") in {"single", "pair"}:
            mesh_rows[str(row["object_id"])] = row
            if row.get("source_id"):
                mesh_rows[str(row["source_id"])] = row
    for index, box in enumerate(trigger_boxes):
        if box.get("twinned"):
            continue
        at = box.get("at") or box.get("centre")
        if not at or len(at) != 3:
            continue
        lowered = str(box.get("trigger") or "").lower()
        if recommendation_matches(lowered, _TRIGGER_FIXED_PATTERNS):
            continue
        host = hosts.get(index)
        owner = mesh_rows.get(host, {})
        # 2026-09-13: A geometric host in the recommendation scope with no
        # transform row is an implicit Skip, just like the mesh itself. An
        # unidentified/out-of-scope host still uses the cabin fallback.
        # A handed door-card control crosses sides with its swapped artwork;
        # ordinary door handles were excluded by the fixed-trigger gate above.
        fallback = core.MODE_SKIP if host in available and host not in slot_swapped else core.MODE_MIRROR
        mode = str(owner.get("trigger_mode", owner.get("mode", fallback)))
        if mode == core.MODE_MIRROR_STRUCTURAL:
            mode = core.MODE_MIRROR
        if mode == core.MODE_TRANSLATE and owner.get("offset") == 0:
            mode = core.MODE_SKIP
        inside = _trigger_in_cabin(at, volume, wheel_y)
        if recommendation_matches(lowered, _TRIGGER_PANEL_PATTERNS) and not inside:
            continue
        # 2026-09-14: Interior hood releases cross sides even when their large
        # host shell stays put; the clickable release is itself handed.
        hood_release = bool(inside and host and recommendation_matches(lowered, (r"^hood|^bonnet",))
                            and recommendation_matches(recommendation_text(context, host),
                                                       (r"interior|dashboard|(?:^|_)dash(?:_|$)",)))
        if hood_release:
            mode = core.MODE_MIRROR
        recommendations.append({
            "kind": "trigger",
            "object_id": str(box.get("label") or box.get("trigger") or ""),
            "source_id": "",
            "mode": mode,
            "reason": (f"interior hood release on {host}; crosses sides independently" if hood_release else
                       f"follows the surface of {host}" if host else "cabin control; follows the fascia"),
            "confidence": "med",
            "equivalent": False,
            "pair_kind": "",
            "trigger_key": box.get("key"),
            "host_id": host,
            "offset": owner.get("offset") if mode == core.MODE_TRANSLATE else None,
        })


def _trigger_in_cabin(
    at,
    volume: tuple[float, float] | None,
    wheel_y: float | None,
) -> bool:
    """Whether a trigger box sits inside the passenger compartment.

    The front edge is the cabin volume the meshes already use; the back edge
    is a car's length of rear seat behind the wheel, which is enough to hold
    a rear bench and short of any boot lid.
    """
    if volume is None or wheel_y is None:
        return True
    return volume[0] <= float(at[1]) <= wheel_y + CABIN_REAR_REACH


# Boxes that stay where they are however the cabin converts. A door is not
# converted, so nothing on it moves -- interior release included. Head-lining
# furniture spans the cabin symmetrically.
_TRIGGER_FIXED_PATTERNS = (
    r"^door",
    r"^sunroof|sunvisor|^visor",
    r"cellinglight|ceilinglight|int_lights|domelight|^table",
)

# Boxes named for a body panel. On the panel when they are out at it; the
# interior release for it when they are inside the cabin.
_TRIGGER_PANEL_PATTERNS = (
    r"^hood|^bonnet",
    r"^trunk|^tailgate|^boot",
    r"latch|catch|^chargingcap|^fuelcap|^gascap",
)
