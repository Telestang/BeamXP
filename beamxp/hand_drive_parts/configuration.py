"""Implementation slice extracted from ``beamng_hand_drive_core``.

Original source lines 3209-3520. Import the public orchestration module
``beamng_hand_drive_core`` rather than this implementation module directly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from beamxp.core.constants import (
    ACTION_OPPOSITE,
    ACTION_SKIP,
    ACTION_TO_LHD,
    ACTION_TO_RHD,
    APP_DIR,
    APP_SETTINGS_PATH,
    BUILD_BOTH,
    BUILD_CHOICES,
    BUILD_CONVERTED,
    BUILD_OFF,
    BUILD_ORIGINAL,
    HAND_AUTO,
    HAND_CHOICES,
    HAND_LHD,
    HAND_RHD,
    HAND_UNKNOWN,
    MODE_CHOICES,
    MODE_FOLLOW,
    MODE_MIRROR,
    MODE_MIRROR_STRUCTURAL,
    MODE_SKIP,
    MODE_TRANSLATE,
    NS,
    NUMBER_RE,
    PART_TEXTURE_CORRECTION_KEY,
    PREVIEW_FAR_LIMIT,
    PROJECTS_DIR,
    SOURCE_ROOT_DIR,
    STEERING_NAME_EXCLUDES,
    THIS_DIR,
    TOOL_VERSION,
    USER_DATA_DIR,
    WORKSPACE_DIR,
    default_beamng_mods_dir,
    default_user_data_dir,
)
from beamxp.core.files import (
    atomic_write_text_file,
    beamng_game_common_zips,
    clean_dir,
    common_zip_candidates,
    direct_vehicle_files,
    fs_path,
    list_vehicle_files,
    load_jbeam_texts,
    make_zip,
    project_dir_for,
    read_json_file,
    safe_id,
    safe_project_segment,
    vehicle_ids_in_zip,
    vehicle_prefix,
    write_bytes_file,
    write_text_file,
    write_xml_tree,
    zip_member_path,
)
from beamxp.core.models import (
    BakedMeshSpec,
    BuildResult,
    MeshPlacement,
    ResolvedMeshPosition,
    SharedBakeContext,
    SlotDef,
    VariantInfo,
    VehicleContext,
)
from beamxp.core.portable_paths import (
    map_paths as map_asset_paths,
    portable_path as portable_asset_path,
    resolved_path as resolved_asset_path,
    shareable_path,
)
from beamxp.jbeam_structure_tolerance import DEFAULT_TOLERANCE_PERCENT
from beamxp.plates import generator as plate_generator


from beamxp.exhaust.settings import normalized as normalized_exhaust_reroute

# The conversion.json layout this build writes. Absent means 1: every mesh and
# every trim spelt out in full, with the plate designs embedded. 2 records only
# what differs from the defaults and keeps the plate designs in plates.json
# beside it. A format-1 file still loads -- the merge below rebuilds the
# defaults either way, so a sparse file and a dense one describe the same
# conversion, and format 1 is simply the dense spelling of it.
CONVERSION_FORMAT = 2

# The keys a saved mesh setting may carry. Anything else in a save -- an old
# build's "textureFlip", say -- is dropped on load and never written back.
PART_SETTING_KEYS = (
    "mode",
    "islands",
    "islandDefault",
    "mirrorSource",
    "translateOffset",
    "translateOffsetY",
    "translateOffsetZ",
    "steeringRef",
    "includeChildren",
    PART_TEXTURE_CORRECTION_KEY,
    "propOriginRepair",
    "viewerVisible",
    "viewerSolo",
)

# Same for a trim. "plate" is listed because a format-1 save carries the
# design inline; format 2 writes it to plates.json instead, and the loader
# takes whichever is there.
VARIANT_SETTING_KEYS = (
    "selected",
    "build",
    "sourceHandOverride",
    "plate",
    "frontPlate",
    "rearPlate",
    "registration",
)


def default_part_setting(object_id: str, obj: object | None = None) -> dict[str, object]:
    return {
        "mode": MODE_SKIP,
        "mirrorSource": None,
        "translateOffset": None,
        "translateOffsetY": None,
        "translateOffsetZ": None,
        "steeringRef": is_default_steering_ref(object_id, obj) if obj is not None else False,
        "includeChildren": False,
        PART_TEXTURE_CORRECTION_KEY: False,
        "propOriginRepair": False,
        "viewerVisible": True,
        "viewerSolo": False,
    }


def default_part_settings(context: VehicleContext) -> dict[str, dict[str, object]]:
    settings: dict[str, dict[str, object]] = {}
    for object_id, obj in sorted(context.objects.items()):
        settings[object_id] = default_part_setting(object_id, obj)
    # Vehicles often index several confident candidates (steering wheel
    # variants, columns, ...); auto-detect must flag only the best one.
    keep_single_steering_ref(context, settings)
    return settings


def normalized_slot_pairs(
    value: object,
    known_slots: set[str] | None = None,
) -> list[dict[str, object]]:
    """Clean a saved ``slotPairs`` list.

    Pairs are keyed by slot type because that is what the user sees and what
    survives a vehicle update; slot paths differ per trim. A slot may appear in
    only one pair -- pairing is a bijection between the two sides of the car,
    so a second pair naming an already-paired slot is dropped rather than
    silently overriding the first.
    """
    if not isinstance(value, (list, tuple)):
        return []
    pairs: list[dict[str, object]] = []
    claimed: set[str] = set()
    for entry in value:
        if not isinstance(entry, dict):
            continue
        slot_a = str(entry.get("a") or "")
        slot_b = str(entry.get("b") or "")
        if not slot_a or not slot_b or slot_a == slot_b:
            continue
        if known_slots is not None and not {slot_a, slot_b} <= known_slots:
            continue
        if slot_a in claimed or slot_b in claimed:
            continue
        claimed.update((slot_a, slot_b))
        # Ordered so the same pairing always serialises identically.
        first, second = sorted((slot_a, slot_b))
        pairs.append({"a": first, "b": second, "enabled": bool(entry.get("enabled", True))})
    pairs.sort(key=lambda pair: (str(pair["a"]), str(pair["b"])))
    return pairs


def normalized_side_pairs(
    value: object,
    *,
    known_parts: set[str] | None = None,
) -> list[dict[str, object]]:
    """Clean saved explicit side-pair records.

    These records are the user-facing intent: this left-side part is the
    equivalent of this right-side part. Authored RHD/LHD source substitution is
    handled by per-part Replace Source settings, not by this equivalence table.
    """
    if not isinstance(value, (list, tuple)):
        return []
    def base_part_id(ref: str) -> str:
        return ref.split("@@", 1)[0]

    pairs: list[dict[str, object]] = []
    claimed: set[tuple[str, str]] = set()
    for entry in value:
        if not isinstance(entry, dict):
            continue
        left = str(entry.get("left") or "")
        right = str(entry.get("right") or "")
        if not left or not right or left == right:
            continue
        if not bool(entry.get("enabled", True)):
            continue
        kind = str(entry.get("kind") or "part").lower()
        named_parts = {base_part_id(left)}
        if kind == "seat_slot":
            if not left.partition("@@")[2].startswith("/") or not right.startswith("slot:") or not right[5:]:
                continue
        else:
            named_parts.add(base_part_id(right))
        if known_parts is not None and not named_parts <= known_parts:
            continue
        key = tuple(sorted((left, right)))
        if key in claimed:
            continue
        claimed.add(key)
        if kind not in {"seat", "seat_slot", "mirror", "door", "part"}:
            kind = "part"
        pair = {
            "left": left,
            "right": right,
            "kind": kind,
        }
        pairs.append(pair)
    pairs.sort(key=lambda pair: (str(pair["kind"]), str(pair["left"]), str(pair["right"])))
    return pairs


def set_side_pair(
    conversion: dict[str, object],
    left: str,
    right: str,
    *,
    kind: str = "part",
) -> None:
    """Add or replace one explicit side-pair record."""
    left = left.strip()
    right = right.strip()
    if not left or not right or left == right:
        return
    pairs = [
        pair
        for pair in normalized_side_pairs(conversion.get("sidePairs"))
        if left not in {pair["left"], pair["right"]}
        and (kind == "seat_slot" or right not in {pair["left"], pair["right"]})
    ]
    entry: dict[str, object] = {
        "left": left,
        "right": right,
        "kind": kind,
    }
    pairs.append(entry)
    conversion["sidePairs"] = normalized_side_pairs(pairs)


def clear_side_pairs(conversion: dict[str, object]) -> None:
    conversion["sidePairs"] = []


# A trigger box is placed by three jbeam nodes plus an offset in the frame
# they build, so what it ends up attached to is a question the automatic
# attribution can only guess at -- and on the scintilla it guesses nothing at
# all for six of sixteen boxes. These records let the user answer directly.
#
# The key is the box's authored position, not the part it is declared in.
# That is what makes the records trim-proof: the same switch declared in a
# road dash and a race dash is one row when both author it at the same place,
# and two rows -- "headlights #1", "headlights #2" -- when they do not. Either
# way the answer travels with the box rather than with a trim's part list.
TRIGGER_POSITION_PLACES = 3  # a millimetre; finer than any authored offset
TRIGGER_MODES = (MODE_SKIP, MODE_TRANSLATE, MODE_MIRROR, MODE_FOLLOW)
# The trigger transforms that actually move the box, and so have a Move X to
# take. Skip is deliberately absent: it is the mode for leaving a box alone.
TRIGGER_OFFSET_MODES = frozenset({MODE_TRANSLATE, MODE_MIRROR})


def trigger_position_key(
    trigger_id: object,
    position: object,
) -> tuple[str, tuple[float, float, float]] | None:
    """(trigger id, position rounded to the millimetre), or None if unusable."""
    name = str(trigger_id or "")
    if not name or not isinstance(position, (list, tuple)) or len(position) != 3:
        return None
    try:
        rounded = tuple(round(float(value), TRIGGER_POSITION_PLACES) for value in position)
    except (TypeError, ValueError):
        return None
    return name, rounded


def trigger_offset_value(value: object, *, allow_zero: bool = False) -> float | None:
    """A per-box Move X override, or None for "use the global delta".

    Signed, exactly like a part's ``translateOffset``: positive travels the way
    the trim converts, negative walks the box back the other way.

    2026-11-05: Zero retains its legacy meaning of absent unless the caller
    explicitly permits it for X on a record with a Y/Z correction. That vector
    moves the box without moving it laterally, so Skip cannot represent it.
    """
    if value in (None, ""):
        return None
    try:
        offset = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(offset) or (offset == 0 and not allow_zero):
        return None
    return offset


def normalized_trigger_modes(value: object) -> list[dict[str, object]]:
    """Clean saved per-trigger transform records, last entry per key winning."""
    if not isinstance(value, (list, tuple)):
        return []
    by_key: dict[tuple[str, tuple[float, float, float]], dict[str, object]] = {}
    for entry in value:
        if not isinstance(entry, dict):
            continue
        key = trigger_position_key(entry.get("id"), entry.get("at"))
        if key is None:
            continue
        mode = str(entry.get("mode") or MODE_SKIP)
        if mode not in TRIGGER_MODES:
            continue
        record: dict[str, object] = {"id": key[0], "at": list(key[1]), "mode": mode}
        # 2026-11-18: Keep the attachment through mode changes and project import.
        if isinstance(entry.get("host"), str) and entry["host"]:
            record["host"] = entry["host"]
        # The Move X is kept whatever the transform, exactly as a mesh keeps
        # its translateOffset: flipping a box to Skip to see what it looks like
        # without it, and back, must not silently cost the distance that was
        # dialled in. Only TRIGGER_OFFSET_MODES ever read the number, so one
        # parked on a Skip row does nothing until that row can use it again.
        for axis in ("Y", "Z"):
            extra = trigger_offset_value(entry.get("offset" + axis))
            if extra is not None:
                record["offset" + axis] = extra
        # 2026-11-05: generation.trigger_modes_for_part and preview_trigger_boxes
        # use the global delta only when X is absent. Preserve an explicit zero
        # when the other axes move; removing both extras restores legacy cleanup.
        offset = trigger_offset_value(entry.get("offset"), allow_zero=any(field in record for field in ("offsetY", "offsetZ")))
        if offset is not None:
            record["offset"] = offset
        by_key[key] = record
    return [by_key[key] for key in sorted(by_key)]


def trigger_mode_map(
    conversion: dict[str, object],
) -> dict[tuple[str, tuple[float, float, float]], str]:
    """(trigger id, authored position) -> the transform the user chose.

    An absent key has no answer from the user, which is what the resolver
    reads as "use the automatic attribution".
    """
    return {
        trigger_position_key(entry["id"], entry["at"]): str(entry["mode"])
        for entry in normalized_trigger_modes(conversion.get("triggers"))
    }


def trigger_offset_map(
    conversion: dict[str, object],
    axis: str = "X",
) -> dict[tuple[str, tuple[float, float, float]], float]:
    """(trigger id, authored position) -> the Move X the user typed for it.

    An absent key means the box travels the shared conversion delta.

    A box parked on Skip keeps its number here so it is still there when the
    box goes back to a transform that moves it. Nothing reads it meanwhile:
    the resolver only consults this map on the Move and Mirror branches.
    """
    offsets: dict[tuple[str, tuple[float, float, float]], float] = {}
    for entry in normalized_trigger_modes(conversion.get("triggers")):
        offset = trigger_offset_value(
            entry.get("offset" if axis == "X" else "offset" + axis),
            allow_zero=axis == "X" and any(field in entry for field in ("offsetY", "offsetZ")),
        )
        key = trigger_position_key(entry["id"], entry["at"])
        if offset is not None and key is not None:
            offsets[key] = offset
    return offsets


def set_trigger_mode(
    conversion: dict[str, object],
    trigger_id: str,
    position: object,
    mode: str,
    *, host: str | None = None,
) -> None:
    """Record the transform for the box of this id at this position.

    A Move X already typed for this box survives every change of transform,
    including a round trip through Skip.
    """
    key = trigger_position_key(trigger_id, position)
    if key is None or mode not in TRIGGER_MODES:
        return
    existing = {
        trigger_position_key(entry["id"], entry["at"]): entry
        for entry in normalized_trigger_modes(conversion.get("triggers"))
    }
    records = [entry for entry_key, entry in existing.items() if entry_key != key]
    record: dict[str, object] = {"id": key[0], "at": list(key[1]), "mode": mode}
    previous = existing.get(key)
    if previous is not None:
        if previous.get("host"):
            record["host"] = previous["host"]
        for field in ("offset", "offsetY", "offsetZ"):
            if previous.get(field) is not None:
                record[field] = previous[field]
    if host:
        record["host"] = host
    records.append(record)
    conversion["triggers"] = normalized_trigger_modes(records)


def set_trigger_offset(
    conversion: dict[str, object],
    trigger_id: str,
    position: object,
    offset: object,
    axis: str = "X",
) -> None:
    """Set (or clear, with None/blank) one box's Move X override.

    A box with no transform record has nothing to override -- the Triggers
    table only offers the column on a row already set to Move -- so this does
    nothing rather than inventing a mode the user did not choose.
    """
    key = trigger_position_key(trigger_id, position)
    if key is None:
        return
    records = normalized_trigger_modes(conversion.get("triggers"))
    for entry in records:
        if trigger_position_key(entry["id"], entry["at"]) != key:
            continue
        cleaned = trigger_offset_value(offset, allow_zero=axis == "X" and any(field in entry for field in ("offsetY", "offsetZ")))
        field = "offset" if axis == "X" else "offset" + axis
        if cleaned is None:
            entry.pop(field, None)
        else:
            entry[field] = cleaned
        conversion["triggers"] = normalized_trigger_modes(records)
        return


def clear_trigger_mode(conversion: dict[str, object], trigger_id: str, position: object) -> None:
    """Drop one record, handing that box back to the automatic attribution."""
    key = trigger_position_key(trigger_id, position)
    conversion["triggers"] = [
        entry
        for entry in normalized_trigger_modes(conversion.get("triggers"))
        if key is None or trigger_position_key(entry["id"], entry["at"]) != key
    ]


def clear_trigger_modes(conversion: dict[str, object]) -> None:
    conversion["triggers"] = []


def default_variant_settings(context: VehicleContext) -> dict[str, dict[str, object]]:
    return {
        name: {
            "selected": False,
            "build": BUILD_OFF,
            "sourceHandOverride": HAND_AUTO,
            "frontPlate": plate_generator.PLATE_PART_AUTO,
            "rearPlate": plate_generator.PLATE_PART_AUTO,
            "registration": "",
        }
        for name in sorted(context.variants)
    }


def variant_build_mode(settings: object) -> str:
    """Return the output mode for one source trim.

    ``selected`` is retained as a compatibility mirror for pre-XP projects;
    old saves therefore migrate to Converted/Off without changing behaviour.
    """
    if not isinstance(settings, dict):
        return BUILD_OFF
    mode = str(settings.get("build") or "").lower()
    if mode in BUILD_CHOICES:
        return mode
    return BUILD_CONVERTED if settings.get("selected") else BUILD_OFF


def set_variant_build_mode(settings: dict[str, object], mode: str) -> None:
    normalized = mode if mode in BUILD_CHOICES else BUILD_OFF
    settings["build"] = normalized
    settings["selected"] = normalized != BUILD_OFF


# Kept here rather than imported from the texture tooling: that package pulls
# in the heavy imaging stack, and the config layer must load without it.
BC7_QUALITY_TIERS = ("basic", "fast", "veryfast")
DEFAULT_BC7_QUALITY = "basic"

TEXTURE_QUALITY_LABELS = {
    "basic": "Basic - best quality (slowest)",
    "fast": "Fast - a little softer, about half the encode time",
    "veryfast": "Very fast - softer again, for quick test builds",
}


def normalized_texture_quality(value: object) -> str:
    """2026-11-14: All conversions use Basic; ignore legacy speed tiers."""
    return DEFAULT_BC7_QUALITY


def texture_quality_setting(conversion: dict[str, object]) -> str:
    return normalized_texture_quality(conversion.get("textureQuality"))


def normalized_symmetry_tolerance_percent(value: object) -> float:
    from beamxp.jbeam_structure_tolerance import normalized_symmetry_tolerance_percent as normalize
    return normalize(value)


def jbeam_fixes_enabled(conversion: dict[str, object]) -> bool:
    from beamxp.jbeam_structure_tolerance import jbeam_fixes_enabled as enabled
    return enabled(conversion)


def normalized_symmetry_tolerance_mm(value: object) -> float:
    """A saved existing-support tolerance in millimetres; 0 means exact.

    2026-10-25: the JBeam structure pass accepts an existing symmetric node
    group as support for a reflected mesh only when every bound node has a
    mirror image. Cabs are not authored perfectly symmetric (the Percheron's
    c21ll/c21rr sit 28 mm off), so the user chooses how far is still a mirror.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    value = float(value)
    return value if math.isfinite(value) and value > 0.0 else 0.0


def _conversion_global_defaults() -> dict[str, object]:
    # 2026-11-14: One source for in-memory defaults and omissions in sparse saves.
    return {
        "slotPairs": [],
        "sidePairs": [],
        "triggers": [],
        "plate": plate_generator.default_plate_binding(),
        "defaultRegistration": "",
        "textureQuality": DEFAULT_BC7_QUALITY,
        "rearWindowSticker": False,
        "fixJbeamStructures": True,
        "exhaustReroute": normalized_exhaust_reroute(None),
        "structureSymmetryTolerancePercent": DEFAULT_TOLERANCE_PERCENT,
    }


def base_conversion_config(context: VehicleContext) -> dict[str, object]:
    parts = default_part_settings(context)
    return {
        **_conversion_global_defaults(),
        "toolVersion": TOOL_VERSION,
        "source": source_summary(context),
        "variants": default_variant_settings(context),
        "parts": parts,
        "delta": {
            "manual": False,
            "magnitude": None,
            "steeringRefs": [
                object_id
                for object_id, part in parts.items()
                if part.get("steeringRef")
            ],
        },
    }


def conversion_path(context: VehicleContext) -> Path:
    return context.project_dir / "conversion.json"


def plates_path(context: VehicleContext) -> Path:
    """Where a project's licence-plate designs live, from format 2 on.

    Separate from conversion.json for two reasons. A design references fonts
    and artwork by absolute path, which is machine-specific and carries the
    user's name in it, so keeping it out is what lets the conversion travel.
    And a design is the part most likely to disagree between builds -- new
    fields, new plate formats -- so a conversion that no longer understands a
    design can still be read.
    """
    return context.project_dir / "plates.json"


def source_summary(context: VehicleContext) -> dict[str, object]:
    """What a conversion records about the vehicle it was authored against.

    The zip's own name and the vehicle id, and nothing else. This used to
    carry the absolute path to the zip -- which named the user's home
    directory, and was read by nothing -- along with copies of the vehicle's
    DAE and trim lists, which describe the vehicle rather than the conversion
    and are equally unread. All three shipped inside every built mod.
    """
    return {
        "fileName": context.source_zip.name,
        "vehicleId": context.vehicle_id,
    }


def plate_document(conversion: dict[str, object]) -> dict[str, object]:
    """The plate designs from an in-memory conversion, ready to write.

    A binding that matches the default is left out: the loader rebuilds it,
    and writing forty identical blocks was most of what made a saved trim
    list long.
    """
    default_general = plate_generator.normalized_plate_binding(None)
    default_variant = plate_generator.normalized_plate_binding(None, variant=True)

    document: dict[str, object] = {"configFormat": CONVERSION_FORMAT}
    general = plate_generator.normalized_plate_binding(conversion.get("plate"))
    if general != default_general:
        document["plate"] = map_asset_paths(general, portable_asset_path)

    variants: dict[str, object] = {}
    saved_variants = conversion.get("variants", {})
    if isinstance(saved_variants, dict):
        for name, settings in sorted(saved_variants.items()):
            if not isinstance(settings, dict):
                continue
            binding = plate_generator.normalized_plate_binding(
                settings.get("plate"), variant=True
            )
            if binding != default_variant:
                variants[name] = map_asset_paths(binding, portable_asset_path)
    if variants:
        document["variants"] = variants
    return document


def apply_plate_document(
    conversion: dict[str, object],
    document: dict[str, object],
) -> dict[str, object]:
    """Put a plates.json back onto an in-memory conversion.

    The rest of the tool reads ``conversion["plate"]`` and each trim's
    ``["plate"]``, so the split is a matter of what reaches the disk and
    nothing else has to know about it.
    """
    expanded = map_asset_paths(document, resolved_asset_path)
    conversion["plate"] = plate_generator.normalized_plate_binding(expanded.get("plate"))
    saved = expanded.get("variants", {})
    saved = saved if isinstance(saved, dict) else {}
    variants = conversion.get("variants", {})
    if isinstance(variants, dict):
        for name, settings in variants.items():
            if isinstance(settings, dict):
                settings["plate"] = plate_generator.normalized_plate_binding(
                    saved.get(name), variant=True
                )
    return conversion


def sparse_part_settings(
    context: VehicleContext,
    conversion: dict[str, object],
) -> dict[str, dict[str, object]]:
    """Only the meshes whose settings differ from the ones load rebuilds.

    Skip is the default for every mesh, and on a real vehicle nine in ten of
    them keep it, so spelling each one out made a saved project ten to twenty
    times larger than the decisions in it. The baseline is the whole default
    map rather than one mesh's defaults, because the steering reference's
    default is worked out across the vehicle.
    """
    baseline = default_part_settings(context)
    saved = conversion.get("parts", {})
    if not isinstance(saved, dict):
        return {}
    out: dict[str, dict[str, object]] = {}
    for object_id, settings in sorted(saved.items()):
        if not isinstance(settings, dict):
            continue
        default = baseline.get(object_id)
        if default is None:
            continue  # a mesh this vehicle no longer indexes
        changed = {
            key: settings[key]
            for key in PART_SETTING_KEYS
            if key in settings and settings[key] != default.get(key)
        }
        if changed:
            out[object_id] = changed
    return out


def sparse_variant_settings(
    context: VehicleContext,
    conversion: dict[str, object],
) -> dict[str, dict[str, object]]:
    """Only the trims whose settings differ from the ones load rebuilds.

    "plate" is never written here -- it goes to plates.json -- and "selected"
    travels with "build" even when only one of them changed, because they are
    two spellings of one answer and an older build reads the other one.
    """
    baseline = default_variant_settings(context)
    saved = conversion.get("variants", {})
    if not isinstance(saved, dict):
        return {}
    out: dict[str, dict[str, object]] = {}
    for name, settings in sorted(saved.items()):
        if not isinstance(settings, dict):
            continue
        default = baseline.get(name)
        if default is None:
            continue
        changed = {
            key: settings[key]
            for key in VARIANT_SETTING_KEYS
            if key != "plate" and key in settings and settings[key] != default.get(key)
        }
        if changed and ("build" in changed or "selected" in changed):
            changed["build"] = variant_build_mode(settings)
            changed["selected"] = changed["build"] != BUILD_OFF
        if changed:
            out[name] = changed
    return out


def load_or_create_conversion(context: VehicleContext, *, cancel_check=None) -> tuple[dict[str, object], bool]:
    path = conversion_path(context)
    if path.exists():
        data = read_json_file(path)
        source = data.get("source", {})
        if not isinstance(source, dict) or source.get("vehicleId") in {None, context.vehicle_id}:
            merged = merge_with_current_inventory(context, data, cancel_check=cancel_check)
            # plates.json is authoritative where it exists. Where it does not,
            # the merge above has already taken the designs a format-1 save
            # embedded, and the next save moves them out.
            document = read_plate_document(context)
            if document is not None:
                apply_plate_document(merged, document)
            plate_generator.migrate_custom_plate_sets(merged, context.vehicle_id)
            return merged, True
    return base_conversion_config(context), False


def read_plate_document(context: VehicleContext) -> dict[str, object] | None:
    """The project's plates.json, or None when it has none or it is unusable.

    Unreadable is treated the same as absent on purpose: a design that cannot
    be parsed must not stop the conversion opening, which is the whole reason
    the designs live in their own file.
    """
    path = plates_path(context)
    if not path.exists():
        return None
    try:
        return read_json_file(path)
    except Exception:
        return None


def _legacy_trigger_replacements(context, saved_keys, check):
    from beamxp.core.cache import context_fingerprint_hash
    from beamxp.core.work_cache import WorkCache
    from beamxp.optional_preview_cache import record_key

    # 2026-11-30: Placement depends on the vehicle and selected trim trees.
    # Modes, offsets and Follow hosts can change independently of these keys.
    check()
    cache = None
    project = getattr(context, "project_dir", None)
    if project and context.source_zip.is_file():
        cache = WorkCache(Path(project) / "prepared" / "trigger_migration", max_bytes=2 * 1024**2)
        cache_key = record_key(1, context_fingerprint_hash(context.source_zip), context.vehicle_id,
                               sorted((k, v.pc_path) for k, v in context.variants.items()), sorted(saved_keys))
        cached = cache.load(cache_key)
        if isinstance(cached, dict):
            return cached
    legacy_by_part = {}
    valid_keys: set[tuple] = set()
    replacements: dict[tuple, set[tuple]] = {}
    complete = True
    for config_name in context.variants:
        check()
        # 2026-11-30: Keep the caller's warm trims. The migration can visit
        # over a thousand others before the user sees a single preview.
        transient = [c for c in (context.selected_parts_cache, context.selected_node_positions_cache)
                     if config_name not in c]
        try:
            selected = selected_parts_for_config(context, config_name)
            nodes = selected_node_positions_for_config(context, config_name)
        except Exception:
            complete = False
            continue
        finally:
            for c in transient:
                c.pop(config_name, None)
        for part_id in selected.get("parts", ()):
            if part_id not in legacy_by_part:
                found = part_body_for_context(context, str(part_id))
                if found is not None and next(iter_trigger_rows(found[0]), None) is not None:
                    legacy_by_part[part_id] = found[0], authored_trigger_positions(found[0], context.node_positions)
                else:
                    legacy_by_part[part_id] = None
            entry = legacy_by_part[part_id]
            if entry is None:
                continue
            body, legacy = entry
            for trigger_id, position in authored_trigger_positions(body, nodes).items():
                key = trigger_position_key(trigger_id, position)
                valid_keys.add(key)
                old_key = trigger_position_key(trigger_id, legacy.get(trigger_id))
                if old_key in saved_keys and old_key != key:
                    replacements.setdefault(old_key, set()).add(key)
        if saved_keys <= valid_keys:
            break
    check()
    replacements = {key: targets for key, targets in replacements.items() if key not in valid_keys}
    if cache is not None and complete:
        cache.store(cache_key, replacements)
    return replacements


def _migrated_trigger_modes(context: VehicleContext, value: object, cancel_check=None) -> list[dict[str, object]]:
    """2026-09-09: Carry obsolete archive-wide trigger keys to resolved trim keys."""
    records = normalized_trigger_modes(value)
    if not records:
        return records
    by_key = {trigger_position_key(row["id"], row["at"]): row for row in records}
    replacements = _legacy_trigger_replacements(context, by_key.keys(), cancel_check or (lambda: None))
    # 2026-09-09: A key still used by a real trim is already authoritative.
    # Explicit choices at corrected positions win over migrated older choices;
    # unknown records remain intact rather than guessing from trigger names.
    migrated = dict(by_key)
    for old_key, keys in replacements.items():
        record = migrated.pop(old_key)
        for key in keys:
            migrated.setdefault(key, {**record, "at": list(key[1])})
    return normalized_trigger_modes(list(migrated.values()))


def merge_with_current_inventory(context: VehicleContext, data: dict[str, object], *, cancel_check=None) -> dict[str, object]:
    from beamxp.island_transforms import normalized_settings
    merged = base_conversion_config(context)
    old_variants = data.get("variants", {})
    if isinstance(old_variants, dict):
        for name, settings in old_variants.items():
            if name in merged["variants"] and isinstance(settings, dict):
                merged["variants"][name].update(
                    {key: settings[key] for key in VARIANT_SETTING_KEYS if key in settings}
                )
                if "build" in settings:
                    migrated_build = variant_build_mode(settings)
                elif "selected" in settings:
                    migrated_build = BUILD_CONVERTED if settings.get("selected") else BUILD_OFF
                else:
                    migrated_build = variant_build_mode(merged["variants"][name])
                set_variant_build_mode(merged["variants"][name], migrated_build)
                merged["variants"][name]["plate"] = plate_generator.normalized_plate_binding(
                    merged["variants"][name].get("plate"), variant=True
                )

    if isinstance(data.get("plate"), dict):
        merged["plate"] = plate_generator.normalized_plate_binding(data["plate"])
    merged["defaultRegistration"] = str(data.get("defaultRegistration") or "").strip()

    old_parts = data.get("parts", {})
    if isinstance(old_parts, dict):
        # The save's steering-ref choice wins over the auto-detected default:
        # clear the default flag(s) whenever the save carries a usable ref, so
        # the two can never combine into multiple refs.
        saved_has_ref = any(
            isinstance(settings, dict)
            and settings.get("steeringRef")
            and object_id in merged["parts"]
            for object_id, settings in old_parts.items()
        )
        if saved_has_ref:
            for settings in merged["parts"].values():
                settings["steeringRef"] = False
        for object_id, settings in old_parts.items():
            if object_id in merged["parts"] and isinstance(settings, dict):
                merged["parts"][object_id].update(normalized_settings(
                    {key: settings[key] for key in PART_SETTING_KEYS if key in settings}))
        # Old saves written before single-ref enforcement may carry several.
        keep_single_steering_ref(context, merged["parts"])
    # A save without any ref (older tool, different detection rules) must not
    # pin detection off forever: re-run it whenever the merge ends up empty.
    ensure_default_steering_ref(context, merged["parts"])

    from beamxp.instance_transforms import valid_settings
    overrides = valid_settings(data.get("instanceTransforms"), context.objects)
    if overrides:
        merged["instanceTransforms"] = overrides

    merged["slotPairs"] = normalized_slot_pairs(data.get("slotPairs"))
    merged["sidePairs"] = normalized_side_pairs(data.get("sidePairs"))
    merged["triggers"] = _migrated_trigger_modes(context, data.get("triggers"), cancel_check)

    merged["textureQuality"] = normalized_texture_quality(data.get("textureQuality"))
    merged["rearWindowSticker"] = data.get("rearWindowSticker") is True
    merged["fixJbeamStructures"] = jbeam_fixes_enabled(data)
    merged["exhaustReroute"] = normalized_exhaust_reroute(data.get("exhaustReroute"))
    merged["structureSymmetryTolerancePercent"] = normalized_symmetry_tolerance_percent(
        data.get("structureSymmetryTolerancePercent")
    )

    old_delta = data.get("delta", {})
    if isinstance(old_delta, dict):
        merged["delta"].update(
            {
                key: old_delta[key]
                for key in ("manual", "magnitude")
                if key in old_delta
            }
        )
    # Derived from the parts, never read back from the file, and until now
    # left holding whatever auto-detection had guessed before the save's own
    # choice was overlaid. Nothing consumed the stale value -- every caller
    # that needs the refs asks selected_steering_refs -- but a loaded
    # conversion that disagrees with itself is a trap for the next reader.
    merged["delta"]["steeringRefs"] = selected_steering_refs(merged)
    return merged


def import_matching_conversion(
    context: VehicleContext,
    current: dict[str, object],
    imported: dict[str, object],
) -> tuple[dict[str, object], dict[str, int]]:
    from beamxp.island_transforms import normalized_settings
    out = merge_with_current_inventory(context, current)
    imported_variants = imported.get("variants", {})
    imported_parts = imported.get("parts", {})
    counts = {
        "variantImported": 0,
        "variantSkipped": 0,
        "partImported": 0,
        "partSkipped": 0,
    }

    if isinstance(imported_variants, dict):
        for name, settings in imported_variants.items():
            if name in out["variants"] and isinstance(settings, dict):
                out["variants"][name].update(
                    {key: settings[key] for key in VARIANT_SETTING_KEYS if key in settings}
                )
                if "build" in settings:
                    imported_build = variant_build_mode(settings)
                elif "selected" in settings:
                    imported_build = BUILD_CONVERTED if settings.get("selected") else BUILD_OFF
                else:
                    imported_build = variant_build_mode(out["variants"][name])
                set_variant_build_mode(out["variants"][name], imported_build)
                out["variants"][name]["plate"] = plate_generator.normalized_plate_binding(
                    out["variants"][name].get("plate"), variant=True
                )
                counts["variantImported"] += 1
            else:
                counts["variantSkipped"] += 1

    if isinstance(imported_parts, dict):
        # Same single-ref rule as merge_with_current_inventory: an imported
        # steering ref replaces the current one instead of joining it.
        imported_has_ref = any(
            isinstance(settings, dict)
            and settings.get("steeringRef")
            and object_id in out["parts"]
            for object_id, settings in imported_parts.items()
        )
        if imported_has_ref:
            for settings in out["parts"].values():
                settings["steeringRef"] = False
        for object_id, settings in imported_parts.items():
            if object_id in out["parts"] and isinstance(settings, dict):
                out["parts"][object_id].update(normalized_settings(
                    {key: settings[key] for key in PART_SETTING_KEYS if key in settings}))
                counts["partImported"] += 1
            else:
                counts["partSkipped"] += 1
        keep_single_steering_ref(context, out["parts"])
    ensure_default_steering_ref(context, out["parts"])
    from beamxp.instance_transforms import valid_settings
    overrides = valid_settings(imported.get("instanceTransforms"), context.objects)
    if overrides:
        out.setdefault("instanceTransforms", {}).update(overrides)
    imported_pairs = normalized_slot_pairs(imported.get("slotPairs"))
    if imported_pairs:
        out["slotPairs"] = imported_pairs
        counts["slotPairImported"] = len(imported_pairs)
    imported_side_pairs = normalized_side_pairs(imported.get("sidePairs"))
    if imported_side_pairs:
        out["sidePairs"] = imported_side_pairs
        counts["sidePairImported"] = len(imported_side_pairs)
    imported_triggers = _migrated_trigger_modes(context, imported.get("triggers"))
    if imported_triggers:
        out["triggers"] = imported_triggers
        counts["triggerModeImported"] = len(imported_triggers)
    if isinstance(imported.get("plate"), dict):
        out["plate"] = plate_generator.normalized_plate_binding(imported["plate"])
    if "defaultRegistration" in imported:
        out["defaultRegistration"] = str(imported["defaultRegistration"] or "").strip()
    if "exhaustReroute" in imported:
        out["exhaustReroute"] = normalized_exhaust_reroute(imported["exhaustReroute"])
    if "fixJbeamStructures" in imported:
        out["fixJbeamStructures"] = imported["fixJbeamStructures"] is True
    if "structureSymmetryTolerancePercent" in imported or "structureSymmetryToleranceMm" in imported:
        out["structureSymmetryTolerancePercent"] = normalized_symmetry_tolerance_percent(
            imported.get("structureSymmetryTolerancePercent")
        )
    return out, counts


def save_conversion(context: VehicleContext, conversion: dict[str, object]) -> Path:
    context.project_dir.mkdir(parents=True, exist_ok=True)
    conversion["toolVersion"] = TOOL_VERSION
    conversion["plate"] = plate_generator.normalized_plate_binding(conversion.get("plate"))
    conversion["slotPairs"] = normalized_slot_pairs(conversion.get("slotPairs"))
    conversion["sidePairs"] = normalized_side_pairs(conversion.get("sidePairs"))
    conversion["triggers"] = normalized_trigger_modes(conversion.get("triggers"))
    conversion["fixJbeamStructures"] = jbeam_fixes_enabled(conversion)
    conversion["exhaustReroute"] = normalized_exhaust_reroute(conversion.get("exhaustReroute"))
    conversion.pop("structureSymmetryToleranceMm", None)
    conversion["structureSymmetryTolerancePercent"] = normalized_symmetry_tolerance_percent(
        conversion.get("structureSymmetryTolerancePercent")
    )
    variants = conversion.get("variants", {})
    if isinstance(variants, dict):
        for settings in variants.values():
            if not isinstance(settings, dict):
                continue
            set_variant_build_mode(settings, variant_build_mode(settings))
            settings["plate"] = plate_generator.normalized_plate_binding(settings.get("plate"), variant=True)
            settings["frontPlate"] = plate_generator.normalized_plate_part_choice(settings.get("frontPlate"))
            settings["rearPlate"] = plate_generator.normalized_plate_part_choice(settings.get("rearPlate"))
    delta = conversion.setdefault("delta", {})
    if isinstance(delta, dict):
        delta["steeringRefs"] = selected_steering_refs(conversion)
    conversion["source"] = source_summary(context)

    document = json.dumps(plate_document(conversion), indent=2)

    # What reaches the disk: the decisions, not the defaults, and no plate
    # designs. The in-memory conversion is left exactly as the caller has it.
    saved = {
        key: value
        for key, value in conversion.items()
        if key not in {"parts", "variants", "plate"}
    }
    saved["configFormat"] = CONVERSION_FORMAT
    saved["parts"] = sparse_part_settings(context, conversion)
    saved["variants"] = sparse_variant_settings(context, conversion)
    # 2026-11-14: The loader reconstructs defaults and derives steeringRefs
    # from parts. Preserve every non-default override, including dormant ones.
    for key, default in _conversion_global_defaults().items():
        if saved.get(key) == default:
            saved.pop(key, None)
    if isinstance(delta, dict):
        saved_delta = {key: value for key, value in delta.items()
                       if key != "steeringRefs" and not (key == "manual" and value is False)
                       and not (key == "magnitude" and value is None)}
        if saved_delta:
            saved["delta"] = saved_delta
        else:
            saved.pop("delta", None)
    path = conversion_path(context)
    recipe = json.dumps(saved, indent=2)
    atomic_write_text_file(plates_path(context), document, encoding="utf-8")
    atomic_write_text_file(path, recipe, encoding="utf-8")
    return path


def load_app_settings() -> dict[str, object]:
    default_mods = default_beamng_mods_dir()
    data: dict[str, object] = {}
    if APP_SETTINGS_PATH.exists():
        try:
            data = json.loads(APP_SETTINGS_PATH.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    return {
        "modsFolder": data.get("modsFolder") or str(default_mods),
        # Empty until the folder is either auto-detected or chosen; unlike the
        # mods folder there is no fixed install path to guess at.
        "gameVehiclesFolder": data.get("gameVehiclesFolder") or "",
        # Set once the user ticks "Don't show this again" on the folder setup
        # prompt, so a deliberate dismissal survives a restart.
        "folderSetupPromptDismissed": bool(data.get("folderSetupPromptDismissed")),
        "blenderExecutable": data.get("blenderExecutable") or "",
        "lastVehicleZipPath": data.get("lastVehicleZipPath") or "",
        "lastVehicleId": data.get("lastVehicleId") or "",
        "lastVehicleZipFolder": data.get("lastVehicleZipFolder") or str(default_mods),
        "lastModsFolder": data.get("lastModsFolder") or str(default_mods),
        "lastBlenderFolder": data.get("lastBlenderFolder") or r"C:\Program Files",
        "previewOutputByVehicle": data.get("previewOutputByVehicle")
        if isinstance(data.get("previewOutputByVehicle"), dict)
        else {},
        "recentVehicles": data.get("recentVehicles")
        if isinstance(data.get("recentVehicles"), list)
        else [],
    }


def save_app_settings(settings: dict[str, object]) -> None:
    write_text_file(APP_SETTINGS_PATH, json.dumps(settings, indent=2), encoding="utf-8")

def active_slot_pairs(conversion: dict[str, object]) -> list[tuple[str, str]]:
    """Enabled slot pairings as (slot_a, slot_b) tuples."""
    return [
        (str(pair["a"]), str(pair["b"]))
        for pair in normalized_slot_pairs(conversion.get("slotPairs"))
        if pair.get("enabled")
    ]


def slot_pair_partner(conversion: dict[str, object], slot_type: str) -> str:
    """The slot ``slot_type`` is paired with, or "" when it is unpaired."""
    for slot_a, slot_b in active_slot_pairs(conversion):
        if slot_a == slot_type:
            return slot_b
        if slot_b == slot_type:
            return slot_a
    return ""


def set_slot_pair(conversion: dict[str, object], slot_type: str, partner: str) -> None:
    """Pair ``slot_type`` with ``partner``, or unpair it when partner is empty.

    Both slots are freed of any previous pairing first, so pairing always
    stays a bijection and the user never has to unpair the old partner by
    hand before choosing a new one.
    """
    pairs = [
        pair
        for pair in normalized_slot_pairs(conversion.get("slotPairs"))
        if slot_type not in {pair["a"], pair["b"]}
        and (not partner or partner not in {pair["a"], pair["b"]})
    ]
    if partner and partner != slot_type:
        first, second = sorted((slot_type, partner))
        pairs.append({"a": first, "b": second, "enabled": True})
    conversion["slotPairs"] = normalized_slot_pairs(pairs)


__all__ = ['normalized_symmetry_tolerance_percent', 'jbeam_fixes_enabled', 'normalized_slot_pairs', 'normalized_symmetry_tolerance_mm', 'normalized_side_pairs', 'set_side_pair', 'clear_side_pairs', 'TRIGGER_MODES', 'TRIGGER_OFFSET_MODES', 'trigger_position_key', 'trigger_offset_value', 'normalized_trigger_modes', 'trigger_mode_map', 'trigger_offset_map', 'set_trigger_mode', 'set_trigger_offset', 'clear_trigger_mode', 'clear_trigger_modes', 'active_slot_pairs', 'slot_pair_partner', 'set_slot_pair', 'default_part_setting', 'default_part_settings', 'default_variant_settings', 'variant_build_mode', 'set_variant_build_mode', 'BC7_QUALITY_TIERS', 'DEFAULT_BC7_QUALITY', 'TEXTURE_QUALITY_LABELS', 'normalized_texture_quality', 'texture_quality_setting', 'base_conversion_config', 'conversion_path', 'plates_path', 'read_plate_document', 'plate_document', 'apply_plate_document', 'portable_asset_path', 'resolved_asset_path', 'shareable_path', 'source_summary', 'map_asset_paths', 'sparse_part_settings', 'sparse_variant_settings', 'CONVERSION_FORMAT', 'PART_SETTING_KEYS', 'VARIANT_SETTING_KEYS', 'load_or_create_conversion', 'merge_with_current_inventory', 'import_matching_conversion', 'save_conversion', 'load_app_settings', 'save_app_settings']
