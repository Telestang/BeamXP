"""2026-11-14: Presentation rules for occupants controlled by the game and BeamXP."""

# 2026-11-14: lua/ge/extensions/gameplay/seatOccupants.lua/setOccupantMeshes
# explicitly recognises these original mesh IDs for both props and flexbodies.
CHARACTER_MESHES = frozenset({"character_head", "character_torso"})


def is_seat_entry_trigger(name):
    # 2026-11-14: seatOccupants.lua/seatIdFromTrigger and
    # onVehicleTriggerActionLabel consume ^enterSeat_(.+)$, including mod seat IDs.
    return isinstance(name, str) and name.startswith("enterSeat_") and len(name) > len("enterSeat_")


def without_seat_entry_boxes(payload):
    # 2026-11-14: Filter only the in-app drawing. Preserve source instances,
    # correction-cache inputs and the automatic trigger/export calculations.
    return {**payload, "trigger_boxes": [box for box in (payload.get("trigger_boxes") or ())
                                          if not is_seat_entry_trigger(box.get("id"))]}


def is_managed_recommendation(row):
    if row.get("kind") == "trigger":
        key = row.get("trigger_key")
        return is_seat_entry_trigger(key[0] if key else row.get("object_id"))
    return any(row.get(key) in CHARACTER_MESHES for key in ("object_id", "source_id"))
