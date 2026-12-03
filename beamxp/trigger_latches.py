"""Identify a handle from its bound action and the latch fitted to its part."""
import re
import zipfile
from functools import lru_cache

from beamxp.core import sjson
from beamxp.jbeam_structures import _table_rows

_LATCH_CALL = re.compile(
    r"""^\s*controller\s*\.\s*getController(?:Safe)?\s*\(\s*(["'])([^"']+)\1\s*\)\s*\.\s*"""
    r"""(?:toggleGroup(?:Conditional)?|detachGroup|tryAttachGroupImpulse)\s*\("""
)
_CONTROLLER_CALL = re.compile(
    r"""\s*controller\s*\.\s*getController(?:Safe)?\s*\(\s*(["'])([^"'\\]+)\1\s*\)\s*[.:]\s*[A-Za-z_]\w*\s*\("""
)
_NATIVE_COUPLER = re.compile(
    r"\s*(?:beamstate\s*\.\s*(?:attachCouplers|detachCouplers|toggleCouplers|activateAutoCoupling|disableAutoCoupling)"
    r"|obj\s*:\s*(?:attachCoupler|detachCoupler|attachLocalCoupler))\s*\("
)


def affects_latch_action(action, fitted):
    """Keep native coupler operations and calls on fitted latch devices out of action remapping."""
    if not isinstance(action, dict) or action.get("ctx", "vlua") != "vlua":
        return False
    for phase in ("onDown", "onUp", "onChange"):
        command = action.get(phase)
        if isinstance(command, str) and (
            _NATIVE_COUPLER.match(command) or ((call := _CONTROLLER_CALL.match(command)) and call[2] in fitted)
        ):
            return True
    return False


@lru_cache(maxsize=128)
def _coupler_sections(part, body):
    try:
        document = sjson.decode(body)[part]
    except (ValueError, TypeError, KeyError):
        return frozenset()
    if not isinstance(document, dict):
        return frozenset()
    sources = list(document.items())
    for _, _, _, row in _table_rows(document.get("controller")):
        sources.append((row.get("name") or row.get("fileName"), row))
    return frozenset(name for name, definition in sources if isinstance(name, str) and isinstance(definition, dict)
                     and any(row.get("cid1") and row.get("cid2")
                             for _, _, _, row in _table_rows(definition.get("couplerNodes"))))


def fitted_latches(core, context, instances, registrations):
    # 2026-12-02: vehicle/controller.lua::init loads by fileName and merges
    # the vehicle-wide section keyed by instance name. A latch's configuration,
    # its registration and its operating trigger can live in three parts.
    owners = {item["instance_id"]: item["part_id"] for item in instances}
    physical = {name for name, _ in registrations.get("advancedCouplerControl", ())}
    declarations = {}
    for part in set(owners.values()):
        found = core.part_body_for_context(context, part)
        if found and "couplerNodes" in found[0]:
            declarations[part] = _coupler_sections(part, found[0])
    configured = set().union(*declarations.values())
    registered = [(name, owners[owner]) for group in registrations.values() for name, owner in group]
    physical.update(name for name, _ in registered if name in configured)
    parts = {part for name, part in registered if name in physical}
    parts.update(part for part, names in declarations.items() if not names.isdisjoint(physical))
    return frozenset(physical), frozenset(parts)


def _actuators(action):
    if not isinstance(action, dict) or action.get("ctx", "vlua") != "vlua":
        return frozenset()
    return frozenset(match[2] for key in ("onDown", "onUp", "onChange")
                     if isinstance(command := action.get(key), str) and (match := _LATCH_CALL.match(command)))


@lru_cache(maxsize=64)
def _part_bindings(body):
    try:
        part = sjson.decode(body)
    except ValueError:
        return frozenset(), {}
    if isinstance(part, dict) and len(part) == 1:
        part = next(iter(part.values()))
    if not isinstance(part, dict):
        return frozenset(), {}
    hardware = set()
    # 2026-12-02: vehicle/controller.lua merges the section named by a controller
    # into its options. advancedCouplerControl.lua/init reads its cid1/cid2 pairs;
    # mods can implement the same actuator interface under another fileName.
    for _, _, _, row in _table_rows(part.get("controller")):
        if not isinstance(name := row.get("name", row.get("fileName")), str) or row.get("disable") is True:
            continue
        config = part.get(name, {})
        pairs = config.get("couplerNodes", row.get("couplerNodes")) if isinstance(config, dict) else None
        if any(pair.get("cid1") and pair.get("cid2") for _, _, _, pair in _table_rows(pairs)):
            hardware.add(name)
    if not hardware:
        return frozenset(), {}

    # 2026-12-02: sections/events.lua/processTriggerEventLinks upgrades V1 events
    # into vehicle actions unless an interaction file already defines that action.
    events = {row["id"]: _actuators(row) for _, _, _, row in _table_rows(part.get("events"))
              if isinstance(row.get("id"), str)}
    bindings = {}
    for _, _, _, row in _table_rows(part.get("triggerEventLinks")):
        trigger = row.get("triggerId:triggers", row.get("triggerId"))
        action = row.get("targetEventId:events", row.get("targetEventId"))
        if isinstance(trigger, str) and isinstance(action, str) and action in events and row.get("action"):
            bindings.setdefault(trigger, []).append((action, events[action]))
    for _, _, _, row in _table_rows(part.get("triggerEventLinks2")):
        trigger = row.get("triggerId:triggers2", row.get("triggerId"))
        action = row.get("inputAction")
        if isinstance(trigger, str) and isinstance(action, str) and row.get("triggerInput"):
            # 2026-12-02: vehicleTriggers.lua/executeLink dispatches common:
            # bindings through the global input map; vehicle actions are separate.
            name = action.removeprefix("vehicle:")
            if ":" not in name:
                bindings.setdefault(trigger, []).append((name, frozenset()))
    return hardware, bindings


def interaction_actions(core, context):
    cached = getattr(context, "_trigger_interaction_actions", None)
    if cached is not None:
        return cached
    actions = {}
    source = getattr(context, "source_zip", None)
    if source is None:
        return actions
    # 2026-12-02: jbeam/interaction.lua/process merges version 2 actions from
    # /vehicles/common first and the selected vehicle directory second.
    vehicle = "vehicles/" + context.source_vehicle_id.lower() + "/"
    documents = {}
    for path in core.common_zip_candidates(source):
        try:
            with zipfile.ZipFile(path) as archive:
                for member in archive.namelist():
                    key = member.replace("\\", "/").lower()
                    if (key in documents or not key.endswith(".interaction.json")
                            or not key.startswith(("vehicles/common/", vehicle))):
                        continue
                    try:
                        doc = sjson.decode(archive.read(member).decode("utf-8-sig"))
                    except ValueError:
                        continue
                    if isinstance(doc, dict) and doc.get("fileversion") == 2 and isinstance(doc.get("actions"), dict):
                        documents[key] = doc["actions"]
        except (OSError, zipfile.BadZipFile):
            continue
    for key in sorted(documents, key=lambda name: (not name.startswith("vehicles/common/"), name)):
        for name, action in documents[key].items():
            if isinstance(action, dict):
                actions.setdefault(name, {}).update(action)
    context._trigger_interaction_actions = actions
    return actions


def operates_part_latch(core, context, body, trigger_id):
    """Does this bound interaction actuate a physical latch on its own part?"""
    if "couplerNodes" not in body or "triggerEventLinks" not in body:
        return False
    hardware, bindings = _part_bindings(body)
    targets = bindings.get(trigger_id)
    if not targets:
        return False
    actions = interaction_actions(core, context)
    return any(not hardware.isdisjoint(_actuators(actions[action]) if action in actions else fallback)
               for action, fallback in targets)
