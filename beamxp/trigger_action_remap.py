"""Reconnect reflected controls to authored actions on equivalent fitted hardware."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from typing import NamedTuple

from beamxp.core import sjson
from beamxp.jbeam_structure_visuals import _set_field
from beamxp.jbeam_structures import _table_rows
from beamxp.trigger_action_features import (
    bilateral_signature,
    bilateral_targets,
    native_mirror_target,
    rebind_mirror_action,
)
from beamxp.trigger_action_pairing import Control, match_controls
from beamxp.trigger_latches import (
    affects_latch_action,
    interaction_actions,
    operates_part_latch,
)


class Schema(NamedTuple):
    triggers: str
    input: str
    target: str


LINKS = {
    "triggerEventLinks": Schema("triggers", "action", "targetEventId"),
    "triggerEventLinks2": Schema("triggers2", "triggerInput", "inputAction"),
}
SECTIONS = (*LINKS, "events", "triggers", "triggers2")


class Binding(NamedTuple):
    owner: str
    section: str
    trigger: str
    input: str
    target: str
    routing: tuple


def _binding(part, section, row):
    schema = LINKS[section]
    trigger = row.get("triggerId:" + schema.triggers, row.get("triggerId"))
    key = "targetEventId:events" if "targetEventId:events" in row else schema.target
    fields = trigger, row.get(schema.input), row.get(key)
    if all(isinstance(value, str) and value for value in fields):
        # 2026-12-02: vehicleTriggers.lua::executeLink consumes the namespace,
        # commonLua and inversion per link. Keep the original input contract.
        namespace = (fields[2].split(":", 1)[0] if section == "triggerEventLinks2" and ":" in fields[2]
                     else "vehicle")
        routing = namespace, bool(row.get("commonLua")), bool(row.get("isInverted") or row.get("invert"))
        return Binding(part, section, *fields, routing), key
    return None, key


def _active(core, row, variables):
    gate = core.jbeam_syntax._disable_is_true
    return not (gate(row.get("disable"), variables) or (
        isinstance(row.get("variables"), dict) and gate(row["variables"].get("disable"), variables)))


def _changed_row(header, values, effective, changes):
    updated = deepcopy(values)
    for key, value in changes.items():
        column = header.index(key) if key in header else len(header)
        for missing in header[len(updated):column]:
            if missing not in effective:
                return None
            updated.append(effective[missing])
        # 2026-12-02: A short JBeam row inherits omitted columns. Keep their
        # effective values if a new setting must be written beyond that prefix.
        if key in header and len(updated) == column:
            updated.append(value)
        else:
            _set_field(updated, header, key, value)
    return updated


@dataclass
class FittedActions:
    targets: object
    interactions: dict
    owners: dict = field(default_factory=lambda: defaultdict(list))
    bindings: dict = field(default_factory=lambda: defaultdict(list))
    events: dict = field(default_factory=dict)
    event_headers: dict = field(default_factory=dict)
    scopes: dict = field(default_factory=dict)
    controls: dict = field(default_factory=dict)
    by_owner: dict = field(default_factory=lambda: defaultdict(list))
    signatures: dict = field(default_factory=dict)
    latches: set = field(default_factory=set)
    latch_parts: set = field(default_factory=set)

    def action(self, binding):
        if binding.section == "triggerEventLinks":
            # 2026-12-02: events.lua/processTriggerEventLinks requires a fitted
            # legacy event even when an interaction overrides its callbacks.
            if (event := self.events.get(binding.target)) is None:
                return None
            return self.interactions.get(binding.target, event)
        else:
            namespace, common_lua, _ = binding.routing
            if namespace == "vehicle" or (namespace == "common" and common_lua):
                return self.interactions.get(binding.target.split(":", 1)[-1])
            return None

    def signature(self, binding):
        key = binding.section, binding.target, binding.routing
        if key not in self.signatures:
            self.signatures[key] = bilateral_signature(self.action(binding), self.targets)
        return self.signatures[key]

    def is_latch(self, binding):
        return affects_latch_action(self.action(binding), self.latches)

    def event_header(self, owner):
        if owner in self.event_headers:
            return self.event_headers[owner]
        # 2026-12-02: slotSystem.lua/unifyParts appends event rows under the
        # first fitted header. A private event on a new owner needs that schema.
        headers = set(self.event_headers.values())
        return next(iter(headers)) if len(headers) == 1 else None


def _fitted_actions(core, context, selected, conversion):
    targets = bilateral_targets(core, context, selected, conversion)
    result = FittedActions(targets, interaction_actions(core, context))
    result.latches, result.latch_parts = targets.latch_hardware
    for instance in core.selected_part_instances(selected):
        part = instance["part_id"]
        found = core.part_body_for_context(context, part)
        if not found:
            continue
        if not any(word in found[0] for word in ("triggers", '"events"')):
            continue
        options = core.part_instance_options(instance)
        variables = core.part_instance_variable_scope(selected, instance)
        result.scopes[part] = variables
        for section in SECTIONS:
            array = core.part_named_array_for_context(context, part, section)
            if not array:
                continue
            if '"$' in array or '"disable"' in array:
                array = core.resolve_jbeam_row_strings(core.drop_disabled_rows(array, variables), variables)
            table = sjson.decode(array)
            if (section == "events" and isinstance(table, list) and table and isinstance(table[0], list)
                    and all(isinstance(k, str) for k in table[0])):
                result.event_headers[part] = tuple(table[0])
            for _, _, _, row in _table_rows(table, options):
                if not _active(core, row, variables):
                    continue
                if section in LINKS:
                    link, _ = _binding(part, section, row)
                    if link:
                        result.bindings[section, link.trigger].append(link)
                elif isinstance(name := row.get("id"), str):
                    if section == "events":
                        # 2026-12-02: Repeated definitions with different
                        # callbacks cannot establish which operation will run.
                        event = {k: v for k, v in row.items() if k in {
                            "id", "name", "title", "desc", "onDown", "onUp", "onChange", "ctx", "cat", "order", "icon"
                        } or k.startswith("on")}
                        result.events[name] = event if result.events.get(name, event) == event else None
                    else:
                        label = row.get("label")
                        result.owners[section, name].append((part, label if isinstance(label, str) else ""))
    for (section, trigger), links in result.bindings.items():
        trigger_section = LINKS[section].triggers
        owners = result.owners.get((trigger_section, trigger), ())
        if len(owners) != 1:
            continue
        owner, label = owners[0]
        inputs = {link.input: link for link in links}
        if len(inputs) != len(links) or any(link.owner != owner for link in links):
            continue
        source = core.part_body_for_context(context, owner)
        if source is None or operates_part_latch(core, context, source[0], trigger):
            continue
        if any(result.is_latch(link) for link in links):
            continue
        control = Control(owner, trigger_section, trigger, label, inputs)
        result.controls[owner, trigger_section, trigger] = control
        result.by_owner[owner, trigger_section].append(control)
    return result


def _private_name(source_part, target, action):
    identity = sjson.encode_beamng_json([source_part, target, action])
    return "beamxp_control_" + sha256(identity.encode()).hexdigest()[:20]


def _bound_mirrors(index, control, peer, mirror_meshes):
    if mirror_meshes is None:
        return True
    for source, destination in ((peer, control), (control, peer)):
        for link in source.inputs.values():
            action = index.action(link)
            mesh = native_mirror_target(action)
            if mesh is not None and mirror_meshes.get(mesh) != mesh:
                if rebind_mirror_action(action, mirror_meshes) is None:
                    return False
                if link.section == "triggerEventLinks":
                    header = index.event_header(destination.owner)
                    if not header or "id" not in header or not all(
                        key in index.events[link.target] or key in action for key in header
                    ):
                        return False
    return True


def _local_event(index, target, source_part, event_ids, table, additions, rebound=None):
    """Keep a single-button panel functional if the donor panel is later removed."""
    if rebound is None and target in event_ids:
        return target
    event = index.events[target] if rebound is None else {**index.events[target], **rebound}
    # 2026-12-02: A vehicle interaction override is looked up by its original
    # name. Keep that identity when its authored event is supplied elsewhere.
    if rebound is None and (target in index.interactions or source_part not in index.event_headers):
        return target
    if not table:
        return None
    header = table[0]
    if not isinstance(header, list) or "id" not in header or not all(key in event for key in header):
        return None
    data = {**event, "id": target}
    name = _private_name(source_part, target, rebound if rebound is not None else data)
    if name in index.events or name in index.interactions:
        return None
    data["id"] = name
    values = [data.pop(key) for key in header]
    additions[name] = [*values, data] if data else values
    return name


def retarget_part_links(core, context, selected, conversion, body, features, *, source_part):
    # 2026-12-02: The exported Follow pose is the evidence that this control
    # actually moved. Skip, translation and stationary door handles keep their links.
    staged = features.get("poses")
    if ("triggerEventLinks" not in body or (staged is None and '"beamxpFollow"' not in body)):
        return body
    clone = core.generation.clone_body_part_id(body)
    spans = sjson.part_field_spans(body, clone, SECTIONS)
    tables = {section: value for section, (_, _, value) in spans.items()}
    candidates = []
    for section in ("triggers", "triggers2"):
        for _, header, values, row in _table_rows(tables.get(section)):
            follow = (staged.get((source_part, section, row.get("id"))) if staged is not None
                      else row.get("beamxpFollow"))
            if not isinstance(follow, dict) or not follow.get("host"):
                continue
            if follow.get("mode") == core.MODE_MIRROR or (
                    follow.get("mode") == core.MODE_MIRROR_STRUCTURAL and follow.get("swap_receiver_part")):
                candidates.append(((source_part, section, row.get("id")), header, values, row, follow))
    if not candidates:
        return body
    if "fitted_actions" not in features:
        features["fitted_actions"] = _fitted_actions(core, context, selected, conversion)
    index = features["fitted_actions"]
    scope = index.scopes.get(source_part, {})
    rows = {key: (h, v, r, pose) for key, h, v, r, pose in candidates if _active(core, r, scope)}
    if staged is None:
        partners = match_controls(index, {key: row[3] for key, row in rows.items()})
    else:
        if "control_partners" not in features:
            features["control_partners"] = match_controls(index, staged)
        partners = features["control_partners"]
    # 2026-12-02: A legacy switch's original events can all be declared on a
    # separate fitted part. Its generated clone can still carry a private event.
    header = index.event_header(source_part)
    events = tables.get("events") or ([list(header)] if header else [])
    event_ids = {row.get("id") for _, _, _, row in _table_rows(events) if _active(core, row, scope)}
    changed, new_events = set(), {}
    for section, schema in LINKS.items():
        local = defaultdict(list)
        for _, header, values, row in _table_rows(tables.get(section)):
            link, target_field = _binding(source_part, section, row)
            if link and _active(core, row, scope) and (source_part, schema.triggers, link.trigger) in rows:
                local[link.trigger].append((link, target_field, header, values, row))
        for trigger, entries in local.items():
            key = source_part, schema.triggers, trigger
            peer = partners.get(key)
            # 2026-12-02: events.lua merges fitted links by trigger and input.
            # Only change a control when its entire binding is local and unique.
            if not peer or sorted(e[0] for e in entries) != sorted(index.bindings[section, trigger]):
                continue
            mirrors = features.get("mirror_meshes")
            if not _bound_mirrors(index, index.controls[key], peer, mirrors):
                continue
            proposed, additions, definitions = [], {}, {}
            for link, target_field, header, values, row in entries:
                donor = peer.inputs[link.input]
                target = donor.target
                rebound = rebind_mirror_action(index.action(donor), mirrors) if mirrors is not None else None
                if section == "triggerEventLinks" and (target != link.target or rebound is not None):
                    # 2026-12-02: events.lua promotes a V1 event with the
                    # trigger's own label unless an authored V2 action wins.
                    if rebound is not None and peer.label and target not in index.interactions:
                        rebound["title"] = peer.label
                    target = _local_event(index, target, source_part, event_ids, events, additions, rebound)
                    if target and rebound is not None:
                        definitions[target] = {k: v for k, v in rebound.items() if k != "id"}
                elif rebound is not None:
                    name = _private_name(source_part, target, rebound)
                    if name in index.events or name in index.interactions:
                        break
                    definitions[name] = rebound
                    prefix, colon, _ = target.rpartition(":")
                    target = prefix + colon + name
                if not target:
                    break
                replacement = _changed_row(header, values, row, {target_field: target})
                if replacement is None:
                    break
                proposed.append((values, replacement))
            if len(proposed) != len(entries):
                continue
            header, values, row, _ = rows[key]
            label = peer.label
            presentation = {}
            if row.get("label", "") != label:
                presentation["label"] = label
            if row.get("beamxpMirrorLabel"):
                presentation["beamxpMirrorLabel"] = False
            if presentation:
                replacement = _changed_row(header, values, row, presentation)
                if replacement is None:
                    continue
                values[:] = replacement
                changed.add(schema.triggers)
            for values, replacement in proposed:
                values[:] = replacement
            changed.add(section)
            new_events.update(additions)
            if definitions:
                features.setdefault("action_definitions", {}).update(definitions)
    if new_events:
        # 2026-12-02: Insert before the first modifier to avoid inheriting
        # unrelated callbacks or disable conditions from the end of the table.
        events[1:1] = new_events.values()
        tables["events"] = events
        if "events" in spans:
            changed.add("events")
    for section in sorted(changed, key=lambda name: spans[name][0], reverse=True):
        start, end, _ = spans[section]
        value = sjson.encode_beamng_json(tables[section], indent=2)
        if section == "triggerEventLinks" and new_events and "events" not in spans:
            value += ',\n  "events": ' + sjson.encode_beamng_json(events, indent=2)
        body = body[:start] + value + body[end:]
    return body
