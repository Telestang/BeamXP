"""Identify matching commands on the two fitted instances of an actuator."""
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from functools import cache, cached_property, lru_cache
from itertools import combinations
from math import isfinite

from beamxp.core import mesh_resolution, sjson
from beamxp.jbeam_structures import _table_rows

_IDENT = r"[A-Za-z_][A-Za-z_0-9]*"
_ARG = r"""(?:true|false|nil|VALUE|VEHICLEID|PLAYER|FILTERTYPE|TRIGGERID|ANGLE|LOCKTYPE|[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)|'(?:[^'\\\r\n]|\\['"\\])*'|"(?:[^"\\\r\n]|\\['"\\])*")"""
_CALL = re.compile(
    rf"""\s*controller\s*\.\s*(getController(?:Safe)?)\s*\(\s*(["'])([^"'\\\r\n]+)\2\s*\)"""
    rf"""\s*([.:])\s*({_IDENT})\s*\(\s*((?:{_ARG}(?:\s*,\s*{_ARG})*)?)\s*\)\s*;?\s*"""
)
_ARGS = re.compile(_ARG)
_PHASES = ("onDown", "onUp", "onChange")


def _arguments(text):
    return tuple(("string", re.sub(r"""\\(['"\\])""", r"\1", s[1:-1])) if s.startswith(("'", '"')) else ("value", s)
                 for s in _ARGS.findall(text))


def _handlers(row):
    if not isinstance(row, dict) or any(
        isinstance(key, str) and key.startswith("on") and key not in _PHASES and value for key, value in row.items()
    ):
        return ()
    return tuple((phase, row[phase]) for phase in _PHASES if row.get(phase) not in (None, ""))


def action_signature(row):
    """Return the addressed controller and the complete supported operation."""
    # 2026-12-02: jbeam/sections/events.lua promotes these three V1 handlers
    # to vehicle inputActions. Compare literal calls only; never evaluate Lua.
    if not isinstance(row, dict) or row.get("ctx", "vlua") != "vlua":
        return None
    target = None
    signature = []
    for phase, command in _handlers(row):
        match = _CALL.fullmatch(command) if isinstance(command, str) else None
        if not match or target is not None and target != match[3]:
            return None
        target = match[3]
        signature.append((phase, match[1], match[4], match[5], _arguments(match[6])))
    return (target, tuple(signature)) if signature else None


@lru_cache(maxsize=128)
def _controller_table(part, body):
    try:
        return sjson.decode(body).get(part, {}).get("controller")
    except (ValueError, AttributeError):
        return None


def _registrations(core, context, selected, instances, documents):
    registrations = defaultdict(list)
    names = Counter()
    for item in instances:
        part = item["part_id"]
        if documents is not None and part in documents:
            table = documents[part].get("controller")
        else:
            found = core.part_body_for_context(context, part)
            if not found or "controller" not in found[0]:
                continue
            table = _controller_table(part, found[0])
        if not table:
            continue
        scope = core.part_instance_variable_scope(selected, item)
        for _, _, _, row in _table_rows(table, core.part_instance_options(item)):
            if "$" in str(row):
                row = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(row), scope))
            variables = row.get("variables")
            gates = (row.get("disable"), variables.get("disable") if isinstance(variables, dict) else None)
            if any(gate is True for gate in gates):
                continue
            # 2026-12-02: vehicle/controller.lua::init keys registrations by
            # v.name or v.fileName. Repeated registrations have no unique owner.
            file_name = row.get("fileName")
            name = row.get("name") or file_name
            if not isinstance(name, str) or not name or "$" in name:
                continue
            names[name] += 1
            if isinstance(file_name, str) and file_name and "$" not in file_name and not any(
                isinstance(gate, str) and "$" in gate for gate in gates
            ):
                registrations[file_name].append((name, item["instance_id"]))
    return registrations, names


def controller_counterparts(core, context, selected, side_pairs=(), *, slot_pairs=(), documents=None,
                            node_positions=None):
    """Map a controller name only when its fitted actuator has a unique reciprocal peer."""
    instances = core.selected_part_instances(selected)
    registrations, names = _registrations(core, context, selected, instances, documents)
    return _fitted_pairs(core, context, selected, instances, side_pairs, slot_pairs, registrations, names, node_positions)


def _fitted_pairs(core, context, selected, instances, side_pairs, slot_pairs, registrations, names, node_positions,
                  direct=()):
    by_id = {item["instance_id"]: item for item in instances}
    resolution = core.part_resolution
    pairs = [p for p in core.normalized_side_pairs(side_pairs) if p["kind"] != "seat_slot"]
    named_refs = resolution._refs_answered_by_part_name(pairs, instances)
    explicit_peers = defaultdict(set)
    for pair in pairs:
        explicit_peers[pair["left"]].add(pair["right"])
        explicit_peers[pair["right"]].add(pair["left"])
    slot_counts = Counter(item.get("slot_id") for item in instances)
    slot_peers = {}
    for pair in core.normalized_slot_pairs(slot_pairs):
        a, b = pair["a"], pair["b"]
        if pair["enabled"] and slot_counts[a] == slot_counts[b] == 1:
            slot_peers[a] = b
            slot_peers[b] = a

    @cache
    def explicit(owner):
        item = by_id[owner]
        result = set()
        slot = item.get("slot_id")
        if slot in slot_peers:
            result.add(("slot", slot, slot_peers[slot]))
        meshes = None
        for ref, peers in explicit_peers.items():
            if not resolution._side_pair_ref_at_instance(ref, item):
                continue
            if not resolution._side_pair_names_part(ref, item):
                if ref in named_refs:
                    continue
                if meshes is None:
                    # 2026-12-02: Only resolve the fitted owner's declarations;
                    # a global inventory would parse every trim's unused parts.
                    get_array = core.part_named_array_for_context
                    flex, props = resolution.resolved_mesh_role_rows(
                        get_array(context, item["part_id"], "flexbodies"), get_array(context, item["part_id"], "props"),
                        core.part_instance_variable_scope(selected, item))
                    meshes = {mesh for mesh, _ in flex} | set(props)
                if resolution._side_pair_base_ref(ref) not in meshes:
                    continue
            result.update(("part", ref, peer) for peer in peers)
        parent = item.get("parent_instance_id")
        if parent in by_id and parent != owner:
            result.update(explicit(parent))
        return result

    @cache
    def geometry(owner):
        item = by_id[owner]
        scope = core.part_instance_variable_scope(selected, item)
        inherited = core.part_instance_options(item)
        array = core.part_named_array_for_context(context, item["part_id"], "nodes")
        rows = core.iter_resolved_rows(array, scope) if array else []
        try:
            header = sjson.decode(rows[0]) if rows else None
        except ValueError:
            return None
        if not isinstance(header, list) or header[:4] != ["id", "posX", "posY", "posZ"]:
            return None
        points = []
        for raw in rows[1:]:
            parsed = mesh_resolution.numeric_node_row(raw)
            if parsed is None:
                return None
            node, position = parsed
            point = (node_positions.get(node) if node_positions is not None else
                     core.pos_after_node_transforms(raw, position, inherited, scope))
            if point is None or not all(map(isfinite, point)):
                return None
            points.append(tuple(round(value, 6) for value in point))
        # 2026-12-02: Compare whole one-sided fitted node sets. A matching
        # centre or part name alone cannot distinguish different actuators.
        if len(set(points)) < 3 or not (all(x > 0 for x, _, _ in points)
                                        or all(x < 0 for x, _, _ in points)):
            return None
        return tuple(sorted(points)), tuple(sorted((-x, y, z) for x, y, z in points))

    candidates = defaultdict(set)
    for a, b in direct:
        candidates[a].add(b)
        candidates[b].add(a)
    for group in registrations.values():
        counts = Counter(owner for _, owner in group)
        for (name, owner), (peer, other) in combinations(group, 2):
            if owner == other:
                continue
            first, second = explicit(owner), explicit(other)
            # 2026-12-02: An assembly can declare both meshes. Two controller
            # branches require independent claims on opposite ends of the pair.
            paired = any((kind, b, a) in second and (kind, b, a) not in first and (kind, a, b) not in second
                         for kind, a, b in first)
            if not paired:
                left, right = geometry(owner), geometry(other)
                paired = left and right and left[0] == right[1]
            if paired:
                candidates[name].add(peer)
                candidates[peer].add(name)
                if counts[owner] > 1 or counts[other] > 1:
                    candidates[name].add(name)
                    candidates[peer].add(peer)
    return {name: peer for name, matches in candidates.items() if len(matches) == 1
            for peer in matches if peer != name and names[name] == names[peer] == 1
            and candidates[peer] == {name}}


class _Targets:
    def __init__(self, core, context, selected, conversion, controllers):
        self.core, self.context, self.selected = core, context, selected
        self.instances = core.selected_part_instances(selected)
        self.pairs = core.normalized_side_pairs(conversion.get("sidePairs", ()))
        self.slots = conversion.get("slotPairs", ())
        registered, counts = _registrations(core, context, selected, self.instances, None)
        self.registrations = registered
        self.shared = {name for group in registered.values() for name, _ in group if counts[name] == 1}
        self.controllers = controllers if controllers is not None else _fitted_pairs(
            core, context, selected, self.instances, self.pairs, self.slots, registered, counts, None)

    @cached_property
    def latch_hardware(self):
        from beamxp.trigger_latches import fitted_latches
        return fitted_latches(self.core, self.context, self.instances, self.registrations)

    @cached_property
    def _mirror_data(self):
        return self._linked_values("mirrors", "mesh")

    @property
    def mirrors(self):
        return self._mirror_data[0]

    @property
    def mirror_meshes(self):
        return self._mirror_data[1]

    @cached_property
    def signals(self):
        return self._linked_values("props", "func")[0]

    @cached_property
    def part_slots(self):
        resolution = self.core.part_resolution
        candidates = defaultdict(set)
        for pair in self.pairs:
            if pair["kind"] == "seat_slot":
                continue
            refs = pair["left"], pair["right"]
            if all(sum(resolution._side_pair_names_part(ref, item) for item in self.instances) == 1 for ref in refs):
                a, b = map(resolution._side_pair_base_ref, refs)
                candidates[a].add(b)
                candidates[b].add(a)
        slots = Counter(item.get("slot_id") for item in self.instances)
        for pair in self.core.normalized_slot_pairs(self.slots):
            a, b = pair["a"], pair["b"]
            if pair["enabled"] and slots[a] == slots[b] == 1:
                candidates[a].add(b)
                candidates[b].add(a)
        return {a: b for a, peers in candidates.items() if len(peers) == 1 for b in peers
                if b != a and candidates[b] == {a}}

    def _linked_values(self, section, field):
        # 2026-12-02: ge/extensions/core/vehicle/mirror.lua::setAngleOffset
        # finds the physical mirror by its fitted mesh. vehicle/props.lua
        # reads each fitted prop's func directly from electrics.values.
        owners, refs = defaultdict(set), defaultdict(set)
        frames = defaultdict(list)
        core = self.core
        for item in self.instances:
            array = core.part_named_array_for_context(self.context, item["part_id"], section)
            if not array:
                continue
            scope = core.part_instance_variable_scope(self.selected, item)
            try:
                table = sjson.decode(core.resolve_jbeam_row_strings(core.drop_disabled_rows(array, scope), scope)
                                     if "$" in array or "disable" in array else array)
            except ValueError:
                return {}, frozenset()
            for _, _, _, row in _table_rows(table, core.part_instance_options(item)):
                if row.get("disable") is True or not isinstance(name := row.get(field), str) or not name or "$" in name:
                    continue
                owners[name].add(item["instance_id"])
                mesh = row.get("mesh")
                if isinstance(mesh, str) and mesh and "$" not in mesh:
                    refs[mesh].add((name, item["instance_id"]))
                if section == "mirrors":
                    frames[name].append(tuple(row.get(key + ":") or row.get(key + ":nodes") or row.get(key)
                                              for key in ("idRef", "id1", "id2")))
        registrations = [(name, owner) for name, group in owners.items() for owner in group]
        by_id = {item["instance_id"]: item for item in self.instances}
        direct = []
        for pair in self.pairs:
            if pair["kind"] == "seat_slot":
                continue
            endpoints = []
            for side in ("left", "right"):
                ref = pair[side]
                values = {name for name, owner in refs[core.part_resolution._side_pair_base_ref(ref)]
                          if core.part_resolution._side_pair_ref_at_instance(ref, by_id[owner])}
                if len(values) == 1:
                    endpoints.extend(values)
            if len(endpoints) == 2 and endpoints[0] != endpoints[1]:
                direct.append(tuple(endpoints))
        counts = {k: len(v) for k, v in (frames or owners).items()}
        unique = frozenset(name for name, n in counts.items() if n == 1)
        peers = _fitted_pairs(core, self.context, self.selected, self.instances, self.pairs, self.slots,
                              {section: registrations}, counts, None, direct)
        shared_owners = Counter(owner for name, rows in frames.items() if len(rows) == 1 and name not in peers
                                for owner in owners[name])
        if not any(n >= 2 for n in shared_owners.values()):
            return peers, unique
        # 2026-12-02: mirror.lua binds each mirror to its own three nodes;
        # one cab part can own both mirrors. An exact reflected fitted frame
        # can identify them even when the containing part spans both sides.
        positions = core.selected_node_positions_for_parts(
            self.selected, self.context.jbeam_texts, self.context.part_body_index)
        frame_names = defaultdict(list)
        for name, rows in frames.items():
            ids = rows[0]
            if len(rows) != 1 or not all(isinstance(i, str) and i in positions for i in ids) or len(set(ids)) != 3:
                continue
            points = tuple(tuple(round(v, 6) for v in positions[i]) for i in ids)
            if len(set(points)) == 3 and (all(x < 0 for x, _, _ in points) or all(x > 0 for x, _, _ in points)):
                frame_names[points].append(name)
        for points, names in frame_names.items():
            opposite = frame_names.get(tuple((-x, y, z) for x, y, z in points), ())
            if len(names) == len(opposite) == 1:
                a, b = names[0], opposite[0]
                if (a not in peers and b not in peers and owners[a] == owners[b]
                        and not any(bool({a, b} & set(pair)) and {a, b} != set(pair) for pair in direct)):
                    peers[a], peers[b] = b, a
        return peers, unique


def bilateral_targets(core, context, selected, conversion, controllers=None):
    """Prepare one trim's evidence; mirror and electrics tables are read only on demand."""
    return _Targets(core, context, selected, conversion, controllers)


_SIDE_SELECTORS = dict(pair for a, b in [("L", "R"), ("left", "right"), ("Left", "Right"), ("LEFT", "RIGHT"),
                                          ("FL", "FR"), ("RL", "RR")] for pair in ((a, b), (b, a)))
_PARAMS = rf"\(\s*((?:{_ARG}(?:\s*,\s*{_ARG})*)?)\s*\)\s*;?\s*"
_MIRROR = re.compile(r"\s*(?:extensions\s*\.\s*)?core_vehicle_mirror\s*\.\s*(setAngleOffset|focusOnMirror|vehicleEvent)\s*"
                     + _PARAMS + r"(?:--(?!\[=*\[)[^\r\n]*\s*)?")
_INPUT = re.compile(r"\s*input\s*\.\s*(event|toggleEvent)\s*" + _PARAMS)
_SIGNAL = re.compile(
    rf"""\s*electrics\s*\.\s*values\s*(?:\.\s*({_IDENT})|\[\s*(["'])([^"'\\]+)\2\s*\])\s*=\s*({_ARG})\s*;?\s*"""
)
_GAME_TOKENS = re.compile("VALUE|VEHICLEID|PLAYER|FILTERTYPE|TRIGGERID|ANGLE|LOCKTYPE")


def _side_words(text):
    return re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower())


def _selector_peer(targets, value, method, row):
    peer = targets.part_slots.get(value) or targets.controllers.get(value)
    if peer:
        return peer
    literal = _SIDE_SELECTORS.get(value)
    if literal and len(value) > 2:
        return literal
    if literal:
        # 2026-12-02: 'L' and 'R' can also mean Low and Reverse. A side
        # parameter or unambiguous full-word description supplies the meaning.
        expected = "left" if value.endswith("L") else "right"
        words = {word for key in ("id", "title", "name", "desc") if isinstance(row.get(key), str)
                 for word in _side_words(row[key])}
        if "side" in _side_words(method) or words & {"left", "right"} == {expected}:
            return literal
    return targets.mirrors.get(value)


@lru_cache(maxsize=128)
def _mirror_call(command):
    match = _MIRROR.fullmatch(command)
    if not match:
        return None
    method, args = match[1], _arguments(match[2])
    if method == "focusOnMirror" and args in ((), (("value", "nil"),)):
        # 2026-12-02: focusOnMirror(nil) restores the driver's yaw/pitch.
        return None, (method, args), None
    i = 2 if method == "vehicleEvent" else 0
    if (method == "focusOnMirror" and len(args) != 1
            or method == "setAngleOffset" and (not 3 <= len(args) <= 5
                                               or len(args) >= 4 and args[3] != ("value", "nil"))
            or method == "vehicleEvent" and (len(args) != 3 or args[1] != ("value", "VEHICLEID")
                                             or args[0] not in {("string", "onDown"), ("string", "onUp")})
            or args[i][0] != "string" or _GAME_TOKENS.search(args[i][1])):
        return None
    arg = list(_ARGS.finditer(match[2]))[i]
    start, end = match.start(2) + arg.start(), match.start(2) + arg.end()
    return args[i][1], (method, args[:i] + (("selector",),) + args[i+1:]), (start, end)


def _mirror_phases(action):
    if not isinstance(action, dict) or action.get("ctx") not in ("elua", "tlua"):
        return None
    target_name = None
    spans = {}
    for phase, command in _handlers(action):
        call = _mirror_call(command) if isinstance(command, str) else None
        if not call:
            return None
        name, _, span = call
        if name is None:
            continue
        if target_name is not None and target_name != name:
            return None
        target_name = name
        spans[phase] = span
    return (target_name, spans) if target_name else None


def native_mirror_target(action):
    """The uniquely addressed emitted-mesh operand of a supported GE action."""
    parsed = _mirror_phases(action)
    return parsed[0] if parsed else None


def mirror_horizontal_signature(action, targets):
    """Match equal and opposite native yaw settings, with direction supplied by the button's binding."""
    mesh = native_mirror_target(action)
    if mesh is None or mesh not in targets.mirror_meshes:
        return None
    phases = []
    signs = set()
    for phase, command in _handlers(action):
        _, (method, args), _ = _mirror_call(command)
        if method == "setAngleOffset":
            # 2026-12-02: core/vehicle/mirror.lua::_mouseUpdate feeds the horizontal
            # mouse offset into z. setAngleOffset applies absolute Euler X/Z angles.
            if args[1][0] != "value" or args[2][0] != "value":
                return None
            try:
                pitch, yaw = float(args[1][1]), float(args[2][1])
            except ValueError:
                return None
            if not (isfinite(pitch) and isfinite(yaw)):
                return None
            if yaw != 0:
                signs.add(1 if yaw > 0 else -1)
            args = (*args[:2], ("yaw_magnitude", abs(yaw)), *args[3:])
        elif method != "focusOnMirror":
            return None
        phases.append((phase, action["ctx"], method, args))
    if len(signs) != 1:
        return None
    sign = signs.pop()
    return ("mirror_yaw", mesh, sign), ("mirror_yaw", mesh, -sign), tuple(phases)


def rebind_mirror_action(action, mesh_names):
    """Copy a native GE action with the mesh argument bound to its emitted name."""
    parsed = _mirror_phases(action)
    if not parsed or not isinstance(mesh_names, Mapping):
        return None
    name, spans = parsed
    emitted = mesh_names.get(name)
    # 2026-12-02: core/input/actions.lua::_replaceCmd expands these tokens
    # throughout the command, including within a Lua string literal.
    if (not isinstance(emitted, str) or not emitted.isprintable() or emitted == name or not emitted
            or _GAME_TOKENS.search(emitted)):
        return None
    changed = {}
    for phase, (start, end) in spans.items():
        command = action[phase]
        quote = command[start]
        escaped = emitted.replace("\\", "\\\\").replace(quote, "\\" + quote)
        changed[phase] = command[:start] + quote + escaped + quote + command[end:]
    return {**action, **changed}


def bilateral_signature(row, targets):
    """Return an endpoint, its opposite and the full operation after factoring out that endpoint."""
    control = action_signature(row)
    if control:
        name, calls = control
        if peer := targets.controllers.get(name):
            return ("controller", name), ("controller", peer), calls
        if name not in targets.shared:
            return None
        result = []
        endpoints = set()
        for phase, lookup, dispatch, method, args in calls:
            selectors = []
            for i, (kind, value) in enumerate(args):
                if kind != "string":
                    continue
                peer = _selector_peer(targets, value, method, row)
                if peer:
                    selectors.append((i, value, peer))
            if not selectors:
                result.append((phase, name, lookup, dispatch, method, args))
                continue
            if len(selectors) > 1:
                return None
            i, value, peer = selectors[0]
            endpoints.add((value, peer))
            result.append((phase, name, lookup, dispatch, method, args[:i] + (("selector",),) + args[i+1:]))
        if len(endpoints) == 1:
            value, peer = endpoints.pop()
            return ("selector", value), ("selector", peer), tuple(result)
        return None

    # 2026-12-02: core/input/actions.lua::executeCommand queues vlua in the
    # vehicle, and elua/tlua in GE. Only recognize the API in its own VM.
    if not isinstance(row, dict):
        return None
    ctx = row.get("ctx", "vlua")
    endpoints = set()
    result = []
    for phase, command in _handlers(row):
        if not isinstance(command, str):
            return None
        if ctx in ("elua", "tlua"):
            call = _mirror_call(command)
            if not call:
                return None
            name, operation, _ = call
            if name is None:
                result.append((phase, ctx, *operation))
                continue
            peer, family = targets.mirrors.get(name), "mirror"
        elif ctx == "vlua" and (match := _SIGNAL.fullmatch(command)):
            name = match[1] or match[3]
            peer, family = targets.signals.get(name), "electrics"
            operation = "write", _arguments(match[4])
        elif ctx == "vlua" and (match := _INPUT.fullmatch(command)):
            method, args = match[1], _arguments(match[2])
            if (method == "toggleEvent" and len(args) != 1 or method == "event" and not 2 <= len(args) <= 7
                    or args[0][0] != "string"):
                return None
            # 2026-12-02: vehicle/input.lua publishes state[k] as k .. "_input".
            name = args[0][1] + "_input"
            peer, family = targets.signals.get(name), "input"
            if not peer or not peer.endswith("_input"):
                return None
            operation = method, args[1:]
        else:
            return None
        if not peer:
            return None
        endpoints.add((family, name, peer))
        result.append((phase, ctx, *operation))
    if len(endpoints) != 1:
        return None
    family, name, peer = endpoints.pop()
    return (family, name), (family, peer), tuple(result)
