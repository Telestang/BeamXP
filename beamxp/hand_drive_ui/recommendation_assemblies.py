"""2026-11-05: Bounded assembly evidence from the selected JBeam slot trees.

Bindings establish neighbourhoods, not visual parenting. Only small, completely
owned supports or dedicated control mounts propagate a recommendation; a common
dashboard frame by itself never does. This reads topology, not the build planner.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from itertools import combinations

import numpy as np

from beamxp.core import sjson
from beamxp.recommendation_progress import cancel_check

from .recommendation_common import mesh_center, prop_func_role
from .recommendation_geometry import (
    cached_surface_symmetry,
    geometry_for_ids,
    surface_symmetric,
)
from .recommendation_pairing import resolve_side_twin
from .shared import core


@dataclass(frozen=True)
class AssemblyDeclaration:
    mesh: str
    part: str
    section: str
    row_index: int
    groups: tuple[str, ...] = ()
    nodes: frozenset[str] = frozenset()
    owned_nodes: frozenset[str] = frozenset()
    frame: tuple[str, ...] = ()
    func: str = ""
    configs: frozenset[str] = frozenset()
    repeated_owner: bool = False
    unresolved: bool = False
    placed: bool = False


@dataclass(frozen=True)
class ControlPanel:
    part: str
    meshes: frozenset[str]
    groups: tuple[str, ...]
    actions: frozenset[str]
    configs: frozenset[str]


@dataclass
class AssemblyEvidence:
    declarations_by_mesh: dict[str, tuple[AssemblyDeclaration, ...]] = field(default_factory=dict)
    meshes_by_part: dict[str, frozenset[str]] = field(default_factory=dict)
    part_configs: dict[str, frozenset[str]] = field(default_factory=dict)
    parents_by_config: dict[tuple[str, str], frozenset[str]] = field(default_factory=dict)
    nodes_by_config: dict[str, dict[str, tuple[str, tuple[str, ...]]]] = field(default_factory=dict)
    control_panels: tuple[ControlPanel, ...] = ()
    remote_actuator_meshes: frozenset[str] = frozenset()
    mechanical_steering_meshes: frozenset[str] = frozenset()
    mechanical_steering_sources: dict[str, frozenset[str]] = field(default_factory=dict)
    console_mounts_by_powertrain_part: dict[str, dict[str, bool]] = field(default_factory=dict)

    def configs(self, mesh):
        return frozenset(c for d in self.declarations_by_mesh.get(mesh, ()) for c in d.configs)


# 2026-11-05: events.lua/processTriggerEventLinks consumes these inputAction
# identifiers. An action gives a panel its role, not its required handed pose.
_DRIVER_ACTIONS = frozenset({
    "common:activateStarterMotor", "common:setIgnitionLevel3Momentary",
    "common:toggle_foglights", "common:toggle_headlights",
    "common:toggle_hazard_signal", "common:toggleESCMode", "common:parkingbrake",
})
_PEDAL_FUNCS = frozenset({"brake", "throttle", "clutch"})
_PASSIVE_FUNCS = frozenset({"", "dummy", "0"})
_SECTIONS = ("nodes", "flexbodies", "props", "controller", "triggers2", "triggerEventLinks2", "hydros", "torsionHydros", "powertrain")
_STRUCTURAL_KEYS = frozenset({
    "id", "group", "mesh", "[group]:", "idRef:", "idX:", "idY:", "func", "disable",
    "fileName", "rearSteeringOutputElectricsName", "inputAction", "triggerId:triggers2",
    "pos", "rot", "scale", "nodeMove", "nodeOffset", "nodeRotate", "variables",
    "inputSource", "id1:", "id2:", "id3:", "id4:",
})
_VARIABLE_RE = re.compile(r"\$[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")


def _part_tables(context, part):
    """Read relevant columns once, avoiding repeatedly decoding every beam."""
    body = context.part_body_index.get(part, ("", ""))[0]
    tables = {}
    for section in _SECTIONS:
        if f'"{section}"' not in body:
            tables[section] = ()
            continue
        text = core.part_named_array_for_context(context, part, section) or "[]"
        keys = {"type", "name", "disable"} if section == "powertrain" else _STRUCTURAL_KEYS
        tables[section] = tuple(
            {key: value for key, value in row.items() if key in keys}
            for row in core.iter_jbeam_table_rows(text)
        )
    return tables


def _contains_expression(value):
    if isinstance(value, str):
        return "$" in value
    if isinstance(value, dict):
        return any(_contains_expression(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_expression(item) for item in value)
    return False


def _nonidentity_placement(row):
    for name in ("pos", "rot", "scale", "nodeMove", "nodeOffset", "nodeRotate"):
        value = row.get(name)
        if value is None:
            continue
        identity = 1 if name == "scale" else 0
        if not isinstance(value, dict) or any(
                not isinstance(item, (int, float)) or item != identity for item in value.values()):
            return True
    return False


def _instance_tables(tables, selected, instance, variables=None):
    inherited = {}
    for option in core.part_instance_options(instance):
        try:
            value = sjson.decode(option)
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict):
            inherited.update({key: value for key, value in value.items() if key in _STRUCTURAL_KEYS})
    result = {}
    for section, rows in tables.items():
        resolved = []
        for row in rows:
            effective = {**inherited, **row} if inherited else row
            if _contains_expression(effective):
                if variables is None:
                    variables = core.part_instance_variable_scope(selected, instance)
                try:
                    # 2026-11-05: The existing resolver handles source variables;
                    # conversion settings and saved recommended answers are absent.
                    effective = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(effective), variables))
                except (ValueError, TypeError):
                    effective = dict(effective)
            if effective.get("disable") is True:
                continue
            local = effective.get("variables")
            if isinstance(local, dict) and local.get("disable") is True:
                continue
            names = [effective.get("mesh")]
            source_mesh = row.get("mesh")
            if isinstance(source_mesh, str) and source_mesh.startswith("$=") and "random" in source_mesh:
                # 2026-11-05: expressionParser.lua exposes random mesh choices;
                # all possible alternatives need the same binding evidence.
                names = [name for name in core.expression_alternatives(source_mesh, variables or {})
                         if isinstance(name, str)] or names
            if section in {"props", "flexbodies"}:
                resolved.extend({**effective, "mesh": name} for name in names)
            else:
                resolved.append(effective)
        result[section] = resolved
    return result


def _shares_console_mount(context, visual, control, nodes):
    if control.nodes <= visual.nodes:
        return True
    # 2026-11-29: The ETK-I lever references ungrouped bodyshell nodes. Its
    # bezel binds to other nodes on that same shell. Confirm both the external
    # support owner and local placement before borrowing the lever's role.
    if (visual.section != "flexbodies" or not visual.nodes or visual.owned_nodes
            or visual.placed or control.placed or visual.mesh in context.variant_dependent_meshes
            or control.mesh in context.variant_dependent_meshes or any(nodes[n][1] for n in control.nodes)):
        return False
    owners = {nodes[n][0] for n in control.nodes}
    shared_groups = {g for n in visual.nodes if nodes[n][0] in owners for g in nodes[n][1]}
    if len(owners) != 1 or not set(visual.groups) <= shared_groups:
        return False
    source = context.preview_by_id.get(control.mesh, {}).get("bounds")
    target = context.preview_by_id.get(visual.mesh, {}).get("bounds")
    return source is not None and target is not None and len(source) == len(target) == 2 and all(
        source[0][axis] <= target[1][axis] and target[0][axis] <= source[1][axis] for axis in range(3))


def assembly_evidence(context, config_names=()):
    """Topology for actual selected part occurrences, cached on the context."""
    index = getattr(context, "part_body_index", {})
    if not index:
        return AssemblyEvidence()
    configs = tuple(sorted(set(config_names)))
    key = (id(index), len(index), configs)
    cached = getattr(context, "_recommendation_assembly_evidence", None)
    if cached is not None and cached[0] == key:
        return cached[1]

    # 2026-11-05: Virtual fitments share immutable source tables and exact
    # option/variable-keyed row resolutions. Membership and ownership remain
    # local to each fitted configuration; ordinary calls keep their local cache.
    inputs = getattr(context, "_recommendation_assembly_inputs", None)
    if inputs is None:
        inputs = {}
    tables = inputs.setdefault("tables", {})
    table_variables = inputs.setdefault("variables", {})
    resolved_instances = inputs.setdefault("instances", {})
    declarations, parents, all_nodes = {}, {}, {}
    part_configs, meshes_by_part = defaultdict(set), defaultdict(set)
    panels, remote_parts, mechanical_roots = {}, set(), defaultdict(set)
    console_mounts = {}
    check = cancel_check(context)
    for config in configs or ("",):
        check()
        if config:
            try:
                selected = core.selected_parts_for_config(context, config)
            except (KeyError, ValueError, OSError):
                continue
        else:
            selected = {"parts": set(index)}
        # 2026-11-05: slotSystem.lua/fillSlots_rec defines active membership;
        # tableSchema.lua/processJbeamTableRow lets the final node row own an id.
        instances = core.selected_part_instances(selected)
        repeats = Counter(str(instance.get("part_id")) for instance in instances)
        part_for_instance = {i.get("instance_id"): str(i.get("part_id")) for i in instances}
        nodes, instance_rows, group_nodes = {}, [], defaultdict(set)
        for instance in instances:
            part = str(instance.get("part_id") or "")
            if part not in index:
                continue
            part_configs[part].add(config)
            parent = part_for_instance.get(instance.get("parent_instance_id"))
            if parent:
                parents.setdefault((config, part), set()).add(parent)
            if part not in tables:
                tables[part] = _part_tables(context, part)
                source = json.dumps(tables[part])
                table_variables[part] = (set(_VARIABLE_RE.findall(source)), "$." in source)
            options = core.part_instance_options(instance)
            names, dynamic = table_variables[part]
            option_source = " ".join(options)
            variables = core.part_instance_variable_scope(selected, instance)
            relevant = names | set(_VARIABLE_RE.findall(option_source))
            # 2026-11-05: Trim variants often select the same part with the same
            # structural variables. Reuse that topology without re-resolving
            # thousands of rows; inherited transforms remain part of the key.
            if dynamic or "$." in option_source:
                needed = variables.keys()
            else:
                needed = relevant & variables.keys()
                for dependency in relevant - variables.keys():
                    needed.update(name for name in variables
                                  if name.startswith(dependency + ".") or dependency.startswith(name + "."))
            variable_key = tuple(sorted((name, repr(variables[name])) for name in needed))
            instance_key = (part, options, variable_key)
            if instance_key not in resolved_instances:
                resolved_instances[instance_key] = _instance_tables(tables[part], selected, instance, variables)
            resolved = resolved_instances[instance_key]
            instance_rows.append((part, resolved))
            for row in resolved["nodes"]:
                node = row.get("id")
                if isinstance(node, str) and node and not _contains_expression(row):
                    nodes[node] = (part, tuple(sorted(core.jbeam_group_names(row.get("group")))))
        # 2026-11-11: Index the final owner after all duplicate IDs have been
        # resolved. Every part otherwise rescans the entire vehicle's nodes.
        nodes_by_part = defaultdict(set)
        for node, (owner, groups) in nodes.items():
            nodes_by_part[owner].add(node)
            for group in groups:
                group_nodes[group].add(node)
        all_nodes[config] = nodes

        for part, resolved in instance_rows:
            own_nodes = nodes_by_part[part]
            visuals = []
            for section in ("flexbodies", "props"):
                for row_index, row in enumerate(resolved[section]):
                    mesh = row.get("mesh")
                    if mesh not in context.objects:
                        continue
                    groups = tuple(sorted(core.jbeam_group_names(row.get("[group]:")))) if section == "flexbodies" else ()
                    frame = tuple(str(row.get(name) or "") for name in ("idRef:", "idX:", "idY:")) if section == "props" else ()
                    bound = set().union(*(group_nodes[g] for g in groups)) if groups else set(frame) - {""}
                    unresolved = _contains_expression(row) or (
                        section == "props" and (len(set(frame)) != 3 or not bound <= nodes.keys())
                    ) or (section == "flexbodies" and any(g not in group_nodes or not group_nodes[g] for g in groups))
                    fact = AssemblyDeclaration(
                        mesh, part, section, row_index, groups, frozenset(bound),
                        frozenset(bound & own_nodes), frame, str(row.get("func") or ""),
                        repeated_owner=repeats[part] != 1, unresolved=unresolved,
                        placed=_nonidentity_placement(row),
                    )
                    declarations.setdefault(fact, set()).add(config)
                    meshes_by_part[part].add(mesh)
                    visuals.append(fact)
            if visuals and any(device.get("type") and device.get("name") for device in resolved["powertrain"]):
                # 2026-11-29: powertrain.lua/init reads the devices; meshs.lua/processProps
                # and processFlexbodies place the selector and its housing on their own
                # nodes. A gearbox part can also declare the casing on a separate mount.
                mounts = console_mounts.setdefault(part, {})
                controls = [d for d in visuals if d.section == "props" and len(d.nodes) == 3
                            and not d.unresolved and not d.repeated_owner and prop_func_role({d.func}) == "centre"]
                for d in visuals:
                    supported = not d.unresolved and not d.repeated_owner and any(
                        _shares_console_mount(context, d, control, nodes) for control in controls)
                    mounts[d.mesh] = mounts.get(d.mesh, True) and supported
            # 2026-11-05: rearWheelSteering.lua/init chooses the output channel;
            # its updateGFXFeedForward drives an auxiliary axle, not the wheel.
            if any(row.get("fileName") == "steering/rearWheelSteering" for row in resolved["controller"]):
                remote_parts.add(part)
            # 2026-11-06: nodeBeam.lua/processHydros and stage2.lua/
            # processTorsionhydros both default inputSource to steering;
            # vehicle/hydros.lua/init normalizes it to steering_input.
            for section in ("hydros", "torsionHydros"):
                for row in resolved[section]:
                    channel = row.get("inputSource", "steering")
                    refs = {row.get(name) for name in ("id1:", "id2:", "id3:", "id4:") if row.get(name)}
                    if channel in {"steering", "steering_input"} and refs and refs <= nodes.keys():
                        mechanical_roots[config].add(part)
            trigger_ids = {str(row["id"]) for row in resolved["triggers2"] if row.get("id") is not None}
            actions = frozenset(str(row["inputAction"]) for row in resolved["triggerEventLinks2"]
                                if row.get("inputAction") in _DRIVER_ACTIONS
                                and str(row.get("triggerId:triggers2")) in trigger_ids)
            bindings = {fact.groups for fact in visuals}
            if (actions and not own_nodes and repeats[part] == 1 and visuals
                    and all(fact.section == "flexbodies" and not fact.unresolved for fact in visuals)
                    and len(bindings) == 1 and next(iter(bindings))):
                panel = ControlPanel(part, frozenset(v.mesh for v in visuals), next(iter(bindings)), actions, frozenset())
                panels.setdefault(panel, set()).add(config)

    by_mesh = defaultdict(list)
    for fact, scope in declarations.items():
        by_mesh[fact.mesh].append(replace(fact, configs=frozenset(scope)))
    remote = frozenset(mesh for mesh, facts in by_mesh.items()
                       if all(fact.part in remote_parts and fact.func not in {"steering", *_PEDAL_FUNCS} for fact in facts))
    result = AssemblyEvidence(
        {mesh: tuple(facts) for mesh, facts in by_mesh.items()},
        {part: frozenset(meshes) for part, meshes in meshes_by_part.items()},
        {part: frozenset(scope) for part, scope in part_configs.items()},
        {key: frozenset(values) for key, values in parents.items()}, all_nodes,
        tuple(replace(panel, configs=frozenset(scope)) for panel, scope in panels.items()), remote,
    )
    result.mechanical_steering_sources = _mechanical_sources(result, mechanical_roots)
    result.console_mounts_by_powertrain_part = console_mounts
    result.mechanical_steering_meshes = frozenset(result.mechanical_steering_sources)
    context._recommendation_assembly_evidence = (key, result)
    return result


def _scoped_declarations(evidence, available):
    by_config = defaultdict(list)
    for mesh in available:
        for fact in evidence.declarations_by_mesh.get(mesh, ()):
            for config in fact.configs:
                by_config[config].append(fact)
    return by_config


def _single_instance(evidence, mesh):
    occurrences = Counter()
    for fact in evidence.declarations_by_mesh.get(mesh, ()):
        if fact.repeated_owner or fact.unresolved:
            return False
        occurrences.update(fact.configs)
    return bool(occurrences) and max(occurrences.values()) == 1


def _signature(row):
    return (row.get("mode"), *(row.get(key) for key in ("offset", "offsetY", "offsetZ")))


def _action(source, mesh, reason, provenance):
    return {
        "kind": "single", "object_id": mesh, "source_id": "", "mode": source["mode"],
        "reason": reason, "confidence": "high", "equivalent": False, "pair_kind": "",
        "evidence": provenance,
        **{key: source[key] for key in ("offset", "offsetY", "offsetZ") if key in source},
    }


def _descends(evidence, config, child, parent):
    frontier, seen = [child], set()
    while frontier:
        part = frontier.pop()
        if part == parent:
            return True
        if part not in seen:
            seen.add(part)
            frontier.extend(evidence.parents_by_config.get((config, part), ()))
    return False


def _mechanical_sources(evidence, roots_by_config):
    """Identify bounded actuator owners and their direct binding consumers."""
    offered = defaultdict(lambda: defaultdict(set))
    covered = defaultdict(lambda: defaultdict(set))
    for config, declarations in _scoped_declarations(evidence, evidence.declarations_by_mesh).items():
        nodes = evidence.nodes_by_config.get(config, {})
        owners, groups = defaultdict(set), defaultdict(set)
        by_part = defaultdict(list)
        for node, (owner, binding) in nodes.items():
            owners[owner].add(node)
            for group in binding:
                groups[group].add(node)
        for fact in declarations:
            by_part[fact.part].append(fact)
        for root in roots_by_config.get(config, ()):
            if root in {d.part for mesh in evidence.remote_actuator_meshes for d in evidence.declarations_by_mesh[mesh]}:
                continue
            root_nodes = owners[root]
            if not root_nodes or len(root_nodes) > 64 or len(by_part[root]) > 32:
                continue
            dedicated = {group for group, members in groups.items() if members and members <= root_nodes}
            parts = {root}
            for part, facts in by_part.items():
                if not owners[part] or len(owners[part]) > 32 or len(facts) > 20:
                    continue
                # 2026-11-05: A second mechanical owner may consume the main
                # actuator's dedicated support, as a linked auxiliary axle
                # does. One direct consumer is bounded; a beam flood is not.
                if any(set(d.groups) & dedicated for d in facts):
                    parts.add(part)
            for fact in declarations:
                if (fact.repeated_owner or fact.unresolved or not fact.nodes
                        or fact.part not in parts and not _descends(evidence, config, fact.part, root)):
                    continue
                offered[fact.mesh][config].add(root)
                covered[fact.mesh][config].add(fact)
    return {mesh: frozenset(root for roots in configs.values() for root in roots)
            for mesh, configs in offered.items()
            if frozenset(configs) == evidence.configs(mesh)
            and all(fact in covered[mesh][config]
                    for fact in evidence.declarations_by_mesh[mesh] for config in fact.configs)}


def dedicated_control_groups(evidence, available):
    """Return scoped mounts justified by a steering frame or a pedalbox owner."""
    groups = {}
    single = {mesh for mesh in available if _single_instance(evidence, mesh)}
    for config, declarations in _scoped_declarations(evidence, single).items():
        nodes = evidence.nodes_by_config.get(config, {})
        members = defaultdict(set)
        for node, (_owner, bound) in nodes.items():
            for group in bound:
                members[group].add(node)
        safe = [d for d in declarations if not d.repeated_owner and not d.unresolved]
        for seed in safe:
            if seed.func == "steering" and len(seed.nodes) == 3:
                supports = [frozenset(value) for value in members.values() if value == seed.nodes]
                role, owners = "steering", None
            elif seed.func in _PEDAL_FUNCS and len(seed.nodes) == 3:
                owners = {nodes[node][0] for node in seed.nodes if node in nodes}
                if len(owners) != 1:
                    continue
                owner = next(iter(owners))
                owned = frozenset(node for node, (part, _bound) in nodes.items() if part == owner)
                supports = [owned] if 3 <= len(owned) <= 8 and seed.nodes <= owned else []
                role = "pedals"
            else:
                continue
            for support in supports:
                attached = [d for d in safe if d.nodes and d.nodes <= support
                            and (d.section == "props" and len(d.nodes) == 3 or d.nodes == support)
                            and (owners is None or any(_descends(evidence, config, d.part, o) for o in owners))]
                if role == "pedals":
                    attached = [d for d in attached if d.func in _PASSIVE_FUNCS | _PEDAL_FUNCS]
                    if not {"brake", "throttle"} <= {d.func for d in attached}:
                        continue
                else:
                    attached = [d for d in attached if prop_func_role(frozenset({d.func})) != "centre"]
                if not 2 <= len({d.mesh for d in attached}) <= 32:
                    continue
                channels = {"steering"} if role == "steering" else _PEDAL_FUNCS
                seeds = frozenset(d.mesh for d in attached if d.func in channels)
                key = (role, frozenset(d.mesh for d in attached), seeds, support)
                groups.setdefault(key, set()).add(config)
    return tuple({"role": role, "meshes": meshes, "seeds": seeds, "nodes": nodes,
                  "configs": frozenset(configs)}
                 for (role, meshes, seeds, nodes), configs in groups.items())


def _refine_controls(evidence, available, rows, target_ids=None):
    proposals = defaultdict(list)
    for group in dedicated_control_groups(evidence, available):
        sources = [rows[mesh] for mesh in group["seeds"] if mesh in rows and rows[mesh].get("kind") == "single"]
        if not sources or len({_signature(row) for row in sources}) != 1:
            continue
        source = sources[0]
        if source.get("mode") != core.MODE_TRANSLATE:
            continue
        for mesh in group["meshes"] - group["seeds"]:
            proposals[mesh].append((source, group))
    for mesh, offers in proposals.items():
        if target_ids is not None and mesh not in target_ids:
            continue
        scope = frozenset(config for _source, group in offers for config in group["configs"])
        if scope != evidence.configs(mesh) or len({_signature(source) for source, _group in offers}) != 1:
            continue
        existing = rows.get(mesh)
        if existing is not None and existing.get("kind") != "single":
            continue
        if existing is not None and existing.get("mode") == core.MODE_SKIP:
            continue
        source, group = offers[0]
        # 2026-11-05: A dedicated physical mount outranks a heuristic shape
        # choice, but an explicit symmetric Skip or a handed pair is retained.
        if existing is not None and _signature(existing) == _signature(source):
            continue
        reason = f"dedicated {group['role']} mount; preserves its controls and support as one assembly"
        retained = {key: value for key, value in (existing or {}).items()
                    if key not in {"offset", "offsetY", "offsetZ"}}
        rows[mesh] = {**retained, **_action(source, mesh, reason, {
            "kind": "dedicated_control_mount", "seeds": sorted({m for _s, g in offers for m in g["seeds"]}),
            "configs": sorted(scope), "nodes": sorted(group["nodes"]),
        })}


def _fitted_visual_groups(declarations):
    # 2026-12-01: A part's declaration can vary by trim. Reuse a support
    # decision only for configurations with exactly the same fitted rows.
    common = declarations[0].configs
    if all(fact.configs == common for fact in declarations):
        if common:
            yield declarations, common
        return
    fitted = defaultdict(list)
    for index, fact in enumerate(declarations):
        for config in fact.configs:
            fitted[config].append(index)
    groups = defaultdict(set)
    for config, indices in fitted.items():
        groups[tuple(indices)].add(config)
    for indices, configs in groups.items():
        yield [declarations[i] for i in indices], configs


def _assembly_edges(evidence, available, rows):
    edges = defaultdict(set)
    single = {mesh for mesh in available if _single_instance(evidence, mesh)}
    owners = defaultdict(list)
    moving_configs = defaultdict(set)
    for mesh in available:
        moving = rows.get(mesh, {}).get("mode", core.MODE_SKIP) != core.MODE_SKIP
        for fact in evidence.declarations_by_mesh.get(mesh, ()):
            owners[fact.part].append(fact)
            if moving:
                for node in fact.owned_nodes:
                    moving_configs[node].add(fact.configs)
    for part, declarations in owners.items():
        for visuals, configs in _fitted_visual_groups(declarations):
            if any(d.repeated_owner or d.unresolved for d in visuals):
                continue
            flexes = [d for d in visuals if d.section == "flexbodies"]
            supports = {d.nodes for d in flexes if 3 <= len(d.nodes) <= 32 and d.nodes == d.owned_nodes}
            for support in supports:
                same = [d for d in flexes if d.nodes == support]
                if len({d.mesh for d in same}) > 8:
                    continue
                if len(support) <= 8:
                    same.extend(d for d in visuals if d.section == "props" and len(d.nodes) == 3 and d.nodes <= support)
                _connect(edges, [d for d in same if d.mesh in single], configs, "complete_owned_support", part)
            signatures = {(d.nodes, d.owned_nodes) for d in visuals}
            if (2 <= len({d.mesh for d in visuals}) <= 8 and len(flexes) == len(visuals)
                    and len(signatures) == 1):
                support, owned = next(iter(signatures))
                parent = support - owned
                if 3 <= len(owned) <= 32 and parent:
                    stationary = set(configs)
                    for node in parent:
                        for moving_scope in moving_configs.get(node, ()):
                            stationary.difference_update(moving_scope)
                    if stationary:
                        _connect(edges, [d for d in visuals if d.mesh in single], stationary,
                                 "owned_support_with_stationary_parent", part)
    return edges


def _connect(edges, declarations, configs, rule, owner):
    roles = sorted((d.mesh, prop_func_role(frozenset({d.func}))) for d in declarations)
    for (left, left_role), (right, right_role) in combinations(roles, 2):
        if left != right and not (left_role and right_role and left_role != right_role):
            edges[(left, right, rule, owner)].update(configs)


def _propagate(evidence, available, rows, target_ids=None):
    graphs = defaultdict(lambda: defaultdict(set))
    for (left, right, _rule, _owner), configs in _assembly_edges(evidence, available, rows).items():
        for config in configs:
            graphs[config][left].add(right)
            graphs[config][right].add(left)
    offers = defaultdict(list)
    # 2026-11-05: Resolve whole components against the original seeds, rather
    # than iteratively adopting a choice that later encounters a conflicting one.
    for config, graph in graphs.items():
        visited = set()
        for start in sorted(graph):
            if start in visited:
                continue
            pending, component = [start], set()
            while pending:
                node = pending.pop()
                if node in component:
                    continue
                component.add(node)
                pending.extend(graph[node] - component)
            visited.update(component)
            if len(component) > 32:
                continue
            roles = {prop_func_role(frozenset({fact.func}))
                     for mesh in component for fact in evidence.declarations_by_mesh.get(mesh, ())
                     if config in fact.configs} - {""}
            if len(roles) > 1:
                continue
            seeds = sorted(component & rows.keys())
            if not seeds or len({_signature(rows[mesh]) for mesh in seeds}) != 1:
                continue
            source = rows[seeds[0]]
            if source.get("kind") != "single" or source.get("mode") not in {core.MODE_MIRROR, core.MODE_TRANSLATE}:
                continue
            for mesh in component - rows.keys():
                offers[mesh].append((config, source, seeds))
    for mesh, proposals in offers.items():
        if target_ids is not None and mesh not in target_ids:
            continue
        if (frozenset(config for config, _source, _seeds in proposals) != evidence.configs(mesh)
                or len({_signature(source) for _config, source, _seeds in proposals}) != 1):
            continue
        rows[mesh] = _action(proposals[0][1], mesh, "shares a small, owned JBeam support with the transformed assembly", {
            "kind": "owned_support", "seeds": sorted({seed for _c, _s, seeds in proposals for seed in seeds}),
            "configs": sorted(evidence.configs(mesh)),
        })


def refine_assembly_recommendations(context, available, config_names, recommendations, *, target_ids=None):
    """Refine in place and return rows, preserving independent layout choices."""
    evidence = assembly_evidence(context, config_names)
    available = set(available)
    rows = {}
    for row in recommendations:
        if row.get("kind") in {"single", "pair", "equivalent"}:
            rows[str(row["object_id"])] = row
            if row.get("source_id"):
                rows[str(row["source_id"])] = row
    removed = {mesh for mesh in evidence.remote_actuator_meshes
               if mesh in rows and rows[mesh].get("kind") == "single"
               and (target_ids is None or mesh in target_ids)}
    for mesh in removed:
        del rows[mesh]
    _refine_controls(evidence, available, rows, target_ids)
    _propagate(evidence, available - removed, rows, target_ids)
    output, seen = [], set()
    for old in recommendations:
        if old.get("kind") in {"single", "pair", "equivalent"}:
            mesh = str(old["object_id"])
            row = rows.get(mesh)
            if row is None:
                continue
            seen.add(mesh)
            if row.get("source_id"):
                seen.add(str(row["source_id"]))
            output.append(row)
        else:
            output.append(old)
    output.extend(rows[mesh] for mesh in sorted(rows.keys() - seen))
    recommendations[:] = output
    return recommendations


def preserve_supported_pedal_placement(recommendations, assembly, available, delta, *, target_ids=None):
    """Keep a physically owned pedalbank at its authored position from the wheel."""
    if delta <= 0:
        return recommendations
    rows = {str(row["object_id"]): row for row in recommendations if row.get("kind") == "single"}
    scopes = defaultdict(set)
    for group in dedicated_control_groups(assembly, available):
        if group["role"] != "pedals":
            continue
        for mesh in group["meshes"]:
            scopes[mesh].update(group["configs"])
    for mesh, configs in scopes.items():
        if target_ids is not None and mesh not in target_ids:
            continue
        row = rows.get(mesh)
        if (row is None or row.get("mode") != core.MODE_TRANSLATE
                or frozenset(configs) != assembly.configs(mesh)):
            continue
        # 2026-11-05: An owned pedalbox is a rigid station installation. The
        # steering displacement preserves that source installation and all its
        # linkage spacing; independent props in a broad body frame do not earn
        # this constraint and retain the separate geometric pedal policy.
        if row.get("offset") is not None and abs(float(row["offset"]) - delta) > 1e-6:
            row["offset"] = delta
            row["reason"] = "owned pedalbox preserves its source placement relative to the steering wheel"
            row["evidence"] = {"kind": "owned_pedal_station", "configs": sorted(configs)}
    return recommendations


def refine_mechanical_steering(context, available, recommendations, assembly, reference, center_x, *, target_ids=None):
    """Reflect asymmetric steering mechanics below the pedal station."""
    wheel = mesh_center(context, reference) if reference else None
    if wheel is None:
        return recommendations
    available = set(available)
    pedals_by_config = defaultdict(list)
    for mesh in available:
        at = mesh_center(context, mesh)
        if at is None:
            continue
        for declaration in assembly.declarations_by_mesh.get(mesh, ()):
            if declaration.func in _PEDAL_FUNCS:
                for config in declaration.configs:
                    pedals_by_config[config].append(at[2])
    eligible = set()
    for mesh in assembly.mechanical_steering_meshes & available:
        at = mesh_center(context, mesh)
        bounds = context.preview_by_id.get(mesh, {}).get("bounds")
        configs = assembly.configs(mesh)
        if at is None or not bounds or not configs:
            continue
        # 2026-11-05: A source actuator may also declare the upper column.
        # Only geometry clearly below its coexisting pedals and wheel belongs
        # to this mechanical policy; cabin column/stalk choices stay separate.
        if (float(bounds[1][2]) < wheel[2] - .15
                and all(pedals_by_config[config]
                        and at[2] < min(pedals_by_config[config]) - .05 for config in configs)):
            eligible.add(mesh)
    candidates = set(eligible)
    if target_ids is not None:
        # 2026-11-05: Whole actuator symmetry still needs every member, but
        # unrelated active mechanisms do not need another geometry query.
        sources = set().union(*(assembly.mechanical_steering_sources.get(mesh, ())
                                for mesh in eligible & target_ids))
        needed = {mesh for mesh in eligible if sources & assembly.mechanical_steering_sources.get(mesh, frozenset())}
    else:
        needed = eligible
    geometry = geometry_for_ids(context, sorted(needed)) if needed else {}
    eligible &= geometry.keys()
    symmetric_groups = {}
    groups_by_scope = defaultdict(set)
    cached_groups = getattr(context, "_recommendation_mechanical_symmetry", None)
    if cached_groups is None:
        cached_groups = {}
        context._recommendation_mechanical_symmetry = cached_groups
    for mesh in eligible:
        for config in assembly.configs(mesh):
            for source in assembly.mechanical_steering_sources.get(mesh, ()):
                if config not in assembly.part_configs.get(source, ()):
                    continue
                members = frozenset(other for other in candidates if config in assembly.configs(other)
                                    and source in assembly.mechanical_steering_sources.get(other, ()))
                groups_by_scope[mesh, config].add(members)
                if members not in symmetric_groups:
                    cache_key = (id(assembly), id(context.preview_by_id), tuple(sorted(members)), float(center_x))
                    if cache_key in cached_groups:
                        symmetric_groups[members] = cached_groups[cache_key]
                    elif members <= geometry.keys():
                        combined = np.concatenate([geometry[other]["triangles"] for other in sorted(members)])
                        symmetric_groups[members] = surface_symmetric(combined, center_x)
                    else:
                        symmetric_groups[members] = None
                    cached_groups[cache_key] = symmetric_groups[members]
    rows = {str(row["object_id"]): row for row in recommendations
            if row.get("kind") in {"single", "pair", "equivalent"}}
    protected = {str(row[key]) for row in recommendations if row.get("kind") in {"pair", "equivalent"}
                 for key in ("object_id", "source_id") if row.get(key)}
    replaced = {}
    for mesh in sorted(eligible):
        if target_ids is not None and mesh not in target_ids:
            continue
        old = rows.get(mesh)
        if mesh in protected:
            continue
        own_symmetry = cached_surface_symmetry(geometry[mesh], center_x)
        if own_symmetry is None:
            continue
        scoped_symmetry = []
        for config in assembly.configs(mesh):
            groups = groups_by_scope[mesh, config]
            scoped_symmetry.append(bool(groups) and all(symmetric_groups[members] for members in groups))
        symmetric = own_symmetry or all(scoped_symmetry)
        if symmetric and old is None:
            continue
        if old is not None and old.get("mode") == core.MODE_SKIP:
            continue
        mode = core.MODE_SKIP if symmetric else core.MODE_MIRROR
        if old is not None and old.get("mode") == mode:
            continue
        replaced[mesh] = _action({"mode": mode}, mesh,
                                 "steering mechanism is symmetric as a complete assembly" if symmetric else
                                 "asymmetric steering actuator assembly below the driver station", {
                                     "kind": "mechanical_steering", "parts": sorted(assembly.mechanical_steering_sources[mesh]),
                                     "configs": sorted(assembly.configs(mesh)),
                                 })
    recommendations[:] = [replaced.pop(str(row.get("object_id")), row)
                           if row.get("kind") in {"single", "pair", "equivalent"} else row
                           for row in recommendations]
    recommendations.extend(replaced[mesh] for mesh in sorted(replaced))
    _reflect_steering_attachments(context, available, recommendations, assembly, center_x, target_ids=target_ids)
    return recommendations


def _steering_attachment_scopes(context, assembly):
    key = id(assembly)
    cached = getattr(context, "_recommendation_steering_attachment_scopes", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    by_config = _scoped_declarations(assembly, assembly.declarations_by_mesh)
    mechanical_parts = defaultdict(set)
    for mesh in assembly.mechanical_steering_meshes:
        for fact in assembly.declarations_by_mesh.get(mesh, ()):
            for config in fact.configs:
                mechanical_parts[config].add(fact.part)
    tables, hits = {}, defaultdict(set)
    for config, parts in mechanical_parts.items():
        selected = core.selected_parts_for_config(context, config) if config else {"parts": set(context.part_body_index)}
        nodes = assembly.nodes_by_config.get(config, {})
        for instance in core.selected_part_instances(selected):
            part = str(instance.get("part_id") or "")
            if part not in parts:
                continue
            own = {node for node, (owner, _groups) in nodes.items() if owner == part}
            if part not in tables:
                text = core.part_named_array_for_context(context, part, "beams") or "[]"
                tables[part] = {"beams": tuple({key: value for key, value in row.items()
                                                if key in {"id1:", "id2:", "disable", "variables"}}
                                               for row in core.iter_jbeam_table_rows(text))}
            foreign = set()
            for row in _instance_tables(tables[part], selected, instance)["beams"]:
                left, right = row.get("id1:"), row.get("id2:")
                if (left in own) != (right in own):
                    foreign.add(right if left in own else left)
            for fact in by_config[config]:
                if (fact.part == part or fact.section != "flexbodies" or fact.repeated_owner or fact.unresolved
                        or not 3 <= len(fact.nodes) <= 8 or fact.nodes != fact.owned_nodes):
                    continue
                # 2026-11-05: nodeBeam.lua creates the authored endpoint links.
                # Majority-node attachment identifies a compact mounting body;
                # touching one axle/frame anchor does not make it a follower.
                if len(fact.nodes & foreign) >= max(2, (len(fact.nodes) + 1) // 2):
                    hits[(fact.mesh, fact.part, part)].add(config)
    result = {key: frozenset(configs) for key, configs in hits.items()}
    context._recommendation_steering_attachment_scopes = key, result
    return result


def _reflect_steering_attachments(context, available, recommendations, assembly, center_x, *, target_ids=None):
    if target_ids is not None and not any(
            fact.section == "flexbodies" and fact.nodes == fact.owned_nodes and 3 <= len(fact.nodes) <= 8
            for mesh in target_ids for fact in assembly.declarations_by_mesh.get(mesh, ())):
        return
    scopes = _steering_attachment_scopes(context, assembly)
    single_rows = {str(row["object_id"]): row for row in recommendations if row.get("kind") == "single"}
    protected = {str(row[key]) for row in recommendations if row.get("kind") in {"pair", "equivalent"}
                 for key in ("object_id", "source_id") if row.get(key)}
    if target_ids is not None:
        protected.update(single_rows.keys() - target_ids)
    offered = defaultdict(set)
    for (mesh, owner, source_part), configs in scopes.items():
        if mesh not in available or mesh in protected:
            continue
        source_meshes = {m for m in assembly.mechanical_steering_meshes
                         if any(d.part == source_part for d in assembly.declarations_by_mesh.get(m, ()))}
        if not any(single_rows.get(source, {}).get("mode") == core.MODE_MIRROR for source in source_meshes):
            continue
        twin = resolve_side_twin(context, mesh, available, center_x)
        if not twin or twin in protected or assembly.configs(mesh) != assembly.configs(twin):
            continue
        first = context.preview_by_id.get(mesh, {}).get("bounds")
        second = context.preview_by_id.get(twin, {}).get("bounds")
        if first is None or second is None:
            continue
        first_center, second_center = mesh_center(context, mesh), mesh_center(context, twin)
        if (first_center is None or second_center is None
                or abs(first_center[1] - second_center[1]) > .1 or abs(first_center[2] - second_center[2]) > .1):
            continue
        if not (first[0][0] > center_x + .05 and second[1][0] < center_x - .05
                or second[0][0] > center_x + .05 and first[1][0] < center_x - .05):
            continue
        for config in configs:
            other = [d for d in assembly.declarations_by_mesh.get(twin, ()) if config in d.configs]
            if any(d.part == owner and d.section == "flexbodies" and d.nodes == d.owned_nodes
                   and 3 <= len(d.nodes) <= 8 and not d.repeated_owner and not d.unresolved for d in other):
                offered[tuple(sorted((mesh, twin)))].add((config, owner))
    changed, added = set(), []
    for (mesh, twin), coverage in sorted(offered.items()):
        if target_ids is not None and not {mesh, twin} & target_ids:
            continue
        configs = {config for config, _owner in coverage}
        complete = all((config, declaration.part) in coverage for member in (mesh, twin)
                       for declaration in assembly.declarations_by_mesh[member] for config in declaration.configs)
        if not complete or frozenset(configs) != assembly.configs(mesh) or {mesh, twin} & changed:
            continue
        if any(single_rows.get(m, {}).get("mode") == core.MODE_SKIP for m in (mesh, twin)):
            continue
        geometry = geometry_for_ids(context, (mesh, twin))
        if set(geometry) != {mesh, twin}:
            continue
        combined = np.concatenate([geometry[mesh]["triangles"], geometry[twin]["triangles"]])
        if surface_symmetric(combined, center_x) is not False:
            continue
        # 2026-11-05: Opposite compact supports keep their left/right IDs while
        # exchanging reflected geometry, matching the existing Swap Mesh path.
        added.append({"kind": "pair", "object_id": mesh, "source_id": twin,
                      "mode": core.MODE_MIRROR_STRUCTURAL, "equivalent": False, "pair_kind": "mechanical",
                      "confidence": "high", "reason": "opposite support bodies carry the reflected steering linkage",
                      "evidence": {"kind": "steering_attachment_pair", "configs": sorted(configs)}})
        changed.update((mesh, twin))
    recommendations[:] = [row for row in recommendations if not (
        row.get("kind") == "single" and row.get("object_id") in changed)] + added
