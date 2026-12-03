"""2026-11-05: Resolve optional geometry through real, compatible source fitments."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import re
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from beamxp import transform_helpers
from beamxp.core import sjson
from beamxp.optional_cargo_roles import neutral_cargo
from beamxp.optional_preview_cache import FITMENT_VERSION
from beamxp.recommendation_progress import cancel_check as recommendation_cancel_check

_VARIABLE = re.compile(r"\$[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")


@dataclass(frozen=True)
class FitmentWitness:
    id: str
    base_config: str
    pc: dict
    selected: dict
    targets: frozenset[str]
    overrides: dict[str, str]

    @property
    def meshes(self):
        return self.targets


@dataclass(frozen=True)
class FitmentInventory:
    witnesses: tuple[FitmentWitness, ...] = ()
    unresolved: dict[str, str] = field(default_factory=dict)
    attempts: int = 0
    excluded_roles: dict[str, dict] = field(default_factory=dict)

    @property
    def neutral(self):
        return self.excluded_roles


def normalize_source_pc(pc):
    """Preserve hierarchical source choices in a private path-qualified PC."""
    result = copy.deepcopy(pc)
    if "parts" in result or not isinstance(result.get("partsTree"), dict):
        return result
    tree = result.pop("partsTree")
    parts = {}

    def visit(node, path):
        for slot, child in sorted(node.get("children", {}).items()):
            if not isinstance(child, dict):
                continue
            child_path = path + str(slot) + "/"
            if "chosenPartName" in child:
                parts[child_path] = child["chosenPartName"]
            visit(child, child_path)

    # 2026-11-05: slotSystem.lua/fillSlots_rec reads children below partsTree;
    # flat parts, when supplied, take precedence over the hierarchical tree.
    visit(tree, "/")
    result["parts"] = parts
    return result


def _resolve(core, context, pc):
    return core.resolve_selected_parts(pc, context.jbeam_texts,
                                       vehicle_id=context.source_vehicle_id,
                                       part_body_index=context.part_body_index)


def _source_selection(core, context, name):
    pc = core.load_context_pc(context, context.variants[name].pc_path)
    normalized = normalize_source_pc(pc)
    selected = (_resolve(core, context, normalized) if "partsTree" in pc and "parts" not in pc
                else core.selected_parts_for_config(context, name))
    return normalized, selected


def _canonical_pc(core, context, source, selected):
    result = copy.deepcopy(source)
    result.pop("partsTree", None)
    result["mainPartName"] = selected["main_part"]
    choices = {}
    selected_paths = selected.get("selected_by_path", {})
    for instance in core.selected_part_instances(selected):
        path = str(instance.get("slot_path") or "/")
        for slot in core.part_slot_defs_for_context(context, str(instance.get("part_id") or "")):
            slot_path = path + slot.slot_type + "/"
            choices[slot_path] = str(selected_paths.get(slot_path) or "")
    result["parts"] = choices
    return result


def _patched_pc(base, overrides):
    result = copy.deepcopy(base)
    choices = result["parts"]
    for path, part in sorted(overrides.items(), key=lambda pair: (pair[0].count("/"), pair[0])):
        # 2026-11-05: fillSlots_rec retains explicit choices when replacing
        # an ancestor. Reached descendants are validated against their new
        # slot; unreachable old paths have no effect and must not be forced in.
        choices[path] = part
    return result


def _flatten_components(value, prefix="$components"):
    result = {}
    if isinstance(value, dict):
        # 2026-11-18: A provider may enable a row through table existence alone.
        result[prefix] = value
        for key, child in value.items():
            result.update(_flatten_components(child, prefix + "." + str(key)))
    else:
        result[prefix] = value
    return result


def _source_index(core, context, check=lambda: None):
    key = (3, id(context.part_body_index), len(context.part_body_index),
           tuple((name, variant.pc_path) for name, variant in sorted(context.variants.items())))
    cached = getattr(context, "_optional_fitment_source_index", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    selected_parts = set()
    for name in sorted(context.variants):
        check()
        selected_parts.update(_source_selection(core, context, name)[1]["parts"])
    foreign = set()
    if context.source_zip.is_file():
        for path in core.direct_vehicle_files(context.source_zip, context.source_vehicle_id, ".pc"):
            check()
            if Path(path).stem not in context.variants:
                pc = normalize_source_pc(core.load_context_pc(context, path))
                foreign.update(_resolve(core, context, pc)["parts"])
    foreign -= selected_parts
    graph, reverse = {}, defaultdict(set)
    pending = deque(sorted(selected_parts))
    reachable = set(selected_parts)
    while pending:
        check()
        part = pending.popleft()
        edges = []
        for slot in core.part_slot_defs_for_context(context, part):
            for child in sorted(core.parts_fitting_slot(context, slot)):
                if child in foreign:
                    continue
                edges.append((slot.slot_type, child))
                reverse[child].add(part)
                if child not in reachable:
                    reachable.add(child)
                    pending.append(child)
        graph[part] = tuple(edges)
    owners, components, declared = defaultdict(set), {}, {}
    for part in sorted(reachable):
        check()
        declared[part] = core.part_mesh_names_for_context(context, part)
        found = core.part_body_for_context(context, part)
        raw = transform_helpers.extract_keyed_object(found[0], "components") if found else None
        if raw:
            try:
                components[part] = _flatten_components(sjson.decode("{" + raw + "}")["components"])
            except (TypeError, ValueError, KeyError):
                continue
    for part, names in declared.items():
        check()
        rows = [row for section in ("flexbodies", "props")
                for row in core.iter_jbeam_table_rows(core.part_named_array_for_context(context, part, section) or "[]")]
        for mesh in names:
            if any(_mesh_may_target(row.get("mesh"), {mesh}, components.values()) for row in rows):
                owners[mesh].add(part)
    result = {"graph": graph, "reverse": dict(reverse), "owners": dict(owners), "components": components}
    context._optional_fitment_source_index = key, result
    return result


def _routes(index, root, target, limit):
    allowed, pending = {target}, [target]
    while pending:
        for parent in index["reverse"].get(pending.pop(), ()):
            if parent not in allowed:
                allowed.add(parent)
                pending.append(parent)
    found = []

    def visit(part, path, choices, ancestry):
        if part == target:
            found.append(tuple(choices))
            return
        if len(ancestry) >= 50 or len(found) > limit:
            return
        for slot, child in index["graph"].get(part, ()):
            if child not in allowed or child in ancestry:
                continue
            child_path = path + slot + "/"
            visit(child, child_path, choices + [(child_path, child)], ancestry | {child})

    visit(root, "/", [], {root})
    unique = sorted(set(found))
    return unique[:limit], len(unique) > limit


def _mesh_may_target(mesh, targets, component_values=()):
    if not isinstance(mesh, str):
        return False
    if mesh in targets:
        return True
    if not mesh.startswith("$"):
        return False
    if targets.intersection(re.findall(r"['\"]([^'\"]+)['\"]", mesh)):
        return True
    names = set(_VARIABLE.findall(mesh))
    return any(value in targets for values in component_values for name, value in values.items()
               if name in names and isinstance(value, str))


def _nearest_routes(core, index, selected, target, limit, check):
    """2026-11-18: Fit an optional part below an already-equipped ancestor."""
    allowed, pending = {target}, [target]
    while pending:
        for parent in index['reverse'].get(pending.pop(), ()):
            if parent not in allowed:
                allowed.add(parent)
                pending.append(parent)
    queue = deque()
    for instance in sorted(core.selected_part_instances(selected),
                           key=lambda item: str(item.get('slot_path') or '/')):
        part = str(instance.get('part_id') or '')
        if part in allowed:
            queue.append((part, str(instance.get('slot_path') or '/'), (), frozenset({part})))
    found, depth = [], None
    while queue:
        check()
        part, path, choices, ancestry = queue.popleft()
        if depth is not None and len(choices) > depth:
            break
        if part == target:
            found.append(choices)
            depth = len(choices)
            if len(found) >= limit:
                break
            continue
        if len(ancestry) >= 50:
            continue
        for slot, child in index['graph'].get(part, ()):
            if child in allowed and child not in ancestry:
                child_path = path + slot + '/'
                queue.append((child, child_path, (*choices, (child_path, child)), ancestry | {child}))
    return sorted(set(found))


def _dependencies(core, context, owner, targets, component_values):
    dependencies, placement = set(), set()
    groups, frames = set(), set()
    for section in ("flexbodies", "props"):
        array = core.part_named_array_for_context(context, owner, section)
        if not array:
            continue
        for row in core.iter_jbeam_table_rows(array):
            mesh = row.get("mesh")
            if not _mesh_may_target(mesh, targets, component_values):
                continue
            dependencies.update(_VARIABLE.findall(json.dumps(row)))
            spatial = {key: value for key, value in row.items() if key not in {"disable", "variables", "mesh"}}
            placement.update(_VARIABLE.findall(json.dumps(spatial)))
            groups.update(core.jbeam_group_names(row.get("[group]:")))
            frames.update(value for key, value in row.items()
                          if key in {"idRef:", "idX:", "idY:"} and isinstance(value, str))
    nodes = core.part_named_array_for_context(context, owner, "nodes") or ""
    uncertain = any("$" in value for value in groups | frames)
    for row in core.iter_jbeam_table_rows(nodes):
        if not (uncertain or row.get("id") in frames or groups.intersection(core.jbeam_group_names(row.get("group")))):
            continue
        spatial = {key: value for key, value in row.items() if key in {
            "id", "posX", "posY", "posZ", "group", "disable", "variables",
            "nodeOffset", "nodeMove", "nodeRotate", "nodeScale"} or core.node_transform_kind(str(key))}
        placement.update(_VARIABLE.findall(json.dumps(spatial)))
    dependencies.update(placement)
    return dependencies, placement


def unresolved_placement(core, row, options, variables):
    """2026-11-18: Share the fitted-source expression check with Inactive."""
    values = sjson.decode(row)
    fields = values[-1] if values and isinstance(values[-1], dict) else {}
    spatial = {"pos", "rot", "scale", "baseRotation", "baseRotationGlobal", "baseTranslation",
               "baseTranslationGlobal", "baseTranslationGlobalElastic", "baseTranslationGlobalRigid",
               "rotation", "translation", "translationOffset", "offset", "multiplier", "min", "max"}
    transforms = {}
    for inherited in [*(sjson.decode(core.resolve_jbeam_row_strings(text, variables)) for text in options), fields]:
        for key, value in inherited.items():
            if core.node_transform_kind(key) is None:
                continue
            if isinstance(value, dict):
                transforms.setdefault(key, {}).update(value)
            else:
                transforms.pop(key, None)
    return (any("$" in json.dumps(value) for key, value in fields.items() if key in spatial)
            or "$" in json.dumps(transforms))


def _enabled_targets(core, context, selected, requested, owners, *, require_placement=False, unbound_groups=None):
    candidate_rows = []
    for instance in core.selected_part_instances(selected):
        part = str(instance.get("part_id") or "")
        wanted = requested & owners.get(part, set())
        if not wanted:
            continue
        variables = core.part_instance_variable_scope(selected, instance)
        for section in ("flexbodies", "props"):
            array = core.part_named_array_for_context(context, part, section)
            if not array:
                continue
            unknown = set()
            for raw in core.iter_jbeam_table_rows(array):
                raw_mesh = raw.get("mesh")
                if not _mesh_may_target(raw_mesh, wanted, (variables,)):
                    continue
                nested = raw.get("variables")
                gates = (raw.get("disable"), nested.get("disable") if isinstance(nested, dict) else None)
                for gate in gates:
                    if isinstance(gate, str) and gate.startswith("$") and any(
                            name not in variables and not name.startswith("$components.") for name in _VARIABLE.findall(gate)):
                        unknown.update(wanted if raw_mesh.startswith("$") else {raw_mesh})
            for row in core.iter_resolved_rows(array, variables):
                mesh = core.flexbody_row_mesh(row) if section == "flexbodies" else core.prop_row_mesh(row)
                if mesh in wanted and mesh not in unknown:
                    if require_placement and unresolved_placement(core, row, core.part_instance_options(instance, section), variables):
                        continue
                    candidate_rows.append((mesh, section, row))
    if not candidate_rows:
        return frozenset()
    from beamxp.source_analysis_inputs import source_analysis_inputs
    inputs = source_analysis_inputs(context)
    groups = inputs.groups(core, context, selected)
    nodes = None
    enabled = set()
    for mesh, section, row in candidate_rows:
        if section == "flexbodies":
            if core.flexbody_row_is_bound(row, groups):
                enabled.add(mesh)
            elif unbound_groups is not None:
                unbound_groups[mesh].update(core.flexbody_row_groups(row))
        else:
            if nodes is None:
                nodes = inputs.nodes(core, context, selected)
            if core.prop_row_nodes_present(row, nodes):
                enabled.add(mesh)
    return frozenset(enabled)


def _merged(first, second):
    result = dict(first)
    for path, part in second:
        if path in result and result[path] != part:
            return None
        result[path] = part
    return result


def _equivalent_provider_routes(core, context, index, routes):
    unique, result = set(), []
    sections = ("nodes", "beams", "triangles", "flexbodies", "props", "triggers", "triggers2", "triggerEventLinks2",
                "mirrors", "controller", "hydros", "torsionHydros", "camerasInternal", "camerasExternal", "refNodes",
                "slots", "slots2", "variables", "pressureWheels", "wheels", "hubWheels")
    for part, route in routes:
        found = core.part_body_for_context(context, part)
        structured = bool(found and any(transform_helpers.extract_keyed_object(found[0], section) for section in sections))
        if route and not structured and not any(core.part_named_array_for_context(context, part, section) for section in sections):
            key = (tuple(route[:-1]), route[-1][0], json.dumps(index["components"][part], sort_keys=True, default=str))
        else:
            key = part, tuple(route)
        if key not in unique:
            unique.add(key)
            result.append((part, route))
    return result


def _can_enable(core, context, selected, owner, wanted, forced, domains):
    from beamxp.source_analysis_inputs import source_analysis_inputs

    if any(isinstance(value, (dict, list)) or isinstance(value, str) and value.startswith("$")
           for value in forced.values()):
        return True
    remaining = sorted(domains.keys() - forced.keys())
    count = 1
    for name in remaining:
        count *= len(domains[name])
        if count > 256:
            return True
    instances = [instance for instance in core.selected_part_instances(selected) if instance.get("part_id") == owner]
    for instance in instances:
        source = core.part_instance_variable_scope(selected, instance)
        for combination in itertools.product(*(domains[name] for name in remaining)):
            variables = {**source, **dict(zip(remaining, combination)), **forced}
            for section in ("flexbodies", "props"):
                array = core.part_named_array_for_context(context, owner, section) or "[]"
                mesh_for_row = core.flexbody_row_mesh if section == "flexbodies" else core.prop_row_mesh
                # 2026-11-18: Provider trials repeatedly ask about the same
                # declarations. Reuse only rows with identical source and
                # consumed variable values; bindings still need a real fitment.
                meshes = source_analysis_inputs(context).get(
                    core, ("fitment_enabled_meshes", section), (array,), variables,
                    lambda array=array, variables=variables, mesh_for_row=mesh_for_row:
                        frozenset(mesh_for_row(row) for row in core.iter_resolved_rows(array, variables)),
                )
                if wanted.intersection(meshes):
                    return True
    return False


class _FitmentTables:
    """Read-only source facts shared by trims during one fitment search."""

    def __init__(self, core):
        # 2026-12-01: Key by the fully resolved table, including slot and
        # component expressions. Retain only the tables this search consumes.
        self.owner_dependencies = {}
        from beamxp.source_analysis_inputs import SourceAnalysisInputs
        self.inputs = SourceAnalysisInputs(max_entries=512)
        self.resolved = OrderedDict()
        rows = self.rows = lru_cache(512)(lambda text: tuple(core.iter_jbeam_table_rows(text)))

        @lru_cache(512)
        def node_groups(text):
            return {row["id"]: core.jbeam_group_names(row.get("group")) for row in rows(text)
                    if isinstance(row.get("id"), str)}

        @lru_cache(512)
        def requirements(text):
            groups, nodes = set(), set()
            for row in rows(text):
                groups.update(core.jbeam_group_names(row.get("[group]:")))
                nodes.update(row[field] for field in ("idRef:", "idX:", "idY:") if isinstance(row.get(field), str))
            return groups, nodes

        self.node_groups = node_groups
        self.requirements = requirements
        self.node_variables = lru_cache(512)(_VARIABLE.findall)

        @lru_cache(1024)
        def matching_nodes(text, groups, nodes):
            matches = [row for row in rows(text) if row.get("id") in nodes
                       or groups.intersection(core.jbeam_group_names(row.get("group")))]
            if matches:
                # 2026-12-01: Keep every effective field and its table order in
                # the identity. Identical mounts can span many installation paths.
                return hashlib.sha256(json.dumps(matches, sort_keys=True, separators=(",", ":"),
                                                 default=str).encode()).hexdigest()

        self.matching_nodes = matching_nodes

    def resolve(self, core, text, variables):
        if "$" not in text and "\\" not in text:
            return text
        key = text, self.inputs.variable_scope_key(core, (text,), variables)
        if key in self.resolved:
            self.resolved.move_to_end(key)
            return self.resolved[key]
        resolved = core.resolve_jbeam_row_strings(text, variables)
        self.resolved[key] = resolved
        if len(self.resolved) > 512:
            self.resolved.popitem(last=False)
        return resolved


def _wheel_modifier(core, context, owner):
    modifiers = core.part_named_array_for_context(context, owner, "pressureWheels")
    if not modifiers:
        return False
    try:
        table = sjson.decode(modifiers)
    except (ValueError, TypeError):
        return False
    if not isinstance(table, list) or not any(isinstance(row, dict) and row for row in table[1:]):
        return False
    if any(isinstance(row, list) and row for row in table[1:]):
        return False
    found = core.part_body_for_context(context, owner)
    return not found or not any(transform_helpers.extract_named_array(found[0], section)
                                for section in ("props", "triggers", "triggers2", "controller", "hydros", "torsionHydros",
                                                "mirrors", "camerasInternal", "camerasExternal", "cameras"))


def _wheel_role_proofs(core, context, index, requested, configs, tables, check):
    owners = {part for mesh in requested for part in index["owners"].get(mesh, ())}
    modifiers = sorted(owner for owner in owners if _wheel_modifier(core, context, owner))
    if not modifiers:
        return {}
    wheel_groups, wheel_axes, source_rows = set(), set(), defaultdict(set)
    for config in configs:
        check()
        _pc, selected = _source_selection(core, context, config)
        node_groups, records = {}, []
        for instance in core.selected_part_instances(selected):
            part = str(instance.get("part_id") or "")
            variables = core.part_instance_variable_scope(selected, instance)
            for section in ("nodes", "pressureWheels"):
                text = core.part_named_array_for_context(context, part, section)
                if not text:
                    continue
                text = tables.resolve(core, text, variables)
                if section == "nodes":
                    node_groups.update(tables.node_groups(text))
                else:
                    records.extend((part, row) for row in tables.rows(text) if isinstance(row.get("name"), str))
        for part, row in records:
            axes = {row[key] for key in ("node1:", "node2:") if isinstance(row.get(key), str)}
            if len(axes) != 2 or not axes <= node_groups.keys():
                continue
            groups = set().union(*(set(core.jbeam_group_names(row.get(key)))
                                   for key in ("group", "hubGroup", "hubcapGroup")))
            groups.update(set().union(*(node_groups[node] for node in axes)))
            if not groups or any("$" in group for group in groups):
                continue
            wheel_groups.update(groups)
            wheel_axes.update(axes)
            source_rows[part, row["name"], tuple(sorted(groups))].add(config)
    provenance = [{"part": part, "wheel": wheel, "groups": list(groups), "configs": sorted(configs)}
                  for (part, wheel, groups), configs in sorted(source_rows.items())]
    owner_proofs = {}
    for owner in modifiers:
        supported = set(wheel_groups)
        own_nodes = core.part_named_array_for_context(context, owner, "nodes") or "[]"
        for row in core.iter_jbeam_table_rows(own_nodes):
            if row.get("id") in wheel_axes:
                supported.update(core.jbeam_group_names(row.get("group")))
        flexbodies = core.part_named_array_for_context(context, owner, "flexbodies") or "[]"
        groups = set()
        valid = True
        rows = list(core.iter_jbeam_table_rows(flexbodies))
        for row in rows:
            bound = set(core.jbeam_group_names(row.get("[group]:")))
            if not bound or not bound <= supported or any("$" in group for group in bound):
                valid = False
                break
            groups.update(bound)
        if rows and valid:
            owner_proofs[owner] = groups
    result = {}
    for mesh in sorted(requested):
        owners = index["owners"].get(mesh, set())
        if owners and owners <= owner_proofs.keys():
            groups = set().union(*(owner_proofs[part] for part in owners))
            # 2026-11-05: wheelTypes/pressureWheels.lua uses group for tyre
            # nodes, hubGroup-or-group for hubs and hubcapGroup-or-group for
            # hubcaps. These flexbodies bind only that physical corner hardware.
            result[mesh] = {"role": "wheel_hardware", "parts": sorted(owners), "groups": sorted(groups),
                            "source": "wheelTypes/pressureWheels.lua/process",
                            "wheelRows": [record for record in provenance if groups.intersection(record["groups"])]}
    return result


def _installation_signature(core, context, selected, owner, route, config, cache, tables, instances, carrier_cache):
    """Only combine source cases whose consulted assembly evidence agrees."""
    location = route[-1][0] if route else "/"
    carrier = location.rstrip("/").rsplit("/", 1)[0] + "/"
    counterpart = core.mirror_lateral_node_id(carrier)
    selected_paths = selected.get("selected_by_path", {})
    if any(selected_paths.get(path) != part for path, part in route[:-1]):
        return config, tuple(route)
    facts, required_nodes, required_groups = [], set(), set()
    ancestry = (item for item in instances if location.startswith(item[1]))
    parent = max(ancestry, key=lambda item: len(item[1]), default=None)
    parent_variables = parent[3] if parent else {}
    if owner not in tables.owner_dependencies:
        owner_body = core.part_body_for_context(context, owner)
        tables.owner_dependencies[owner] = frozenset(_VARIABLE.findall(owner_body[0])) if owner_body else frozenset()
    owner_dependencies = tables.owner_dependencies[owner]
    if any(name not in parent_variables and not name.startswith("$components.") for name in owner_dependencies):
        return config, tuple(route)
    owner_fact = ("optional_owner_scope", owner, tuple(sorted((name, parent_variables.get(name)) for name in owner_dependencies)))
    for section in ("flexbodies", "props"):
        text = core.part_named_array_for_context(context, owner, section) or "[]"
        text = tables.resolve(core, text, parent_variables)
        groups, nodes = tables.requirements(text)
        required_groups.update(groups)
        required_nodes.update(nodes)
    if any("$" in value for value in required_groups | required_nodes):
        return config, tuple(route)
    carrier_key = (carrier, counterpart,
                   tuple(sorted(required_groups)), tuple(sorted(required_nodes)))
    if carrier_key in carrier_cache:
        cached = carrier_cache[carrier_key]
        return ((config, tuple(route)) if cached is None else
                (owner, tuple(route), json.dumps(owner_fact, sort_keys=True, default=str), cached))
    carrier_cache[carrier_key] = None
    for part, path, options, variables in instances:
        if part not in cache:
            found = core.part_body_for_context(context, part)
            body = found[0] if found else ""
            props = core.part_named_array_for_context(context, part, "props") or "[]"
            functional = any(row.get("func") in {"steering", "brake", "throttle", "clutch"}
                             for row in core.iter_jbeam_table_rows(props))
            triggers = any(core.part_named_array_for_context(context, part, section)
                           for section in ("triggers2", "triggers", "controller", "hydros", "torsionHydros", "camerasInternal"))
            cache[part] = frozenset(_VARIABLE.findall(body)), functional or triggers
        dependencies, controls = cache[part]
        relevant = (path.startswith(carrier) or carrier.startswith(path)
                    or counterpart and path.startswith(counterpart) or controls)
        if not relevant:
            continue
        if any(name not in variables and not name.startswith("$components.") for name in dependencies):
            return config, tuple(route)
        facts.append((path, part, options, tuple(sorted((name, variables.get(name)) for name in dependencies))))
        for section in ("flexbodies", "props", "triggers2", "triggers"):
            text = core.part_named_array_for_context(context, part, section) or "[]"
            text = tables.resolve(core, text, variables)
            groups, nodes = tables.requirements(text)
            required_groups.update(groups)
            required_nodes.update(nodes)
    # 2026-11-05: A frame or shared group can be owned outside the declaring
    # subtree. Keep its actual source owner and variable scope in the key too.
    required_nodes, required_groups = frozenset(required_nodes), frozenset(required_groups)
    for part, path, options, variables in instances:
        text = core.part_named_array_for_context(context, part, "nodes") or "[]"
        resolved = tables.resolve(core, text, variables)
        matches = tables.matching_nodes(resolved, required_groups, required_nodes)
        if matches:
            dependencies = tables.node_variables(text)
            facts.append((path, part, options, tuple(sorted((name, variables.get(name)) for name in dependencies)), matches))
    encoded = hashlib.sha256(json.dumps(facts, sort_keys=True, separators=(",", ":"), default=str).encode()).digest()
    carrier_cache[carrier_key] = encoded
    return owner, tuple(route), json.dumps(owner_fact, sort_keys=True, default=str), encoded


def _intern_selection(selected, scopes, options):
    # 2026-11-05: Resolved instance scopes are read through copying facade
    # accessors. Sharing equal private scopes avoids retaining a full duplicate
    # variable dictionary for every part of every virtual source fitment.
    # 2026-11-18: Parent component tables are shared by many scopes. Serialize
    # each once per selection, retaining the object to prevent identity reuse.
    containers = {}

    def value_key(value):
        if isinstance(value, (dict, list)):
            cached = containers.get(id(value))
            if cached is None:
                cached = value, json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
                containers[id(value)] = cached
            return cached[1]
        return value

    for scope_field in ("part_variables", "part_instance_variables"):
        for identity, values in selected.get(scope_field, {}).items():
            key = tuple((name, type(value).__name__, value_key(value)) for name, value in sorted(values.items()))
            try:
                hash(key)
            except TypeError:
                key = json.dumps(values, sort_keys=True, separators=(",", ":"), default=str)
            shared = scopes.setdefault(key, values)
            if shared == values:
                selected[scope_field][identity] = shared
    for instance in selected.get("part_instances", ()):
        value = tuple(instance.get("inherited_options") or ())
        instance["inherited_options"] = options.setdefault(value, value)
    for part, value in selected.get("part_slot_options", {}).items():
        value = tuple(value)
        selected["part_slot_options"][part] = options.setdefault(value, value)
    return selected


def fitment_inventory_key(context, meshes, config_names=(), *, max_attempts=1024, max_routes=256,
                          representative=False):
    # 2026-11-11: A child result uses the parent's identities when adopted;
    # process-local object IDs must never become the parent's cache key.
    requested = frozenset(str(mesh) for mesh in meshes if mesh in context.objects)
    configs = tuple(sorted(set(config_names) or set(context.variants)))
    return (FITMENT_VERSION, id(context.part_body_index), len(context.part_body_index), id(context.objects),
            configs, tuple(sorted(requested)), max_attempts, max_routes, representative)


def _restore_witnesses(core, context, saved, check):
    bases, scopes, options = {}, {}, {}
    witnesses = []
    for identifier, config, targets, overrides in saved["recipes"]:
        check()
        if config not in bases:
            source, selected = _source_selection(core, context, config)
            bases[config] = _canonical_pc(core, context, source, selected), selected
        base, selected = bases[config]
        pc = _patched_pc(base, overrides)
        if pc["parts"] != base["parts"]:
            selected = _resolve(core, context, pc)
            _intern_selection(selected, scopes, options)
        witnesses.append(FitmentWitness(identifier, config, pc, selected, targets, overrides))
    return FitmentInventory(tuple(witnesses), saved["unresolved"], saved["attempts"])


def optional_fitments(core, context, meshes, config_names=(), *, max_attempts=1024, max_routes=256,
                      representative=False, cancel_check=None, disk_source=None):
    """Return validated source witnesses; incomplete searches remain explicit.

    2026-11-05: slotSystem.lua/fillSlots_rec admits only recursively reached
    compatible parts. variables.lua/processComponents obtains component flags
    from those parts. Search changes slot choices, never component values.
    """
    requested = frozenset(str(mesh) for mesh in meshes if mesh in context.objects)
    configs = tuple(sorted(set(config_names) or set(context.variants)))
    check = cancel_check or recommendation_cancel_check(context)
    check()
    key = fitment_inventory_key(context, requested, configs, max_attempts=max_attempts, max_routes=max_routes,
                                representative=representative)
    cache_attr = "_inactive_fitment_inventory" if representative else "_optional_fitment_inventory"
    cached = getattr(context, cache_attr, None)
    if cached is not None and cached[0] == key:
        return cached[1]
    if not requested or not configs:
        return FitmentInventory(unresolved=dict.fromkeys(requested, "No source configuration is available."))
    cache = None
    if representative and disk_source is not None:
        from beamxp.optional_preview_cache import project_cache, record_key
        cache = project_cache(context)
        disk_key = record_key("fitments", key[0], disk_source, key[4:])
        if cache is not None and (saved := cache.load(disk_key)) is not None:
            result = _restore_witnesses(core, context, saved, check)
            check()
            setattr(context, cache_attr, (key, result))
            return result
    index = _source_index(core, context, check)
    # 2026-11-18: Inactive needs one real placement, including neutral hardware.
    # Recommendation still requires consensus and keeps its role-based exclusions.
    tables = _FitmentTables(core)
    excluded_roles = {} if representative else _wheel_role_proofs(core, context, index, requested, configs, tables, check)
    if not representative:
        excluded_roles.update(neutral_cargo(core, context, index, requested - excluded_roles.keys()))
    requested = requested - excluded_roles.keys()
    owners = defaultdict(set)
    for mesh in requested:
        for owner in index["owners"].get(mesh, ()):
            owners[owner].add(mesh)
    jobs = []
    for owner, wanted in owners.items():
        grouped = defaultdict(set)
        for mesh in wanted:
            dependencies, placement = _dependencies(core, context, owner, {mesh}, index["components"].values())
            grouped[frozenset(dependencies), frozenset(placement)].add(mesh)
        jobs.extend((owner, group, dependencies, placement)
                    for (dependencies, placement), group in grouped.items())
    unresolved = {mesh: "No compatible model-scoped declaration was found." for mesh in requested if mesh not in index["owners"]}
    route_cache, trial_cache, witnesses = {}, {}, {}
    installation_cache, installations = {}, {}
    scope_pool, option_pool = {}, {}
    deferred = {mesh: "Multiple declaring part owners; no single fitted placement is established."
                for mesh in requested if not representative and len(index["owners"].get(mesh, ())) > 1}
    attempts = 0
    incomplete = set()
    represented = set()
    unbound_groups = defaultdict(set) if representative else None
    for config in configs:
        check()
        if representative and requested <= represented:
            break
        source, source_selected = _source_selection(core, context, config)
        instances = core.selected_part_instances(source_selected)
        instance_facts = [(str(i.get("part_id") or ""), str(i.get("slot_path") or "/"),
                           core.part_instance_options(i, "flexbodies"), core.part_instance_variable_scope(source_selected, i))
                          for i in instances]
        paths_by_part = defaultdict(list)
        for instance in instances:
            paths_by_part[instance.get("part_id")].append(str(instance.get("slot_path") or "/"))
        carrier_cache = {}
        base = _canonical_pc(core, context, source, source_selected)
        base_key = json.dumps({key: base.get(key) for key in ("mainPartName", "parts", "vars")},
                              sort_keys=True, separators=(",", ":"))
        root = str(source_selected["main_part"])
        config_attempts = 0
        config_budget = max(1, max_attempts // len(configs))
        distance = dict.fromkeys(source_selected["parts"], 0)
        pending = deque(sorted(distance))
        while pending:
            parent = pending.popleft()
            for _slot, child in index["graph"].get(parent, ()):
                if child not in distance:
                    distance[child] = distance[parent] + 1
                    pending.append(child)
        owner_order = sorted(jobs, key=lambda item: (distance.get(item[0], float("inf")), item[0], tuple(sorted(item[1]))))
        for owner, wanted, dependencies, placement in owner_order:
            check()
            wanted = wanted - deferred.keys()
            if representative:
                wanted = wanted - represented
            if not wanted:
                continue
            component_dependencies = {name for name in dependencies if name.startswith("$components.")}
            providers = {part for part, values in index["components"].items() if component_dependencies & values.keys()}
            domains = {name: [None] for name in component_dependencies}
            for part in providers:
                for name, value in index["components"][part].items():
                    if name in domains and not isinstance(value, (list, dict)) and value not in domains[name]:
                        domains[name].append(value)

            def routes(part, source_selected=source_selected, root=root, wanted=wanted, base=base,
                       paths_by_part=paths_by_part):
                existing = paths_by_part.get(part)
                if existing:
                    selected_paths = source_selected.get("selected_by_path", {})
                    return [tuple(sorted(((path, choice) for path, choice in selected_paths.items()
                                          if path != "/" and location.startswith(path)),
                                         key=lambda item: (item[0].count("/"), item[0]))) for location in existing]
                if representative:
                    # 2026-11-18: Starting at equipped ancestors avoids walking
                    # every unrelated chassis/cab combination before reaching
                    # an empty optional slot. The resolved trial still validates
                    # every choice and checks that the mesh is enabled and bound.
                    return _nearest_routes(core, index, source_selected, part, max_routes, check)
                route_key = root, part
                if route_key not in route_cache:
                    route_cache[route_key] = _routes(index, root, part, max_routes)
                result, truncated = route_cache[route_key]
                if truncated:
                    incomplete.update(wanted)
                # 2026-11-05: Fit the requested part to the nearest existing
                # parent. Unrelated ancestor replacements
                # are other configurations, not requirements of this fitment.
                costs = {route: sum(base["parts"].get(path) != choice for path, choice in route)
                         for route in result}
                best = min(costs.values(), default=0)
                return [route for route in result if costs[route] == best]

            owner_routes = routes(owner)
            if len(owner_routes) > 1 and not representative:
                for mesh in wanted:
                    deferred[mesh] = "Multiple source installation paths or parent options; no single placement is established."
                continue
            provider_routes = _equivalent_provider_routes(core, context, index,
                [(part, route) for part in sorted(providers) for route in routes(part)])
            fresh_routes = []
            for route in owner_routes:
                signature = (_installation_signature(core, context, source_selected, owner, route, config, installation_cache,
                                                     tables, instance_facts, carrier_cache),
                             tuple(sorted(wanted)))
                if signature not in installations:
                    installations[signature] = config
                    fresh_routes.append(route)
            queue = deque((dict(route), frozenset()) for route in fresh_routes)
            visited = set()
            while queue:
                check()
                if representative and wanted <= represented:
                    break
                overrides, changed = queue.popleft()
                signature = tuple(sorted(overrides.items()))
                if signature in visited:
                    continue
                visited.add(signature)
                trial_key = json.dumps({"mainPartName": base.get("mainPartName"), "vars": base.get("vars"),
                                        "parts": base["parts"] | overrides}, sort_keys=True, separators=(",", ":"))
                trial = trial_cache.get(trial_key)
                if trial is None and trial_key != base_key and config_attempts >= config_budget:
                    incomplete.update(wanted)
                    continue
                pc = _patched_pc(base, overrides)
                if trial is None:
                    if trial_key == base_key:
                        selected = source_selected
                    else:
                        selected = _resolve(core, context, pc)
                        attempts += 1
                        config_attempts += 1
                    if representative and selected["missing_parts"] and not selected["cycles"]:
                        # 2026-11-25: slotSystem.lua/fillSlots_rec leaves a child
                        # slot empty when its default cannot be loaded. Replay that
                        # choice in the private PC, then validate the entire tree.
                        empty = {path: "" for path, part in selected.get("missing_by_path", selected["selected_by_path"]).items()
                                 if part in selected["missing_parts"]}
                        if empty and "/" not in empty and empty.keys().isdisjoint(overrides):
                            queue.appendleft(({**overrides, **empty}, changed))
                            continue
                    valid = (not selected.get("missing_parts") and not selected.get("cycles")
                             and all(selected["selected_by_path"].get(path, "") == part for path, part in overrides.items()))
                    enabled = (_enabled_targets(core, context, selected, requested, owners,
                                                require_placement=representative, unbound_groups=unbound_groups)
                               if valid else frozenset())
                    trial = selected, enabled
                    if enabled or trial_key == base_key:
                        # 2026-11-18: Failed trials are discarded immediately;
                        # only retained witnesses need scope deduplication.
                        if trial_key != base_key:
                            _intern_selection(selected, scope_pool, option_pool)
                        trial_cache[trial_key] = trial
                selected, enabled = trial
                if wanted & enabled:
                    identity = hashlib.sha256(trial_key.encode()).hexdigest()[:20]
                    witnesses[identity] = FitmentWitness("optional-" + identity, config, pc, selected, enabled, dict(overrides))
                    represented.update(enabled)
                if representative and wanted <= represented:
                    break
                missing = wanted - enabled
                for provider, route in provider_routes:
                    if provider in changed:
                        continue
                    affected = index["components"][provider].keys() & component_dependencies
                    if not missing and not affected & placement:
                        continue
                    forced = {name: value for name, value in index["components"][provider].items() if name in dependencies}
                    if not _can_enable(core, context, selected, owner, wanted, forced, domains):
                        continue
                    merged = _merged(overrides, route)
                    if merged is not None and merged != overrides:
                        queue.append((merged, changed | {provider}))
    witnesses = {identity: FitmentWitness(w.id, w.base_config, w.pc, w.selected,
                                          frozenset(w.targets - deferred.keys()), w.overrides)
                 for identity, w in witnesses.items() if w.targets - deferred.keys()}
    covered = set().union(*(w.targets for w in witnesses.values())) if witnesses else set()
    for mesh in requested - covered:
        if unbound_groups and mesh in unbound_groups:
            groups = sorted(unbound_groups[mesh])
            noun = "group" if len(groups) == 1 else "groups"
            unresolved[mesh] = f"No equipped nodes found in JBeam {noun} {', '.join(groups)}."
        else:
            unresolved.setdefault(mesh, "No valid source fitment enabled and bound this declaration.")
    for mesh in incomplete - (covered if representative else set()):
        unresolved[mesh] = "Fitment search limit reached; placement coverage is incomplete."
    unresolved.update(deferred)
    result = FitmentInventory(tuple(witnesses[key] for key in sorted(witnesses)), unresolved, attempts, excluded_roles)
    check()
    if cache is not None:
        cache.store(disk_key, {"recipes": [(w.id, w.base_config, w.targets, w.overrides) for w in result.witnesses],
                               "unresolved": unresolved, "attempts": attempts})
    setattr(context, cache_attr, (key, result))
    return result
