"""Conservative, configuration-specific physical counterparts to mesh transforms."""

from __future__ import annotations

import copy
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import pairwise

from beamxp import transform_helpers
from beamxp.core import sjson
from beamxp.jbeam_structure_diagnostics import checkpoint, record, reject
from beamxp.jbeam_structure_latches import (
    PAIR_FIELDS,
    SOUND_FIELDS,
    CouplerFrame,
    latch_edits,
)
from beamxp.jbeam_structure_motion import (
    MOTION_SECTIONS,
    motion_option_updates,
    option_replacements,
)
from beamxp.jbeam_structure_tolerance import (
    mesh_tolerances,
    mount_allowance,
    node_tolerance,
)
from beamxp.jbeam_tolerance_search import current_trial, within

# 2026-10-20: Experimental attachment tolerance is 1 mm in vehicle space.
# It is deliberately independent of the visual converter's fuzzy node map.
ATTACHMENT_TOLERANCE = 0.001
PASSIVE_SECTIONS = {"beams", "triangles", "quads"}
PHYSICAL_SECTIONS = PASSIVE_SECTIONS | MOTION_SECTIONS
VISUAL_SECTIONS = {"flexbodies", "props"}
FRAME_SECTIONS = {"props", "mirrors", "triggers", "triggers2"}
RAIL_SECTIONS = {"rails", "rails2", "slidenodes"}
SEMANTIC_GROUPS = ("breakGroup", "deformGroup")


SHARED_BINDING_REASON = "Binding is shared with an unchanged or differently transformed mesh."
RIDES_ON_MOVED_REASON = "Rides on a structure another mesh's transform moved; its art keeps its own placement."
SEPARATE_REASON = "Another conversion step handles this part."
COUPLER_FRAME_REASON = "Coupler controller does not have a complete, supported moving frame."


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _distance(a, b):
    return math.dist(a, b)


def _apply(transform, point):
    scale, delta = transform
    return (scale * point[0] + delta, point[1], point[2])


def _table_rows(table, inherited=()):
    """Keep vector-valued header cells separate from trailing row options."""
    if not isinstance(table, list) or not table or not isinstance(table[0], list):
        return
    header = table[0]
    if not all(isinstance(key, str) for key in header):
        return
    options = {}
    for text in inherited:
        decoded = sjson.decode(text)
        if isinstance(decoded, dict):
            options.update(decoded)
    for index, values in enumerate(table[1:], 1):
        if isinstance(values, dict):
            options.update(values)
        elif isinstance(values, list):
            effective = dict(options)
            for extra in values[len(header):]:
                if isinstance(extra, dict):
                    effective.update(extra)
            # 2026-10-20: tableSchema.lua processJbeamTableRow merges inline
            # options first; authored header cells overwrite matching options.
            effective.update(zip(header, values))
            yield index, header, values, effective


def _node_links(effective):
    # 2026-10-20: common/jbeam/links.lua prepareLinksDestructive treats an
    # empty link suffix (or :nodes) as nodes; [group]: is a group link instead.
    result = {}
    for key, value in effective.items():
        if ":" in key and "[" not in key and key.split(":", 1)[1] in ("", "nodes"):
            result[key] = tuple(_strings(value))
    return result


@dataclass
class StructureRow:
    part: str
    section: str
    index: int | str
    header: list
    values: list
    effective: dict
    refs: tuple[str, ...]
    raw: dict = field(default_factory=dict)

    @property
    def key(self):
        return self.part, self.section, self.index


@dataclass
class StructureNode:
    part: str
    index: int
    position: tuple
    groups: tuple
    effective: dict
    raw: dict
    inherited: tuple
    variables: dict
    editable: bool
    singleton_parent: str | None = None


@dataclass
class StructurePlan:
    positions: dict = field(default_factory=dict)
    edits: dict = field(default_factory=dict)
    decisions: list = field(default_factory=list)
    before_positions: dict = field(default_factory=dict)
    visual_parts: set = field(default_factory=set)
    graph_errors: list = field(default_factory=list)
    inactive_source_rows: list = field(default_factory=list)
    carried_seats: set = field(default_factory=set)
    carried_occupants: list = field(default_factory=list)
    visual_support: dict = field(default_factory=dict)
    visual_support_revision: int = 0
    bench_slots_by_mesh: dict = field(default_factory=dict)

    @property
    def required_parts(self):
        return {key[0] for key in self.edits} | self.visual_parts

    def report(self):
        # 2026-10-24: An assembly can hold nodes on the mirror plane -- the
        # mixer chute's hinge couplers sit at x=0 -- which belong to it but
        # map onto themselves; they are planned, not moved.
        return {
            "movedNodes": sorted(name for name, point in self.positions.items()
                                 if name not in self.before_positions
                                 or _distance(self.before_positions[name], point) > 1e-9),
            "changedParts": sorted(self.required_parts),
            "candidates": self.decisions,
            **({"graphErrors": self.graph_errors} if self.graph_errors else {}),
            **({"inactiveSourceRows": self.inactive_source_rows} if self.inactive_source_rows else {}),
            **({"carriedSeats": sorted(self.carried_seats)} if self.carried_seats else {}),
            **({"carriedOccupants": self.carried_occupants} if self.carried_occupants else {}),
            **({"visualSupport": self.visual_support} if getattr(self, 'visual_support', None) else {}),
        }

    def rewrite(self, part, body):
        sections = set()
        latch_sections = {}
        for (owner, section, key), edits in self.edits.items():
            if owner == part:
                if isinstance(key, str) and section not in RAIL_SECTIONS:
                    latch_sections.setdefault(section, {})[key] = edits
                else:
                    sections.add(section)
        if latch_sections:
            from beamxp.jbeam_structure_latches import rewrite_latches
            body = rewrite_latches(part, body, latch_sections)
        for section in sorted(sections):
            def rewrite_array(text, section=section):
                table = sjson.decode(text)
                for (owner, name, index), replacements in self.edits.items():
                    if owner == part and name == section:
                        row = table[index]
                        for column, value in replacements.items():
                            if column == len(row):
                                row.append(copy.deepcopy(value))
                            else:
                                row[column] = copy.deepcopy(value)
                return sjson.encode_beamng_json(table, indent=2)
            body = transform_helpers.replace_array_region(body, section, rewrite_array)
            # 2026-11-02: Rails can be named dictionaries (tableSchema.lua).
            # Array rewriting above intentionally leaves that form alone.
            if any(isinstance(key[2], str) for key in self.edits if key[:2] == (part, section)):
                masked = transform_helpers.mask_comments_preserve_offsets(body)
                match = re.search(rf'"{re.escape(section)}"\s*:\s*\{{', masked)
                if match:
                    start = masked.rfind("{", match.start(), match.end())
                    end = transform_helpers.find_matching(body, start, "{", "}")
                    body = body[:start] + rewrite_array(body[start:end]) + body[end:]
        return body


def _read_part_rows(core, part, source, inherited, variables, *, visual_only=False, flexbody_options=""):
    """2026-11-11: Resolve source rows independently of fitted node positions."""
    try:
        document = sjson.decode(source)[part]
    except (ValueError, KeyError, TypeError):
        return None, [], 1
    rows, unreadable = [], 0
    for section, table in document.items():
        if section in RAIL_SECTIONS and table and not (
            isinstance(table, dict) or isinstance(table, list) and isinstance(table[0], list)
            and all(isinstance(key, str) for key in table[0])
        ):
            unreadable += 1
            continue
        # 2026-12-01: Column planning consumes visual rows and the identical
        # graph diagnostics. Only nodes and rail table validation can add
        # diagnostics outside the visual sections.
        if visual_only and section not in VISUAL_SECTIONS and section != "nodes":
            if section in RAIL_SECTIONS and isinstance(table, dict):
                unreadable += sum(not isinstance(raw, dict) for raw in table.values())
            continue
        # 2026-10-24: tableSchema.lua/process leaves named dictionaries
        # intact; sectionMerger.lua/process also accepts named rails2 rows.
        if section in RAIL_SECTIONS and isinstance(table, dict):
            for name, raw in table.items():
                if not isinstance(raw, dict):
                    unreadable += 1
                    continue
                effective = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(raw), variables))
                refs = tuple(ref for links in _node_links(effective).values() for ref in links)
                rows.append(StructureRow(part, section, name, [], [], effective, refs, raw))
            continue
        section_options = (*inherited, flexbody_options) if section == "flexbodies" and flexbody_options else inherited
        for index, header, values, raw in _table_rows(table, section_options):
            effective = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(raw), variables))
            if effective.get("disable") is True or (
                isinstance(effective.get("variables"), dict)
                and effective["variables"].get("disable") is True
            ):
                continue
            refs = tuple(ref for values_ in _node_links(effective).values() for ref in values_)
            rows.append(StructureRow(part, section, index, header, values, effective, refs, raw))
    return document, rows, unreadable


def _read_graph(core, context, selected, positions, *, inactive_source_rows=None):
    nodes = {}
    rows = []
    documents = {}
    instances = core.selected_part_instances(selected)
    repeated = Counter(str(i.get("part_id")) for i in instances)
    instance_parts = {i["instance_id"]: i.get("part_id") for i in instances if i.get("instance_id")}
    node_rows = {}
    node_owners = defaultdict(set)
    unreadable = []
    slot_rows, rows_by_instance = [], {}
    children = defaultdict(list)
    for instance in instances:
        children[(instance.get('parent_instance_id'), instance.get('slot_id'))].append(instance.get('instance_id'))
    inputs = getattr(context, "_source_analysis_inputs", None)
    for instance in instances:
        part = str(instance.get("part_id") or "")
        found = core.part_body_for_context(context, part)
        if not found:
            unreadable.append(part)
            continue
        inherited = core.part_instance_options(instance)
        flexbody_options = instance.get("flexbody_options", "")
        variables = core.part_instance_variable_scope(selected, instance)
        if inputs is None:
            document, part_rows, errors = _read_part_rows(core, part, found[0], inherited, variables,
                                                         flexbody_options=flexbody_options)
        else:
            document, part_rows, errors = inputs.get(
                core, ("structure_rows", part), (found[0], *inherited, flexbody_options), variables,
                lambda part=part, found=found, inherited=inherited, variables=variables, pose=flexbody_options:
                    _read_part_rows(core, part, found[0], inherited, variables, flexbody_options=pose))
        unreadable.extend([part] * errors)
        if document is None:
            continue
        documents[part] = document
        rows_by_instance[instance.get('instance_id')] = part_rows
        for row in part_rows:
            if row.section == 'slots2':
                row = copy.copy(row)
                slot_rows.append((row, instance.get('instance_id')))
            rows.append(row)
            if row.section != "nodes":
                continue
            raw, effective, index = row.raw, row.effective, row.index
            node_id = effective.get("id")
            # 2026-11-29: Keep the final source declaration for diagnostics even
            # when its position failed to resolve. Only fitted nodes enter physics.
            node_rows[node_id] = row
            if node_id not in positions:
                unreadable.append(part)
                continue
            node_owners[node_id].add(part)
            numeric = all(type(raw.get(key)) in (float, int) for key in ("posX", "posY", "posZ"))
            transform_options = {k: v for k, v in raw.items() if core.node_transform_kind(k)}
            fixed_transform = not any("$" in text for text in _strings(transform_options))
            point = tuple(positions[node_id])
            own_point = tuple(effective.get(key, float("nan")) for key in ("posX", "posY", "posZ"))
            try:
                resolved = core.pos_after_node_transforms(json.dumps(raw), own_point, (), variables)
                consistent = _distance(resolved, point) < 1e-7
            except (ValueError, TypeError):
                consistent = False
            nodes[node_id] = StructureNode(
                part, index, point, core.jbeam_group_names(effective.get("group")),
                effective, raw, inherited, variables,
                numeric and fixed_transform and consistent and repeated[part] == 1,
            )
    # 2026-11-15: Resolve slot consumers by the selected instance path, never
    # a slot default or a matching bulb name elsewhere in the vehicle.
    for row, parent in slot_rows:
        fitted = children.get((parent, row.effective.get('name')), ())
        if len(fitted) == 1:
            row.selected_child_rows = rows_by_instance.get(fitted[0], ())
    # 2026-10-26: slotSystem.lua/unifyParts appends child rows; then
    # tableSchema.lua/processJbeamTableRow replaces newList[id] with the last
    # declaration. Only that effective row owns the node and its properties.
    # Repeated instances remain ambiguous even when the final position agrees.
    rows = [row for row in rows if row.section != "nodes"
            or node_rows.get(row.effective.get("id")) is row]
    # 2026-11-02: common/jbeam/links.lua/prepareLinksDestructive discards a
    # beam with a missing required endpoint before physics is created. Keep
    # those authored rows in the output, but not in the active attachment
    # graph (Hopper's frame still names absent f5/f6 transfer-case mounts).
    # Limit this to direct beam endpoints; optional links and other sections
    # retain their existing validation.
    active_rows = []
    for row in rows:
        missing = sorted({value for key, value in row.effective.items()
                          if row.section == "beams"
                          and key in {"id1:", "id2:", "id1:nodes", "id2:nodes"}
                          and isinstance(value, str) and value not in positions})
        if missing:
            if inactive_source_rows is not None:
                inactive_source_rows.append({"part": row.part, "section": row.section,
                                             "index": row.index, "missingNodes": missing,
                                             "reason": "BeamNG discards this beam during required-link resolution."})
        else:
            active_rows.append(row)
    rows = active_rows
    # 2026-11-26: slotSystem.lua/fillSlots_rec supplies the fitted parent.
    # Only unambiguous child and parent instances can identify sibling mounts.
    singleton_nodes = Counter(node.part for node in nodes.values())
    parents = {i.get("part_id"): instance_parts.get(i.get("parent_instance_id")) for i in instances}
    for name, owners in node_owners.items():
        if any(repeated[owner] != 1 for owner in owners):
            nodes[name].editable = False
        node = nodes[name]
        parent = parents.get(node.part)
        if (singleton_nodes[node.part] == 1 and repeated[node.part] == repeated[parent] == 1
                and owners <= {node.part, parent}):
            node.singleton_parent = parent
    return nodes, rows, documents, repeated, unreadable


def _rail_mechanisms(rows):
    rails = defaultdict(list)
    sliders = defaultdict(list)
    for row in rows:
        if row.section in {"rails", "rails2"}:
            name = row.effective.get("id") if row.header else row.index
            rails[name if isinstance(name, str) else None].append(row)
        elif row.section == "slidenodes":
            name = row.effective.get("railName")
            sliders[name if isinstance(name, str) else None].append(row)
    return [(name, rails[name], sliders[name]) for name in sorted(rails.keys() | sliders.keys(), key=lambda name: name or "")]


def _validate_rails(nodes, rows, names, repeated, excluded_parts, mapping=None, transform=None, travel=None):
    """Verify each fitted rail and all its sliders, including proved travel along a fixed rail."""
    supported = set()
    evidence = []
    def node_options(row):
        labels = {"id"} if row.section in {"rails", "rails2"} else {"railName"}
        return {key: value for key, value in row.effective.items() if key not in labels}
    for name, rails, sliders in _rail_mechanisms(rows):
        mechanism = rails + sliders
        if not any(names.intersection(_strings(node_options(row))) for row in mechanism):
            continue
        if not name or len(rails) != 1:
            return None, reject("Rail mechanism has a missing or ambiguous named rail.",
                                nodes={n for row in mechanism for n in row.refs}, rows=mechanism), []
        rail = rails[0]
        links = rail.effective.get("links:")
        broken = rail.effective.get("broken:", [])
        if broken == {}:
            broken = []
        if (not isinstance(links, list) or len(links) < 2
                or not all(isinstance(ref, str) and ref in nodes for ref in links)
                or not isinstance(broken, list) or not all(isinstance(ref, str) and ref in links for ref in broken)):
            return None, reject("Rail has unresolved links or broken-link markers.", nodes=rail.refs, rows=[rail]), []
        # 2026-10-24: vehicle/jbeam/stage2.lua/processRails preserves link
        # order, caps and broken markers, removing a repeated closing link on
        # loops. Reflection changes node positions, not this ordered topology.
        looped = rail.effective.get("looped") in (1, True)
        path = links[:-1] if looped and links[0] == links[-1] else links
        edges = list(pairwise(path))
        if looped and path:
            edges.append((path[-1], path[0]))
        if len(set(path)) < 2 or any(_distance(nodes[a].position, nodes[b].position) < 1e-8 for a, b in edges):
            return None, reject("Rail contains a degenerate segment.", nodes=rail.refs, rows=[rail]), []
        refs = set(links)
        for slider in sliders:
            node = slider.effective.get("id:", slider.effective.get("id:nodes"))
            slider_links = _node_links(slider.effective)
            if not isinstance(node, str) or node not in nodes or set(slider_links) not in ({"id:"}, {"id:nodes"}):
                return None, reject("Slide node has unresolved or unsupported node references.", nodes=slider.refs, rows=[slider]), []
            refs.add(node)
        for row in mechanism:
            known = {"links:", "broken:"} if row is rail else {"id:", "id:nodes"}
            # 2026-11-02: stage2.lua/processSlidenodes resolves railName in
            # vehicle.rails, not vehicle.nodes. Table-form rail id names that
            # same namespace. Hopper's antenna legitimately names both a rail
            # and a node ant1; only actual node links belong to the node graph.
            other = {key: value for key, value in node_options(row).items() if key not in known}
            if names.intersection(_strings(other)) or set(_node_links(row.effective)) - known:
                return None, reject("Rail mechanism has unsupported node consumers.", nodes=row.refs, rows=[row]), []
            if row.part in excluded_parts or repeated[row.part] != 1:
                return None, reject("Rail mechanism is separately relocated or multiply instanced.", nodes=row.refs, rows=[row]), []
        # 2026-11-02: stage2.lua/processRails and processSlidenodes consume
        # ordered node IDs. Stationary equivalent mounts are valid only
        # when every rail/slider point still undergoes the same isometry.
        if not (travel and rail is travel.rail) and not refs <= names and (
            mapping is None or transform is None or not refs <= mapping.keys()
            or any(ref not in names and (mapping[ref] not in nodes or
                   _distance(_apply(transform, nodes[ref].position), nodes[mapping[ref]].position) > 1e-7)
                   for ref in refs)
        ):
            reason = "Rail and every slide node must belong to the same moving assembly."
            moving_sliders = names & (refs - set(links))
            fixed_ends = set(links) - names
            drives = [row for row in rows if row.section == "hydros"
                      and moving_sliders.intersection(row.refs) and fixed_ends.intersection(row.refs)]
            if drives:
                ends = sorted({node for drive in drives for node in drive.refs if node in fixed_ends})
                reason += (f" The slider on rail {name} is driven by a hydro attached to "
                           f"{', '.join(ends)}. Moving the slider alone changes its actuator geometry.")
            return None, reject(reason, nodes=refs, rows=mechanism + drives), []
        # 2026-10-24: stage2.lua/processSlidenodes passes id, railName and
        # scalar attachment/spring/strength settings to addSlidenode. A common
        # rigid transform preserves all slider-to-segment distances and travel;
        # no rail reordering, node-link rewrite or actuator sign change applies.
        supported.update(row.key for row in mechanism)
        evidence.append({"name": name, "part": rail.part, "links": links,
                         "sliders": [row.effective.get("id:", row.effective.get("id:nodes")) for row in sliders]})
    return supported, "", evidence


def _mesh_transform(core, context, config_name, mesh, modes, magnitudes, hand):
    mode = modes.get(mesh)
    delta = core.signed_delta_for_target(hand, magnitudes.get(mesh, 0.0))
    if mode == core.MODE_MIRROR:
        return (-1.0, delta)
    if mode == core.MODE_TRANSLATE:
        return (1.0, delta)
    if mode == core.MODE_MIRROR_POSITION:
        point = core.source_object_position(context, mesh, config_name)
        if point is not None:
            return (1.0, -2 * point[0] + delta)
    return None


def _compatible_transforms(left, right, tolerance=0.0):
    # 2026-11-09: Compare requested placements using the project's allowance;
    # physical mount and mechanism equivalence retain their own strict checks.
    return (left is not None and right is not None and left[0] == right[0]
            and within(abs(left[1] - right[1]), tolerance, 1e-7))


def _seed_candidates(core, context, config_name, nodes, rows, modes, magnitudes, hand, handled=(), tolerance=0.0):
    groups = defaultdict(set)
    for name, node in nodes.items():
        for group in node.groups:
            groups[group].add(name)
    limits = mesh_tolerances(core, tolerance, nodes, rows, groups)
    consumers = defaultdict(list)
    seeds = []
    decisions = []
    for row in rows:
        if row.key in handled:
            continue
        if row.section not in VISUAL_SECTIONS:
            continue
        mesh = row.effective.get("mesh")
        if not isinstance(mesh, str):
            continue
        transform = _mesh_transform(core, context, config_name, mesh, modes, magnitudes, hand)
        bindings = []
        if row.section == "flexbodies":
            for group in core.jbeam_group_names(row.effective.get("[group]:")):
                if group in groups:
                    bindings.append(groups[group])
        else:
            # 2026-10-20: A prop's frame can include chassis anchors. Only its
            # own part's nodes seed ownership; every referenced node still
            # records this mesh as a consumer to detect conflicting transforms.
            bindings = [{name for name in row.refs if name in nodes and nodes[name].part == row.part}]
        all_bound = set().union(*bindings) if bindings else set()
        if row.section == "props":
            all_bound.update(name for name in row.refs if name in nodes)
        for name in all_bound:
            consumers[name].append((mesh, transform))
        if transform is not None:
            for binding in bindings:
                if binding:
                    seeds.append((mesh, set(binding), transform, row.part))
        elif modes.get(mesh, core.MODE_SKIP) != core.MODE_SKIP:
            decisions.append({"meshes": [mesh], "status": "visual-only", "reason": "Mesh replacement has no unambiguous physical ownership transform."})
    safe_seeds = []
    for mesh, names, transform, owner in seeds:
        allowed = node_tolerance(tolerance, nodes, names)
        # 2026-10-20: A broad chassis binding is independent of a dedicated
        # subassembly group on the same mesh. Reject that group, not both.
        # 2026-10-25: A reflection outranks a translation on shared nodes. Only
        # a reflection says the structure itself is handed; a moved child (the
        # Percheron's gauges, column and shifter on its dash cage) keeps its
        # own visual placement and rides on the reflected nodes. An untouched
        # consumer still blocks, so cab trim cannot drag the cab shell along.
        conflicts = {name for name in names
                     if any(other is None or (
                         not within(_distance(_apply(other, nodes[name].position), _apply(transform, nodes[name].position)),
                                    min(allowed, limits[other_mesh]), 1e-7)
                         and not (transform[0] < 0 < other[0]))
                            for other_mesh, other in consumers[name])}
        # 2026-10-25: A group can include a mounting node owned by another
        # part (Percheron's tilt box includes a cab-suspension node). Keep
        # that node as an attachment; validate its opposite through the same
        # physical mapping as every other mount. Conflicting owned nodes
        # still reject the assembly, and a group with no owned nodes cannot
        # use this exception to take over somebody else's structure.
        if conflicts and any(nodes[name].part == owner for name in names) and all(nodes[name].part != owner for name in conflicts):
            names = names - conflicts
            conflicts = set()
        if conflicts:
            decisions.append({"meshes": [mesh], "status": "visual-only", "reason": SHARED_BINDING_REASON})
            record(nodes, names, transform, reject(SHARED_BINDING_REASON, nodes=conflicts), meshes=[mesh])
            continue
        safe_seeds.append(({mesh}, names, transform))
    # 2026-11-09: A tolerated merge keeps one requested transform, chosen
    # deterministically rather than by source row order or averaged offsets.
    safe_seeds.sort(key=lambda seed: (seed[2], sorted(seed[0])))
    # 2026-10-20: Merge compatible ownership and connected groups so validation
    # is atomic for an assembly, including its ungrouped prop-frame nodes.
    changed = True
    connections = [set(row.refs) for row in rows if row.section in PASSIVE_SECTIONS | {"hydros", "torsionbars", "torsionHydros"}]
    connections.extend({ref for row in rails + sliders for ref in row.refs}
                       for _, rails, sliders in _rail_mechanisms(rows))
    # 2026-11-15: Two seeds touch the same physical hyperedge iff their
    # incident-edge sets overlap. Keep the existing ordered merge decisions,
    # without scanning every vehicle constraint for each candidate pair.
    incident = defaultdict(set)
    for index, refs in enumerate(connections):
        for name in refs:
            incident[name].add(index)
    seed_info = [(node_tolerance(tolerance, nodes, names),
                  min(limits[mesh] for mesh in meshes),
                  {nodes[name].part for name in names},
                  set().union(*(incident[name] for name in names)))
                 for meshes, names, _ in safe_seeds]
    while changed:
        changed = False
        for i, (meshes, names, transform) in enumerate(safe_seeds):
            for j in range(i + 1, len(safe_seeds)):
                other_meshes, other_names, other_transform = safe_seeds[j]
                allowed, mesh_limit, owners, edges = seed_info[i]
                other_allowed, other_limit, other_owners, other_edges = seed_info[j]
                merged = transform
                if not _compatible_transforms(transform, other_transform, min(
                        allowed, other_allowed, mesh_limit, other_limit)):
                    # 2026-10-25: One part's connected structure is reflected
                    # whole when any of it is. The Percheron dashboard part
                    # owns both its dash cage (Mirror) and the steering column
                    # beamed to it (Move, from the wheel and stalks); planned
                    # apart, the two pull the same beams different ways.
                    reflected = [t for t in (transform, other_transform) if t[0] < 0]
                    if (len(reflected) != 1
                            or not owners & other_owners):
                        continue
                    merged = reflected[0]
                if names & other_names or edges & other_edges:
                    safe_seeds[i] = meshes | other_meshes, names | other_names, merged
                    safe_seeds.pop(j)
                    seed_info[i] = (node_tolerance(tolerance, nodes, names | other_names),
                                    min(mesh_limit, other_limit), owners | other_owners, edges | other_edges)
                    seed_info.pop(j)
                    changed = True
                    break
            if changed:
                break
    return safe_seeds, decisions, consumers


def _coupler_dependencies(rows, documents):
    """Identify the controller implementation before interpreting its node fields."""
    dependencies = []
    registrations = Counter(row.effective.get("name", row.effective.get("fileName"))
                            for row in rows if row.section == "controller"
                            and isinstance(row.effective.get("name", row.effective.get("fileName")), str))
    for row in rows:
        if row.section != "controller" or row.effective.get("fileName") != "advancedCouplerControl":
            continue
        name = row.effective.get("name", "advancedCouplerControl")
        sections = [(part, document[name]) for part, document in documents.items()
                    if isinstance(document.get(name), dict)]
        definitions = (sections if len(sections) == 1 else
                       [(part, section) for part, section in sections if 'couplerNodes' in section])
        if len(definitions) != 1:
            continue
        part, config = definitions[0]
        # 2026-11-15: slotSystem.lua/unifyParts applies numeric $+/$*/$</$>
        # modifiers. advancedCouplerControl.lua/init consumes these four
        # scalar force settings independently of its node-derived direction.
        # Preserve them verbatim; they do not add another attachment frame.
        force_settings = {'openForceMagnitude', 'openForceDuration', 'closeForceMagnitude', 'closeForceDuration'}
        modifiers = [section for owner, section in sections if owner != part]
        if any(not all(key[:2] in {'$+', '$*', '$<', '$>'} and key[2:] in force_settings
                       and type(value) in (int, float) and math.isfinite(value)
                       for key, value in section.items()) for section in modifiers):
            continue
        # 2026-10-21: controller.lua/init merges the named section into the
        # controller row. advancedCouplerControl.lua/init consumes cid1/cid2
        # and forceCid1/forceCid2 as node names; applyForceTime derives its
        # direction from those nodes. A rigidly moved complete latch needs no
        # control rewrite. Other split/merged definitions remain opaque.
        editable = registrations[name] == 1 and not any(key in row.effective for key in ('couplerNodes', *SOUND_FIELDS))
        config = {**row.effective, **config}
        refs = set()
        endpoints = set()
        valid = True
        break_groups = set()
        pairs = list(_table_rows(config.get("couplerNodes")))
        if not pairs:
            continue
        for _, header, values, pair in pairs:
            # 2026-12-02: vehicle/ve_utils.lua::tableFromHeaderTable gives the
            # trailing options dictionary precedence over positional cells.
            if len(values) > len(header) and isinstance(values[-1], dict):
                pair.update(values[-1])
            if not pair.get("cid1") or not pair.get("cid2"):
                valid = False
            endpoints.update(_strings(pair.get("cid1")))
            endpoints.update(_strings(pair.get("cid2")))
            for key in PAIR_FIELDS:
                refs.update(_strings(pair.get(key)))
            # 2026-10-24: advancedCouplerControl.lua/init registers a pair's
            # breakGroup by name (beamstate.registerExternalCouplerBreakGroup)
            # and beamstate detaches the coupler when a beam of that name
            # breaks. A rigid move keeps the link unless the plan renames the
            # group, which _candidate_edits refuses. Only a single name is a
            # registrable key.
            group = pair.get("breakGroup")
            if isinstance(group, str):
                if group:
                    break_groups.add(group)
            elif group is not None:
                valid = False
        refs.update(_strings(config.get("soundNode:")))
        refs.update(_strings(config.get("soundNode:nodes")))
        dependencies.append(CouplerFrame(part, name, refs, endpoints, valid, editable, break_groups))
    return dependencies


def _sound_controller_sections(rows, documents, names, controller_fields=None):
    # 2026-10-24: controller.lua/init merges the named section into its row.
    # propAnimation/singleAxisLever.lua/init and updateGFX use shiftSoundNode
    # only as a live CID for playSFXOnceCT; moving that node needs no rewrite.
    supported = set()
    for row in rows:
        if row.section == "powertrain" and row.effective.get("type") in {"hydraulicPump", "electricMotor"}:
            section = row.effective.get("name")
            definitions = [(part, doc[section]) for part, doc in documents.items() if isinstance(doc.get(section), dict)]
            if len(definitions) != 1:
                continue
            part, config = definitions[0]
            if row.effective["type"] == "hydraulicPump":
                # 2026-10-25: powertrain/hydraulicPump.lua/initSounds uses
                # pumpLoopNode only as the live positional sound source.
                permitted = {"pumpLoopNode"}
            else:
                # 2026-10-25: electricMotor.lua/new uses a single reaction
                # node as engineNodeID; it cannot define a torque axis.
                # Three-node reaction frames remain unsupported here.
                refs = config.get("torqueReactionNodes:", config.get("torqueReactionNodes:nodes"))
                if not isinstance(refs, list) or len(refs) != 1 or not isinstance(refs[0], str):
                    continue
                permitted = {"torqueReactionNodes:", "torqueReactionNodes:nodes"}
            other = {key: value for key, value in {**row.effective, **config}.items() if key not in permitted}
            if not names.intersection(_strings(other)):
                supported.add((part, section))
            continue
        # 2026-10-26: propAnimation/hPattern.lua/init and updateGFX likewise
        # use shiftSoundNode only for playSFXOnceCT/debug text. Gear coordinates
        # drive electrics, independently of that positional sound reference.
        builtin = {"propAnimation/singleAxisLever", "propAnimation/hPattern", "propAnimation/sequentialLever",
                   "propAnimation/dualAxisLever"}
        filename = row.effective.get("fileName")
        if row.section != "controller" or filename not in builtin | (controller_fields or {}).keys():
            continue
        # 2026-11-29: dualAxisLever.lua::init/updateGFX uses moveSoundNode
        # for positional shift audio and debug text; the gear map drives X/Y.
        permitted = ({"moveSoundNode:", "moveSoundNode:nodes"} if filename == "propAnimation/dualAxisLever"
                     else {"shiftSoundNode:", "shiftSoundNode:nodes"} if filename in builtin
                     else controller_fields[filename])
        section = row.effective.get("name", row.effective["fileName"])
        # 2026-10-29: propAnimation/sequentialLever.lua/init and updateGFX
        # likewise use shiftSoundNode only for positional sound/debug text;
        # its lever electrics follow gearbox state, not a node-derived axis.
        definitions = [(part, doc[section]) for part, doc in documents.items() if isinstance(doc.get(section), dict)]
        if len(definitions) != 1:
            continue
        part, config = definitions[0]
        other = {key: value for key, value in {**row.effective, **config}.items()
                 if key not in permitted}
        if not names.intersection(_strings(other)):
            supported.add((part, section))
    return supported


def _assembly_closure(nodes, rows, names, transform, consumers, couplers, tolerance=0.0, consumer_limits=None):
    names = set(names)
    # 2026-11-10: Freeze the seed span before closure adds internal nodes.
    # Original consumer limits also survive merges of distant seed groups.
    tolerance = node_tolerance(tolerance, nodes, names)
    consumer_limits = consumer_limits or {}
    changed = True
    while changed:
        added = set()
        owners = {nodes[name].part for name in names}
        # 2026-10-25: An ungrouped tetrahedral rigidifier belongs to its
        # enclosing assembly when all its beam neighbours are already owned.
        # Three distinct neighbours supply attachment evidence; do not adopt
        # a loose mount, a node shared with another mechanism, or a prop node.
        neighbours = defaultdict(set)
        for row in rows:
            if row.section == "beams" and len(row.refs) == 2:
                a, b = row.refs
                neighbours[a].add(b)
                neighbours[b].add(a)
        added.update(name for name, refs in neighbours.items()
                     if len(refs) >= 3 and refs <= names)
        # 2026-10-26: Internal mass/rigidifier nodes can connect to one
        # another. Judge their connected component together: it must have
        # three owned supports and no neighbour outside that assembly.
        eligible = {name for name, node in nodes.items() if name not in names
                    and node.part in owners and not node.groups
                    and not any(other is None or not within(_distance(_apply(other, node.position), _apply(transform, node.position)),
                                 min(tolerance, consumer_limits.get(mesh, tolerance)), 1e-7)
                                for mesh, other in consumers[name])}
        while eligible:
            component = {eligible.pop()}
            frontier = set(component)
            while frontier:
                following = set().union(*(neighbours[name] for name in frontier)) & eligible
                eligible.difference_update(following)
                component.update(following)
                frontier = following
            boundary = set().union(*(neighbours[name] for name in component)) - component
            if len(boundary) >= 3 and boundary <= names:
                added.update(component)
            # 2026-10-30: An actuator's ungrouped base can itself brace to
            # the chassis (LC500 shifter). Adopt the connected base only when
            # at least three moving supports and a complete actuated frame
            # identify it. All external mounts still undergo normal validation.
            mechanism = names | component
            actuated = [row for row in rows if row.section in {"hydros", "torsionHydros"}
                        and names.intersection(row.refs) and component.intersection(row.refs)]
            motion = [row for row in rows if row.section in MOTION_SECTIONS and component.intersection(row.refs)]
            if (len(boundary & names) >= 3 and actuated
                    and all(set(row.refs) <= mechanism for row in motion)):
                added.update(component)
        for row in rows:
            # 2026-10-21: stage2.lua/processTorsionhydros uses the first node
            # as the moving arm. Adopt an unbound arm only when all three
            # remaining references already belong to this moving assembly.
            if row.section in {"torsionbars", "torsionHydros"} and len(row.refs) == 4 and set(row.refs[1:]) <= names:
                added.add(row.refs[0])
        for latch in couplers:
            if latch.valid and latch.refs & names:
                added.update(latch.refs)
        changed = False
        for name in sorted(added - names):
            node = nodes.get(name)
            if node is None or node.part not in owners or node.groups:
                continue
            if any(other is None or not within(_distance(_apply(other, node.position), _apply(transform, node.position)),
                              min(tolerance, consumer_limits.get(mesh, tolerance)), 1e-7) for mesh, other in consumers[name]):
                continue
            names.add(name)
            changed = True
    return names


def _damage_group_updates(nodes, rows, physical, names, transform, *, retained_mapping=None, retained_groups=None,
                          excluded_parts=(), matched_groups=None):
    """Match damage relationships by their fixed physical rows, never labels."""
    physical_keys = {row.key for row in physical}
    # 2026-10-24: A moving node's own row moves with the assembly; it is not
    # fixed structure. Its breakGroup names the group that detaches its coupler
    # (beamstate.lua init, couplerBreakGroupCache), so the mixer chute's
    # couplerWeld nodes sharing "mixer_chute" with its swing beams are one
    # assembly, not a counterpart to find.
    moving_node_rows = [row for row in rows if row.section == "nodes" and row.effective.get("id") in names]
    moving_node_keys = {row.key for row in moving_node_rows}
    carried_keys = physical_keys | moving_node_keys
    updates = defaultdict(dict)
    for key in SEMANTIC_GROUPS:
        fixed = defaultdict(list)
        for row in rows:
            if row.key not in carried_keys and row.section not in VISUAL_SECTIONS:
                for group in set(_strings(row.effective.get(key))) - {""}:
                    fixed[group].append(row)
        groups = set().union(*(set(_strings(row.effective.get(key))) for row in physical)) - {""}
        remap = {}

        def fingerprint(group, reflected, boundary=None, fixed=fixed):
            members = fixed[group]
            if boundary is not None:
                if (not boundary or not boundary <= {n for row in members for n in row.refs}
                        or any(row.section not in PHYSICAL_SECTIONS or not row.refs
                               or row.part in excluded_parts or not set(row.refs) <= nodes.keys()
                               for row in members)):
                    return None
                # 2026-11-15: A damage group can also include disconnected
                # hardware. Match the complete fixed component reached by the
                # actual mounts, preserving every other member of both groups.
                reached = set(boundary)
                pending, members = list(members), []
                while True:
                    connected = [row for row in pending if reached.intersection(row.refs)]
                    if not connected:
                        break
                    members.extend(connected)
                    reached.update(n for row in connected for n in row.refs)
                    keys = {row.key for row in connected}
                    pending = [row for row in pending if row.key not in keys]
            result = []
            for row in members:
                if row.section not in PHYSICAL_SECTIONS or not row.refs or any(ref not in nodes for ref in row.refs):
                    return None
                points = [(_apply(transform, nodes[ref].position) if reflected else nodes[ref].position) for ref in row.refs]
                properties = {k: v for k, v in row.effective.items()
                              if k not in _node_links(row.effective) and k not in SEMANTIC_GROUPS and k != "name"}
                # 2026-10-21: beamstate.lua/beamBroken uses breakGroupType
                # to distinguish initiating and receiving beams. Include it,
                # along with all physical coefficients, in the counterpart.
                # Beam names identify individual rows, not their force law.
                result.append((row.section, tuple(sorted(tuple(round(v, 6) for v in p) for p in points)),
                               json.dumps(properties, sort_keys=True)))
            return Counter(result)

        for group in groups & fixed.keys():
            expected = fingerprint(group, True)
            matches = [other for other in fixed if expected is not None and fingerprint(other, False) == expected]
            if len(matches) != 1:
                involved = [row for row in physical if group in _strings(row.effective.get(key))] + fixed[group]
                # 2026-11-14: beamstate.lua::beamBroken dispatches by group,
                # not side. A carried assembly whose mounts still belong to
                # the same fixed group retains that break relationship; no
                # force-law-equivalent opposite group is needed. Rewired mounts
                # and opaque/nonphysical group consumers still need a match.
                moving_refs = {n for row in physical if group in _strings(row.effective.get(key)) for n in row.refs}
                fixed_refs = {n for row in fixed[group] for n in row.refs}
                external = moving_refs - names
                if (retained_mapping is not None and not matches
                        and all(row.section in PHYSICAL_SECTIONS and row.refs
                                and row.part not in excluded_parts and set(row.refs) <= nodes.keys()
                                and all(math.isfinite(v) for n in row.refs for v in nodes[n].position)
                                for row in fixed[group])):
                    # 2026-11-14: A group spanning both sides can already be
                    # its own counterpart. Compare its unchanged membership,
                    # not spring coefficients that are deliberately left intact.
                    def members(reflected, fixed_rows=fixed[group]):
                        return Counter((row.part, row.section, tuple(sorted(
                            tuple(round(v, 6) for v in (_apply(transform, nodes[n].position)
                                                       if reflected else nodes[n].position))
                            for n in row.refs))) for row in fixed_rows)
                    same_attachment = (external & fixed_refs and all(
                        retained_mapping.get(n) in fixed_refs for n in external & fixed_refs))
                    if same_attachment or members(True) == members(False):
                        if retained_groups is not None:
                            retained_groups.append({'field': key, 'group': group})
                        continue
                if retained_mapping is not None and not matches:
                    # 2026-11-15: beamstate.lua/init and beamBroken retain a
                    # group's global membership. Only the remounted rows adopt
                    # the uniquely matched destination group; other members
                    # and their initiating/receiving roles remain untouched.
                    boundary = external & fixed_refs
                    destination = {retained_mapping[n] for n in boundary if n in retained_mapping}
                    expected_component = fingerprint(group, True, boundary)
                    counterparts = [other for other in fixed
                                    if expected_component is not None and len(destination) == len(boundary)
                                    and fingerprint(other, False, destination) == expected_component]
                    if len(counterparts) == 1:
                        counterpart = counterparts[0]
                        if counterpart != group:
                            remap[group] = counterpart
                        if matched_groups is not None:
                            matched_groups.append({'field': key, 'source': group, 'target': counterpart,
                                                   'sourceMounts': sorted(boundary), 'targetMounts': sorted(destination)})
                        continue
                return None, reject(f"Shared {key} requires a verified damage-group counterpart.",
                                    nodes={n for row in involved for n in row.refs}, rows=involved)
            remap[group] = matches[0]
        # The plan rewrites a moving node's position only, never its options.
        if any(set(_strings(row.effective.get(key))) & remap.keys() for row in moving_node_rows):
            return None, f"A moving node's {key} would need renaming with its beams."
        for row in physical:
            value = row.effective.get(key)
            if isinstance(value, str) and value in remap:
                updates[row.key][key] = remap[value]
            elif isinstance(value, list) and any(item in remap for item in value if isinstance(item, str)):
                updates[row.key][key] = [remap.get(item, item) for item in value]
    return updates, ""


def _anchor_signature(node):
    keys = ("nodeWeight", "nodeMaterial", "collision", "selfCollision", "fixed")
    return node.part, tuple(repr(node.effective.get(key)) for key in keys)


def _equivalent_owners(nodes, rows, source_part, target_part, transform):
    """Establish opposite mounts from complete physical parts, without names."""
    source = {name for name, node in nodes.items() if node.part == source_part}
    target = {name for name, node in nodes.items() if node.part == target_part}
    if not source or len(source) != len(target):
        return False
    mapping = {}
    for name in source:
        expected = _apply(transform, nodes[name].position)
        matches = [other for other in target if _anchor_signature(nodes[name])[1] == _anchor_signature(nodes[other])[1]
                   and _distance(expected, nodes[other].position) <= ATTACHMENT_TOLERANCE]
        if len(matches) != 1:
            return False
        mapping[name] = matches[0]
    if len(set(mapping.values())) != len(mapping):
        return False
    physical_keys = ("beamType", "beamSpring", "beamDamp", "beamDeform", "beamStrength", "beamPrecompression", "beamLongBound", "beamShortBound")
    def connections(part, member_nodes, remap):
        return Counter((tuple(sorted(remap.get(name, name) for name in row.refs)), tuple(repr(row.effective.get(key)) for key in physical_keys))
                       for row in rows if row.part == part and row.section == "beams" and row.refs and set(row.refs) <= member_nodes)
    left = connections(source_part, source, mapping)
    return bool(left) and left == connections(target_part, target, {})


def _candidate_edits(core, nodes, rows, documents, repeated, names, transform, excluded_parts, couplers,
                     companion_targets=None, controller_fields=None, *, equivalent_mounts=None, remap_rails=False,
                     node_targets=None, seat_slots=(), retain_fixed_mounts=False, h_pattern_axes=None, panels=None,
                     mount_allowance=None):
    checkpoint()
    result, reason = _candidate_edits_impl(
        core, nodes, rows, documents, repeated, names, transform, excluded_parts, couplers,
        companion_targets, controller_fields, equivalent_mounts=equivalent_mounts,
        remap_rails=remap_rails, node_targets=node_targets, seat_slots=seat_slots,
        retain_fixed_mounts=retain_fixed_mounts, h_pattern_axes=h_pattern_axes, panels=panels,
        mount_allowance=mount_allowance)
    if result is None and reason not in {"Structure already occupies the requested position.",
                                        "Existing structure already covers the transformed geometry."}:
        targets = {name: _apply(transform, nodes[name].position) for name in names}
        targets.update(node_targets or {})
        record(nodes, names, transform, reason, targets=targets)
    return result, reason


def _candidate_edits_impl(core, nodes, rows, documents, repeated, names, transform, excluded_parts, couplers,
                          companion_targets=None, controller_fields=None, *, equivalent_mounts=None, remap_rails=False,
                          node_targets=None, seat_slots=(), retain_fixed_mounts=False, h_pattern_axes=None, panels=None,
                          mount_allowance=None):
    if any(not nodes[name].editable or nodes[name].part in excluded_parts for name in names):
        return None, reject("Node ownership, coordinates or inherited transforms are unresolved.",
                            nodes={n for n in names if not nodes[n].editable or nodes[n].part in excluded_parts})
    targets = {name: _apply(transform, nodes[name].position) for name in names}
    targets.update(node_targets or {})
    combined_targets = {**(companion_targets or {}), **targets}
    if all(_distance(nodes[name].position, targets[name]) < 1e-7 for name in names):
        return None, "Structure already occupies the requested position."
    if all(any(_distance(nodes[other].position, target) < 1e-7 for other in names) for target in targets.values()):
        return None, "Existing structure already covers the transformed geometry."
    touched = [row for row in rows if names.intersection(row.refs)]
    if h_pattern_axes is None:
        from beamxp.h_pattern import controller_axes
        h_pattern_axes = controller_axes(documents, [row.effective for row in rows if row.section == 'controller'])
    from beamxp.jbeam_structure_attachments import attachment_mapping
    affected_latches = [latch for latch in couplers if latch.refs & names]
    split_couplers = [latch for latch in affected_latches if not latch.refs <= names]
    latch_anchors = {ref for latch in split_couplers for ref in latch.refs - names}
    rail_refs = {ref for _, rails, sliders in _rail_mechanisms(rows)
                 if any(names.intersection(row.refs) for row in rails + sliders)
                 for row in rails + sliders for ref in row.refs} if remap_rails else set()
    mapping, reason, evidence = attachment_mapping(
        nodes, rows, names, transform, excluded_parts,
        lambda a, b, t: _equivalent_owners(nodes, rows, a, b, t),
        companion_targets, equivalent_mounts=equivalent_mounts, extra_refs=rail_refs | latch_anchors,
        retain_fixed_mounts=retain_fixed_mounts, mount_allowance=mount_allowance,
    ) if remap_rails else (None, "", {})
    if remap_rails and mapping is None:
        return None, reason
    from beamxp.jbeam_structure_sliders import translated_slider
    travel = None
    if not remap_rails and not node_targets and not companion_targets:
        travel = translated_slider(nodes, rows, documents, touched, names, transform, excluded_parts, repeated)
        if travel:
            mapping = {name: name for name in names | travel.anchors}
            evidence["strategy"] = "translated slider on stationary rail"
    supported_rails, reason, rail_evidence = _validate_rails(
        nodes, rows, names, repeated, excluded_parts, mapping, transform if remap_rails else None, travel)
    if supported_rails is None:
        return None, reason
    positions = {name: node.position for name, node in nodes.items()}
    trigger_frames = []
    cameras = []
    reference_corners = {}
    unchanged_light_rows = set()
    from beamxp.jbeam_structure_controllers import ControllerDependencies
    dependencies = (controller_fields if isinstance(controller_fields, ControllerDependencies)
                    else ControllerDependencies(custom_fields=controller_fields or {}))
    from beamxp.jbeam_structure_visuals import supported_global_light
    for row in touched:
        if (repeated[row.part] > 1 and row.part not in excluded_parts
                and supported_global_light(core, row, documents.get(row.part), positions, {**positions, **combined_targets})):
            # 2026-11-15: Validate each resolved bulb instance separately.
            # Its global pose needs no rewrite of the shared source row.
            unchanged_light_rows.add(id(row))
            continue
        if row.part in excluded_parts or repeated[row.part] != 1:
            return None, reject("A dependent part is relocated, authored separately or instanced more than once.",
                                nodes=row.refs, rows=[row])
        if row.section == 'camerasInternal' and mapping is not None:
            from beamxp.jbeam_structure_cameras import reflected_camera
            camera = reflected_camera(nodes, rows, row, combined_targets, mapping, transform)
            if camera is None:
                return None, reject('Onboard camera does not retain its reflected attachment geometry.',
                                    nodes=row.refs, rows=[row])
            cameras.append(camera)
            continue
        if row.section == 'refNodes':
            from beamxp.jbeam_structure_refnodes import reflected_corners
            updates, reason = reflected_corners(row, positions, combined_targets, transform)
            if updates is None:
                return None, reject(reason, nodes=row.refs, rows=[row])
            reference_corners[row.key] = updates
            continue
        emitter = dependencies.emitter_rows.get(row.key)
        if emitter is not None and not names.intersection(emitter):
            continue
        if row.section not in PHYSICAL_SECTIONS | FRAME_SECTIONS | {"soundscape"} and row.key not in supported_rails:
            return None, reject(f"Unsupported physical or positional dependency: {row.section}.", nodes=row.refs, rows=[row])
        if row.section in FRAME_SECTIONS:
            from beamxp.jbeam_structure_visuals import supported_structure_visual_frame
            after = {**positions, **combined_targets}
            # 2026-11-02: A reflected cage can reuse its opposite stationary
            # anchors. Validate the actual remapped trigger triad, not a
            # stretched triad with the old anchor IDs left in place.
            frame_map = {n: mapping.get(n, n) for n in row.refs} if mapping else {}
            if row.section in {"triggers", "triggers2"} and frame_map:
                after = {**after, **{n: after[target] for n, target in frame_map.items()}}
            if not supported_structure_visual_frame(core, row.section, row.header, row.effective, positions, after):
                return None, reject("Specialised, degenerate or unresolved visual frame requires unsupported compensation.",
                                    nodes=row.refs, rows=[row])
            if row.section in {"triggers", "triggers2"} and any(n != t for n, t in frame_map.items()):
                trigger_frames.append({"part": row.part, "section": row.section,
                                       "sourceNodes": list(row.refs), "targetNodes": [frame_map[n] for n in row.refs]})
        if row.section == "mirrors" and not set(row.refs) <= names:
            return None, reject("A mirror frame mixes moving nodes and stationary anchors.", nodes=row.refs, rows=[row])
    supported_couplers = set()
    coupler_break_groups = set()
    for latch in affected_latches:
        if not latch.valid or latch.part in excluded_parts or repeated[latch.part] != 1:
            return None, reject(COUPLER_FRAME_REASON, nodes=latch.refs)
        supported_couplers.add((latch.part, latch.section))
        coupler_break_groups |= latch.break_groups
    # 2026-10-21: Unknown controllers remain opaque. The known complete
    # advancedCouplerControl frame retains IDs, ranges and node-derived forces.
    # sounds.lua/createSoundscapeSound attaches sound to its live node ID.
    known_sections = PHYSICAL_SECTIONS | VISUAL_SECTIONS | FRAME_SECTIONS | RAIL_SECTIONS | {"nodes", "soundscape"}
    if cameras:
        known_sections.add('camerasInternal')
    sound_sections = _sound_controller_sections(rows, documents, names, dependencies.custom_fields)
    sound_sections.update(key for key, other in dependencies.emitter_sections.items() if not names.intersection(other))
    for part, document in documents.items():
        for section, value in document.items():
            if section in known_sections or (part, section) in supported_couplers | sound_sections:
                continue
            if isinstance(value, list) and value and isinstance(value[0], list):
                continue
            if names.intersection(_strings(value)):
                return None, reject(f"Unsupported node consumer: {section}.", nodes=names.intersection(_strings(value)))
    for row in rows:
        if row.key in reference_corners:
            continue
        if row.key not in seat_slots and row.section not in known_sections and names.intersection(_strings(row.effective)):
            emitter = dependencies.emitter_rows.get(row.key)
            if emitter is not None and not names.intersection(emitter):
                continue
            if (row.section == 'slots2' and row.part not in excluded_parts and repeated[row.part] == 1
                    and getattr(row, 'selected_child_rows', ())
                    and all(child.part not in excluded_parts
                            and supported_global_light(core, child, documents.get(child.part), positions,
                                                       {**positions, **combined_targets})
                            for child in row.selected_child_rows)):
                # 2026-11-15: These variables feed only resolved static global
                # light props. Keep their per-slot identity and source values;
                # no node consumer or ambiguous shared-row rewrite is omitted.
                continue
            return None, reject(f"Unsupported node consumer: {row.section}.", nodes=row.refs, rows=[row])
    physical = [row for row in touched if row.section in PHYSICAL_SECTIONS]
    if not physical:
        return None, "No supported physical connections."
    if mapping is None:
        mapping, reason, evidence = attachment_mapping(
            nodes, rows, names, transform, excluded_parts,
            lambda a, b, t: _equivalent_owners(nodes, rows, a, b, t),
            companion_targets, equivalent_mounts=equivalent_mounts, extra_refs=latch_anchors,
            retain_fixed_mounts=retain_fixed_mounts, mount_allowance=mount_allowance,
        )
    if mapping is None:
        if split_couplers:
            return None, reject(f"{COUPLER_FRAME_REASON} {reason}", nodes=latch_anchors | set(getattr(reason, 'nodes', ())),
                                rows=getattr(reason, 'rows', ()))
        return None, reason
    retained_groups, matched_groups = [], []
    panel_updates, panel_visuals = {}, {}
    if panels:
        from beamxp.jbeam_structure_panels import complete_panels
        panel_index, opposite = panels
        panel_updates = complete_panels(panel_index, rows, physical, nodes, targets, transform, mapping,
                                       companion_targets or {}, opposite, excluded_parts, repeated)
        if panel_updates is None:
            return None, "The mirrored damage panels do not have complete opposite mounts."
        panel_visuals = panel_index.visual_edits
    damage_updates, reason = _damage_group_updates(
        nodes, rows, physical, names, transform, retained_mapping=mapping if retain_fixed_mounts else None,
        retained_groups=retained_groups, excluded_parts=excluded_parts, matched_groups=matched_groups)
    if damage_updates is None:
        return None, reason
    for key, updates in panel_updates.items():
        if any(field in damage_updates[key] and damage_updates[key][field] != value for field, value in updates.items()):
            return None, "The mirrored panels have conflicting damage groups."
        damage_updates[key].update(updates)
    if retained_groups:
        evidence['retainedDamageGroups'] = retained_groups
    if matched_groups:
        evidence['damageGroupCounterparts'] = matched_groups
    renamed = set()
    for row in physical:
        new = damage_updates.get(row.key, {}).get("breakGroup")
        if new is not None:
            renamed.update(old for old, value in zip(_strings(row.effective.get("breakGroup")), _strings(new))
                           if old != value)
    if coupler_break_groups & renamed:
        return None, "A coupler's breakGroup would be renamed by the damage-group counterpart."
    changed_mounts = {tuple(key) for key in evidence.get("changedMountingRows", [])}
    row_mappings = {tuple(entry['key']): entry['mapping'] for entry in evidence.get('rowMappings', [])}
    edits = {key: updates for key, updates in reference_corners.items() if updates}
    from beamxp.jbeam_structure_controllers import pressure_emitter_edits
    sound_edits = pressure_emitter_edits(dependencies, physical, mapping, excluded_parts, repeated)
    if sound_edits is None:
        return None, "The remounted pneumatic sound emitter has no editable attachment."
    edits.update(sound_edits)
    edits.update(panel_visuals)
    for latch in split_couplers:
        # 2026-12-02: A latch's force direction and lock radius rely on the
        # whole frame retaining its geometry. An approximate spring remount
        # does not establish that for a positional controller.
        if (not latch.editable or (latch.refs - names) & combined_targets.keys() or
                any(n not in mapping or n not in nodes or
                    not _distance(_apply(transform, nodes[n].position),
                                  combined_targets.get(n, nodes[mapping[n]].position)) <= 1e-7 for n in latch.refs)):
            return None, reject(COUPLER_FRAME_REASON, nodes=latch.refs)
        destinations = {mapping[n] for n in latch.endpoints if mapping[n] != n}
        if any(destinations & other.endpoints for other in couplers if other is not latch):
            return None, reject(f"{COUPLER_FRAME_REASON} Destination already serves another latch.", nodes=latch.refs)
        try:
            edits.update(latch_edits(latch.part, latch.section, documents[latch.part][latch.section], names, mapping))
        except (TypeError, ValueError) as error:
            return None, reject(f"{COUPLER_FRAME_REASON} {error}", nodes=latch.refs)
    if remap_rails:
        for row in rows:
            if row.key not in supported_rails:
                continue
            updates = {}
            for key, refs in _node_links(row.effective).items():
                if "$" in json.dumps(row.raw.get(key)):
                    return None, "Rail remapping contains tunable node references."
                value = row.effective[key]
                changed = [mapping.get(ref, ref) for ref in refs]
                replacement = changed if isinstance(value, list) else changed[0]
                if replacement != value:
                    updates[key] = replacement
            if updates:
                edits[row.key] = option_replacements(row.header, row.values, updates) if row.header else updates
    constraint_changes = []
    if travel:
        refs = [next(iter(names)), *travel.rail.effective["links:"]]
        constraint_changes.append({"part": travel.slider.part, "section": "slidenodes", "index": travel.slider.index,
                                   "sourceNodes": refs, "targetNodes": refs, "optionUpdates": {},
                                   "sliderRestShift": transform[1]})
        evidence["sliderTravel"] = {"part": travel.prop.part, "mesh": travel.prop.effective["mesh"],
                                    "frame": [travel.prop.effective[k] for k in travel.prop.header[2:5]],
                                    "beforeLength": travel.before,
                                    "afterLength": travel.after, "strokeEachWay": travel.stroke}
    if remap_rails:
        # 2026-11-02: Report each slider with its whole ordered rail path so
        # export verification checks travel as well as the rewritten node ID.
        for _, rails, sliders in _rail_mechanisms(rows):
            if not rails or rails[0].key not in supported_rails:
                continue
            rail = rails[0]
            links = list(rail.effective["links:"])
            for row in rails + sliders:
                refs = links if row is rail else [row.effective.get("id:", row.effective.get("id:nodes")), *links]
                options = {}
                if row is rail and rail.effective.get("broken:"):
                    options["broken:"] = [mapping[n] for n in rail.effective["broken:"]]
                constraint_changes.append({"part": row.part, "section": row.section, "index": row.index,
                                           "sourceNodes": refs, "targetNodes": [mapping[n] for n in refs],
                                           "optionUpdates": options})
    for row in physical:
        row_mapping = {**mapping, **row_mappings.get(row.key, {})}
        if any(name not in mapping for name in row.refs):
            return None, "Physical row contains an unresolved node reference."
        old_points = [nodes[name].position for name in row.refs]
        new_points = [combined_targets.get(name, nodes[row_mapping[name]].position) for name in row.refs]
        from beamxp.jbeam_structure_actuators import (
            reoriented_reference_arm,
            reversed_reference_arm,
        )
        reference_reversed = bool(node_targets and set(node_targets).intersection(row.refs)
                                  and reversed_reference_arm(row.section, old_points, new_points))
        reference_reoriented = bool(not reference_reversed and node_targets
                                    and set(node_targets).intersection(row.refs)
                                    and reoriented_reference_arm(row.section, old_points, new_points))
        reference_rephased = reference_reversed or reference_reoriented
        for i in range(len(old_points)):
            for j in range(i):
                old_length = _distance(old_points[i], old_points[j])
                new_length = _distance(new_points[i], new_points[j])
                if old_length < 1e-8 or new_length < 1e-8:
                    return None, reject("Attachment contains a degenerate constraint.", nodes=row.refs, rows=[row])
                # 2026-10-25: stage2.lua/processTriangles hands obj:setTriangle
                # node ids with aero, pressure and collision settings only; a
                # triangle (or a quad's pair) stores no rest shape. The
                # Percheron dash cage's triangles span the cab's c21ll/c21rr,
                # which sit 30.9 mm off mirror.
                if (row.section not in {"triangles", "quads"} and row.key not in changed_mounts and not reference_rephased
                        and not (travel and row is travel.hydro)
                        and abs(old_length - new_length) > min(ATTACHMENT_TOLERANCE, old_length * 0.002)):
                    return None, reject("Attachment would change a constraint's rest geometry.", nodes=row.refs, rows=[row])
        replacements = {}
        for index, key in enumerate(row.header):
            if key in _node_links(row.effective):
                if index >= len(row.values) or not isinstance(row.values[index], str) or row.values[index] not in mapping:
                    return None, "Physical link is not a direct authored node reference."
                replacements[index] = row_mapping[row.values[index]]
        if set(row.refs) != {row.values[i] for i in replacements}:
            return None, "Physical links in row options require unsupported rewriting."
        option_updates = dict(damage_updates.get(row.key, {}))
        if row.section in MOTION_SECTIONS:
            motion_updates, reason = motion_option_updates(
                row.section, row.effective, transform[0] < 0 and not reference_rephased,
                preserve_input_direction=h_pattern_axes.get(row.effective.get('inputSource')) == 'x')
            if motion_updates is None:
                return None, reject(reason, nodes=row.refs, rows=[row])
            # 2026-10-21: Preserve tunable expressions; baking their resolved
            # value would only be correct for this one configuration setting.
            if any("$" in str(row.raw.get(key, "")) for key in motion_updates):
                return None, "Reflected actuator options contain tunable expressions."
            option_updates.update(motion_updates)
            if travel and row is travel.hydro:
                option_updates.update(travel.updates)
        try:
            replacements.update(option_replacements(row.header, row.values, option_updates))
        except ValueError as error:
            return None, str(error)
        if transform[0] < 0 and row.section in {"triangles", "quads"}:
            # 2026-10-20: stage2.lua processTriangles passes ordered nodes to C;
            # nodeBeam.lua processQuads emits (1,2,3),(3,4,1). Reverse winding.
            columns = {key.split(":", 1)[0]: index for index, key in enumerate(row.header) if key in _node_links(row.effective)}
            expected = [f"id{i}" for i in range(1, 4 if row.section == "triangles" else 5)]
            if any(key not in columns for key in expected):
                return None, "Collision surface has unsupported node columns."
            ids = [columns[key] for key in expected]
            order = [ids[0], *reversed(ids[1:])]
            old = dict(replacements)
            for destination, source in zip(ids, order):
                replacements[destination] = old[source]
        edits[row.key] = replacements
        constraint_changes.append({"part": row.part, "section": row.section, "index": row.index,
                                   "sourceNodes": list(row.refs),
                                   "targetNodes": [replacements[i] for i, key in enumerate(row.header)
                                                   if key in _node_links(row.effective)],
                                   "optionUpdates": option_updates,
                                   **({"sliderRestShift": transform[1]} if travel and row is travel.hydro else {}),
                                   **({"referenceArmReversed": True} if reference_reversed else {}),
                                   **({"referenceArmReoriented": True} if reference_reoriented else {})})
    for name in sorted(names):
        node = nodes[name]
        text = json.dumps(node.raw)
        local = core.pos_before_node_transforms(text, targets[name], (), node.variables)
        round_trip = core.pos_after_node_transforms(text, local, (), node.variables)
        if _distance(round_trip, targets[name]) > 1e-7 or not all(math.isfinite(v) for v in local):
            return None, "Target cannot be represented through the inherited node transforms."
        node_row = next(row for row in rows if row.part == node.part and row.section == "nodes" and row.index == node.index)
        edits[(node.part, "nodes", node.index)] = {node_row.header.index(key): round(value, 9) for key, value in zip(("posX", "posY", "posZ"), local)}
    evidence["visualParts"] = sorted({row.part for row in touched if row.section in FRAME_SECTIONS
                                      and id(row) not in unchanged_light_rows})
    if cameras:
        evidence['onboardCameras'] = cameras
    if reference_corners:
        evidence['referenceCorners'] = [
            {'part': row.part, 'section': row.section, 'index': row.index,
             'sourceNodes': [row.effective[key] for key in row.effective
                             if key.split(':', 1)[0] in ('leftCorner', 'rightCorner')],
             'rolesSwapped': bool(reference_corners[row.key])}
            for row in touched if row.key in reference_corners
        ]
    evidence["controllers"] = sorted(section for _, section in supported_couplers | sound_sections)
    evidence["constraints"] = constraint_changes
    evidence["rails"] = rail_evidence
    if trigger_frames:
        evidence["triggerFrames"] = trigger_frames
    reason = ("Slider moved along its original rail with its actuator stroke and speed preserved." if travel else
              "Verified attachments with intact moving mechanisms and compensated visual frames.")
    return (targets, edits, mapping, evidence), reason


def plan_jbeam_structures(core, context, config_name, selected, modes, magnitudes, hand, excluded_parts=(),
                          symmetry_tolerance=0.0, swap_sources=None, *, _defer_coupled_bindings=False, seat_candidates=()):
    """Plan atomic, evidenced node/constraint changes; rejected candidates no-op.

    2026-11-10: ``symmetry_tolerance`` accepts a StructureTolerance percentage
    or legacy metres. Original binding spans govern mesh-transform
    compatibility and assembly surface support. As of 2026-12-12 a verified
    passive mount can also use the percentage for position and node weight.
    Mechanism and rest-geometry checks keep their independent limits. ``swap_sources`` maps
    each Swap Mesh mesh to the twin whose reflected art it renders.
    """
    positions = core.selected_node_positions_for_config(context, config_name)
    inactive_source_rows = []
    from beamxp.source_structure_cache import source_graph_for_selection
    nodes, rows, documents, repeated, unreadable = source_graph_for_selection(
        core, context, selected, positions, inactive_source_rows=inactive_source_rows,
    )
    if unreadable:
        active = {r.effective.get("mesh") for r in rows if r.section in VISUAL_SECTIONS}
        missing = sorted({str(r.effective["id"]) for r in rows if r.section == "nodes"
                          and r.effective.get("id") is not None and r.effective["id"] not in positions})
        error = {"parts": sorted(set(unreadable)), "missingNodes": missing}
        return StructurePlan(before_positions=dict(positions), graph_errors=[error],
                             inactive_source_rows=inactive_source_rows, decisions=[{
            "meshes": sorted(mesh for mesh in active if mesh in modes and modes[mesh] != core.MODE_SKIP),
            "status": "visual-only", "reason": "Selected JBeam graph could not be fully read.", **error,
        }])
    from beamxp.h_pattern import axes_for_selection
    from beamxp.jbeam_structure_controllers import controller_dependencies
    controller_fields = controller_dependencies(context, rows, documents)
    h_pattern_axes = axes_for_selection(core, context, selected)
    from beamxp.core.models import ResolvedMeshPosition
    from beamxp.jbeam_structure_bindings import (
        SUPPORT_MAX_VERTICES,
        existing_bindings,
        generated_node_groups,
        groups_for,
        moved_bindings,
    )
    from beamxp.jbeam_structure_geometry import (
        surface_vertices,
        symmetric_surface_order,
    )
    from beamxp.jbeam_structure_visuals import effective_row_text

    trial = current_trial()
    geometry = {} if trial is None else trial.cache.setdefault("rowGeometry", {})
    surface_symmetries = {} if trial is None else trial.cache.setdefault("surfaceSymmetries", {})

    def row_cloud(row, max_points=SUPPORT_MAX_VERTICES):
        key = row.key, json.dumps(row.effective, sort_keys=True)
        if key in geometry:
            return geometry[key][0]
        try:
            matrix = core.flexbody_row_source_matrix(
                effective_row_text(row.header, row.effective), source_object=context.objects.get(row.effective["mesh"])
            )
        except (TypeError, ValueError, KeyError):
            return None
        placement = ResolvedMeshPosition((0.0, 0.0, 0.0), (tuple(tuple(line) for line in matrix),))
        # 2026-10-30: Unreferenced POSITION entries are not rendered support
        # evidence (Ardente shaft boot). Keep every indexed vertex, including
        # a small unsupported island that striding could miss.
        triangles = core.surface_triangles_for_resolved_placement(context, row.effective["mesh"], placement)
        points = surface_vertices(triangles)
        geometry[key] = points, triangles
        return points

    def row_correspondence(row, transform, mirror_offset=0.0):
        if transform[0] != 1:
            return None
        key = row.key, json.dumps(row.effective, sort_keys=True)
        if key not in surface_symmetries:
            points = row_cloud(row)
            surface_symmetries[key] = symmetric_surface_order(geometry.get(key, (None, None))[1], points)
        symmetry = surface_symmetries[key]
        if symmetry is None:
            return None
        order, centre = symmetry
        return order, abs(2 * centre + transform[1] - mirror_offset)

    def transform_for(mesh):
        return _mesh_transform(core, context, config_name, mesh, modes, magnitudes, hand) if isinstance(mesh, str) else None

    binding_edits, binding_decisions, handled = existing_bindings(
        core, nodes, rows,
        lambda mesh: _mesh_transform(core, context, config_name, mesh, modes, magnitudes, hand),
        set(excluded_parts),
        symmetry_tolerance,
        swap_sources,
    )
    couplers = _coupler_dependencies(rows, documents)
    consumer_limits = mesh_tolerances(core, symmetry_tolerance, nodes, rows, groups_for(nodes))
    if _defer_coupled_bindings:
        whole_seeds, _, whole_consumers = _seed_candidates(
            core, context, config_name, nodes, rows, modes, magnitudes, hand, set(), symmetry_tolerance)
        coupled_nodes = set()
        for _, names, transform in whole_seeds:
            names = _assembly_closure(nodes, rows, names, transform, whole_consumers, couplers, symmetry_tolerance, consumer_limits)
            if any(latch.valid and latch.refs & names and latch.refs <= names for latch in couplers):
                coupled_nodes.update(names)
        coupled_groups = {group for name in coupled_nodes for group in nodes[name].groups}
        deferred_meshes = {mesh for decision in binding_decisions
                           if coupled_groups.intersection(decision.get("sourceGroups", [])
                                                          + decision.get("targetGroups", []))
                           for mesh in decision["meshes"]}
        deferred_rows = {row.key for row in rows if row.section in VISUAL_SECTIONS
                         and row.effective.get("mesh") in deferred_meshes}
        handled.difference_update(deferred_rows)
        binding_edits = {key: value for key, value in binding_edits.items() if key not in deferred_rows}
        binding_decisions = [decision for decision in binding_decisions
                             if not deferred_meshes.intersection(decision["meshes"])]
    seeds, decisions, consumers = _seed_candidates(
        core, context, config_name, nodes, rows, modes, magnitudes, hand, handled, symmetry_tolerance)
    from beamxp.jbeam_structure_shared import (
        shared_binding_candidates,
        shared_binding_support,
    )
    blocked_meshes = {mesh for mesh, mode in modes.items() if mode != core.MODE_SKIP and transform_for(mesh) is None}
    recovered = shared_binding_candidates(
        core, nodes, rows, transform_for,
        {mesh for decision in decisions if decision["reason"] == SHARED_BINDING_REASON for mesh in decision["meshes"]},
        {name for _, names, _ in seeds for name in names}, set(excluded_parts),
        lambda row: row_cloud(row, max_points=2**63 - 1), blocked_meshes,
    )
    candidates = [(meshes, _assembly_closure(nodes, rows, names, transform, consumers, couplers, symmetry_tolerance, consumer_limits), transform, None)
                  for meshes, names, transform in seeds]
    # 2026-10-26: Recovered shared bindings have checked exactly these nodes;
    # neither ownership closure nor coordinated planning may extend that set.
    candidates += [(item["meshes"], item["nodes"], item["transform"], item) for item in recovered]
    plan = StructurePlan(edits=binding_edits, decisions=decisions + binding_decisions,
                         before_positions=dict(positions), inactive_source_rows=inactive_source_rows)

    def evaluate(index, companions=None):
        meshes, names, transform, recovery = candidates[index]
        result, reason = _candidate_edits(core, nodes, rows, documents, repeated, names, transform,
                                          set(excluded_parts), couplers, companions, controller_fields,
                                          h_pattern_axes=h_pattern_axes,
                                          mount_allowance=mount_allowance(symmetry_tolerance, consumer_limits, meshes))
        if result and (travel := result[3].get("sliderTravel")):
            pivot = context.mesh_pivots.get(travel["mesh"])
            if pivot is None or not all(math.isfinite(v) for v in pivot):
                return None, "The animated slider prop has no verified stock mesh pivot."
            ref, slider, _ = travel["frame"]
            travel["axisWeight"] = (pivot[0] - positions[ref][0]) / (positions[slider][0] - positions[ref][0])
        if result and recovery is not None:
            if any(name in result[2] and result[2][name] != target for name, target in recovery["anchors"].items()):
                result, reason = None, "Visual supports disagree with the physical attachment mapping."
            else:
                result[2].update(recovery["anchors"])
                result[3]["sharedBinding"] = recovery["evidence"]
        if result:
            bindings = moved_bindings(core, nodes, rows, meshes, result[0], result[2], result[1])
            if bindings is None:
                result, reason = None, "A physical binding needs an uneditable node group."
            else:
                result[3]["bindings"] = bindings
        return result, reason

    from beamxp.jbeam_structure_coupled import coordinate_candidates
    evaluations = [evaluate(index) for index in range(len(candidates))]
    coordinated = coordinate_candidates(nodes, rows, candidates, evaluations, evaluate)
    accepted = []
    accepted_indices = {}
    shared_checks = []
    for index, ((meshes, names, transform, recovery), (result, reason)) in enumerate(zip(candidates, evaluations)):
        status = "fixed" if result else "visual-only"
        if reason in {"Structure already occupies the requested position.", "Existing structure already covers the transformed geometry."}:
            status = "existing"
        decision = {"meshes": sorted(meshes), "nodes": sorted(names), "status": status, "reason": reason}
        plan.decisions.append(decision)
        if result:
            decision["attachments"] = result[3]
            accepted_indices[index] = len(accepted)
            if recovery is not None:
                shared_checks.append((len(accepted), recovery))
            accepted.append((result, decision))
    coordinated = [{accepted_indices[index] for index in group} for group in coordinated]
    # 2026-10-20: Independent candidates cannot rely on anchors another
    # candidate moves, or issue different edits to the same physical row.
    conflicts = set()
    reserved_groups = {group for decision in binding_decisions
                       for group in decision.get("sourceGroups", []) + decision.get("targetGroups", [])}
    reserved_nodes = {name for name, node in nodes.items() if reserved_groups.intersection(node.groups)}
    reserved_nodes.update(name for decision in binding_decisions for name in decision.get("bindingNodes", []))
    for i, ((targets, edits, mapping, _), _) in enumerate(accepted):
        if reserved_nodes.intersection(targets):
            conflicts.add(i)
        # 2026-10-30: A private existing-support binding must survive later
        # physical edits, including options added to stationary anchor nodes.
        if any(column in binding_edits.get(key, {}) and binding_edits[key][column] != value
               for key, values in edits.items() for column, value in values.items()):
            conflicts.add(i)
        for j, ((other_targets, other_edits, other_mapping, _), _) in enumerate(accepted[i + 1:], i + 1):
            anchors = set(mapping.values()) - set(targets)
            other_anchors = set(other_mapping.values()) - set(other_targets)
            together = any(i in group and j in group for group in coordinated)
            if ((not together and (anchors & other_targets.keys() or other_anchors & targets.keys()))
                    or any(edits[key] != other_edits[key] for key in edits.keys() & other_edits.keys())):
                conflicts.update((i, j))
    for index, recovery in shared_checks:
        other_positions = {name: point for other, ((targets, _, _, _), _) in enumerate(accepted)
                           if other != index for name, point in targets.items()}
        checked = shared_binding_support(
            core, nodes, rows, recovery, transform_for, set(excluded_parts),
            lambda row: row_cloud(row, max_points=2**63 - 1), other_positions, blocked_meshes,
        )
        if checked is None:
            conflicts.add(index)
        else:
            accepted[index][0][3]["sharedBinding"]["protectedMeshes"] = checked
    for group in coordinated:
        if group & conflicts:
            conflicts.update(group)
    displaced = set()
    for i, ((targets, edits, _, evidence), decision) in enumerate(accepted):
        if i in conflicts:
            decision.update(status="visual-only", reason="Candidate conflicts with another physical transformation.")
            record(nodes, set(targets), (1, 0), decision['reason'], targets=targets, meshes=decision['meshes'])
        else:
            plan.positions.update(targets)
            for key, replacements in edits.items():
                plan.edits.setdefault(key, {}).update(replacements)
            plan.visual_parts.update(evidence["visualParts"])
            # 2026-10-25: A merged assembly keeps reflection precedence, but
            # a child whose requested placement differs still needs support
            # validation. Do not let the assembly's fixed status exempt it.
            displaced.update(
                mesh for name, target in targets.items() for mesh, transform in consumers[name]
                if mesh in decision["meshes"] and transform is not None
                and _distance(_apply(transform, nodes[name].position), target) > 1e-7
            )
    if displaced:
        for decision in plan.decisions:
            if decision["status"] in {"fixed", "existing", "rebound"}:
                decision["meshes"] = [mesh for mesh in decision["meshes"] if mesh not in displaced]
        plan.decisions.extend({"meshes": [mesh], "status": "visual-only", "reason": RIDES_ON_MOVED_REASON}
                              for mesh in sorted(displaced))
    # 2026-10-25: A child left on a structure another transform moved (the
    # Percheron's gauges and shifter on its mirrored dash cage) is a different
    # concern from one that never moved: its art stays put, its nodes did not.
    # A mesh converted physically through another binding is not a rider; its
    # rejected binding is only an intermediate decision.
    physical = {mesh for decision in plan.decisions if decision["status"] in {"fixed", "existing", "rebound"}
                for mesh in decision["meshes"]}
    riders = {mesh for name in plan.report()["movedNodes"] for mesh, _ in consumers[name]} - physical
    riding = [decision for decision in plan.decisions
              if decision["status"] == "visual-only" and decision["reason"] in {SHARED_BINDING_REASON, RIDES_ON_MOVED_REASON}
              and riders.intersection(decision["meshes"])]
    for decision in riding:
        decision["reason"] = RIDES_ON_MOVED_REASON
    # 2026-10-25: Whatever stopped a mesh's physical plan, its art may still
    # sit on the nodes it already binds; jbeam_structure_bindings measures it
    # per vertex and per row.
    unsupported = {mesh for decision in plan.decisions if decision["status"] == "visual-only"
                   for mesh in decision["meshes"]} - physical
    from beamxp.jbeam_structure_bindings import vertex_support_bindings

    generated_groups = generated_node_groups(core, rows)
    support_edits, supported = vertex_support_bindings(
        core, nodes, rows, {**positions, **plan.positions},
        lambda mesh: _mesh_transform(core, context, config_name, mesh, modes, magnitudes, hand),
        unsupported, {mesh for decision in riding for mesh in decision["meshes"]}, set(excluded_parts),
        row_cloud, symmetry_tolerance, row_correspondence, generated_groups=generated_groups,
    )
    for key, replacements in support_edits.items():
        plan.edits.setdefault(key, {}).update(replacements)
    settled = {decision["meshes"][0] for decision in supported}
    plan.decisions = [decision for decision in plan.decisions
                      if not (decision["status"] == "visual-only" and decision["meshes"]
                              and set(decision["meshes"]) <= settled)] + supported
    # 2026-10-25: Excluded parts are converted by another path (an authored
    # swap, an Equivalent Parts selection or relocation, a slot-moved seat).
    # The seeding step still judged their rows, so the Percheron 8x8's
    # mirrors read as visual-only although the build replaces both parts.
    owners = defaultdict(set)
    for row in rows:
        if row.section in VISUAL_SECTIONS and isinstance(row.effective.get("mesh"), str):
            owners[row.effective["mesh"]].add(row.part)
    separate = {mesh for mesh, parts in owners.items() if parts <= set(excluded_parts)}
    mentioned = {mesh for decision in plan.decisions for mesh in decision["meshes"]} & separate
    plan.decisions = [decision for decision in plan.decisions
                      if not (decision["meshes"] and set(decision["meshes"]) <= separate)]
    plan.decisions += [{"meshes": [mesh], "status": "separate", "reason": SEPARATE_REASON}
                       for mesh in sorted(mentioned)]
    from beamxp.jbeam_structure_assessment import assess_support

    assess_support(core, nodes, rows, plan, transform_for, set(excluded_parts),
                   lambda row: row_cloud(row, max_points=2**63 - 1), symmetry_tolerance, row_correspondence,
                   generated_groups=generated_groups)
    # 2026-10-26: Rebinding a symmetric subset can strand an asymmetric latch
    # on the same mechanism. Try complete physical ownership atomically;
    # 2026-11-09: Prefer fewer final visual-only meshes. Attachment, controller
    # and conflict checks still apply; remaining support failures stay visible.
    if not _defer_coupled_bindings and any(
        decision["status"] == "visual-only" and decision["reason"].startswith(COUPLER_FRAME_REASON)
        for decision in plan.decisions
    ):
        alternative = plan_jbeam_structures(
            core, context, config_name, selected, modes, magnitudes, hand, excluded_parts,
            symmetry_tolerance, swap_sources, _defer_coupled_bindings=True, seat_candidates=seat_candidates)

        from beamxp.jbeam_structure_assessment import visual_only_meshes

        if len(visual_only_meshes(alternative)) < len(visual_only_meshes(plan)):
            plan = alternative
    if not _defer_coupled_bindings:
        from beamxp.jbeam_structure_assemblies import recover_assemblies
        recover_assemblies(core, nodes, rows, documents, repeated, plan, transform_for,
                           row_cloud, set(excluded_parts), couplers, controller_fields, blocked_meshes,
                           symmetry_tolerance, h_pattern_axes=h_pattern_axes, row_correspondence=row_correspondence)
        if seat_candidates:
            # 2026-11-14: Keep every successful ordinary conversion first.
            # Only unresolved carriers get a second attempt with complete
            # matching seats; all attachment/consumer checks still apply.
            from beamxp.jbeam_structure_occupants import prepare as prepare_occupants
            def occupant_follower(seats, names, transform):
                return prepare_occupants(core, context, selected, nodes, rows, documents, seats, names, transform)
            recover_assemblies(core, nodes, rows, documents, repeated, plan, transform_for,
                               row_cloud, set(excluded_parts), couplers, controller_fields, blocked_meshes,
                               symmetry_tolerance, seat_candidates=seat_candidates, occupant_follower=occupant_follower,
                               h_pattern_axes=h_pattern_axes, row_correspondence=row_correspondence)
            if controller_fields.pressure_emitters:
                from beamxp.jbeam_structure_benches import recover
                recover(core, context, selected, nodes, rows, documents, repeated, plan, seat_candidates, transform_for,
                        row_cloud, excluded_parts, couplers, controller_fields, blocked_meshes, symmetry_tolerance)
            from beamxp.jbeam_structure_seats import recover_independent
            recover_independent(core, context, selected, nodes, rows, documents, repeated, plan, seat_candidates,
                                modes, transform_for, row_cloud, excluded_parts, couplers, controller_fields,
                                blocked_meshes, symmetry_tolerance)
    # 2026-11-17: Report-only proximity is deliberately separate from
    # decisions/visual_only_meshes: fallback choices and exported edits must
    # not change when an otherwise supported flexbody stops raising a warning.
    from beamxp.jbeam_structure_diagnostics import current_attempts
    from beamxp.jbeam_visual_support import VERSION as visual_support_version
    from beamxp.jbeam_visual_support import assess as assess_visual_support

    plan.visual_support = assess_visual_support(core, nodes, rows, plan, transform_for,
                                                set(excluded_parts), row_cloud, current_attempts(),
                                                generated_groups=generated_groups)
    plan.visual_support_revision = visual_support_version
    return plan
