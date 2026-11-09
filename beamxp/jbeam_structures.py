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
from beamxp.jbeam_structure_motion import (
    MOTION_SECTIONS,
    motion_option_updates,
    option_replacements,
)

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
SEPARATE_REASON = "Its part is converted by another path (authored swap, Equivalent Parts or slot move)."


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


@dataclass
class StructurePlan:
    positions: dict = field(default_factory=dict)
    edits: dict = field(default_factory=dict)
    decisions: list = field(default_factory=list)
    before_positions: dict = field(default_factory=dict)
    visual_parts: set = field(default_factory=set)
    graph_errors: list = field(default_factory=list)
    inactive_source_rows: list = field(default_factory=list)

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
        }

    def rewrite(self, part, body):
        sections = {key[1] for key in self.edits if key[0] == part}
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


def _read_graph(core, context, selected, positions, *, inactive_source_rows=None):
    nodes = {}
    rows = []
    documents = {}
    repeated = Counter(str(i.get("part_id")) for i in core.selected_part_instances(selected))
    node_rows = {}
    node_owners = defaultdict(set)
    unreadable = []
    for instance in core.selected_part_instances(selected):
        part = str(instance.get("part_id") or "")
        found = core.part_body_for_context(context, part)
        if not found:
            unreadable.append(part)
            continue
        inherited = core.part_instance_options(instance)
        variables = core.part_instance_variable_scope(selected, instance)
        try:
            document = sjson.decode(found[0])[part]
        except (ValueError, KeyError, TypeError):
            unreadable.append(part)
            continue
        documents[part] = document
        for section, table in document.items():
            if section in RAIL_SECTIONS and table and not (
                isinstance(table, dict) or isinstance(table, list) and isinstance(table[0], list)
                and all(isinstance(key, str) for key in table[0])
            ):
                unreadable.append(part)
                continue
            # 2026-10-24: tableSchema.lua/process leaves named dictionaries
            # intact; sectionMerger.lua/process also accepts named rails2 rows.
            if section in RAIL_SECTIONS and isinstance(table, dict):
                for name, raw in table.items():
                    if not isinstance(raw, dict):
                        unreadable.append(part)
                        continue
                    effective = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(raw), variables))
                    refs = tuple(ref for links in _node_links(effective).values() for ref in links)
                    rows.append(StructureRow(part, section, name, [], [], effective, refs, raw))
                continue
            for index, header, values, raw in _table_rows(table, inherited):
                effective = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(raw), variables))
                if effective.get("disable") is True or (
                    isinstance(effective.get("variables"), dict)
                    and effective["variables"].get("disable") is True
                ):
                    continue
                refs = tuple(ref for values_ in _node_links(effective).values() for ref in values_)
                row = StructureRow(part, section, index, header, values, effective, refs, raw)
                rows.append(row)
                if section != "nodes":
                    continue
                node_id = effective.get("id")
                if node_id not in positions:
                    unreadable.append(part)
                    continue
                node_rows[node_id] = row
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
    for name, owners in node_owners.items():
        if any(repeated[owner] != 1 for owner in owners):
            nodes[name].editable = False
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


def _validate_rails(nodes, rows, names, repeated, excluded_parts, mapping=None, transform=None):
    """Keep the complete rail/slider mechanism rigid, including other parts' sliders."""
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
            return None, "Rail mechanism has a missing or ambiguous named rail.", []
        rail = rails[0]
        links = rail.effective.get("links:")
        broken = rail.effective.get("broken:", [])
        if broken == {}:
            broken = []
        if (not isinstance(links, list) or len(links) < 2
                or not all(isinstance(ref, str) and ref in nodes for ref in links)
                or not isinstance(broken, list) or not all(isinstance(ref, str) and ref in links for ref in broken)):
            return None, "Rail has unresolved links or broken-link markers.", []
        # 2026-10-24: vehicle/jbeam/stage2.lua/processRails preserves link
        # order, caps and broken markers, removing a repeated closing link on
        # loops. Reflection changes node positions, not this ordered topology.
        looped = rail.effective.get("looped") in (1, True)
        path = links[:-1] if looped and links[0] == links[-1] else links
        edges = list(pairwise(path))
        if looped and path:
            edges.append((path[-1], path[0]))
        if len(set(path)) < 2 or any(_distance(nodes[a].position, nodes[b].position) < 1e-8 for a, b in edges):
            return None, "Rail contains a degenerate segment.", []
        refs = set(links)
        for slider in sliders:
            node = slider.effective.get("id:", slider.effective.get("id:nodes"))
            slider_links = _node_links(slider.effective)
            if not isinstance(node, str) or node not in nodes or set(slider_links) not in ({"id:"}, {"id:nodes"}):
                return None, "Slide node has unresolved or unsupported node references.", []
            refs.add(node)
        for row in mechanism:
            known = {"links:", "broken:"} if row is rail else {"id:", "id:nodes"}
            # 2026-11-02: stage2.lua/processSlidenodes resolves railName in
            # vehicle.rails, not vehicle.nodes. Table-form rail id names that
            # same namespace. Hopper's antenna legitimately names both a rail
            # and a node ant1; only actual node links belong to the node graph.
            other = {key: value for key, value in node_options(row).items() if key not in known}
            if names.intersection(_strings(other)) or set(_node_links(row.effective)) - known:
                return None, "Rail mechanism has unsupported node consumers.", []
            if row.part in excluded_parts or repeated[row.part] != 1:
                return None, "Rail mechanism is separately relocated or multiply instanced.", []
        # 2026-11-02: stage2.lua/processRails and processSlidenodes consume
        # ordered node IDs. Stationary equivalent mounts are valid only
        # when every rail/slider point still undergoes the same isometry.
        if not refs <= names and (
            mapping is None or transform is None or not refs <= mapping.keys()
            or any(ref not in names and (mapping[ref] not in nodes or
                   _distance(_apply(transform, nodes[ref].position), nodes[mapping[ref]].position) > 1e-7)
                   for ref in refs)
        ):
            return None, "Rail and every slide node must belong to the same moving assembly.", []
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


def _seed_candidates(core, context, config_name, nodes, rows, modes, magnitudes, hand, handled=()):
    groups = defaultdict(set)
    for name, node in nodes.items():
        for group in node.groups:
            groups[group].add(name)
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
        elif mesh in modes:
            decisions.append({"meshes": [mesh], "status": "visual-only", "reason": "Mesh replacement has no unambiguous physical ownership transform."})
    safe_seeds = []
    for mesh, names, transform, owner in seeds:
        # 2026-10-20: A broad chassis binding is independent of a dedicated
        # subassembly group on the same mesh. Reject that group, not both.
        # 2026-10-25: A reflection outranks a translation on shared nodes. Only
        # a reflection says the structure itself is handed; a moved child (the
        # Percheron's gauges, column and shifter on its dash cage) keeps its
        # own visual placement and rides on the reflected nodes. An untouched
        # consumer still blocks, so cab trim cannot drag the cab shell along.
        conflicts = {name for name in names
                     if any(other is None or (
                         _distance(_apply(other, nodes[name].position), _apply(transform, nodes[name].position)) > 1e-7
                         and not (transform[0] < 0 < other[0]))
                            for _, other in consumers[name])}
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
            continue
        safe_seeds.append(({mesh}, names, transform))
    # 2026-10-20: Merge compatible ownership and connected groups so validation
    # is atomic for an assembly, including its ungrouped prop-frame nodes.
    changed = True
    connections = [set(row.refs) for row in rows if row.section in PASSIVE_SECTIONS | {"hydros", "torsionbars", "torsionHydros"}]
    connections.extend({ref for row in rails + sliders for ref in row.refs}
                       for _, rails, sliders in _rail_mechanisms(rows))
    while changed:
        changed = False
        for i, (meshes, names, transform) in enumerate(safe_seeds):
            for j in range(i + 1, len(safe_seeds)):
                other_meshes, other_names, other_transform = safe_seeds[j]
                merged = transform
                if transform != other_transform:
                    # 2026-10-25: One part's connected structure is reflected
                    # whole when any of it is. The Percheron dashboard part
                    # owns both its dash cage (Mirror) and the steering column
                    # beamed to it (Move, from the wheel and stalks); planned
                    # apart, the two pull the same beams different ways.
                    reflected = [t for t in (transform, other_transform) if t[0] < 0]
                    if (len(reflected) != 1
                            or not {nodes[n].part for n in names} & {nodes[n].part for n in other_names}):
                        continue
                    merged = reflected[0]
                if names & other_names or any(edge & names and edge & other_names for edge in connections):
                    safe_seeds[i] = meshes | other_meshes, names | other_names, merged
                    safe_seeds.pop(j)
                    changed = True
                    break
            if changed:
                break
    return safe_seeds, decisions, consumers


def _coupler_dependencies(rows, documents):
    """Identify the controller implementation before interpreting its node fields."""
    dependencies = []
    for row in rows:
        if row.section != "controller" or row.effective.get("fileName") != "advancedCouplerControl":
            continue
        name = row.effective.get("name", "advancedCouplerControl")
        sections = [(part, document[name]) for part, document in documents.items()
                    if isinstance(document.get(name), dict)]
        if len(sections) != 1:
            continue
        part, config = sections[0]
        # 2026-10-21: controller.lua/init merges the named section into the
        # controller row. advancedCouplerControl.lua/init consumes cid1/cid2
        # and forceCid1/forceCid2 as node names; applyForceTime derives its
        # direction from those nodes. A rigidly moved complete latch needs no
        # control rewrite. Split/merged controller definitions remain opaque.
        config = {**row.effective, **config}
        refs = set()
        valid = True
        break_groups = set()
        pairs = list(_table_rows(config.get("couplerNodes")))
        if not pairs:
            continue
        for _, _, _, pair in pairs:
            if not pair.get("cid1") or not pair.get("cid2"):
                valid = False
            for key in ("cid1", "cid2", "forceCid1", "forceCid2"):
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
        dependencies.append((part, name, refs, valid, break_groups))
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
        builtin = {"propAnimation/singleAxisLever", "propAnimation/hPattern", "propAnimation/sequentialLever"}
        filename = row.effective.get("fileName")
        if row.section != "controller" or filename not in builtin | (controller_fields or {}).keys():
            continue
        permitted = ({"shiftSoundNode:", "shiftSoundNode:nodes"} if filename in builtin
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


def _assembly_closure(nodes, rows, names, transform, consumers, couplers):
    names = set(names)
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
                    and not any(other is None or _distance(_apply(other, node.position),
                                _apply(transform, node.position)) > 1e-7
                                for _, other in consumers[name])}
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
        for _, _, refs, valid, _ in couplers:
            if valid and refs & names:
                added.update(refs)
        changed = False
        for name in sorted(added - names):
            node = nodes.get(name)
            if node is None or node.part not in owners or node.groups:
                continue
            if any(other is None or _distance(_apply(other, node.position), _apply(transform, node.position)) > 1e-7
                   for _, other in consumers[name]):
                continue
            names.add(name)
            changed = True
    return names


def _damage_group_updates(nodes, rows, physical, names, transform):
    """Match damage relationships by their fixed physical rows, never labels."""
    physical_keys = {row.key for row in physical}
    # 2026-10-24: A moving node's own row moves with the assembly; it is not
    # fixed structure. Its breakGroup names the group that detaches its coupler
    # (beamstate.lua init, couplerBreakGroupCache), so the mixer chute's
    # couplerWeld nodes sharing "mixer_chute" with its swing beams are one
    # assembly, not a counterpart to find.
    moving_node_rows = [row for row in rows if row.section == "nodes" and row.effective.get("id") in names]
    moving_node_keys = {row.key for row in moving_node_rows}
    updates = defaultdict(dict)
    for key in SEMANTIC_GROUPS:
        fixed = defaultdict(list)
        for row in rows:
            if row.key not in physical_keys | moving_node_keys and row.section not in VISUAL_SECTIONS:
                for group in set(_strings(row.effective.get(key))) - {""}:
                    fixed[group].append(row)
        groups = set().union(*(set(_strings(row.effective.get(key))) for row in physical)) - {""}
        remap = {}

        def fingerprint(group, reflected, fixed=fixed):
            result = []
            for row in fixed[group]:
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
                return None, f"Shared {key} requires a verified damage-group counterpart."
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
                     node_targets=None):
    if any(not nodes[name].editable or nodes[name].part in excluded_parts for name in names):
        return None, "Node ownership, coordinates or inherited transforms are unresolved."
    targets = {name: _apply(transform, nodes[name].position) for name in names}
    targets.update(node_targets or {})
    combined_targets = {**(companion_targets or {}), **targets}
    if all(_distance(nodes[name].position, targets[name]) < 1e-7 for name in names):
        return None, "Structure already occupies the requested position."
    if all(any(_distance(nodes[other].position, target) < 1e-7 for other in names) for target in targets.values()):
        return None, "Existing structure already covers the transformed geometry."
    touched = [row for row in rows if names.intersection(row.refs)]
    from beamxp.jbeam_structure_attachments import attachment_mapping
    rail_refs = {ref for _, rails, sliders in _rail_mechanisms(rows)
                 if any(names.intersection(row.refs) for row in rails + sliders)
                 for row in rails + sliders for ref in row.refs} if remap_rails else set()
    mapping, reason, evidence = attachment_mapping(
        nodes, rows, names, transform, excluded_parts,
        lambda a, b, t: _equivalent_owners(nodes, rows, a, b, t),
        companion_targets, equivalent_mounts=equivalent_mounts, extra_refs=rail_refs,
    ) if remap_rails else (None, "", {})
    if remap_rails and mapping is None:
        return None, reason
    supported_rails, reason, rail_evidence = _validate_rails(
        nodes, rows, names, repeated, excluded_parts, mapping, transform if remap_rails else None)
    if supported_rails is None:
        return None, reason
    positions = {name: node.position for name, node in nodes.items()}
    trigger_frames = []
    for row in touched:
        if row.part in excluded_parts or repeated[row.part] != 1:
            return None, "A dependent part is relocated, authored separately or instanced more than once."
        if row.section not in PHYSICAL_SECTIONS | FRAME_SECTIONS | {"soundscape"} and row.key not in supported_rails:
            return None, f"Unsupported physical or positional dependency: {row.section}."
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
                return None, "Specialised, degenerate or unresolved visual frame requires unsupported compensation."
            if row.section in {"triggers", "triggers2"} and any(n != t for n, t in frame_map.items()):
                trigger_frames.append({"part": row.part, "section": row.section,
                                       "sourceNodes": list(row.refs), "targetNodes": [frame_map[n] for n in row.refs]})
        if row.section == "mirrors" and not set(row.refs) <= names:
            return None, "A mirror frame mixes moving nodes and stationary anchors."
    supported_couplers = set()
    coupler_break_groups = set()
    for part, section, refs, valid, break_groups in couplers:
        if names & refs:
            if not valid or not refs <= names or part in excluded_parts or repeated[part] != 1:
                return None, "Coupler controller does not have a complete, supported moving frame."
            supported_couplers.add((part, section))
            coupler_break_groups |= break_groups
    # 2026-10-21: Unknown controllers remain opaque. The known complete
    # advancedCouplerControl frame retains IDs, ranges and node-derived forces.
    # sounds.lua/createSoundscapeSound attaches sound to its live node ID.
    known_sections = PHYSICAL_SECTIONS | VISUAL_SECTIONS | FRAME_SECTIONS | RAIL_SECTIONS | {"nodes", "soundscape"}
    sound_sections = _sound_controller_sections(rows, documents, names, controller_fields)
    for part, document in documents.items():
        for section, value in document.items():
            if section in known_sections or (part, section) in supported_couplers | sound_sections:
                continue
            if isinstance(value, list) and value and isinstance(value[0], list):
                continue
            if names.intersection(_strings(value)):
                return None, f"Unsupported node consumer: {section}."
    for row in rows:
        if row.section not in known_sections and names.intersection(_strings(row.effective)):
            return None, f"Unsupported node consumer: {row.section}."
    physical = [row for row in touched if row.section in PHYSICAL_SECTIONS]
    if not physical:
        return None, "No supported physical connections."
    if mapping is None:
        mapping, reason, evidence = attachment_mapping(
            nodes, rows, names, transform, excluded_parts,
            lambda a, b, t: _equivalent_owners(nodes, rows, a, b, t),
            companion_targets, equivalent_mounts=equivalent_mounts,
        )
    if mapping is None:
        return None, reason
    damage_updates, reason = _damage_group_updates(nodes, rows, physical, names, transform)
    if damage_updates is None:
        return None, reason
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
    edits = {}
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
        from beamxp.jbeam_structure_actuators import reversed_reference_arm
        reference_reversed = bool(node_targets and set(node_targets).intersection(row.refs)
                                  and reversed_reference_arm(row.section, old_points, new_points))
        for i in range(len(old_points)):
            for j in range(i):
                old_length = _distance(old_points[i], old_points[j])
                new_length = _distance(new_points[i], new_points[j])
                if old_length < 1e-8 or new_length < 1e-8:
                    return None, "Attachment contains a degenerate constraint."
                # 2026-10-25: stage2.lua/processTriangles hands obj:setTriangle
                # node ids with aero, pressure and collision settings only; a
                # triangle (or a quad's pair) stores no rest shape. The
                # Percheron dash cage's triangles span the cab's c21ll/c21rr,
                # which sit 30.9 mm off mirror.
                if (row.section not in {"triangles", "quads"} and row.key not in changed_mounts and not reference_reversed
                        and abs(old_length - new_length) > min(ATTACHMENT_TOLERANCE, old_length * 0.002)):
                    return None, "Attachment would change a constraint's rest geometry."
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
            motion_updates, reason = motion_option_updates(row.section, row.effective, transform[0] < 0 and not reference_reversed)
            if motion_updates is None:
                return None, reason
            # 2026-10-21: Preserve tunable expressions; baking their resolved
            # value would only be correct for this one configuration setting.
            if any("$" in str(row.raw.get(key, "")) for key in motion_updates):
                return None, "Reflected actuator options contain tunable expressions."
            option_updates.update(motion_updates)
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
                                   **({"referenceArmReversed": True} if reference_reversed else {})})
    for name in sorted(names):
        node = nodes[name]
        text = json.dumps(node.raw)
        local = core.pos_before_node_transforms(text, targets[name], (), node.variables)
        round_trip = core.pos_after_node_transforms(text, local, (), node.variables)
        if _distance(round_trip, targets[name]) > 1e-7 or not all(math.isfinite(v) for v in local):
            return None, "Target cannot be represented through the inherited node transforms."
        node_row = next(row for row in rows if row.part == node.part and row.section == "nodes" and row.index == node.index)
        edits[(node.part, "nodes", node.index)] = {node_row.header.index(key): round(value, 9) for key, value in zip(("posX", "posY", "posZ"), local)}
    evidence["visualParts"] = sorted({row.part for row in touched if row.section in FRAME_SECTIONS})
    evidence["controllers"] = sorted(section for _, section in supported_couplers | sound_sections)
    evidence["constraints"] = constraint_changes
    evidence["rails"] = rail_evidence
    if trigger_frames:
        evidence["triggerFrames"] = trigger_frames
    return (targets, edits, mapping, evidence), "Verified attachments with intact moving mechanisms and compensated visual frames."


def plan_jbeam_structures(core, context, config_name, selected, modes, magnitudes, hand, excluded_parts=(),
                          symmetry_tolerance=0.0, swap_sources=None, *, _defer_coupled_bindings=False):
    """Plan atomic, evidenced node/constraint changes; rejected candidates no-op.

    ``symmetry_tolerance`` (metres) widens only the existing-support check in
    jbeam_structure_bindings; every acceptance beyond its exact threshold is
    recorded on the decision as ``mirrorDeviations``. ``swap_sources`` maps
    each Swap Mesh mesh to the twin whose reflected art it renders.
    """
    positions = core.selected_node_positions_for_config(context, config_name)
    inactive_source_rows = []
    from beamxp.source_structure_cache import source_graph_for_selection
    nodes, rows, documents, repeated, unreadable = source_graph_for_selection(
        core, context, selected, positions, inactive_source_rows=inactive_source_rows,
    )
    from beamxp.jbeam_structure_controllers import verified_sound_fields
    controller_fields = verified_sound_fields(context, rows)
    if unreadable:
        active = {r.effective.get("mesh") for r in rows if r.section in VISUAL_SECTIONS}
        missing = sorted({str(r.effective.get("id")) for r in rows
                          if r.section == "nodes" and r.effective.get("id") not in positions})
        error = {"parts": sorted(set(unreadable)), "missingNodes": missing}
        return StructurePlan(before_positions=dict(positions), graph_errors=[error],
                             inactive_source_rows=inactive_source_rows, decisions=[{
            "meshes": sorted(mesh for mesh in active if mesh in modes and modes[mesh] != core.MODE_SKIP),
            "status": "visual-only", "reason": "Selected JBeam graph could not be fully read.", **error,
        }])
    from beamxp.core.models import ResolvedMeshPosition
    from beamxp.jbeam_structure_bindings import (
        SUPPORT_MAX_VERTICES,
        existing_bindings,
        moved_bindings,
    )
    from beamxp.jbeam_structure_geometry import (
        surface_vertices,
        symmetric_surface_order,
    )
    from beamxp.jbeam_structure_visuals import effective_row_text

    geometry = {}

    def row_cloud(row, max_points=SUPPORT_MAX_VERTICES):
        key = row.key, json.dumps(row.effective, sort_keys=True)
        if key in geometry:
            return geometry[key][0]
        try:
            matrix = core.flexbody_row_source_matrix(effective_row_text(row.header, row.effective), (), {})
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

    def row_correspondence(row, transform):
        if transform[0] != 1:
            return None
        points = row_cloud(row)
        key = row.key, json.dumps(row.effective, sort_keys=True)
        symmetry = symmetric_surface_order(geometry.get(key, (None, None))[1], points)
        if symmetry is None:
            return None
        order, centre = symmetry
        return order, abs(2 * centre + transform[1])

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
    if _defer_coupled_bindings:
        whole_seeds, _, whole_consumers = _seed_candidates(
            core, context, config_name, nodes, rows, modes, magnitudes, hand, set())
        coupled_nodes = set()
        for _, names, transform in whole_seeds:
            names = _assembly_closure(nodes, rows, names, transform, whole_consumers, couplers)
            if any(valid and refs & names and refs <= names for _, _, refs, valid, _ in couplers):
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
    seeds, decisions, consumers = _seed_candidates(core, context, config_name, nodes, rows, modes, magnitudes, hand, handled)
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
    candidates = [(meshes, _assembly_closure(nodes, rows, names, transform, consumers, couplers), transform, None)
                  for meshes, names, transform in seeds]
    # 2026-10-26: Recovered shared bindings have checked exactly these nodes;
    # neither ownership closure nor coordinated planning may extend that set.
    candidates += [(item["meshes"], item["nodes"], item["transform"], item) for item in recovered]
    plan = StructurePlan(edits=binding_edits, decisions=decisions + binding_decisions,
                         before_positions=dict(positions), inactive_source_rows=inactive_source_rows)

    def evaluate(index, companions=None):
        meshes, names, transform, recovery = candidates[index]
        result, reason = _candidate_edits(core, nodes, rows, documents, repeated, names, transform,
                                          set(excluded_parts), couplers, companions, controller_fields)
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

    support_edits, supported = vertex_support_bindings(
        core, nodes, rows, {**positions, **plan.positions},
        lambda mesh: _mesh_transform(core, context, config_name, mesh, modes, magnitudes, hand),
        unsupported, {mesh for decision in riding for mesh in decision["meshes"]}, set(excluded_parts),
        row_cloud, symmetry_tolerance, row_correspondence,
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
                   lambda row: row_cloud(row, max_points=2**63 - 1), symmetry_tolerance, row_correspondence)
    # 2026-10-26: Rebinding a symmetric subset can strand an asymmetric latch
    # on the same mechanism. Try complete physical ownership atomically;
    # retain the original plan unless every previously supported mesh remains
    # supported and at least one fallback is resolved. All attachment,
    # controller and conflict checks above still apply to the alternative.
    if not _defer_coupled_bindings and any(
        decision["status"] == "visual-only" and decision["reason"] ==
        "Coupler controller does not have a complete, supported moving frame."
        for decision in plan.decisions
    ):
        alternative = plan_jbeam_structures(
            core, context, config_name, selected, modes, magnitudes, hand, excluded_parts,
            symmetry_tolerance, swap_sources, _defer_coupled_bindings=True)

        def supported(candidate, *, include_props=False):
            statuses = {"fixed", "existing", "rebound", "separate"}
            if include_props:
                statuses.add("prop-visual")
            return {mesh for decision in candidate.decisions
                    if decision["status"] in statuses
                    for mesh in decision["meshes"]}

        # 2026-10-29: Verified prop visuals must not replace an existing
        # physical result when choosing the alternative ownership plan.
        if (supported(plan) < supported(alternative)
                and supported(plan, include_props=True) <= supported(alternative, include_props=True)):
            plan = alternative
    if not _defer_coupled_bindings:
        from beamxp.jbeam_structure_assemblies import recover_assemblies
        recover_assemblies(core, nodes, rows, documents, repeated, plan, transform_for,
                           row_cloud, set(excluded_parts), couplers, controller_fields, blocked_meshes)
    return plan
