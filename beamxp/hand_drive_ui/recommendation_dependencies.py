"""2026-11-06: Bounded physical dependencies of reflected steering assemblies."""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from beamxp.jbeam_structure_counterparts import StationaryCounterparts
from beamxp.jbeam_structures import _rail_mechanisms, _read_graph, _validate_rails
from beamxp.recommendation_progress import cancel_check

from .recommendation_archives import mesh_archive_stamps, track_shape_reads
from .recommendation_common import mesh_center
from .recommendation_geometry import geometry_for_ids, surface_symmetric
from .recommendation_placement import _mesh_rows
from .shared import core


@dataclass(frozen=True)
class CarrierNomination:
    group: str
    meshes: frozenset[str]
    nodes: frozenset[str]
    moving: frozenset[str]


@dataclass(frozen=True)
class DependencyClosure:
    carriers: tuple[CarrierNomination, ...] = ()
    moving: frozenset[str] = frozenset()
    rails: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()


@dataclass(frozen=True)
class DependencyComponent:
    config: str
    root_part: str
    roots: frozenset[str]
    carriers: frozenset[str]
    dependents: frozenset[str]
    groups: tuple[str, ...] = ()
    nodes: frozenset[str] = frozenset()
    blockers: tuple[str, ...] = ()


def _nominate_groups(nodes, rows, root_part, counterparts, mesh_ids, *, seed_groups=()):
    """Find source carriers while stopping at proved stationary opposite mounts."""
    own = {name for name, node in nodes.items() if node.part == root_part}
    if not own or len(own) > 64 or any(not nodes[name].editable for name in own):
        return DependencyClosure(blockers=("Actuator support is missing, repeated or unresolved.",))
    groups, consumers, neighbours = defaultdict(set), defaultdict(set), defaultdict(set)
    for name, node in nodes.items():
        for group in node.groups:
            groups[group].add(name)
    for row in rows:
        if row.section == "flexbodies" and row.effective.get("mesh") in mesh_ids:
            for group in core.jbeam_group_names(row.effective.get("[group]:")):
                consumers[group].add(row.effective["mesh"])
        if row.section == "beams" and len(row.refs) == 2:
            left, right = row.refs
            neighbours[left].add(right)
            neighbours[right].add(left)
    moving, nominees, blockers = set(own), {}, set()
    rails_seen, rails = set(), []
    group_state = {}

    def stationary(name):
        # 2026-11-06: A reflected node cannot remount to an image that this
        # same closure moves away. Centreline self-images remain stationary.
        return counterparts.opposite(name, moving - {name})

    def candidate(group):
        if group in group_state:
            return group_state[group]
        members = groups[group]
        opposite = {name: stationary(name) for name in members}
        handed = frozenset(name for name, target in opposite.items() if target is None)
        stationary_members = members - handed
        # 2026-11-06: A large carrier may contain a tiny handed mounting
        # feature. Bound that feature; prove the entire stationary remainder
        # is a bijective existing support rather than flooding the chassis.
        broad = (1 <= len(handed) <= 8 and len(stationary_members) >= .9 * len(members)
                 and len({nodes[name].part for name in handed}) == 1
                 and {opposite[name] for name in stationary_members} == stationary_members)
        valid = (handed and all(nodes[name].editable for name in handed)
                 and (len(members) <= 32 or broad))
        group_state[group] = CarrierNomination(group, frozenset(consumers[group]), frozenset(members), handed) if valid else None
        return group_state[group]

    for group in seed_groups:
        if group in groups:
            item = candidate(group)
            if item is not None:
                nominees[group] = item
                moving.update(item.moving)
    transient = {}
    for _iteration in range(32):
        previous = set(moving)
        group_state.clear()
        transient = {}
        boundary = {ref for row in rows if row.section in {"beams", "hydros", "torsionHydros", "torsionbars"}
                    and moving.intersection(row.refs) for ref in row.refs if ref not in moving}
        for name, rail_rows, sliders in _rail_mechanisms(rows):
            references = {ref for row in rail_rows + sliders for ref in row.refs}
            if not references & moving or name in rails_seen:
                continue
            rails_seen.add(name)
            if not isinstance(name, str) or len(rail_rows) != 1 or not references <= nodes.keys():
                blockers.add("Named rail has missing or ambiguous source references.")
                continue
            repeated = {row.part: 1 for row in rows}
            supported, reason, _evidence = _validate_rails(nodes, rows, moving | references, repeated, ())
            if supported is None or any(not nodes[ref].editable for ref in references):
                blockers.add(reason or "Rail support is repeated or unresolved.")
                continue
            rails.append(name)
            boundary.update(references - moving)
        for name in sorted(boundary):
            if name not in nodes:
                blockers.add("Physical boundary has an unresolved node.")
                continue
            if stationary(name) is not None:
                continue
            if counterparts.opposite(name) in moving:
                transient[name] = f"Stationary image for physical mount {name} is already moving."
                continue
            choices = [group for group in nodes[name].groups if consumers[group] and candidate(group) is not None]
            if not choices:
                # 2026-11-06: Internal ungrouped tetrahedral braces belong to
                # an already selected carrier only when every external support
                # is moving or has a proved stationary image. The full planner
                # validates their exact edits through its existing recovery.
                supported = own | set().union(*(item.nodes for item in nominees.values()))
                peers = neighbours[name]
                if (not nodes[name].groups and nodes[name].editable and len(peers) >= 3
                        and nodes[name].part in {nodes[member].part for member in supported}
                        and all(peer in supported or peer in nodes and stationary(peer) is not None for peer in peers)):
                    moving.add(name)
                    continue
                transient[name] = f"No bounded carrier for physical mount {name}."
                continue
            minimum = min(len(groups[group]) for group in choices)
            smallest = [group for group in choices if len(groups[group]) == minimum]
            if len(smallest) != 1:
                transient[name] = f"Physical mount {name} has ambiguous carrier groups."
                continue
            item = candidate(smallest[0])
            nominees[item.group] = item
            moving.update(item.moving)
            group_state.clear()
        if moving == previous:
            break
    else:
        blockers.add("Physical dependency search exceeded its bounded closure.")
    blockers.update(reason for name, reason in transient.items() if name not in moving)
    return DependencyClosure(tuple(nominees[group] for group in sorted(nominees)), frozenset(moving),
                             tuple(sorted(rails)), tuple(sorted(blockers)))


def _filter_carrier_consumers(context, nodes, rows, carriers, *, required_meshes=frozenset()):
    """Compare every source vertex with its complete before/after support."""
    if not carriers and not required_meshes:
        return (), ()
    from scipy.spatial import cKDTree

    from beamxp.core.models import ResolvedMeshPosition
    from beamxp.jbeam_structure_geometry import surface_vertices
    from beamxp.jbeam_structure_visuals import effective_row_text

    groups = defaultdict(set)
    for name, node in nodes.items():
        for group in node.groups:
            groups[group].add(name)
    changed_groups = {item.group for item in carriers}
    cloud_cache = getattr(context, "_recommendation_dependency_clouds", None)
    if cloud_cache is None:
        cloud_cache = context._recommendation_dependency_clouds = {}
    accepted, blockers = set(), set()
    votes = defaultdict(list)
    for row in rows:
        mesh = row.effective.get("mesh")
        if row.section != "flexbodies" or mesh not in context.objects:
            continue
        declared = core.jbeam_group_names(row.effective.get("[group]:"))
        bound = set().union(*(groups.get(group, set()) for group in declared))
        if not changed_groups.intersection(declared) and mesh not in required_meshes:
            continue
        if not bound or any(group not in groups for group in declared):
            blockers.add(f"Carrier consumer {mesh} has unresolved support.")
            continue
        try:
            matrix = core.flexbody_row_source_matrix(effective_row_text(row.header, row.effective),
                                                    source_object=context.objects.get(mesh))
            matrix_key = tuple(tuple(float(value) for value in line) for line in matrix)
            key = mesh, matrix_key
            if key not in cloud_cache:
                placement = ResolvedMeshPosition((0., 0., 0.), (matrix_key,))
                cloud_cache[key] = np.asarray(surface_vertices(core.surface_triangles_for_resolved_placement(context, mesh, placement)), dtype=float)[:, :3]
            points = cloud_cache[key]
            if not len(points) or not np.isfinite(points).all():
                raise ValueError("Unavailable source surface")
            names = sorted(bound)
            before = np.asarray([nodes[name].position for name in names], dtype=float)
            # 2026-11-06: Existing stationary mounts are remapped only in
            # the nominated binding. Another declared group still contains
            # its original stationary node, even when the groups overlap.
            after = np.asarray(list({(-nodes[name].position[0], *nodes[name].position[1:])
                                     if group in changed_groups else nodes[name].position
                                     for group in declared for name in groups[group]}), dtype=float)
            distance = cKDTree(before).query(points)[0]
            target = cKDTree(after)
            unchanged = float(np.max(np.abs(target.query(points)[0] - distance)))
            reflected = points * (-1, 1, 1)
            mirrored = float(np.max(np.abs(target.query(reflected)[0] - distance)))
        except (ValueError, TypeError, IndexError, KeyError, OSError):
            blockers.add(f"Carrier consumer {mesh} lacks source surface support evidence.")
            continue
        # 2026-11-06: This is recover_assemblies._support's full-vertex
        # nearest-support metric and exact threshold. Shared group membership
        # alone does not move oiljugs, separate window nets or spare hardware.
        if mirrored <= 1e-6 and (unchanged > 1e-6 or mesh in required_meshes):
            votes[mesh].append(True)
        elif unchanged <= 1e-6 and mesh not in required_meshes:
            votes[mesh].append(False)
        else:
            blockers.add(f"Neither allowed pose preserves complete source support for {mesh}.")
    accepted.update(mesh for mesh, values in votes.items() if values and all(values))
    blockers.update(f"Source instances disagree about carrier consumer {mesh}." for mesh, values in votes.items() if any(values) and not all(values))
    filtered = tuple(CarrierNomination(item.group, frozenset(item.meshes & accepted), item.nodes, item.moving)
                     for item in carriers if item.meshes & accepted)
    return filtered, tuple(sorted(blockers))


def _shaft_consumers(rows, documents, moving, supported, nodes, counterparts):
    """Use the game's shaft channel and named break beam, not prop-owner names."""
    devices = {}
    for row in rows:
        if row.section != "powertrain" or row.effective.get("type") != "shaft":
            continue
        device = dict(row.effective)
        name = device.get("name")
        if not isinstance(name, str):
            continue
        # 2026-11-06: vehicle/powertrain.lua/init merges the device's named
        # section over its powertrain row. Only literal fields used by this
        # proof are accepted; unresolved channels do not establish a binding.
        named = defaultdict(list)
        for document in documents.values():
            extra = document.get(name)
            if isinstance(extra, dict):
                for field in ("electricsName", "breakTriggerBeam", "type"):
                    if field in extra:
                        named[field].append(extra[field])
                device.update(extra)
        if (device.get("type") != "shaft"
                or any(any(value != values[0] for value in values) for values in named.values())):
            continue
        channel, trigger = device.get("electricsName"), device.get("breakTriggerBeam")
        if not isinstance(channel, str) or not channel or "$" in channel:
            continue
        names = {trigger} if isinstance(trigger, str) else set(trigger) if isinstance(trigger, list) and all(isinstance(value, str) for value in trigger) else set()
        beams = [beam for beam in rows if beam.section == "beams" and beam.effective.get("name") in names]
        if (beams and any(moving.intersection(beam.refs) for beam in beams)
                and all(len(beam.refs) == 2 and all(ref in supported or ref in nodes and counterparts.opposite(ref, moving - {ref}) is not None for ref in beam.refs) for beam in beams)):
            devices[channel] = devices.get(channel, 0) + 1
    result = set()
    for row in rows:
        if row.section != "props" or devices.get(row.effective.get("func")) != 1:
            continue
        frame = [row.effective.get(key) for key in ("idRef:", "idX:", "idY:")]
        # 2026-11-06: powertrain.lua/updateGFX exports visualShaftAngle through
        # electricsName; meshs.lua/processProps consumes it as func. Every
        # fitted frame point must belong to this supported physical closure.
        if (all(isinstance(ref, str) and ref in nodes for ref in frame) and len(set(frame)) == 3
                and moving.intersection(frame)
                and all(ref in supported or counterparts.opposite(ref, moving - {ref}) is not None for ref in frame)):
            mesh = row.effective.get("mesh")
            if isinstance(mesh, str):
                result.add(mesh)
    return frozenset(result)


def _mount_companions(context, nodes, rows, carriers):
    """Find compact passive art mounted beside a genuinely moving carrier node.

    2026-11-06: meshs.lua/processFlexbodies binds broad groups, so the mesh
    need not directly bind its neighbouring mount. A shared owner alone is
    insufficient: require its bound beam anchors, a local contact patch that
    reflection removes, and exact support for the reflected complete surface.
    These are visual dependents and never seed another physical carrier.
    """
    from scipy.spatial import cKDTree

    from .recommendation_placement import _SurfaceQuery

    if not carriers:
        return frozenset()
    groups, neighbours = defaultdict(set), defaultdict(set)
    for name, node in nodes.items():
        for group in node.groups:
            groups[group].add(name)
    for row in rows:
        if row.section == "beams" and len(row.refs) == 2:
            left, right = row.refs
            neighbours[left].add(right)
            neighbours[right].add(left)
    carrier_meshes = {mesh for item in carriers for mesh in item.meshes}
    moving = set().union(*(item.moving for item in carriers))
    candidates, declared_instances = defaultdict(list), defaultdict(set)
    for row in rows:
        mesh = row.effective.get("mesh")
        if row.section != "flexbodies" or mesh not in context.objects or mesh in carrier_meshes:
            continue
        declared_instances[mesh].add(row.key)
        declared = core.jbeam_group_names(row.effective.get("[group]:"))
        if not declared or any(group not in groups for group in declared):
            continue
        bound = set().union(*(groups[group] for group in declared))
        bounds = context.preview_by_id.get(mesh, {}).get("bounds")
        if bounds is None:
            continue
        low, high = np.asarray(bounds, dtype=float)
        for item in carriers:
            for mount in item.moving:
                node = nodes[mount]
                if node.part != row.part or len(neighbours[mount] & bound) < 3:
                    continue
                # 2026-11-06: Bound the entire companion to a 150 mm mount
                # neighbourhood; a frame or remote accessory cannot follow a
                # mechanism merely because its owner and groups are shared.
                reach = np.linalg.norm(np.maximum(abs(low - node.position), abs(high - node.position)))
                if np.isfinite(reach) and reach <= .15:
                    candidates[mesh].append((row, bound, item))
    if not candidates:
        return frozenset()
    geometry = geometry_for_ids(context, set(candidates) | {host for values in candidates.values()
                                                          for _, _, item in values for host in item.meshes})
    queries, accepted = {}, set()
    for mesh, evidence in candidates.items():
        item = geometry.get(mesh)
        if item is None:
            continue
        points = np.asarray(item["triangles"], dtype=float).reshape(-1, 3)
        if not len(points) or not np.isfinite(points).all():
            continue
        reflected = points * (-1, 1, 1)
        instances = defaultdict(list)
        for row, bound, carrier in evidence:
            before = np.asarray([nodes[name].position for name in sorted(bound)])
            after = np.asarray([np.asarray(nodes[name].position) * (-1, 1, 1)
                                if name in moving else nodes[name].position for name in sorted(bound)])
            source_distance = cKDTree(before).query(points)[0]
            reflected_distance = cKDTree(after).query(reflected)[0]
            if float(np.max(abs(source_distance - reflected_distance))) > 1e-6:
                instances[row.key].append(False)
                continue
            matched = False
            for host in carrier.meshes:
                if host not in geometry:
                    continue
                if host not in queries:
                    queries[host] = _SurfaceQuery(geometry[host]["triangles"])
                distance = queries[host].distances(points)
                contact = distance <= .008
                # 2026-11-06: Use every authored face vertex against filled
                # host triangles. A nontrivial contact patch must disappear
                # when the host reflects while the companion stays still.
                if (float(np.min(distance)) <= .003 and float(np.quantile(distance, .05)) <= .008
                        and float(np.min(queries[host].distances(reflected[contact]))) > .02):
                    matched = True
                    break
            instances[row.key].append(matched)
        if (instances and instances.keys() == declared_instances[mesh]
                and all(any(votes) for votes in instances.values())):
            accepted.add(mesh)
    return frozenset(accepted)


def _source_components(context, assembly, configs, center_x):
    configs = tuple(sorted(configs))
    key = (id(assembly), id(context.part_body_index), id(context.preview_by_id), mesh_archive_stamps(context),
           configs, float(center_x))
    cached = getattr(context, "_recommendation_dependency_components", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    with track_shape_reads() as failures:
        result = _build_components(context, assembly, configs)
    if not failures:
        context._recommendation_dependency_components = key, result
    return result


def _build_components(context, assembly, configs):
    expected_roots = set().union(*assembly.mechanical_steering_sources.values()) if assembly.mechanical_steering_sources else set()

    @lru_cache(maxsize=4)
    def graph_for(config):
        try:
            selected = core.selected_parts_for_config(context, config)
            positions = core.selected_node_positions_for_config(context, config)
            nodes, rows, documents, repeated, unreadable = _read_graph(core, context, selected, positions)
        except (KeyError, ValueError, TypeError, OSError):
            return None
        if unreadable:
            return None
        # 2026-11-06: Plain Mirror exports x -> -x, independent of the
        # recommender's estimated visual centre. All physical proofs use that
        # exact exported plane; shifted existing Mirrors cannot seed this pass.
        roots = {row.part for row in rows if row.section in {"hydros", "torsionHydros"}
                 and row.effective.get("inputSource", "steering") in {"steering", "steering_input"}}
        roots = {root for root in roots & expected_roots if repeated[root] == 1}
        if roots:
            counterparts = StationaryCounterparts(nodes, rows, excluded_parts={part for part, count in repeated.items() if count != 1}, transform=(-1., 0.))
            return nodes, rows, documents, counterparts, roots

    completed = {}
    check = cancel_check(context)
    required = defaultdict(set)
    result = []
    # 2026-11-06: Recommendations are global mesh settings. A carrier needed
    # by one trim must receive the same source proof in every fitted trim;
    # seed its actual bound groups there and repeat until dependencies settle.
    # This does not copy saved answers or follow the powertrain parent tree.
    for _iteration in range(16):
        result = []
        discovered = {mesh: set(groups) for mesh, groups in required.items()}
        for config in configs:
            check()
            forced = {mesh: frozenset(groups) for mesh, groups in required.items() if config in assembly.configs(mesh)}
            # 2026-12-01: A new global binding only changes fits that contain
            # that consumer. Keep their per-root decisions, not a whole JBeam
            # graph for every trim while waiting for the next consensus pass.
            previous = completed.get(config)
            if previous is not None and previous[0] == forced:
                result.extend(previous[1])
                continue
            graph = graph_for(config)
            if graph is None:
                completed[config] = forced, ()
                continue
            nodes, rows, documents, counterparts, roots = graph
            start = len(result)
            seed_groups = {group for row in rows if row.section == "flexbodies" and row.effective.get("mesh") in forced
                           for group in core.jbeam_group_names(row.effective.get("[group]:"))
                           if group in forced[row.effective["mesh"]]} if forced else set()
            source_groups = defaultdict(set)
            if seed_groups:
                for name, node in nodes.items():
                    for group in node.groups:
                        source_groups[group].add(name)
            for root in sorted(roots):
                root_meshes = frozenset(mesh for mesh in assembly.mechanical_steering_meshes
                                        if root in assembly.mechanical_steering_sources.get(mesh, ())
                                        and config in assembly.configs(mesh))
                closure = _nominate_groups(nodes, rows, root, counterparts, context.objects, seed_groups=seed_groups)
                candidates = list(closure.carriers)
                nominated_groups = {item.group for item in candidates}
                for group in seed_groups - nominated_groups:
                    members = source_groups.get(group, set())
                    mapping = {name: counterparts.opposite(name) for name in members}
                    # 2026-11-06: A globally required mesh can also have a
                    # completely stationary support in another fitment. Keep
                    # that fitting only after a complete bijective source proof
                    # and the full reflected-vertex check below.
                    if members and None not in mapping.values() and set(mapping.values()) == members:
                        meshes = {row.effective.get("mesh") for row in rows if row.section == "flexbodies"
                                  and row.effective.get("mesh") in forced
                                  and group in core.jbeam_group_names(row.effective.get("[group]:"))}
                        candidates.append(CarrierNomination(group, frozenset(meshes), frozenset(members), frozenset()))
                filtered, visual_blockers = _filter_carrier_consumers(context, nodes, rows, candidates, required_meshes=forced)
                carriers = frozenset(mesh for item in filtered for mesh in item.meshes)
                supported = set(closure.moving).union(*(item.nodes for item in candidates))
                dependents = (_shaft_consumers(rows, documents, closure.moving, supported, nodes, counterparts)
                              | _mount_companions(context, nodes, rows, filtered))
                blockers = tuple(sorted(set(closure.blockers) | set(visual_blockers)))
                if forced.keys() - carriers:
                    blockers += ("Shared carrier lacks complete support in this fitted configuration.",)
                result.append(DependencyComponent(config, root, root_meshes, carriers, dependents,
                                                   tuple(item.group for item in filtered), closure.moving, blockers))
                # 2026-11-06: A source candidate may have an unresolved adjacent assembly.
                # Shared-fitment expansion can resolve that boundary, but no
                # component is emitted until the final blockers are empty.
                for item in filtered:
                    for mesh in item.meshes:
                        discovered.setdefault(mesh, set()).add(item.group)
            completed[config] = forced, tuple(result[start:])
        if discovered == required:
            break
        required = defaultdict(set, discovered)
    else:
        result = []
    return tuple(result)


def _below_station(context, assembly, mesh, wheel, pedal_heights):
    at = mesh_center(context, mesh)
    bounds = context.preview_by_id.get(mesh, {}).get("bounds")
    configs = assembly.configs(mesh)
    return (at is not None and bounds is not None and configs
            and float(bounds[1][2]) < wheel[2] - .15
            and all(pedal_heights[config] and at[2] < min(pedal_heights[config]) - .05 for config in configs))


def refine_mechanical_dependencies(context, available, recommendations, assembly, reference, center_x, *, target_ids=None):
    """Offer only complete source-supported components shared by all fitments."""
    wheel = mesh_center(context, reference) if reference else None
    available = frozenset(available)
    targets = available if target_ids is None else available & frozenset(target_ids)
    if wheel is None or not targets or not assembly.mechanical_steering_meshes:
        return
    pedal_heights = defaultdict(list)
    for mesh in available:
        at = mesh_center(context, mesh)
        if at is None:
            continue
        for fact in assembly.declarations_by_mesh.get(mesh, ()):
            if fact.func in {"brake", "throttle", "clutch"}:
                for config in fact.configs:
                    pedal_heights[config].append(at[2])
    eligible = {mesh for mesh in assembly.mechanical_steering_meshes & available
                if _below_station(context, assembly, mesh, wheel, pedal_heights)}
    if not eligible:
        return
    if target_ids is not None:
        target_facts = [fact for mesh in targets for fact in assembly.declarations_by_mesh.get(mesh, ())]
        if not target_facts:
            return
        # 2026-11-06: Optional cargo and unrelated cabin widgets must not
        # reparse a complete physical graph. Shared support ownership or an
        # actual powertrain declaration provides a conservative source lead.
        support_owners = {owner for mesh in eligible for fact in assembly.declarations_by_mesh.get(mesh, ())
                          for config in fact.configs for node in fact.nodes
                          for owner, _groups in [assembly.nodes_by_config.get(config, {}).get(node, ("", ())) ] if owner}
        related = bool(targets & eligible) or any(
            fact.part in support_owners or any(
                assembly.nodes_by_config.get(config, {}).get(node, ("", ()))[0] in support_owners
                for config in fact.configs for node in fact.nodes)
            or '"powertrain"' in context.part_body_index.get(fact.part, ("", ""))[0]
            or fact.section == "props" and fact.func not in {"", "steering", "brake", "throttle", "clutch"}
            for fact in target_facts)
        if not related:
            return
    configs = frozenset(config for mesh in eligible for config in assembly.configs(mesh))
    components = _source_components(context, assembly, configs, center_x)
    old = _mesh_rows(recommendations)
    votes, requirements = defaultdict(set), defaultdict(set)
    proofs = defaultdict(list)
    geometry = geometry_for_ids(context, {mesh for component in components for mesh in component.roots | component.carriers | component.dependents})
    for component in components:
        roots = component.roots & eligible
        members = roots | component.carriers | component.dependents
        if (component.blockers or not roots or not component.carriers or not members <= available
                or not members & targets or not members <= geometry.keys()
                or any(mesh in context.variant_dependent_meshes for mesh in members)
                or any(fact.repeated_owner or fact.unresolved or fact.placed
                       for mesh in members for fact in assembly.declarations_by_mesh.get(mesh, ())
                       if component.config in fact.configs)):
            continue
        if any(mesh in old and (old[mesh].get("kind") != "single" or old[mesh].get("mode") != core.MODE_MIRROR
                or any(not math.isfinite(float(old[mesh].get(axis) or 0)) or float(old[mesh].get(axis) or 0) != 0
                       for axis in ("offset", "offsetY", "offsetZ"))) for mesh in members):
            continue
        # 2026-11-06: Symmetry suppresses an isolated actuator. A connected
        # carrier's real surface asymmetry can instead justify moving that
        # complete mechanism; dependent shafts are not rejected independently.
        triangles = np.concatenate([geometry[mesh]["triangles"] for mesh in sorted(roots | component.carriers)])
        if surface_symmetric(triangles, 0.) is not False:
            continue
        for mesh in members:
            votes[mesh].add(component.config)
            requirements[mesh].update(members)
            proofs[mesh].append(component)
    accepted = {mesh for mesh, configs in votes.items() if configs == set(assembly.configs(mesh))}
    while True:
        rejected = {mesh for mesh in accepted if not requirements[mesh] <= accepted}
        if not rejected:
            break
        accepted.difference_update(rejected)
    for mesh in sorted(accepted & targets):
        if mesh in old:
            continue
        seeds = sorted(requirements[mesh])
        recommendations.append({"kind": "single", "object_id": mesh, "source_id": "", "mode": core.MODE_MIRROR,
                                "confidence": "high", "equivalent": False, "pair_kind": "",
                                "reason": "source mechanical dependency follows its asymmetric steering carrier",
                                "evidence": {"kind": "mechanical dependencies", "seeds": seeds,
                                             "configs": sorted(votes[mesh]),
                                             "parts": sorted({part.root_part for part in proofs[mesh]}),
                                             "groups": sorted({group for part in proofs[mesh] for group in part.groups})}})
