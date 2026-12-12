"""2026-11-14: Read-only node/beam proposals, separate from accepted build edits."""

from collections import OrderedDict, defaultdict
from dataclasses import dataclass, replace
from functools import cached_property
from types import SimpleNamespace

import numpy as np

UNCHANGED = (.42, .51, .58)
ACCEPTED = (.28, .82, .60)
PROPOSED = (.95, .72, .25)
REJECTED = (1.0, .16, .16)
BEAM_COLOR = (.24, .29, .32)


@dataclass
class StructurePreview:
    source: dict
    accepted: dict
    beams: list
    accepted_beams: list
    bindings: dict
    proposals: list
    notes: tuple = ()
    inspected_meshes: set | None = None
    local_nodes: dict | None = None
    accepted_nodes: dict | None = None
    proposal_nodes: list | None = None
    outcomes: dict | None = None
    display_nodes: dict | None = None
    original_display_nodes: dict | None = None
    converted_bindings: dict | None = None
    physical_display_nodes: dict | None = None
    physical_positions: dict | None = None
    physical_beams: list | None = None

    def drawing(self, selection=(), original=False, visible=None, *, show_proposals=False):
        meshes = set(self.bindings) if self.inspected_meshes is None else set(self.inspected_meshes)
        if selection:
            meshes &= set(selection)
        if visible is not None:
            meshes &= set(visible)
        key = frozenset(meshes), bool(original), bool(show_proposals)
        cache = self.__dict__.setdefault('_drawings', OrderedDict())
        if key not in cache:
            cache[key] = self._drawing(meshes, original, show_proposals)
            while len(cache) > 8:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key]

    @cached_property
    def _beam_neighbours(self):
        result = []
        for beams in (self.beams, self.accepted_beams, self.physical_beams):
            if beams is None:
                continue
            if result and beams is self.beams:
                result.append(result[0])
                continue
            neighbours = defaultdict(set)
            for a, b in beams:
                neighbours[a].add(b)
                neighbours[b].add(a)
            result.append(dict(neighbours))
        return result

    def _drawing(self, meshes, original, show_proposals):
        local = self.bindings if self.local_nodes is None else self.local_nodes
        accepted_scope = local if self.accepted_nodes is None else self.accepted_nodes
        display_scope = self.original_display_nodes if original else self.display_nodes
        if display_scope is not None:
            accepted_scope = display_scope
        physical_scope = self.original_display_nodes if original else self.physical_display_nodes
        if physical_scope is None:
            physical_scope = self.bindings if original or self.converted_bindings is None else self.converted_bindings
            if display_scope is not None:
                physical_scope = display_scope
        positions = self.accepted if show_proposals or self.physical_positions is None else self.physical_positions
        beam_index = 0 if original else 1 if show_proposals or self.physical_beams is None else 2
        layers = []
        moving = defaultdict(set)
        destinations = defaultdict(set)
        for index, proposal in enumerate(self.proposals):
            for mesh in meshes.intersection(proposal['meshes']):
                scope = local if self.proposal_nodes is None else self.proposal_nodes[index]
                if display_scope is not None:
                    scope = display_scope
                names = set(scope.get(mesh, ())) & proposal['targets'].keys()
                if not names:
                    continue
                moving[mesh].update(names)
                evidence = names if self.proposal_nodes is None else names & self.proposal_nodes[index].get(mesh, set())
                if (self.outcomes or {}).get(mesh, {}).get('status') == 'flex-visual':
                    evidence = set()
                layers.append((mesh, names, proposal, evidence))
                for name in names:
                    destinations[name].add(tuple(proposal['targets'][name]))
        points, lines, reasons = {}, set(), defaultdict(set)
        proposal_messages = defaultdict(set)

        def add_layer(names, positions, neighbours, proposal=None, evidence=()):
            names = names & positions.keys()
            for name in sorted(names):
                position = tuple(self.source[name] if original else positions[name])
                moved = tuple(positions[name]) != self.source[name]
                proposed = proposal is not None and name in proposal['targets']
                messages = set()
                # 2026-11-14: A rejected assembly can depend on remote or
                # stationary nodes. Only the local, actually transformed
                # endpoint is a red marker; never spread red through a beam.
                attempted_move = proposed and tuple(proposal['targets'][name]) != self.source[name]
                if attempted_move and name in proposal['nodes'] and name in evidence:
                    messages.add(proposal['reason'])
                    if len(destinations[name]) > 1:
                        messages.add('Selected transforms propose different positions for this shared node.')
                color = PROPOSED if show_proposals and attempted_move else ACCEPTED if moved else UNCHANGED
                key = name, position
                if proposed:
                    proposal_messages[key].add(proposal['reason'])
                previous = points.get(key)
                if previous:
                    messages.update(previous[1])
                points[key] = (REJECTED if messages else color, messages)
                if messages:
                    reasons[name].update(messages)
            # 2026-11-15: Inspect only incident beams. Scanning the entire
            # vehicle once per displayed mesh stalled Tk's overlay refresh.
            for a in names:
                for b in neighbours.get(a, ()):
                    if b not in names or a > b:
                        continue
                    pa = tuple(self.source[a] if original else positions[a])
                    pb = tuple(self.source[b] if original else positions[b])
                    lines.add(tuple(sorted((pa, pb))))

        for mesh in sorted(meshes):
            names = (set(accepted_scope.get(mesh, ())) - moving[mesh] if show_proposals
                     else set(physical_scope.get(mesh, ())))
            add_layer(names, positions, self._beam_neighbours[beam_index])
        for mesh, names, proposal, evidence in layers:
            if not show_proposals:
                # 2026-12-02: A rejected mesh move can cover a whole parent cage.
                # Mark its evidence at the emitted node and keep the emitted beams.
                add_layer(names.intersection(physical_scope.get(mesh, ())), positions, {}, proposal, evidence)
                continue
            # 2026-11-16: Keep beams to stationary members of the same binding.
            # Surface proximity controls rejection markers, not cage coverage.
            names |= set(accepted_scope.get(mesh, ())) - moving[mesh]
            targets = {n: proposal['targets'].get(n, self.accepted[n]) for n in names}
            add_layer(names, targets, self._beam_neighbours[0], proposal, evidence)
        point_rows = [(position, color, name, ' '.join(sorted(messages)))
                      for (name, position), (color, messages) in points.items()]
        point_rows.sort(key=lambda item: (bool(item[3]), item[2], item[0]))
        vertex_rows = [(*point, *BEAM_COLOR) for ends in sorted(lines) for point in ends]
        details = []
        for position, color, name, message in point_rows:
            if not message:
                rejected = proposal_messages.get((name, position))
                message = ('Proposed only; correction rejected: ' + ' '.join(sorted(rejected)) if rejected else
                           'Accepted physical movement.' if color == ACCEPTED else
                           "No local rejection recorded; check the selected mesh's result.")
            details.append(message)
        return {
            'points': np.asarray([(*p, *c) for p, c, _, _ in point_rows], dtype=np.float32).reshape(-1, 6),
            'lines': np.asarray(vertex_rows, dtype=np.float32).reshape(-1, 6),
            'names': [name for _, _, name, _ in point_rows],
            'point_reasons': [message for _, _, _, message in point_rows],
            'point_details': details,
            'reasons': {n: ' '.join(sorted(messages)) for n, messages in reasons.items()},
            'unlocated': sum(not p['nodes'] for p in self.proposals if meshes.intersection(p['meshes'])),
        }


def _with_pipe_plan(core, nodes, rows, plan, exhaust_plan):
    from copy import deepcopy

    from beamxp.exhaust.pipes import merge, plans
    from beamxp.jbeam_preview_bindings import mesh_names
    from beamxp.jbeam_structure_bindings import groups_for

    if exhaust_plan is None:
        return plan, set()
    # 2026-11-17: generation.write_generated_jbeam_and_configs applies the
    # exhaust edits after the ordinary structure edits. Compose that same final
    # state for display without changing either cached physical plan.
    combined = deepcopy(plan)
    merge(combined, exhaust_plan.structure)
    corrected = {pipe.mesh for pipe in plans(exhaust_plan)}
    positions = exhaust_plan.structure.positions
    owners = {nodes[name].part for name in positions if name in nodes}
    groups = groups_for(nodes)
    coverage = defaultdict(list)
    for row in rows:
        if row.section != 'flexbodies':
            continue
        bound = {name for group in core.jbeam_group_names(row.effective.get('[group]:'))
                 for name in groups.get(group, ())}
        # 2026-11-17: The legacy exhaust planner also corrects downstream
        # assemblies. Attribute their result only to fully covered bindings;
        # touching an attachment row does not verify its entire owning part.
        covered = row.part in owners and bool(bound) and bound <= positions.keys()
        for mesh in mesh_names(core, row.effective.get('mesh')):
            coverage[mesh].append(covered)
    corrected.update(mesh for mesh, instances in coverage.items() if all(instances))
    combined.decisions.append({'status': 'fixed', 'meshes': sorted(corrected),
                               'reason': 'Final JBeam correction from pipe rerouting.'})
    return combined, corrected


def _beam_ends(row, edits, source):
    if edits:
        refs = tuple(edits.get(i, row.effective[key]) for i, key in enumerate(row.header)
                     if key.split(':', 1)[0] in {'id1', 'id2'})
        if len(refs) == 2 and all(n in source for n in refs):
            return refs
    return tuple(row.refs)


def from_plan(core, nodes, rows, plan, attempts, *, notes=(), modes=None, exhaust_plan=None, apply_structure=True):
    from beamxp.jbeam_structure_assessment import visual_only_meshes
    from beamxp.jbeam_structure_bindings import groups_for

    plan, pipe_meshes = _with_pipe_plan(core, nodes, rows, plan, exhaust_plan)
    if exhaust_plan is not None:
        notes = (*notes, 'Showing final rerouted-pipe JBeam corrections, including connected parts.')
    source = {n: tuple(node.position) for n, node in nodes.items()}
    groups = groups_for(nodes)
    bindings = defaultdict(set)
    beams, accepted_beams = [], []
    # 2026-12-02: The diagnostic planner can run with physical fixes disabled.
    # An independently applied pipe correction still contributes its own edits.
    pipe_only = not apply_structure and exhaust_plan is not None
    physical_beams = [] if pipe_only else None
    for row in rows:
        mesh = row.effective.get('mesh')
        if row.section == 'flexbodies' and isinstance(mesh, str):
            bindings[mesh].update(n for g in core.jbeam_group_names(row.effective.get('[group]:')) for n in groups.get(g, ()))
        elif row.section == 'props' and isinstance(mesh, str):
            bindings[mesh].update(n for n in row.refs if n in source)
        if row.section in {'beams', 'hydros'} and len(row.refs) == 2 and all(n in source for n in row.refs):
            beams.append(tuple(row.refs))
            accepted_beams.append(_beam_ends(row, plan.edits.get(row.key), source))
            if pipe_only:
                physical_beams.append(_beam_ends(row, exhaust_plan.structure.edits.get(row.key), source))
    unresolved = visual_only_meshes(plan)
    unresolved -= {mesh for mesh, evidence in getattr(plan, 'visual_support', {}).items()
                   if evidence['basis'] == 'accepted'}
    supported_proposals = {mesh: evidence['proposalIndex'] for mesh, evidence in getattr(plan, 'visual_support', {}).items()
                           if evidence['basis'] == 'proposed' and mesh not in pipe_meshes}
    proposals, covered, seen = [], set(), {}
    # 2026-11-14: Prefer the complete failed assembly over the earlier small
    # attempts it supersedes. Separate conflicting mesh requests remain visible.
    ordered = sorted(enumerate(attempts), key=lambda item: (len(item[1]['targets']), item[0]), reverse=True)
    for index, attempt in ordered:
        targets = {n: tuple(p) for n, p in attempt['targets'].items() if n in source}
        meshes = (set(attempt['meshes']) if attempt['meshes'] else
                  {m for m, bound in bindings.items() if bound.intersection(targets)}) & unresolved
        # 2026-11-17: Show the actual proposal that passed visual proximity;
        # its dependent flexbody must not inherit its own superseded attempt.
        meshes -= supported_proposals.keys()
        meshes.update(mesh for mesh, candidate in supported_proposals.items() if candidate == index)
        meshes -= covered
        if not meshes or not targets:
            continue
        key = tuple(sorted(targets.items()))
        covered.update(meshes)
        if key in seen:
            proposal = seen[key]
            proposal['meshes'] = sorted(set(proposal['meshes']) | meshes)
            proposal['nodes'] = sorted(set(proposal['nodes']) | (set(attempt['nodes']) & source.keys()))
            proposal['rows'] = list(dict.fromkeys(tuple(row) for row in [*proposal['rows'], *attempt['rows']]))
            if attempt['reason'] not in proposal['reason']:
                proposal['reason'] += ' ' + attempt['reason']
            continue
        proposals.append({**attempt, 'targets': targets, 'meshes': sorted(meshes),
                          'nodes': sorted(set(attempt['nodes']) & source.keys())})
        seen[key] = proposals[-1]
    # 2026-11-14: An ambiguous replacement has no unique proposed positions.
    # Keep its reason explicit instead of inventing a transform or culprit.
    missing = unresolved - covered
    if missing:
        notes = (*notes, f'{len(missing)} mesh(es) have no unique physical proposal.')
    unlocated = sum(not p['nodes'] for p in proposals)
    if unlocated:
        notes = (*notes, f'{unlocated} rejection(s) have no precise node location.')
    inspected = ({mesh for mesh, mode in modes.items() if mode != core.MODE_SKIP} if modes is not None else
                 {mesh for mesh, names in bindings.items() if names & plan.positions.keys()}
                 | {mesh for p in proposals for mesh in p['meshes']})
    inspected |= pipe_meshes
    from beamxp.jbeam_preview_bindings import describe
    from beamxp.jbeam_preview_status import outcomes_for

    outcomes = outcomes_for(plan, proposals)
    converted_bindings = {}
    support, declared = describe(core, nodes, rows, plan, converted_bindings=converted_bindings)
    for mesh, result in support.items():
        outcomes.setdefault(mesh, result)
    for mesh, names in declared.items():
        bindings[mesh].update(names)
    physical_positions = None
    if not apply_structure:
        physical_positions = source
        if pipe_only:
            physical_positions = {**source, **{n: tuple(p) for n, p in exhaust_plan.structure.positions.items()}}
            converted_bindings = {}
            describe(core, nodes, rows, exhaust_plan.structure, converted_bindings=converted_bindings)
        else:
            physical_beams = beams
            converted_bindings = dict(bindings)
    return StructurePreview(source, {**source, **{n: tuple(p) for n, p in plan.positions.items()}},
                            beams, accepted_beams, dict(bindings), proposals, tuple(notes), inspected_meshes=inspected,
                            outcomes=outcomes, converted_bindings=converted_bindings if not plan.graph_errors else None,
                            physical_positions=physical_positions, physical_beams=physical_beams)


def prepare(core, context, conversion, config, check=lambda: None, *, scene=None):
    from beamxp.instance_transforms import project
    from beamxp.jbeam_preparation import (
        _key,
        prepare_config_structure,
        prepare_structure_plan,
    )
    from beamxp.prepared_build import identity, prepare_inputs
    from beamxp.prepared_support import prepare_support
    from beamxp.source_structure_cache import source_graph_for_selection

    check()
    context, conversion = project(core, context, conversion, check)
    inputs, _ = prepare_inputs(core, context, conversion, check)
    output = None
    exhaust_plan = None

    def planner(core, context, config, selected, modes, magnitudes, hand, excluded, tolerance, swaps, **kwargs):
        nonlocal output
        from beamxp.exhaust.pipes import plans

        seat_candidates = kwargs.get('seat_candidates', ())
        key, _ = _key(core, context, config, selected, modes, magnitudes, hand, excluded, tolerance, swaps,
                      seat_candidates=seat_candidates)
        # 2026-11-17: Older persisted pipe plans omit newer reporting fields.
        # Fingerprint their stored state without requiring today's dataclass
        # schema; the completed physical edits remain valid and reusable.
        pipe_key = (identity((vars(exhaust_plan.structure), [(pipe.mesh, pipe.owner) for pipe in plans(exhaust_plan)]))
                    if exhaust_plan is not None else None)
        apply_structure = enabled and preparation_error is None
        key = key, tuple(getattr(inputs, 'structural_fallbacks', ())), pipe_key, apply_structure
        cache = getattr(context, '_jbeam_preview_cache', {})
        if key in cache:
            output = cache[key]
            return SimpleNamespace(plan=None)
        check()
        positions = core.selected_node_positions_for_config(context, config)
        nodes, rows, _, _, errors = source_graph_for_selection(core, context, selected, positions)
        prepared = prepare_structure_plan(core, context, config, selected, modes, magnitudes, hand, excluded, tolerance, swaps,
                                          seat_candidates=seat_candidates, cancel_check=check, capture_attempts=True)
        plan, attempts = prepared.plan, prepared.plan.fallback_attempts
        check()
        notes = []
        fallbacks = getattr(inputs, 'structural_fallbacks', ())
        if fallbacks:
            notes.append(f'Swap Mesh fell back to Mirror for {len(fallbacks)} mesh(es).')
        if errors:
            notes.append('Some selected JBeam parts could not be resolved.')
        if set(excluded) - (exhaust_plan.structure.required_parts if exhaust_plan is not None else set()):
            notes.append('Separately managed parts retain their source nodes in this diagnostic view.')
        output = from_plan(core, nodes, rows, plan, attempts, notes=notes, modes=modes,
                           exhaust_plan=exhaust_plan, apply_structure=apply_structure)
        cache[key] = output
        while len(cache) > 4:
            cache.pop(next(iter(cache)))
        context._jbeam_preview_cache = cache
        return SimpleNamespace(plan=plan)

    enabled = core.jbeam_fixes_enabled(conversion)
    diagnostic_recipe = conversion if enabled else {**conversion, 'fixJbeamStructures': True}
    preparation_error = None
    try:
        authored, exhaust_plan, seats = prepare_support(core, context, conversion, config, inputs=inputs, check=check)
        prepared = prepare_config_structure(core, context, diagnostic_recipe, config, inputs=inputs,
                                            authored_parts=authored, exhaust_plan=exhaust_plan, seat_bodies=seats,
                                            cancel_check=check, planner=planner)
    except ValueError as error:
        from copy import copy

        from beamxp.exhaust.settings import normalized, selected_meshes
        if not normalized(conversion.get('exhaustReroute'))['enabled']:
            raise
        check()
        preparation_error = str(error)
        exhaust_plan = None
        # 2026-11-15: A failed optional route must not hide the structure
        # needed to diagnose it. Reuse its whole-pipe support proposal without
        # preparing/exporting a route or publishing it as a completed pipe.
        inputs = copy(inputs)
        inputs.object_modes = {**inputs.object_modes, **{
            mesh: core.MODE_MIRROR for mesh in selected_meshes(conversion.get('exhaustReroute'))}}
        output = None
        prepared = prepare_config_structure(core, context, diagnostic_recipe, config, inputs=inputs,
                                            exhaust_plan=None, cancel_check=check, planner=planner)
    if output is None and prepared is not None:
        selected = core.selected_parts_for_config(context, config)
        positions = core.selected_node_positions_for_config(context, config)
        nodes, rows, *_ = source_graph_for_selection(core, context, selected, positions)
        modes = dict(inputs.object_modes)
        from beamxp.exhaust.settings import selected_meshes
        modes.update({mesh: core.MODE_MIRROR for mesh in selected_meshes(conversion.get('exhaustReroute'))})
        output = from_plan(core, nodes, rows, prepared.plan, getattr(prepared.plan, 'fallback_attempts', ()),
                           modes=modes, exhaust_plan=exhaust_plan, apply_structure=enabled and preparation_error is None)
    check()
    if preparation_error is not None and output is not None:
        output = replace(output, notes=('Pipe correction failed. ' + preparation_error, *output.notes))
    if not enabled and output is not None:
        output = replace(output, notes=('JBeam structure fixes are disabled.', *output.notes))
    if output is not None and scene is not None:
        from beamxp.jbeam_preview_scope import scope_to_scene
        output = scope_to_scene(output, scene, check)
    return output
