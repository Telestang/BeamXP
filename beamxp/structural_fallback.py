"""2026-11-14: Retry blocked Swap Mesh attachments as complete reflections."""

import math
from itertools import combinations


def with_modes(conversion, meshes, mirror_mode):
    result = dict(conversion)
    result['parts'] = dict(conversion.get('parts', {}))
    for mesh in meshes:
        result['parts'][mesh] = {**result['parts'].get(mesh, {}), 'mode': mirror_mode}
    return result


def _retains_outcomes(before, after, plan):
    if after <= before:
        return True
    if len(after) >= len(before):
        return False
    local, rejected = set(), set()
    for decision in plan.decisions:
        if decision['status'] != 'visual-only':
            continue
        meshes = set(decision['meshes'])
        if decision.get('physicalAssemblyCorrected') and meshes <= decision.get('meshSupport', {}).keys():
            local.update(meshes)
        else:
            rejected.update(meshes)
    return after - before <= local - rejected


def _has_mirrored_attachment(core, context, inputs, check):
    from beamxp.jbeam_structure_bindings import groups_for
    from beamxp.jbeam_structures import PHYSICAL_SECTIONS
    from beamxp.source_structure_cache import source_graph_for_config

    for config in sorted(inputs.generated_variant_targets):
        check()
        _, (nodes, rows, *_rest) = source_graph_for_config(core, context, config)
        groups = groups_for(nodes)
        bound = {core.MODE_MIRROR: set(), core.MODE_MIRROR_STRUCTURAL: set()}
        for row in rows:
            mode = inputs.object_modes.get(row.effective.get('mesh'))
            if mode not in bound or row.section not in {'flexbodies', 'props'}:
                continue
            refs = set(row.refs) if row.section == 'props' else set().union(
                *(groups.get(g, set()) for g in core.jbeam_group_names(row.effective.get('[group]:'))))
            bound[mode].update(refs)
        if any(bound[core.MODE_MIRROR].intersection(row.refs)
               and bound[core.MODE_MIRROR_STRUCTURAL].intersection(row.refs)
               for row in rows if row.section in PHYSICAL_SECTIONS):
            return True
    return False


def _assess(core, context, conversion, inputs, check):
    from beamxp.jbeam_preparation import (
        prepare_config_structure,
        prepare_structure_plan,
    )
    from beamxp.jbeam_structure_assessment import visual_only_meshes
    from beamxp.source_structure_cache import source_graph_for_config

    plans, blocked, details = {}, set(), {}
    for config in sorted(inputs.generated_variant_targets):
        check()
        attempts = []
        restrictions = {}

        def planner(*args, attempts=attempts, restrictions=restrictions, **kwargs):
            restrictions['excluded'] = args[7]
            prepared = prepare_structure_plan(*args, capture_attempts=True, **kwargs)
            attempts.extend(prepared.plan.fallback_attempts)
            return prepared

        prepared = prepare_config_structure(core, context, conversion, config, inputs=inputs,
                                            cancel_check=check, planner=planner)
        plan = prepared.plan
        if hasattr(plan, 'pipe_excluded_parts') and not restrictions:
            # 2026-11-15: Pipe preparation already completed this baseline;
            # retain its rejection evidence for ordinary Swap Mesh fallbacks.
            restrictions['excluded'] = plan.pipe_excluded_parts
            attempts.extend(getattr(plan, 'fallback_attempts', ()))
        plans[config] = plan
        details[config] = attempts, restrictions
        unresolved = visual_only_meshes(plan)
        if not unresolved:
            continue
        _, (nodes, rows, *_rest) = source_graph_for_config(core, context, config)
        owners = {nodes[n].part for attempt in attempts
                  if set(attempt['meshes']) & unresolved
                  for n in attempt['nodes'] if n in nodes and n not in attempt['targets']}
        # 2026-11-14: Attachment evidence names the actual owning part. Include
        # its Swap Mesh rows together, then their explicitly selected twins;
        # neither mesh names nor spatial proximity establish this dependency.
        blocked.update(row.effective.get('mesh') for row in rows
                       if row.part in owners and row.section in {'flexbodies', 'props'})
    return plans, blocked, details


def _locally_supported(core, context, config, meshes, attempts, restrictions):
    from beamxp import jbeam_structures as structures
    from beamxp.jbeam_structure_visuals import supported_structure_visual_frame
    from beamxp.source_structure_cache import source_graph_for_config

    _, (nodes, rows, documents, repeated, errors) = source_graph_for_config(core, context, config)
    if errors:
        return False
    owners = {row.part for row in rows if row.section in {'flexbodies', 'props'}
              and row.effective.get('mesh') in meshes}
    if not owners:
        return True
    if owners & set(restrictions['excluded']) or any(repeated[part] != 1 for part in owners):
        return False
    before = {n: node.position for n, node in nodes.items()}
    for attempt in sorted(attempts, key=lambda item: len(item['targets']), reverse=True):
        targets = attempt['targets']
        names = {n for n in targets if n in nodes and nodes[n].part in owners}
        if {nodes[n].part for n in names} != owners or names & set(attempt['nodes']):
            continue
        offsets = {round(targets[n][0] + nodes[n].position[0], 8) for n in names}
        if len(offsets) != 1:
            continue
        after = {**before, **targets}
        touched = [row for row in rows if names.intersection(row.refs)]
        physical = [row for row in touched if row.section in structures.PHYSICAL_SECTIONS]
        references = {n for row in physical for n in row.refs}
        if any(n not in before or not all(math.isfinite(v) for v in (*before[n], *after[n])) for n in references):
            continue
        # 2026-11-14: This proves the fallback's placement on a proposed
        # carrier, not permission to emit physical edits. Keep every local
        # constraint length and frame intact, including connected rail points;
        # the ordinary full planner still validates damage groups, ownership,
        # attachments and all other mechanisms before moving any actual nodes.
        if not physical or any(
                a not in before or b not in before
                or abs(math.dist(before[a], before[b]) - math.dist(after[a], after[b])) > 1e-7
                for row in physical for a, b in combinations(row.refs, 2)):
            continue
        if any(not supported_structure_visual_frame(core, row.section, row.header, row.effective, before, after)
               for row in touched if row.section in structures.FRAME_SECTIONS):
            continue
        rails = [{n for row in links + sliders for n in row.refs}
                 for _, links, sliders in structures._rail_mechanisms(rows)]
        if any(not refs <= before.keys() or any(
                abs(math.dist(before[a], before[b]) - math.dist(after[a], after[b])) > 1e-7
                for a, b in combinations(refs, 2)) for refs in rails if refs & names):
            continue
        known = (structures.PHYSICAL_SECTIONS | structures.FRAME_SECTIONS | structures.VISUAL_SECTIONS
                 | structures.RAIL_SECTIONS | {'nodes', 'soundscape'})
        if any(names.intersection(structures._strings(value)) for doc in documents.values()
               for section, value in doc.items() if section not in known):
            continue
        if all(nodes[n].editable and nodes[n].position[1:] == tuple(targets[n][1:]) for n in names):
            return True
    return False


def resolve(core, context, conversion, inputs, make_inputs, check):
    from beamxp.jbeam_structure_assessment import visual_only_meshes

    swaps = {mesh for mesh, mode in inputs.object_modes.items() if mode == core.MODE_MIRROR_STRUCTURAL}
    if (not swaps or not core.jbeam_fixes_enabled(conversion) or not inputs.generated_variant_targets
            or core.MODE_MIRROR not in core.active_part_modes(conversion).values()):
        return inputs
    if not _has_mirrored_attachment(core, context, inputs, check):
        return inputs
    original, blocked, _ = _assess(core, context, conversion, inputs, check)
    baseline = {config: visual_only_meshes(plan) for config, plan in original.items()}
    fallback = set()
    while True:
        proposed = fallback | (blocked & swaps)
        while True:
            paired = proposed | {inputs.structural_sources[m] for m in proposed
                                 if inputs.structural_sources.get(m) in swaps}
            paired |= {m for m in swaps if inputs.structural_sources.get(m) in paired}
            if paired == proposed:
                break
            proposed = paired
        if proposed == fallback:
            return inputs
        fallback = proposed
        check()
        recipe = with_modes(conversion, fallback, core.MODE_MIRROR)
        candidate = make_inputs(recipe)
        plans, blocked, details = _assess(core, context, recipe, candidate, check)
        after = {config: visual_only_meshes(plan) for config, plan in plans.items()}
        # 2026-11-14: A fallback is global to the recipe, so every selected
        # trim must retain its accepted movement and gain no new physical
        # rejection. A validated assembly may leave local surface warnings
        # when the final warning count falls, as in the assembly planner itself.
        compatible = (after.keys() == baseline.keys()
                      and all(_retains_outcomes(baseline[c], after[c], plans[c]) for c in baseline)
                      and all(all(plans[c].positions.get(n) == p for n, p in plan.positions.items())
                              for c, plan in original.items()))
        # 2026-11-14: An unrelated rejected attachment can keep the whole cab
        # visual-only. Require a local geometry proof on the proposed
        # carrier before retaining a fallback in that case; final build safety
        # still decides whether the whole carrier can physically move.
        supported = compatible and all(
            len(after[c]) < len(baseline[c]) or _locally_supported(core, context, c, fallback, *details[c])
            for c in baseline)
        if supported and not (blocked & fallback):
            candidate.structural_fallbacks = tuple(sorted(fallback))
            return candidate


def preview_may_fallback(core, conversion):
    modes = set(core.active_part_modes(conversion).values())
    return core.jbeam_fixes_enabled(conversion) and {core.MODE_MIRROR, core.MODE_MIRROR_STRUCTURAL} <= modes


def preview_recipe(core, context, conversion, config, check):
    """2026-11-14: Preview the same cached fallback used by the exporter."""
    # 2026-11-14: This fallback requires an explicitly mirrored carrier.
    # Ordinary slot swaps need no build preparation just to display a preview.
    if not preview_may_fallback(core, conversion):
        return conversion, ()
    from beamxp.build_preparation import IncompleteBuildInputs
    from beamxp.prepared_build import prepare_inputs

    try:
        inputs, _ = prepare_inputs(core, context, conversion, check)
    except IncompleteBuildInputs:
        # 2026-11-14: Keep editing previews available before the user chooses
        # a usable source or movement distance. Build still reports the error.
        return conversion, ()
    meshes = getattr(inputs, 'structural_fallbacks', ()) if config in inputs.generated_variant_targets else ()
    return (with_modes(conversion, meshes, core.MODE_MIRROR), meshes) if meshes else (conversion, ())
