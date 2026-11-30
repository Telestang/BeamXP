"""2026-11-15: Check a bounded next step for the current physical blocker."""

import copy
import math
from itertools import combinations


def blocked(model):
    return {mesh for mesh, outcome in (model.outcomes or {}).items() if outcome['status'] == 'visual-only'}


def issues(model):
    remaining = blocked(model)
    # 2026-11-15: A successfully moved assembly can leave one unchanged mesh
    # unsupported. Its older rejected assembly attempts are not that mesh's
    # current blocker; try its accepted support before those historical attempts.
    local = [mesh for mesh in sorted(remaining) if any(
        n in model.accepted and n in model.source and math.dist(model.accepted[n], model.source[n]) > 1e-7
        for n in model.bindings.get(mesh, ()))]
    result = [{'meshes': [mesh], 'targets': model.accepted, 'nodes': [], 'rows': [],
               'reason': 'Mesh does not follow its corrected physical support.'} for mesh in local]
    for proposal in model.proposals:
        meshes = remaining.intersection(proposal['meshes'])
        if meshes:
            result.append({**proposal, 'meshes': sorted(meshes)})
            remaining -= meshes
    return [*result, *({'meshes': [mesh], 'targets': model.accepted, 'nodes': [], 'rows': [],
                       'reason': model.outcomes[mesh]['reason']} for mesh in sorted(remaining - set(local)))]


def candidates(core, context, conversion, config, model, issue, nodes, rows):
    from beamxp.exhaust.settings import selected_meshes
    from beamxp.hand_drive_ui.managed_occupants import CHARACTER_MESHES

    owners = {}
    for row in rows:
        if row.section in {'flexbodies', 'props'}:
            owners.setdefault(row.part, set()).add(row.effective.get('mesh'))
    if not issue['rows'] and not issue['nodes']:
        meshes = set(issue['meshes'])
    else:
        faulty = set(issue['nodes'])
        meshes = {m for m, bound in model.bindings.items() if faulty.intersection(bound)}
        for name in faulty:
            if name in nodes and not nodes[name].groups:
                meshes.update(owners.get(nodes[name].part, ()))
    meshes -= CHARACTER_MESHES | set(selected_meshes(conversion.get('exhaustReroute')))
    hand = core.variant_target_hand(context, conversion, config)
    direction = core.signed_delta_for_target(hand, 1.0)
    proposals = []
    for mesh in sorted(meshes):
        if mesh not in context.objects:
            continue
        settings = conversion.get('parts', {}).get(mesh, {})
        mode = settings.get('mode', core.MODE_SKIP)
        if (mode not in {core.MODE_SKIP, core.MODE_MIRROR, core.MODE_TRANSLATE}
                or settings.get('includeChildren') or settings.get('mirrorSource')
                or any(settings.get(key) not in (None, '', 0, 0.0) for key in ('translateOffsetY', 'translateOffsetZ'))):
            continue
        bound = set(model.bindings.get(mesh, ()))
        own = {part for part, fitted in owners.items() if mesh in fitted}
        bound.update(n for n, node in nodes.items() if node.part in own and not node.groups)
        known = {n: issue['targets'][n] for n in bound & issue['targets'].keys()
                 if n in model.source and math.dist(model.source[n], issue['targets'][n]) > 1e-7}
        if not known:
            continue
        current_scale = -1 if mode == core.MODE_MIRROR else 1
        current_delta = (core.signed_delta_for_target(hand, core.part_translate_magnitude(context, conversion, mesh, mode))
                         if mode != core.MODE_SKIP else 0)
        if all(math.dist(p, (current_scale * model.source[n][0] + current_delta, *model.source[n][1:])) < 1e-7
               for n, p in known.items()):
            continue
        options = []
        for proposed_mode, scale in ((core.MODE_MIRROR, -1), (core.MODE_TRANSLATE, 1)):
            deltas = [p[0] - scale * model.source[n][0] for n, p in known.items()]
            delta = sum(deltas) / len(deltas)
            if any(abs(d - delta) > 1e-7 or math.dist(p[1:], model.source[n][1:]) > 1e-7
                   for d, (n, p) in zip(deltas, known.items())):
                continue
            options.append({'mesh': mesh, 'mode': proposed_mode,
                            'translateOffset': None if proposed_mode == core.MODE_MIRROR and abs(delta) < 1e-7
                            else delta / direction,
                            'deltaX': delta, 'before': mode})
        if options:
            proposals.append(options)
    return proposals


def apply_changes(conversion, changes):
    result = copy.deepcopy(conversion)
    for change in changes:
        settings = result.setdefault('parts', {}).setdefault(change['mesh'], {})
        settings.update(mode=change['mode'], translateOffset=change['translateOffset'])
    return result


def clears_issue(before, after, issue, changes, rows):
    if not blocked(after).intersection(issue['meshes']):
        return True
    # 2026-11-15: An iterative suggestion can clear one physical constraint
    # while a later validator still rejects the assembly. Prove that specific
    # constraint and the companion's rigid support; a changed error string alone
    # is not evidence. Unknown consumers still need a completed accepted plan.
    from beamxp.jbeam_structures import PHYSICAL_SECTIONS

    affected = [r for r in rows if r.key in {tuple(key) for key in issue['rows']}]
    if not affected or any(r.section not in PHYSICAL_SECTIONS for r in affected):
        return False
    original = {**before.source, **issue['targets']}
    for proposal in after.proposals:
        if not set(proposal['meshes']).intersection(issue['meshes']):
            continue
        final = {**after.accepted, **proposal['targets']}
        host_nodes = set().union(*(before.bindings.get(m, ()) for m in issue['meshes'])) & issue['targets'].keys()
        if any(n not in final or math.dist(final[n], issue['targets'][n]) > 1e-7 for n in host_nodes):
            continue
        was_broken, repaired = False, True
        for row in affected:
            if not set(row.refs) <= before.source.keys() & final.keys():
                repaired = False
                break
            for a, b in combinations(row.refs, 2):
                length = math.dist(before.source[a], before.source[b])
                tolerance = min(.001, length * .002)
                was_broken |= abs(math.dist(original[a], original[b]) - length) > tolerance
                repaired &= length > 1e-8 and abs(math.dist(final[a], final[b]) - length) <= tolerance
        if not was_broken or not repaired:
            continue
        for change in changes:
            bound = before.bindings.get(change['mesh'], ())
            scale = -1 if change['mode'] == 'mirror' else 1
            if not bound or any(not any(math.dist(
                    (scale * before.source[n][0] + change['deltaX'], *before.source[n][1:]), final[other]) < 1e-7
                    for other in bound if other in final) for n in bound if n in before.source):
                repaired = False
                break
        if repaired:
            return True
    return False


def recommend(core, context, conversion, config, check=lambda: None, progress=lambda message: None, *, assess=None):
    from beamxp.core.temporary_work import temporary_directory
    from beamxp.jbeam_preview import prepare
    from beamxp.source_structure_cache import source_graph_for_config

    assess = assess or prepare
    recipe = copy.deepcopy(conversion)
    for name, settings in recipe.get('variants', {}).items():
        core.set_variant_build_mode(settings, core.BUILD_CONVERTED if name == config else core.BUILD_OFF)
    recipe.setdefault('variants', {}).setdefault(config, {})
    core.set_variant_build_mode(recipe['variants'][config], core.BUILD_CONVERTED)
    check()
    # 2026-11-15: Hypothetical recipes own disposable caches. Registered worker
    # directories are also reclaimed when cancellation terminates the process.
    with temporary_directory() as directory:
        private = copy.copy(context)
        private.project_dir = directory
        private.__dict__.update({key: dict(value) for key, value in context.__dict__.items() if isinstance(value, dict)})
        progress('Reading the current JBeam blockers…')
        before = assess(core, private, recipe, config, check)
        if before is None:
            return {'changes': [], 'message': 'No JBeam assessment is available for this configuration.'}
        pending = issues(before)
        if not pending:
            return {'changes': [], 'message': 'No visual-only transforms were found in this configuration.'}
        _, (nodes, rows, *_rest) = source_graph_for_config(core, private, config)
        trials = {}
        for issue in pending:
            check()
            options = candidates(core, private, recipe, config, before, issue, nodes, rows)
            batches = [[choice] for choices in options for choice in choices]
            if len(options) > 1:
                batches.append([choices[0] for choices in options])
            # 2026-11-15: Shared support can require several missed companions
            # together. Try the evidenced mixed batch and one batch per mode; never follow
            # newly introduced blockers or search combinations across the car.
            for mode in (core.MODE_MIRROR, core.MODE_TRANSLATE):
                batch = [next((choice for choice in choices if choice['mode'] == mode), None) for choices in options]
                batch = [choice for choice in batch if choice is not None]
                if len(batch) > 1:
                    batches.append(batch)
            for changes in batches:
                check()
                key = tuple((c['mesh'], c['mode'], c['translateOffset']) for c in changes)
                progress('Checking ' + ', '.join(c['mesh'] for c in changes) + '…')
                if key not in trials:
                    try:
                        trials[key] = assess(core, private, apply_changes(recipe, changes), config, check)
                    except ValueError:
                        check()
                        trials[key] = None
                after = trials[key]
                if after is not None and clears_issue(before, after, issue, changes, rows):
                    return {'changes': changes, 'affected': issue['meshes'], 'reason': issue['reason'],
                            'remaining': sorted(blocked(after)), 'introduced': sorted(blocked(after) - blocked(before)),
                            'partial': bool(blocked(after).intersection(issue['meshes'])),
                            'message': 'Suggested changes address this blocker. Recheck diagnostics after applying.'}
        return {'changes': [], 'message': 'No Mirror or Move change could be verified for the current blockers.'}
