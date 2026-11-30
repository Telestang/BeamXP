"""2026-11-15: Texture eligibility and selective waiting during preview edits."""

import json

from beamxp.preview_texture_dependencies import geometry_edit_scope
from beamxp.preview_texture_inputs import recipe, texture_mode


def correction_meshes(scene):
    value = getattr(scene, 'texture_payload', {}).get('texture_correction_meshes')
    # 2026-11-15: Exported atlas-dependent flexbody pieces need their matching
    # maps. An unchecked prop that only shares those maps does not.
    return None if value is None else ((frozenset(value) | frozenset(getattr(scene, 'corrected_geometry_meshes', ())))
                                      - frozenset(getattr(scene, 'pose_source_texture_meshes', ())))


def pending_meshes(previous, current, pending=()):
    before = getattr(previous, 'texture_payload', {})
    after = getattr(current, 'texture_payload', {})
    if (not before.get('instances') or not after.get('instances')
            or before.get('appearance') != after.get('appearance')):
        return None

    def signatures(payload, *, bindings_only=False):
        result = {}
        fixes = payload.get('texture_correction_meshes', ())
        for instance in payload['instances']:
            source = payload['dae_files'][instance['dae']]
            # 2026-11-18: Pose/trigger changes rebuild vertices, not pixels.
            # Resolved correction jobs below cover genuine geometry dependencies.
            row = {key: instance.get(key) for key in ('node', 'node_names', 'material_source_node',
                                                     'material_overrides', 'mode', 'kind', 'view')}
            row['mode'] = texture_mode(row['mode'])
            if bindings_only:
                row.pop('mode')
                row.pop('view')
            row['source'] = (source.get('zip'), source.get('dae_path')) if source.get('zip') else source.get('path')
            row['texture_fix'] = instance['mesh'] in fixes
            result.setdefault(instance['mesh'], []).append(json.dumps(row, sort_keys=True))
        return {mesh: tuple(sorted(rows)) for mesh, rows in result.items()}

    old, new = signatures(before), signatures(after)
    changed = {mesh for mesh in new if new[mesh] != old.get(mesh)}
    if 'texture_correction_jobs' in before and 'texture_correction_jobs' in after:
        def jobs(payload):
            return {(job['source']['source_zip'], job['source']['dae_member']): job
                    for job in payload['texture_correction_jobs']}

        previous_jobs, current_jobs = jobs(before), jobs(after)
        affected = {source: set(current_jobs.get(source, {}).get('source', {}).get('nodes', ())) |
                            set(previous_jobs.get(source, {}).get('source', {}).get('nodes', ()))
                    for source in previous_jobs.keys() | current_jobs.keys()
                    if json.dumps(previous_jobs.get(source), sort_keys=True) != json.dumps(current_jobs.get(source), sort_keys=True)}
        for source in affected.keys() & previous_jobs.keys() & current_jobs.keys():
            old_job, new_job = previous_jobs[source], current_jobs[source]
            scope = geometry_edit_scope([old_job])
            if scope is not None and scope == geometry_edit_scope([new_job]):
                # 2026-11-24: Unedited surfaces keep their matching geometry
                # and maps while a new shared-atlas neighbour is being checked.
                left, right = old_job['build']['dependencies'], new_job['build']['dependencies']
                affected[source] = {name for name in left.keys() | right.keys() if left.get(name) != right.get(name)}
        for instance in after['instances']:
            source = after['dae_files'][instance['dae']]
            names = set(instance.get('node_names') or [instance.get('node')])
            if names & affected.get((str(source.get('zip')), str(source.get('dae_path'))), set()):
                changed.add(instance['mesh'])
    if ('texture_correction_jobs' in before and 'texture_correction_jobs' in after
            and before['texture_correction_jobs'] == after['texture_correction_jobs']
            and not after.get('texture_correction_pending') and not after.get('texture_correction_error')):
        # 2026-11-18: A different reflection/binding may select an already
        # resident map without requiring any correction work.
        old_bindings, new_bindings = signatures(before, bindings_only=True), signatures(after, bindings_only=True)
        changed = {mesh for mesh in new_bindings if new_bindings[mesh] != old_bindings.get(mesh)}
    changed -= set(getattr(current, 'texture_glyph_free_meshes', ()))
    if pending is not None and getattr(current, 'retained_texture_materials', None) is not None:
        unreflected = changed & old.keys()
        unreflected.update(mesh for mesh in getattr(previous, 'pose_source_texture_meshes', ()) if mesh in new)
        unreflected -= {i['mesh'] for i in after['instances'] if texture_mode(i.get('mode')) != 'skip'}
        if unreflected:
            left, right = signatures(before, bindings_only=True), signatures(after, bindings_only=True)
            same_source = {mesh for mesh in unreflected if left.get(mesh) == right.get(mesh)}
            changed -= same_source
            pending = set(pending) - same_source
    # 2026-11-15: A second edit must not expose the first edit's stale maps.
    return None if pending is None else frozenset((changed | set(pending)) & new.keys())


def pending_recipe_meshes(previous, current, pending=(), *, glyph_free=()):
    try:
        before, after = json.loads(previous), json.loads(current)
    except (TypeError, ValueError):
        return pending
    old, new = recipe(before.get('conversion', {}), placement=False), recipe(after.get('conversion', {}), placement=False)
    if ({k: v for k, v in before.items() if k != 'conversion'} !=
            {k: v for k, v in after.items() if k != 'conversion'} or
            {k: v for k, v in old.items() if k != 'parts'} !=
            {k: v for k, v in new.items() if k != 'parts'}):
        return None
    old, new = old.get('parts', {}), new.get('parts', {})
    changed = {mesh for mesh in old.keys() | new.keys() if old.get(mesh, {}) != new.get(mesh, {})}
    for mesh in set(glyph_free) & changed:
        left, right = old.get(mesh, {}), new.get(mesh, {})
        if ({k: v for k, v in left.items() if k not in {'mode', 'textureCorrection'}} ==
                {k: v for k, v in right.items() if k not in {'mode', 'textureCorrection'}}
                and {left.get('mode', 'skip'), right.get('mode', 'skip')} <=
                    {'skip', 'mirror', 'translate', 'mirrorPosition'}):
            changed.discard(mesh)
    return None if pending is None else frozenset(changed | set(pending))
