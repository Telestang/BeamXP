"""2026-11-18: Reuse corrections whose changed members have proven no effect."""

import json
from copy import deepcopy


def inert_names(bundle):
    return ({name for item in bundle.get('geometry', ()) if item.get('glyph_free')
             for name in item['names'] if name} | set(bundle.get('unused_dependencies', ())))


def effective_job(job, inert):
    result = deepcopy(job)
    source = result.get('source', {})
    for key in ('nodes', 'glyph_nodes'):
        if key in source:
            source[key] = sorted(set(source[key]) - inert)
    if 'build' in result:
        build = result['build']
        for key in ('meshes', 'forced', 'whole_mirrors'):
            build[key] = sorted(set(build.get(key, ())) - inert)
        build['dependencies'] = {key: value for key, value in build.get('dependencies', {}).items() if key not in inert}
    else:
        for key in ('dependencies', 'forced', 'adoptable_props'):
            if key in result:
                result[key] = sorted(set(result[key]) - inert)
    return result


def geometry_edit_scope(jobs):
    """2026-11-24: Identify in-flight pixel work worth finishing across a geometry edit."""
    if not jobs or any('build' not in job for job in jobs):
        return None
    scopes = []
    for job in jobs:
        build = job['build']
        neighbours = set(build.get('dependencies', ())).difference(build.get('meshes', ()), build.get('forced', ()))
        scopes.append(effective_job(job, neighbours))
    return json.dumps(scopes, sort_keys=True)


def reusable_bundle(job, bundles):
    for bundle in bundles:
        old = bundle.get('job')
        if old is None:
            continue
        inert = inert_names(bundle)
        # 2026-11-18: Previously unshared dependencies may become an explicit
        # request. Their absence from this job proves no glyph absence.
        requested = set(job.get('build', {}).get('meshes', job.get('source', {}).get('glyph_nodes', ())))
        inert -= requested & set(bundle.get('unused_dependencies', ()))
        common = set(old['source'].get('nodes', ())) & set(job['source'].get('nodes', ()))
        for mesh in inert & common:
            before, after = old.get('build', old), job.get('build', job)
            if any((mesh in before.get(key, ())) != (mesh in after.get(key, ()))
                   for key in ('forced', 'whole_mirrors', 'adoptable_props')):
                inert.discard(mesh)
        if inert and json.dumps(effective_job(old, inert), sort_keys=True) == json.dumps(effective_job(job, inert), sort_keys=True):
            return bundle
    return None


def matching_bundles(ready, jobs, signature):
    result = {}
    if not jobs and ready.bundles:
        return None
    for job in jobs:
        key = signature(job, ready.prepared)
        bundle = ready.bundles.get(key)
        if bundle is None:
            bundle = reusable_bundle(job, ready.bundles.values())
        if bundle is None:
            return None
        result[key] = bundle
    # 2026-11-18: Removing an entire source job can remove shared corrections;
    # per-mesh absence must never silently drop another job's marked surfaces.
    if len({id(bundle) for bundle in result.values()}) != len(ready.bundles):
        return None
    return result


def inert_meshes(payload, bundles):
    names = {(bundle['source']['source_zip'], bundle['source']['dae_member'], name)
             for bundle in bundles for item in bundle.get('geometry', ()) if item.get('glyph_free')
             for name in item['names']}
    states = {}
    for item in payload.get('instances', ()):
        if item.get('view') == 'stock':
            continue
        source = payload['dae_files'][item['dae']]
        aliases = item.get('node_names') or [item.get('node')]
        known = any((str(source.get('zip')), str(source.get('dae_path')), name) in names for name in aliases)
        mesh = item.get('mesh')
        states[mesh] = states.get(mesh, True) and known
    return frozenset(mesh for mesh, known in states.items() if known)
