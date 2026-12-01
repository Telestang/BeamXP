"""2026-11-18: Display the build's prepared corrections for any fitted config."""

import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def jobs_for_conversion(core, context, conversion, check=lambda: None, *, inputs=None, cache_owner=None):
    from beamxp.instance_transforms import project
    from beamxp.prepared_build import prepare_inputs
    from beamxp.preview_texture_inputs import recipe_key, reusable_placement
    from beamxp.steering_columns import column_plan
    context, conversion = project(core, context, conversion, check)
    # 2026-11-18: Eligibility follows resolved build modes. A saved Replace
    # Source may become Mirror, so checking active flags before resolution loses it.
    if inputs is None and not any(isinstance(setting, dict) and setting.get(core.PART_TEXTURE_CORRECTION_KEY)
                                  for setting in conversion.get('parts', {}).values()):
        return []
    key = recipe_key(conversion)
    cached = getattr(context, '_build_correction_preview_jobs', None)
    if inputs is None and cached is not None and (cached[0] == key or reusable_placement(
            getattr(context, '_build_correction_recipe', None), conversion,
            {'texture_placement_meshes': getattr(context, '_texture_placement_meshes', None)})):
        check()
        return cached[1]
    if inputs is None:
        inputs, _ = prepare_inputs(core, context, conversion, check)
    columns, steering = column_plan(core, context, conversion, inputs.generated_variant_targets, check)
    groups = {}
    for mesh in sorted(inputs.texture_correction_source_ids):
        obj = context.objects.get(mesh)
        if obj is not None and obj.dae_path:
            source = str(obj.dae_source_zip or context.source_zip), obj.dae_path
            groups.setdefault(source, []).append(mesh)
    part_owners = core.texture_correction_owners_by_source(context, groups, check)
    jobs = []
    for (archive, member), meshes in sorted(groups.items()):
        check()
        dependencies = {
            mesh: sorted(targets) for mesh, targets in inputs.shared_atlas_dependency_targets.items()
            if (obj := context.objects.get(mesh)) is not None
            and (str(obj.dae_source_zip or context.source_zip), obj.dae_path) == (archive, member)
        }
        names = sorted(set(meshes) | dependencies.keys())
        jobs.append({
            'source': {'source_zip': archive, 'dae_member': member, 'nodes': names, 'glyph_nodes': meshes},
            'build': {'vehicle_archive': str(context.source_zip), 'meshes': meshes,
                      'dependencies': dependencies,
                      **part_owners.get((archive, member), {}),
                      'forced': sorted(set(names) & inputs.force_mirrored_dependency_ids),
                      'whole_mirrors': sorted(set(names) & inputs.whole_mesh_mirror_ids)},
            'steering_columns': columns,
            'uv_flipped': {k: sorted(v) for k, v in core.display_texture_flip_scope(context).items()},
        })
    # 2026-11-18: Config selection and viewport filters are absent. The source
    # worker is replaced on source edits; only a recipe edit changes this scope.
    owner = context if cache_owner is None else cache_owner
    owner._build_correction_preview_jobs = key, jobs
    from beamxp.preview_texture_inputs import recipe
    owner._build_correction_recipe = json.loads(json.dumps(recipe(conversion)))
    # 2026-11-18: Lightweight callers/tests can supply only the texture scope;
    # missing role metadata means conservative placement invalidation.
    if hasattr(inputs, 'flexbody_meshes'):
        from beamxp.preview_texture_inputs import placement_dependencies
        owner._texture_placement_meshes = placement_dependencies(core, conversion, inputs, columns, steering)
    return jobs


def attach_jobs(core, context, conversion, payload, check, *, provisional=None, visual_inputs=None):
    from beamxp.build_preparation import IncompleteBuildInputs
    from beamxp.preview_texture_inputs import recipe, recipe_key, reusable_placement

    payload['texture_correction_jobs'] = []
    if visual_inputs is not None:
        # 2026-11-24: These jobs describe the displayed pre-physics meshes. Only
        # the full resolver can populate the context's authoritative recipe cache.
        owner = SimpleNamespace()
        if any(part.get(core.PART_TEXTURE_CORRECTION_KEY) for part in conversion.get('parts', {}).values()
               if isinstance(part, dict)):
            payload['texture_correction_jobs'] = jobs_for_conversion(
                core, context, conversion, check, inputs=visual_inputs, cache_owner=owner)
        payload['texture_recipe'] = recipe(conversion)
        payload['texture_placement_meshes'] = getattr(owner, '_texture_placement_meshes', None)
        return
    if provisional is not None:
        # 2026-11-18: Keep the fast provisional pose, but never publish a new
        # correction derived from its incomplete physical/build inputs.
        payload['texture_correction_jobs'] = provisional.get('texture_correction_jobs', [])
        payload['texture_recipe'] = provisional.get('texture_recipe')
        payload['texture_placement_meshes'] = provisional.get('texture_placement_meshes')
        if not reusable_placement(provisional.get('texture_recipe'), conversion, provisional):
            payload['texture_correction_pending'] = recipe_key(conversion)
        return
    try:
        payload['texture_correction_jobs'] = jobs_for_conversion(core, context, conversion, check)
        payload['texture_recipe'] = recipe(conversion)
        payload['texture_placement_meshes'] = getattr(context, '_texture_placement_meshes', None)
    except IncompleteBuildInputs as exc:
        payload['texture_correction_error'] = str(exc)


def build_bundle(job, assets, destination, progress=lambda _event: None):
    from beamxp import hand_drive_core as core
    from beamxp.core.temporary_work import temporary_directory
    from beamxp.core.texture_cache import (
        PixelReference,
        decoded_texture_cache,
        retain_pixel_file,
    )
    from mesh_segmentation_transform.prepared_correction import export_prepared_parts

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    source, recipe = job['source'], job['build']
    cache = decoded_texture_cache()
    source_misses = cache.misses
    maps, captured, geometry, plans, preparations, lines = [], [], [], [], [], []
    retained = set()

    def retain(member, scope, layers, reference, description):
        names = sorted(p.key for p in scope)
        captured.append({'member': member, 'parts': names, 'layers': layers, 'sha256': description['sha256']})
        maps.append({'member': member, 'parts': names, 'layers': layers, 'key': reference.key})
        if reference.key not in retained:
            target = destination / f'{reference.key}.npz'
            if Path(reference.path).resolve() != target.resolve():
                retain_pixel_file(reference.path, target)
            cache.retain_reference(PixelReference(reference.key, target))
            retained.add(reference.key)

    def pixels(member, scope, layers, rgba):
        key = cache.store_pixels(rgba)
        target = destination / f'{key}.npz'
        if key not in retained:
            np.savez(target, rgba=rgba)
        retain(member, scope, layers, PixelReference(key, target),
               {'sha256': hashlib.sha256(rgba.tobytes()).hexdigest()})

    def collect(archive, loaded, parts, output, config, *args, **kwargs):
        # 2026-11-18: The build supplies every scope, force rule, column and
        # ordering decision. Only the consumer changes from DDS to raw pixels.
        result = export_prepared_parts(
            archive, loaded, parts, output, config, *args, **kwargs,
            pixel_sink=pixels, pixel_reference_sink=retain,
        )
        if result.failed_parts or result.texture_failures:
            raise RuntimeError(f'Correction failed: {result.failed_parts or result.texture_failures}')
        preparations.append(result.report['preparation'])
        for exported in result.report['dae_exports']:
            part = exported['source_part']
            name = f'{len(geometry)}.dae'
            target = destination / name
            shutil.copyfile(exported['dae_path'], target)
            from beamxp.trigger_follow import correction_regions

            geometry.append({'names': [part['key'], part['node_id'], part['node_name']], 'path': name,
                             'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                             'nodes': [row['node_id'] for row in exported['generated_flexbody_rows']],
                             'mesh_adoption': exported.get('mesh_adoption'),
                             'glyph_free': exported.get('glyph_free', False),
                             'follow_regions': correction_regions(exported.get('export_info', {}))})
        plans.extend({k: v for k, v in texture.report.items()
                      if k.endswith(('_flips', '_regions')) or k in {'texture', 'part_scope', 'layer_bindings', 'recipe', 'source_sha256'}}
                     for texture in result.textures)
        return result

    # 2026-11-18: Short, registered extraction paths also survive forced
    # preview cancellation without leaving disposable source textures behind.
    with temporary_directory() as workspace:
        context = SimpleNamespace(
            source_zip=Path(recipe['vehicle_archive']), project_dir=workspace,
            objects={name: SimpleNamespace(dae_path=source['dae_member'], dae_source_zip=Path(source['source_zip']))
                     for name in source['nodes']},
        )
        report = core.export_texture_correction_artifacts(
            context, workspace / 'export', recipe['meshes'],
            shared_atlas_dependency_targets={k: set(v) for k, v in recipe['dependencies'].items()},
            force_mirrored_dependency_ids=set(recipe['forced']), whole_mesh_mirror_ids=set(recipe['whole_mirrors']),
            uv_flipped_materials={k: frozenset(v) for k, v in job['uv_flipped'].items()},
            steering_columns=tuple(job['steering_columns']),
            prepared_export=collect, asset_archives=[Path(p) for p in assets], extraction_root=workspace / 'source',
            part_owners_by_source={(source['source_zip'], source['dae_member']): recipe},
            preview_skins=job.get('preview_skins'),
            progress=lines.append, progress_events=progress,
        )
        if report['failures'] or report['textureFailures'] or report['missing']:
            raise RuntimeError(f"Correction failed: {report['failures'] or report['textureFailures'] or report['missing']}")
    from beamxp.corrected_preview import PREVIEW_VERSION

    manifest = {'version': PREVIEW_VERSION, 'source': source, 'job': job, 'materials': [], 'geometry': geometry,
                'pixels': captured, 'maps': maps, 'plans': plans, 'preparations': preparations,
                # 2026-11-18: The authoritative exporter omits dependencies
                # with no shared texture member. Their mode cannot change this job.
                'unused_dependencies': sorted(set(recipe['dependencies']) - set(recipe['meshes']) -
                                               {name for item in geometry for name in item['names']}),
                'log': lines, 'source_pixel_misses': cache.misses - source_misses}
    (destination / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return manifest
