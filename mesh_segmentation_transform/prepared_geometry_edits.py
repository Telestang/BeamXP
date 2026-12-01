"""Reuse finished atlas pixels for edits to their geometry-only neighbours."""

import dataclasses
from pathlib import Path

import numpy as np

from beamxp.core.temporary_work import temporary_directory


def _proposals(sweeps, parts, forced, config, mirrored_children=()):
    from mesh_segmentation_transform.mesh_adoption import propose

    selected = {part.key: sweeps[part.key] for part in parts}
    proposals = propose(selected, forced, config.adoptable_prop_meshes, mirrored_children,
                        mesh_part_owners=config.mesh_part_owners, mesh_owner_slots=config.mesh_owner_slots)
    return {child: (host, candidate.candidate_id, np.asarray(transform).tobytes())
            for child, (host, candidate, transform) in proposals.items()}


def adapt_geometry(prepared, archive, loaded, parts, texture_parts, config, forced, check, log, source_digest=None):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.correction_work_cache import SweepCache
    from mesh_segmentation_transform.dae_workers import export_daes
    from mesh_segmentation_transform.prepared_correction import (
        _geometry_images,
        _rebase,
    )
    from mesh_segmentation_transform.surgery_glyphs import retain_qualified_sweeps

    result = prepared['result']
    if (result.failed_parts or result.texture_failures or 'assets' not in prepared
            or rhd._base_colours_by_alias(result.textures)):
        return None
    by_key = {part.key: part for part in loaded.parts}
    old_keys = [row['key'] for row in result.report.get('selected_parts', ())]
    keys = [part.key for part in parts]
    if old_keys == keys:
        return prepared
    changed = set(keys) ^ set(old_keys)
    if (not old_keys or not changed or changed.intersection(part.key for part in texture_parts)
            or not set(old_keys) <= by_key.keys() or len(keys) != len(set(keys))
            or [k for k in keys if k not in changed] != [k for k in old_keys if k not in changed]):
        return None
    old_parts = [by_key[k] for k in old_keys]
    aliases = rhd.runtime_display_dae_aliases_for_parts(archive, loaded, parts)
    if aliases != set(result.report['runtime_display_uv_flip_aliases']):
        return None
    added = [part for part in parts if part.key in changed]
    output = Path(prepared['output'])
    kept = {row['source_part']['key']: row for row in result.report['dae_exports']
            if row['source_part']['key'] not in changed}
    # 2026-11-24: The ordinary exporter disambiguates filenames in traversal
    # order. A collision or a changed retained name needs its full writer.
    used = set()
    for part in parts:
        stem = part.node_name or part.label
        target = rhd._unique_output_path(output, stem, '_rhd.dae', used)
        expected = (Path(kept[part.key]['dae_path']) if part.key in kept else
                    rhd._unique_output_path(output, stem, '_rhd.dae', set()))
        if target != expected:
            return None

    # 2026-11-24: Geometry-only members supply no glyph evidence to the
    # exporter. Their sweeps can still change which host carries a control,
    # including by introducing a competing host. Check both complete graphs.
    sweeps = SweepCache(loaded, source_digest)
    protected = result.report.get("recipe_material_symbols", {})
    whole = set(result.report.get("recipe_whole_mirrors", ()))
    from mesh_segmentation_transform import racing_texture_export as racing

    for key in dict.fromkeys([*old_keys, *keys]):
        check()
        if key in whole:
            sweeps[key] = racing.mirror_whole(loaded, by_key[key], config)
        else:
            rhd.sweep_part(loaded, by_key[key], config, sweeps)
    racing.protect_faces(loaded, sweeps, protected)
    before = _proposals(sweeps, old_parts, forced, config, protected)
    after = _proposals(sweeps, parts, forced, config, protected)
    if before != after:
        return None
    kept_files = {Path(row['dae_path']).name for row in kept.values()}
    geometry = {name: contents for name, contents in prepared['geometry'] if name in kept_files}
    assets = dict(prepared['assets'])
    if added:
        with temporary_directory() as temp:
            isolated = {part.key: sweeps[part.key] for part in added}
            retain_qualified_sweeps(isolated, {}, log)
            exported = export_daes(archive, loaded, added, config, isolated, temp, {}, aliases, log, None)
            replacements = [(str(temp), str(output)), (temp.as_posix(), output.as_posix()),
                            (str(archive.workspace), prepared['workspace']),
                            (Path(archive.workspace).as_posix(), Path(prepared['workspace']).as_posix())]
            for index, part in enumerate(added):
                check()
                path, info, error, _seconds = exported[index]
                if error is not None:
                    return None
                for wired in (info.get('blender_texture') or {}).get('wired_materials', ()):
                    asset = Path(wired['output_texture'])
                    name = str(asset.resolve().relative_to(temp.resolve()))
                    contents = np.frombuffer(asset.read_bytes(), dtype=np.uint8)
                    if name in assets and not np.array_equal(assets[name], contents):
                        return None
                    assets[name] = contents
                geometry[path.name] = _rebase(path.read_text(encoding='utf-8'), replacements)
                kept[part.key] = {'source_part': rhd._part_report(part), 'dae_path': str(output / path.name),
                                  'generated_flexbody_rows': rhd._generated_mesh_rows_from_export(info),
                                  'export_info': _rebase(rhd._json_safe(info), replacements),
                                  'mesh_adoption': isolated[part.key].mesh_adoption, 'glyph_free': False}
    rows = [kept[key] for key in keys]
    paths = tuple(Path(row['dae_path']) for row in rows)
    report = {**result.report, 'dae_exports': rows, 'selected_parts': [rhd._part_report(p) for p in parts],
              'outputs': {**result.report['outputs'], 'dae_paths': list(map(str, paths))}}
    result = dataclasses.replace(result, dae_path=paths[0], dae_paths=paths, report=report)
    used_assets = {str(Path(row['output_texture']).relative_to(output)) for row in _geometry_images(result)}
    log(f'Reusing corrected atlas pixels and {len(parts) - len(added)} previously prepared meshes')
    return {**prepared, 'result': result, 'geometry': list(geometry.items()),
            'assets': [(name, data) for name, data in assets.items() if name in used_assets]}
