import json
import os
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.core import shape_source
from beamxp.mesh_preview import build_scene, parse_dae_geometry


@pytest.mark.skipif(not (os.getenv('BEAMXP_TEST_DACIA_ARCHIVE') and os.getenv('BEAMXP_SCRATCH_DIR')),
                    reason='requires the Dacia M0 pack and scripts/run_in_scratch.py')
def test_sandero_rs_preserves_selected_cluster_in_converted_preview_and_export(tmp_path):
    archive = Path(os.environ['BEAMXP_TEST_DACIA_ARCHIVE'])
    ctx = core.load_vehicle_context(archive, 'sandero')
    assert ctx.project_dir.is_relative_to(Path(os.environ['BEAMXP_SCRATCH_DIR']))
    trim = '2.0L R.S. [Renault Sandero] 2020'
    stock = core.selected_parts_for_config(ctx, trim)['parts']
    assert {'sandero_interior', 'sandero_gauges_rsnew'} <= stock
    assert {'sandero_interior_rhd', 'sandero_gauges_basic_rhd'} <= ctx.part_body_index.keys()
    config = core.base_conversion_config(ctx)
    core.set_variant_build_mode(config['variants'][trim], core.BUILD_CONVERTED)
    config['variants'][trim]['sourceHandOverride'] = core.HAND_LHD
    config['fixJbeamStructures'] = False
    meshes = {'sandero_dash', 'sandero_speedo_rs', 'sandero_tacho_rs'}
    for mesh in meshes:
        config['parts'][mesh]['mode'] = core.MODE_MIRROR

    preview = core.full_vehicle_preview_payload(ctx, config, trim, tmp_path, source_only=True)
    rows = [row for row in preview['instances'] if row.get('view') != 'stock']
    assert meshes <= {row['mesh'] for row in rows if row['mode'] == core.MODE_MIRROR}
    assert 'sandero_dash_rhd' not in {row['mesh'] for row in rows}

    result = core.build_batch(ctx, config, write_zip=False, install=False, save_project_config=False)
    output = result.unpacked_dir / ctx.vehicle_path
    output_name, = result.generated_configs
    pc = json.loads((output / f'{output_name}.pc').read_text(encoding='utf-8-sig'))
    generated = {p.relative_to(output).as_posix(): p.read_text(encoding='utf-8-sig')
                 for p in output.rglob('*.jbeam')}
    index = {**ctx.part_body_index, **core.build_part_body_index(generated)}
    fitted = core.resolve_selected_parts(pc, {**ctx.jbeam_texts, **generated},
                                         vehicle_id=ctx.source_vehicle_id, part_body_index=index)['parts']
    assert not {'sandero_interior_rhd', 'sandero_gauges_basic_rhd'} & fitted
    declared = {mesh for part in fitted for mesh in core.transform_helpers.extract_part_mesh_names(index[part][0])}
    expected = {core.generated_mesh_name(mesh, core.HAND_RHD) for mesh in meshes}
    assert expected <= declared
    exported = {node for path in result.generated_daes for node in parse_dae_geometry(path).nodes}
    assert expected <= exported


@pytest.mark.skipif(not (os.getenv('BEAMXP_TEST_DACIA_ARCHIVE') and os.getenv('BEAMXP_SCRATCH_DIR')),
                    reason='requires the Dacia M0 pack and scripts/run_in_scratch.py')
def test_logan_climate_decal_follows_its_authored_fascia_across_trim_alternatives(tmp_path):
    from beamxp.core.files import load_jbeam_texts
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as geometry
    from mesh_segmentation_transform import mesh_adoption, surgery_glyphs
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    source = Path(os.environ['BEAMXP_TEST_DACIA_ARCHIVE'])
    member = 'vehicles/sandero/dae/sandero.dts'
    decal = 'sandero_dashcontrol_renault_aircon'
    fascia = 'sandero_dashcontrol_renault'
    controls = {decal, fascia, 'sandero_dashcontrol_aircon', 'sandero_dashcontrol'}
    assert shape_source.CACHE_DIR.is_relative_to(Path(os.environ['BEAMXP_SCRATCH_DIR']))
    with zipfile.ZipFile(source) as archive:
        loaded = geometry.load_dae_tree(Path(member), shape_source.parse_member(archive, member))
    parts = {p.key: p for p in loaded.parts if p.key in controls}
    assert parts.keys() == controls
    texts = load_jbeam_texts(source, 'sandero')
    context = SimpleNamespace(jbeam_texts=texts, part_body_index=core.build_part_body_index(texts),
                              part_mesh_names_cache={}, source_zip=source,
                              objects={name: SimpleNamespace(dae_source_zip=source, dae_path=member) for name in parts})
    location = str(source), member
    declared = core.texture_correction_owners_by_source(context, {location}, lambda: None)[location]
    owners = tuple((name, tuple(ids)) for name, ids in declared['part_owners'].items())
    assert {declared['owner_slots'][owner] for _, ids in owners for owner in ids} == {'sandero_dash'}
    slots = tuple((name, 'sandero_dash') for name, _ in owners)
    config = replace(rhd.DEFAULT_RHD_CONFIG, mesh_part_owners=owners, mesh_owner_slots=slots, texture_job_workers=1,
                     detect_on_normal_map=True, enable_correction_work_cache=False,
                     write_debug_overlays=False, write_preview_png=False)
    sweeps = {}
    for part in parts.values():
        rhd.sweep_part(loaded, part, config, sweeps)
    assert decal not in mesh_adoption.propose(sweeps)

    assets = rhd.scan_vehicle_archive(source, tmp_path/'assets')
    bindings = rhd.texture_bindings_for_parts(assets, loaded, [parts[decal]])
    processing = {'archive': assets, 'loaded': loaded, 'config': config, 'mser_config': rhd.DEFAULT_CONFIG,
                  'relief_mser_config': rhd.DEFAULT_RELIEF_DETECTION_CONFIG, 'session': rhd.ProductionDetectionSession()}
    surgery_glyphs.prepare_surgery_glyphs(bindings, processing, tmp_path/'glyphs', sweeps, lambda _: None)
    assert sweeps[decal].mesh_adoption['host'] == fascia
    assert not sweeps[decal].remaining_faces
    assert len(sweeps[decal].candidates) == 1 and len(sweeps[decal].candidates[0].faces) == 94
    assert sweeps[decal].mesh_adoption['candidate'] in {c.candidate_id for c in sweeps[fascia].candidates}


@pytest.mark.skipif(not (os.getenv('BEAMXP_TEST_DACIA_ARCHIVE') and os.getenv('BEAMXP_SCRATCH_DIR')),
                    reason='requires the Dacia M0 pack and scripts/run_in_scratch.py')
def test_dacia_trims_preview_and_export_fitted_meshes(tmp_path):
    archive = Path(os.environ['BEAMXP_TEST_DACIA_ARCHIVE'])
    trim = '0.9L Laureate (EU) [Sandero]'
    logan = '0.9L 10th Anniversary Edition (EU) [Logan]'
    dash = 'sandero_dash'
    sticker = 'logan_elf_sticker'
    window = 'logan_doorglass_RR_openable'
    ctx = core.load_vehicle_context(archive, 'sandero')
    assert ctx.project_dir.is_relative_to(Path(os.environ['BEAMXP_SCRATCH_DIR']))
    assert ctx.objects[dash].dae_path == 'vehicles/sandero/dae/sandero.dts'
    assert ctx.objects['sandero_dash_rhd'].dae_path == 'vehicles/sandero/dae/sandero_rhd.dts'
    sources = {obj.dae_path for obj in ctx.objects.values()}
    assert 'vehicles/sandero/dae/plate_holders.dts' in sources
    assert 'vehicles/common/daciapack_wheels/daciawheels.dts' in sources
    assert len(ctx.variants) >= 1300
    config = core.base_conversion_config(ctx)
    for selected in (trim, logan):
        core.set_variant_build_mode(config['variants'][selected], core.BUILD_CONVERTED)
        config['variants'][selected]['sourceHandOverride'] = core.HAND_LHD
    for mesh in (dash, sticker, window):
        config['parts'][mesh]['mode'] = core.MODE_MIRROR
    config['fixJbeamStructures'] = False
    for selected in (trim, '1.6L Zen (BR) [Renault Logan] 2021', logan):
        payload = core.full_vehicle_preview_payload(ctx, config, selected, tmp_path, source_only=True)
        scene = build_scene(payload, cache_dir=tmp_path / 'preview-cache')
        assert dash in scene.groups and scene.triangle_count > 10000
        if selected == logan:
            # 2026-11-30: Measured in BeamNG from getInitVertexPos and the
            # rendered prop vertices transformed back into their rest frame.
            bounds = {
                sticker: [[.407384, 1.736064, 1.208143], [.516619, 1.799873, 1.248895]],
                window: [[-.792637, .420755, 1.041363], [-.639582, 1.054319, 1.456418]],
            }
            for mesh, expected in bounds.items():
                (_, _, first, end), = scene.groups[mesh]
                stock = scene.verts_stock[first:end]
                np.testing.assert_allclose([stock.min(0), stock.max(0)], expected, atol=.0002)
                np.testing.assert_allclose(scene.verts_converted[first:end], stock * [-1, 1, 1], atol=.0002)
        del scene
    result = core.build_batch(ctx, config, write_zip=False, install=False, save_project_config=False)
    assert len(result.generated_configs) == 2
    output = next(path for path in result.generated_daes if path.name.startswith('sandero_handdrive'))
    assert output.suffix == '.dae'
    transformed = parse_dae_geometry(output)
    node, = [name for name in transformed.nodes if dash in name and transformed.nodes[name]]
    package = tmp_path / 'generated.zip'
    with zipfile.ZipFile(package, 'w') as z:
        z.write(output, 'dashboard.dae')
    verified = tmp_path / 'reimported.dae'
    with zipfile.ZipFile(package) as z:
        shape_source._import_source(z, 'dashboard.dae', tmp_path, verified, lambda: None)
    game = parse_dae_geometry(verified)
    assert (len(game.geoms[game.nodes[node][0][1]][1])
            == len(transformed.geoms[transformed.nodes[node][0][1]][1]) > 0)
    assert core.load_vehicle_context(archive, 'sandero').loaded_from_cache
