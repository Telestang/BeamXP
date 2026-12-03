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
def test_sandero_rs_window_switches_and_door_handles_follow_their_mounts(tmp_path):
    from beamxp.build_preparation import prepare_build_inputs
    from beamxp.core import sjson
    from beamxp.prepared_generation import prepare_generation

    ctx = core.load_vehicle_context(Path(os.environ['BEAMXP_TEST_DACIA_ARCHIVE']), 'sandero')
    assert ctx.project_dir.is_relative_to(Path(os.environ['BEAMXP_SCRATCH_DIR']))
    trim = '2.0L R.S. [Renault Sandero] 2020'
    fitted = core.selected_parts_for_config(ctx, trim)
    config = core.base_conversion_config(ctx)
    core.set_variant_build_mode(config['variants'][trim], core.BUILD_CONVERTED)
    config['variants'][trim]['sourceHandOverride'] = core.HAND_LHD
    left = 'daciapack_windowswitch_electric2_FL'
    right = 'daciapack_windowswitch_electric_FR'
    for a, b in ((left, right), ('daciapack_doorpanel_FL', 'daciapack_doorpanel_FR')):
        config['parts'][a].update(mode=core.MODE_MIRROR_STRUCTURAL, mirrorSource=b)
        config['parts'][b].update(mode=core.MODE_MIRROR_STRUCTURAL, mirrorSource=a)
    config['parts']['sandero_dashcontrol_windows']['mode'] = core.MODE_MIRROR
    switches = {'window_left_prop': left, 'window_right_prop': left, 'window_right_prop2': right}
    dashboard = {'window_rleft_prop3', 'window_rright_prop3'}
    handles = {f'door_{side}{suffix}' for side in ('FL', 'FR', 'RL', 'RR') for suffix in ('', '_int')}
    controls = handles | switches.keys() | dashboard | {'window_rleft_prop2', 'window_rright_prop2'}
    for box in core.preview_trigger_boxes(ctx, config, fitted):
        if box['id'] in controls:
            host = 'sandero_dashcontrol_windows' if box['id'] in dashboard else None
            core.set_trigger_mode(config, box['id'], box['at'], core.MODE_FOLLOW, host=host)

    payload = core.full_vehicle_preview_payload(ctx, config, trim, tmp_path, provisional={})
    rendered = {row['mesh']: row['node'] for row in payload['instances'] if row.get('view') == 'converted'}
    assert (rendered[left], rendered[right]) == (right, left)
    boxes = {box['id']: box for box in payload['trigger_boxes'] if box['id'] in controls}
    assert boxes.keys() == controls
    for name, host in switches.items():
        assert boxes[name]['follow']['host'] == host
    expected = {}
    for name, box in boxes.items():
        scale = [-1, 1, 1] if name in switches or name in dashboard else [1, 1, 1]
        expected[name] = np.asarray(box['vertices_stock']) * scale
        np.testing.assert_allclose(box['vertices'], expected[name], atol=1e-6, err_msg=name)

    record = prepare_generation(core, ctx, config, prepare_build_inputs(core, ctx, config))
    output, = record['configs']
    pc = sjson.decode(record['files'][f'{output}.pc'].decode('utf-8-sig'))
    generated = {name: data.decode('utf-8-sig') for name, data in record['files'].items() if name.endswith('.jbeam')}
    built = replace(ctx, part_body_index={**ctx.part_body_index, **core.build_part_body_index(generated)},
                    jbeam_texts={**ctx.jbeam_texts, **generated})
    selected = core.resolve_selected_parts(pc, built.jbeam_texts, vehicle_id=built.source_vehicle_id,
                                           part_body_index=built.part_body_index)
    exported = {box['id']: np.asarray(box['vertices_stock']) for box in core.preview_trigger_boxes(built, {}, selected)}
    for name, vertices in expected.items():
        distances = np.linalg.norm(vertices[:, None] - exported[name][None, :], axis=2)
        assert distances.min(axis=1).max() < .0001, name

    def attachments(context, selection):
        frames, actions, events, targets = {}, {}, {}, {}
        for _, body in core.trigger_part_views(context, selection):
            for name, _, _, _, refs in core.iter_trigger_rows(body):
                if name in controls:
                    frames[name] = tuple(refs)
            links = core.transform_helpers.extract_named_array(body, 'triggerEventLinks') or '[]'
            definitions = core.transform_helpers.extract_named_array(body, 'events') or '[]'
            for event in core.iter_jbeam_table_rows(definitions):
                events[event['id']] = tuple(event.get(key) for key in ('onDown', 'onUp', 'onChange', 'title', 'desc'))
            for link in core.iter_jbeam_table_rows(links):
                name, event = link['triggerId:triggers'], link['targetEventId:events']
                if name in controls:
                    targets[name] = event
                    actions[name] = link['action']
        return frames, {name: (actions[name], events[event]) for name, event in targets.items()}

    original_refs, original_actions = attachments(ctx, fitted)
    refs, actions = attachments(built, selected)
    assert actions.keys() == original_actions.keys() == controls
    # 2026-12-02: The same switch on the opposite door takes the other window.
    # The two rear-window controls on the mirrored dash reverse together.
    opposite_actions = {'window_left_prop': 'window_right_prop', 'window_right_prop': 'window_left_prop',
                        'window_right_prop2': 'window_left_prop', 'window_rleft_prop3': 'window_rright_prop3',
                        'window_rright_prop3': 'window_rleft_prop3'}
    assert actions == {name: original_actions[opposite_actions.get(name, name)] for name in controls}
    for _, body in core.trigger_part_views(built, selected):
        for section in core.TRIGGER_SECTIONS:
            triggers = core.transform_helpers.extract_named_array(body, section) or '[]'
            for row in core.iter_jbeam_table_rows(triggers):
                if row.get('id') in opposite_actions:
                    assert not row.get('beamxpMirrorLabel'), row['id']
    for name in handles | dashboard | {'window_rleft_prop2', 'window_rright_prop2'}:
        assert refs[name] == original_refs[name], name
    for name, host in switches.items():
        opposite = 'window_right_prop2' if host == left else 'window_left_prop'
        assert refs[name] == original_refs[opposite], name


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
def test_sandero_rs_navigation_clock_keeps_its_screen_position(tmp_path):
    from beamxp.core import sjson
    from beamxp.core.dae import list_dae_objects_for_path

    source = Path(os.environ['BEAMXP_TEST_DACIA_ARCHIVE'])
    ctx = core.load_vehicle_context(source, 'sandero')
    assert ctx.project_dir.is_relative_to(Path(os.environ['BEAMXP_SCRATCH_DIR']))
    trim = '2.0L R.S. [Renault Sandero] 2020'
    host, clock, bezel = 'sandero_screen', 'daciapack_clock_screen', 'sandero_screen_frame'
    meshes = (host, clock, bezel)
    config = core.base_conversion_config(ctx)
    core.set_variant_build_mode(config['variants'][trim], core.BUILD_CONVERTED)
    config['variants'][trim]['sourceHandOverride'] = core.HAND_LHD
    config['fixJbeamStructures'] = False
    for mesh in meshes:
        config['parts'][mesh]['mode'] = core.MODE_MIRROR
        config['parts'][mesh]['textureCorrection'] = mesh in (host, clock)

    # 2026-12-02: genericGauges.lua draws the clock HTML to its own material.
    # Its textured quad is physically offset from the separate navigation display.
    result = core.build_batch(ctx, config, write_zip=False, install=False, save_project_config=False)
    preview = core.full_vehicle_preview_payload(ctx, config, trim, tmp_path, source_only=True)
    preview['instances'] = [row for row in preview['instances'] if row['mesh'] in meshes]
    scene = build_scene(preview, cache_dir=tmp_path / 'meshes')
    stock, converted, source_uv = {}, {}, {}
    for name in meshes:
        (_, _, first, end), = scene.groups[name]
        stock[name] = scene.verts_stock[first:end]
        converted[name] = scene.verts_converted[first:end]
        source_uv[name] = scene.uvs[first:end]

    def centre(points):
        return (points.max(axis=0) + points.min(axis=0)) / 2

    authored = centre(stock[clock]) - centre(stock[host])
    # 2026-12-02: BeamNG X increases towards the driver's left. The original
    # clock sits 63.72 mm left of centre, close to the top of the 146 mm screen.
    assert .063 < authored[0] < .065 and authored[2] > .03
    np.testing.assert_allclose(centre(converted[clock]) - centre(converted[host]), authored, atol=.0004)

    output = result.unpacked_dir / ctx.vehicle_path
    pc = sjson.decode((output / (result.generated_configs[0] + '.pc')).read_text(encoding='utf-8-sig'))
    generated = {p.relative_to(output).as_posix(): p.read_text(encoding='utf-8-sig') for p in output.rglob('*.jbeam')}
    index = {**ctx.part_body_index, **core.build_part_body_index(generated)}
    fitted = core.resolve_selected_parts(pc, {**ctx.jbeam_texts, **generated},
                                         vehicle_id=ctx.source_vehicle_id, part_body_index=index)['parts']
    names = {core.generated_mesh_name(name, core.HAND_RHD): name for name in meshes}
    mounts = {}
    for part in fitted:
        array = core.transform_helpers.extract_named_array(index[part][0], 'flexbodies')
        for row in core.iter_jbeam_table_rows(array or '[]'):
            if row.get('mesh') in names:
                mounts[row['mesh']] = json.dumps([row])
    assert mounts.keys() == names.keys()
    mounted = {}
    for path in result.generated_daes:
        objects = list_dae_objects_for_path(path)
        found = mounts.keys() & objects.keys()
        if not found:
            continue
        dae = parse_dae_geometry(path)
        for name in found:
            mount = np.asarray(core.flexbody_row_source_matrix(mounts[name], source_object=objects[name]))
            points, uvs = [], []
            for matrix, gid in dae.nodes[name]:
                world = mount @ matrix
                points.append(dae.geoms[gid][0] @ world[:3, :3].T + world[:3, 3])
                uvs.append(dae.uvs[gid][0])
            part = names[name]
            mounted[part] = np.vstack(points)
            if part in (host, clock):
                uv = np.vstack(uvs)
                np.testing.assert_allclose([uv.min(0), uv.max(0)],
                                           [source_uv[part].min(0), source_uv[part].max(0)], atol=.00001)
                source_direction = np.corrcoef(stock[part][:, 0], source_uv[part][:, 0])[0, 1]
                output_direction = np.corrcoef(mounted[part][:, 0], uv[:, 0])[0, 1]
                assert source_direction * output_direction > .95, part
    assert mounted.keys() == set(meshes)
    np.testing.assert_allclose(centre(mounted[clock]) - centre(mounted[host]), authored, atol=.0004)
    for part in (host, bezel):
        np.testing.assert_allclose(centre(mounted[part]), centre(stock[part]) * [-1, 1, 1], atol=.0004)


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
