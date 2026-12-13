"""Opt-in texture regressions using installed vehicle archives."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mesh_segmentation_transform import glyph_visibility
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from scripts.run_in_scratch import scratch_workspace


@pytest.mark.skipif(not os.environ.get('BEAMXP_TEST_VEHICLES'), reason='requires the stock Scintilla')
def test_scintilla_luxe_relief_keeps_the_emblem_and_leaves_the_leather_alone(tmp_path):
    source = Path(os.environ['BEAMXP_TEST_VEHICLES']) / 'scintilla.zip'
    member = 'vehicles/scintilla/scintilla_interior_luxe_nm.normal.DDS'
    config = replace(rhd.DEFAULT_RHD_CONFIG, detect_on_normal_map=True, texture_job_workers=1,
                     write_preview_png=False, write_debug_overlays=False,
                     enable_glyph_evidence_cache=False, enable_correction_work_cache=False)
    with scratch_workspace(tmp_path, peak_gb=3) as work:
        archive = rhd.scan_vehicle_archive(source, work/'assets')
        loaded = rhd.load_dae(rhd.extract_archive_member(archive, 'vehicles/scintilla/scintilla.dae'))
        keys = {'scintilla_dashboard', 'scintilla_door_panel_L', 'scintilla_door_panel_R',
                'scintilla_door_panel_race_L', 'scintilla_door_panel_race_R'}
        parts = [p for p in loaded.parts if p.key in keys]
        assert {p.key for p in parts} == keys
        result = rhd.export_parts_preview(archive, loaded, parts, work/'export', config, bake=False,
                                          texture_member_scope={member}, log=lambda _: None)
        assert not result.failed_parts and not result.texture_failures
        regions = [step for texture in result.textures if texture.texture_member == member
                   for field in ('in_place_flips', 'island_flips') for step in texture.report[field]]

        def covered(x, y):
            return any(s['x'] <= x < s['x'] + s['w'] and s['y'] <= y < s['y'] + s['h'] for s in regions)

        assert covered(3130, 1652)
        # 2026-12-13: These eight points are leather pores in the real Luxe
        # normal atlas. A closed slope component alone admitted all eight.
        grain = [(3650, 2060), (3702, 643), (3615, 1113), (2850, 2644),
                 (3207, 2777), (2241, 3168), (3656, 533), (2915, 2980)]
        assert not any(covered(x, y) for x, y in grain)


@pytest.mark.skipif(not os.environ.get('BEAMXP_TEST_CSERIES'), reason='requires the ETK C-Series mod ZIP')
def test_cseries_start_button_and_embossed_dashboard_badge(tmp_path):
    source = Path(os.environ['BEAMXP_TEST_CSERIES'])
    config = replace(rhd.DEFAULT_RHD_CONFIG, detect_on_normal_map=True, texture_job_workers=1,
                     write_preview_png=False, write_debug_overlays=False)
    members = {f'vehicles/c100/c100_interior_{name}.dds' for name in ('b.color', 'n.normal')}
    with scratch_workspace(tmp_path, peak_gb=3) as work:
        archive = rhd.scan_vehicle_archive(source, work/'assets')
        loaded = rhd.load_dae(rhd.extract_archive_member(archive, 'vehicles/c100/c100.dae'))
        dashboard = next(part for part in loaded.parts if part.key == 'c100_dashboard_upper')
        result = rhd.export_parts_preview(archive, loaded, [dashboard], work/'export', config, bake=False,
                                          texture_member_scope=members, log=lambda _: None)
        assert not result.failed_parts and not result.texture_failures
        frames = {}
        for texture in result.textures:
            plan = texture.report
            if plan.get('material_layer_scope') != [['vehicles/c100/main.materials.json', 'etkc100_interior']]:
                continue
            step, = [s for s in plan['in_place_flips'] if (s['x'], s['y']) == (3859, 1176)]
            assert texture.dds_path is not None and step['exchangeable'] == 1
            frames[plan['texture']] = (step['rotated_corners'], step['rotated_axis'])
            if 'normalMap' in plan['stage_keys']:
                # 2026-12-13: The separate passenger badge has no colour
                # lettering. Its baseline and upright are oblique on the atlas.
                badge, = [s for s in plan['in_place_flips'] if (s['x'], s['y']) == (1202, 1558)]
                assert (badge['w'], badge['h']) == (49, 79)
                _, long, short = rhd.outline_frame(badge['rotated_corners'])
                reflection = rhd.outline_reflection_matrix(long, short, badge['rotated_axis'])
                axes = np.array([[-.2464, .9988], [.9692, .0481]])
                np.testing.assert_allclose(reflection @ axes, axes * [-1, 1], atol=.025)
        assert set(frames) == members
        colour, normal = frames.values()
        assert colour == normal
        corners, axis = colour
        _, long, short = rhd.outline_frame(corners)
        reflection = rhd.outline_reflection_matrix(long, short, axis)
        # 2026-12-12: Measured on the original button face. Its printed
        # baseline runs at 102.5 degrees on the atlas, its upright at 51.8.
        angles = np.radians([102.5, 51.8])
        directions = np.array([np.cos(angles), np.sin(angles)])
        np.testing.assert_allclose(reflection @ directions, directions * [-1, 1], atol=.025)


@pytest.mark.skipif(not os.environ.get('BEAMXP_TEST_VEHICLES'), reason='requires installed Ardente assets')
def test_ardente_upholstery_preserves_separate_window_switches(tmp_path):
    vehicles = Path(os.environ['BEAMXP_TEST_VEHICLES'])
    config = replace(rhd.DEFAULT_RHD_CONFIG, detect_on_normal_map=True, texture_job_workers=1,
                     write_preview_png=False, write_debug_overlays=False, enable_glyph_evidence_cache=False,
                     enable_correction_work_cache=False, enable_decoded_texture_cache=False)
    with scratch_workspace(tmp_path, peak_gb=3) as work:
        archive = rhd.scan_vehicle_archive(vehicles/'vivace.zip', work/'assets', [vehicles/'common.zip'])
        loaded = rhd.load_dae(rhd.extract_archive_member(archive, 'vehicles/vivace/ardente/ardente.dae'))
        door = next(p for p in loaded.parts if p.key == 'ardente_doorpanel_L')
        result = rhd.export_parts_preview(archive, loaded, [door], work/'export', config, bake=False,
                                          force_mirrored_part_keys={door.key}, log=lambda _: None)
        assert not result.texture_failures and not result.failed_parts
        trim_masks = set()
        checked = set()
        for texture in result.textures:
            plan = texture.report
            if plan['layer_bindings'][0]['material_key'] != 'ardente_interior':
                continue
            if 'opacityMap' in plan['stage_keys']:
                trim_masks.add(Path(plan['texture']).name)
                assert not plan['independent_opacity_marks']
                assert texture.dds_path is None
            for stage in {'baseColorMap', 'normalMap'}.intersection(plan['stage_keys']):
                checked.add(stage)
                expected = ((3892, 2500, 36, 31), (3832, 2501, 36, 31))
                boxes = {}
                for step in plan['in_place_flips']:
                    x, y, w, h = (step[key] for key in ('x', 'y', 'w', 'h'))
                    if any(x <= sx + sw / 2 < x + w and y <= sy + sh / 2 < y + h
                           for sx, sy, sw, sh in expected):
                        boxes[x, y, w, h] = (step['axis'], step.get('rotated_corners'), step.get('rotated_axis'))
                if stage == 'baseColorMap':
                    # 2026-12-12: The icons sit square on two separate pads.
                    # The L MIRROR R caption also fits its narrow strip exactly.
                    assert set(boxes) == set(expected)
                    assert all(corners is None for _, corners, _ in boxes.values())
                    caption, = [s for s in plan['in_place_flips']
                                if s['x'] <= 3877 < s['x'] + s['w'] and s['y'] <= 2423 < s['y'] + s['h']]
                    assert caption['rotated_corners'] is None and caption['exchangeable'] == 1
                else:
                    # 2026-12-12: The two printed icons have smooth switch
                    # normals beneath them. Colour must not stamp the pads.
                    assert not boxes
                    if texture.dds_path is not None:
                        area = (3820, 2490, 3940, 2540)
                        with rhd.open_texture_image(texture.dds_path) as output, rhd.open_texture_image(
                                rhd.extract_archive_member(archive, plan['texture'])) as original:
                            np.testing.assert_array_equal(np.asarray(output.convert('RGB').crop(area))[:, :, :2],
                                                          np.asarray(original.convert('RGB').crop(area))[:, :, :2])
        assert trim_masks == {f'ardente_interior_{trim}_o.data.dds' for trim in ('carpet', 'headliner', 'leather')}
        assert checked == {'baseColorMap', 'normalMap'}


@pytest.mark.skipif(not os.environ.get('BEAMXP_TEST_LC500'), reason='requires the Lexus LC500 mod ZIP')
def test_lexus_facelift_recovers_decal_text_without_replacing_colour_marks(tmp_path, monkeypatch):
    config = replace(rhd.DEFAULT_RHD_CONFIG, detect_on_normal_map=True, texture_job_workers=1,
                     write_preview_png=False, write_debug_overlays=False, enable_glyph_evidence_cache=False,
                     enable_correction_work_cache=False, enable_decoded_texture_cache=False)
    with scratch_workspace(tmp_path, peak_gb=2) as work:
        archive = rhd.scan_vehicle_archive(Path(os.environ['BEAMXP_TEST_LC500']), work/'assets')
        loaded = rhd.load_dae(rhd.extract_archive_member(archive, 'vehicles/lc500/lc500.dae'))
        part = next(p for p in loaded.parts if p.key == 'lc500_interior_facelift')
        member = 'vehicles/lc500/textures/intemis_opmap.png'
        with rhd.open_texture_image(rhd.extract_archive_member(archive, member)) as image:
            original = np.asarray(image.convert('RGBA'))
        masks = rhd.build_domain_masks(loaded, [part], {'lc500_intemissive-material'},
                                       original.shape[1::-1], config, {}, lambda _: None, {part.key})
        def correct(output):
            pixels = []
            result = rhd.build_rhd_texture(
                archive, loaded, member, output, config, part_scope=[part], material_scope=('lc500_intemissive',),
                material_layer_scope=(('vehicles/lc500/main.materials.json', 'lc500_intemis_off'),),
                masks=masks, pixel_sink=lambda _m, _p, _l, rgba: pixels.append(rgba))
            return result.report, pixels[0]

        with monkeypatch.context() as ordinary_only:
            ordinary_only.setattr(glyph_visibility, 'decal_opacity_member', lambda *_: None)
            baseline, before = correct(work/'ordinary')
        report, after = correct(work/'corrected')
        ordinary = [r for r in report['in_place_flips'] if r['stencil'] == 'mirror']
        assert len(ordinary) == 2 and ordinary == baseline['in_place_flips']
        for r in ordinary:
            x, y, w, h = (r[k] for k in ('x', 'y', 'w', 'h'))
            np.testing.assert_array_equal(before[y:y + h, x:x + w], after[y:y + h, x:x + w])
        # 2026-11-30: These rectangles cover the mode stalk, starter, HUD, fuel,
        # boot, park, gear diagram and brake hold on the mod's 512px decal atlas.
        for x, y, x1, y1 in ((453, 0, 512, 85), (13, 313, 122, 398), (153, 430, 216, 459),
                             (155, 398, 185, 431), (191, 398, 240, 431), (391, 322, 441, 391),
                             (445, 322, 512, 427), (4, 268, 46, 307)):
            np.testing.assert_array_equal(before[y:y1, x:x1], original[y:y1, x:x1])
            assert np.any(after[y:y1, x:x1, 0] != original[y:y1, x:x1, 0]), (x, y)
