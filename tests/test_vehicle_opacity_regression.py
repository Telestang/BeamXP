"""2026-11-30: Opt-in regressions for the installed Ardente and Lexus LC500 archives."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mesh_segmentation_transform import glyph_visibility
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from scripts.run_in_scratch import scratch_workspace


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
        switch_boxes = []
        for texture in result.textures:
            plan = texture.report
            if plan['layer_bindings'][0]['material_key'] != 'ardente_interior':
                continue
            if 'opacityMap' in plan['stage_keys']:
                trim_masks.add(Path(plan['texture']).name)
                assert not plan['independent_opacity_marks']
                assert texture.dds_path is None
            if 'baseColorMap' in plan['stage_keys']:
                switch_boxes.extend((r['x'], r['y'], r['w'], r['h']) for r in plan['in_place_flips'])
        assert trim_masks == {f'ardente_interior_{trim}_o.data.dds' for trim in ('carpet', 'headliner', 'leather')}
        # 2026-11-30: The left door has two neighbouring 36x31 icons on the
        # 4096 colour atlas. A single flip over the bezel exchanges their order.
        assert (3892, 2500, 36, 31) in switch_boxes
        assert (3832, 2501, 36, 31) in switch_boxes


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
