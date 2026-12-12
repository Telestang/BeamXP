import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform.printed_legends import separate_printed_legends
from scripts.run_in_scratch import scratch_workspace


def selector(vertical, split_chart=False, symbols_only=False, parallel=False, whole=False):
    image = Image.new("RGB", (160, 96))
    draw = ImageDraw.Draw(image)
    hub = np.array([80, 83])
    centres = []
    for i, angle in enumerate(np.deg2rad([-60, -20, 20, 60])):
        ray = np.array([np.sin(angle), -np.cos(angle)])
        inner, outer, legend = [tuple(np.rint(hub + r * ray).astype(int)) for r in (21, 43, 56)]
        if parallel:
            inner = (outer[0], outer[1] + 22)
        draw.line((inner, outer), fill="white", width=2)
        x, y = legend
        if i >= 2 or symbols_only:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline="white", width=2)
        else:
            for dx in (-6, 0, 6):
                draw.line((x + dx - 2, y + 3, x + dx - 2, y - 3, x + dx + 2, y - 3), fill="white")
            centres.append((x, y))
    image = np.array(image)
    regions = [(20, 20, 120, 60)] if whole else [(0, 0, 80, 90), (80, 0, 80, 90)]
    owners = np.ones(image.shape[:2], np.int32)
    if split_chart:
        owners[:, 80:] = 2
    if vertical:
        image, owners = image.transpose(1, 0, 2), owners.T
        regions = [(y, x, h, w) for x, y, w, h in regions]
        centres = [(y, x) for x, y in centres]
    coverage = np.ones(image.shape[:2], bool)
    axes = np.full(coverage.shape, rhd.AXIS_VERTICAL if vertical else rhd.AXIS_HORIZONTAL, np.uint8)
    masks = rhd.DomainMasks(coverage, ~coverage, 0., 2, 0, 1, axis_map=axes)
    masks.island_labels = owners
    masks.island_stats = np.zeros((int(owners.max()) + 1, 5), dtype=int)
    stencils = [coverage[y:y+h, x:x+w] for x, y, w, h in regions]
    result, _, _ = separate_printed_legends(image, masks, regions, [None] * len(regions), stencils, 0)
    return result, regions, centres


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("whole", [False, True])
def test_selector_only_flips_lettering_at_each_setting(vertical, whole):
    result, _, centres = selector(vertical, whole=whole)
    assert sorted((x + (w - 1) / 2, y + (h - 1) / 2) for x, y, w, h in result) == sorted(centres)


def test_fragments_on_different_uv_charts_cannot_establish_a_dial():
    result, regions, _ = selector(False, split_chart=True)
    assert result == regions


def test_selector_with_only_pictograms_needs_no_texture_flip():
    result, _, _ = selector(False, symbols_only=True)
    assert result == []


def test_parallel_dividers_keep_the_ordinary_printed_legend_groups(monkeypatch):
    from mesh_segmentation_transform import printed_legends

    actual, _, _ = selector(False, parallel=True)
    monkeypatch.setattr(printed_legends, "dial_fragment", lambda *args: None)
    ordinary, _, _ = selector(False, parallel=True)
    assert actual == ordinary


def test_wentward_caption_exception_ignores_replacement_artwork_at_the_same_coordinates():
    rgba = np.broadcast_to(np.uint8(128), (4096, 4096, 4))
    masks = SimpleNamespace(mirror=np.broadcast_to(True, rgba.shape[:2]), rigid=np.broadcast_to(False, rgba.shape[:2]),
                            axis_map=np.broadcast_to(rhd.AXIS_VERTICAL, rgba.shape[:2]))
    binding = SimpleNamespace(material_key="citybus_intdetail", stage_key="baseColorMap")
    candidates = [(SimpleNamespace(key="citybus_sideconsole"), binding)]
    assert rhd._wentward_door_caption("vehicles/citybus/citybus_intdetail_b.color.dds", rgba,
                                     candidates, masks, []) is None


@pytest.mark.skipif(not os.environ.get("BEAMXP_TEST_VEHICLES"), reason="requires the stock Wentward archive")
def test_wentward_console_restores_door_caption_and_keeps_dial_settings(tmp_path):
    vehicles = Path(os.environ["BEAMXP_TEST_VEHICLES"])
    config = replace(rhd.DEFAULT_RHD_CONFIG, detect_on_normal_map=True, texture_job_workers=1,
                     enable_glyph_evidence_cache=False, enable_correction_work_cache=False,
                     enable_decoded_texture_cache=False, write_preview_png=False, write_debug_overlays=False)
    with scratch_workspace(tmp_path, peak_gb=2) as work:
        archive = rhd.scan_vehicle_archive(vehicles / "citybus.zip", work / "assets", include_surface_materials=True)
        dae = rhd.load_dae(rhd.extract_archive_member(archive, "vehicles/citybus/citybus.dae"))
        console = next(p for p in dae.parts if p.key == "citybus_sideconsole")
        layers = {m for m in rhd.texture_bindings_for_parts(archive, dae, [console]) if "intdetail_" in m}
        colour = "vehicles/citybus/citybus_intdetail_b.color.dds"
        # 2026-12-11: Include the entire rotary scale in the regression. The
        # words read along atlas V and both have to stay at their own settings.
        dial = (95, 3036, 189, 3194)
        door = (230, 3230, 257, 3354)
        with rhd.open_texture_image(rhd.extract_archive_member(archive, colour)) as image:
            stock = np.array(image.crop(dial).convert("RGB"))
            stock_door = np.array(image.crop(door).convert("RGB"))
        corrected = []

        def pixels(member, parts, bindings, rgba):
            if member == colour:
                corrected.append(tuple(rgba[y:y1, x:x1, :3].copy() for x, y, x1, y1 in (dial, door)))

        result = rhd.export_parts_preview(archive, dae, [console], work / "export", config, bake=False,
                                          texture_member_scope=layers, pixel_sink=pixels, log=lambda _: None)
        assert not result.failed_parts and not result.texture_failures
        (actual, actual_door), = corrected
        lettering = np.zeros(stock.shape[:2], bool)
        for x, y, w, h in ((144, 3046, 14, 26), (105, 3076, 25, 27)):
            area = np.s_[y-dial[1]:y-dial[1]+h, x-dial[0]:x-dial[0]+w]
            lettering[area] = True
            threshold = np.median(stock[area]) + 25
            ink = stock[area].mean(axis=2) > threshold
            assert ink.any() and not np.array_equal(ink, ink[::-1])
            np.testing.assert_array_equal(actual[area].mean(axis=2) > threshold, ink[::-1])
        np.testing.assert_array_equal(actual[~lettering], stock[~lettering])
        caption = np.s_[3238-door[1]:3345-door[1], 236-door[0]:251-door[0]]
        reflected = stock_door[caption][::-1]
        assert not np.array_equal(reflected, stock_door[caption])
        # 2026-12-11: The colour writer feathers the rectangle's outer texel.
        # All the printed strokes and their distress lie inside that fringe.
        np.testing.assert_array_equal(actual_door[caption][1:-1, 1:-1], reflected[1:-1, 1:-1])
        surround = np.ones(stock_door.shape[:2], bool)
        surround[caption] = False
        np.testing.assert_array_equal(actual_door[surround], stock_door[surround])
