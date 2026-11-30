"""2026-11-22: Hidden atlas paint must not suppress real opacity-only lettering."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from mesh_segmentation_transform import glyph_visibility as visibility
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd


@pytest.fixture
def masked_material(tmp_path, monkeypatch):
    stage = {'baseColorMap': 'colour.png', 'opacityMap': 'opacity.png'}
    material = {'version': 1.5, 'translucent': True, 'Stages': [stage, {}, {}, {}]}
    archive = SimpleNamespace(materials=[SimpleNamespace(
        materials_member='main.materials.json', key='decal', source_material=material)])
    binding = SimpleNamespace(materials_member='main.materials.json', material_key='decal', stage_key='baseColorMap')
    monkeypatch.setattr(rhd, 'resolve_archive_texture_member', lambda _archive, name, _material: name)
    monkeypatch.setattr(rhd, 'extract_archive_member', lambda _archive, member: tmp_path/member)
    return archive, [(None, binding)], material, stage, tmp_path


def test_hidden_patch_does_not_count_but_visible_ink_does(masked_material):
    archive, candidates, _material, _stage, root = masked_material
    rgba = np.full((16, 16, 4), 255, np.uint8)
    rgba[:, :, 0] = 0
    rgba[2:5, 2:5, 0] = 1
    Image.fromarray(rgba).save(root/'opacity.png')
    # 2026-11-22: Red controls visibility, even with opaque alpha/green/blue.
    regions = [(0, 0, 8, 8), (2, 2, 3, 3), (0, 0, 8, 8)]
    ink = np.zeros((8, 8), bool)
    ink[2:5, 2:5] = True
    keep = visibility.visible_region_indices(archive, candidates, 'colour.png', regions,
                                             [None, None, ink], (16, 16), rhd.DEFAULT_RHD_CONFIG)
    assert keep == [1, 2]


@pytest.mark.parametrize('change', ['opaque', 'uv1', 'different_uv', 'animated', 'detail', 'layers'])
def test_non_comparable_opacity_does_not_discard_ordinary_marks(masked_material, change):
    archive, candidates, material, stage, _root = masked_material
    if change == 'opaque':
        material['translucent'] = False
    elif change == 'uv1':
        stage.update(diffuseMapUseUV=1, opacityMapUseUV=1)
    elif change == 'different_uv':
        stage['opacityMapUseUV'] = 1
    elif change == 'animated':
        stage['animFlags'] = 1
    elif change == 'detail':
        stage['opacityDetailMap'] = 'detail.png'
    else:
        material['activeLayers'] = 2
    assert visibility.visible_region_indices(archive, candidates, 'colour.png', [(0, 0, 8, 8)],
                                             [None], (16, 16), rhd.DEFAULT_RHD_CONFIG) == [0]
    assert visibility.decal_opacity_member(archive, ('main.materials.json', 'decal')) is None


def test_opacity_resolution_is_matched_before_checking_ink(masked_material):
    archive, candidates, _material, _stage, root = masked_material
    mask = np.zeros((8, 8, 3), np.uint8)
    mask[:4, :4, 0] = 255
    Image.fromarray(mask).save(root/'opacity.png')
    assert visibility.visible_region_indices(archive, candidates, 'colour.png', [(0, 0, 8, 8), (8, 8, 8, 8)],
                                             [None, None], (16, 16), rhd.DEFAULT_RHD_CONFIG) == [0]


def test_unreadable_visibility_is_not_silently_treated_as_no_glyphs(masked_material):
    archive, candidates, _material, _stage, _root = masked_material
    with pytest.raises(FileNotFoundError):
        visibility.visible_region_indices(archive, candidates, 'colour.png', [(0, 0, 8, 8)],
                                          [None], (16, 16), rhd.DEFAULT_RHD_CONFIG)


def test_independent_marks_respect_final_rigid_faces_islands_and_donation_routes():
    boxes = tuple((x, 4, 4, 4) for x in (2, 8, 14, 20))
    marks = rhd.SharedLayerRegionEvidence(
        (32, 16), boxes, (None,) * 4, (np.ones((4, 4), bool),) * 4,
        target_stage_keys=('baseColorMap',), independent_opacity=True)
    ledger = rhd.SharedLayerRegionLedger({'opacity': marks})
    mirror = np.ones((16, 32), bool)
    rigid = np.zeros_like(mirror)
    rigid[4, 8] = True
    masks = rhd.DomainMasks(mirror & ~rigid, rigid, 0, 0, 0, 1)
    flipped = np.zeros_like(mirror)
    flipped[7, 17] = True
    def donated(stage):
        return [box for box, _, _ in visibility.independent_marks(
            ledger, 'other', (stage,), masks, flipped, [boxes[0]], rhd.DEFAULT_RHD_CONFIG)]
    assert donated('baseColorMap') == [boxes[-1]]
    assert donated('normalMap') == []
