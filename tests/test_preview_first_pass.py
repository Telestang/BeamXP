"""2026-11-19: New scenes paint placed source meshes before correction work."""

import copy
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_preview_payload import context as preview_context
from test_preview_payload import conversion_with

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.preview_source_cache import adopt_placements, capture_placements


def forbidden(*_args, **_kwargs):
    raise AssertionError('First paint waited for correction/analysis work')


@pytest.mark.parametrize('mode', [core.MODE_SKIP, core.MODE_TRANSLATE, core.MODE_MIRROR, core.MODE_MIRROR_STRUCTURAL])
def test_first_pass_uses_real_source_placement_without_physical_or_texture_planning(tmp_path, monkeypatch, mode):
    context = preview_context(tmp_path)
    conversion = conversion_with({'mesh_L': {'mode': mode, 'mirrorSource': 'mesh_R', 'textureCorrection': True}})
    reference = core.full_vehicle_preview_payload(context, conversion, 'trim', tmp_path / 'complete')
    original = copy.deepcopy(conversion)
    for name in ('beamxp.structural_fallback.preview_recipe', 'beamxp.exhaust.service.apply_preview',
                 'beamxp.steering_columns.references_for_config', 'beamxp.build_correction_preview.attach_jobs',
                 'beamxp.preview_reuse.build_preview_scene'):
        monkeypatch.setattr(name, forbidden)
    monkeypatch.setitem(core.full_vehicle_preview_payload.__globals__, 'preview_trigger_boxes', forbidden)
    monkeypatch.setattr(core, 'preview_entries_for_config', forbidden)
    assembler = Mock()
    assembler.build.side_effect = lambda *_args: SimpleNamespace()
    scene = BuildAndPreviewMixin._mesh_scene_worker(context, conversion, 'trim', assembler=assembler, source_only=True)
    assert scene.texture_payload['instances'] == reference['instances']
    assert scene.texture_payload['trigger_boxes'] == []
    assert 'steering_columns' not in scene.texture_payload
    assert scene.texture_payload['texture_correction_pending']
    assert scene.texture_payload['physical_preparation_pending']
    assert scene.pose_instances == reference['instances']
    assert scene.source_preview and not hasattr(scene, 'prepared_texture_result')
    assert scene.source_material_identity
    assert ('mesh_L' in scene.source_material_pending) == (mode in core.TEXTURE_CORRECTION_MODES)
    assert conversion == original


def source_context():
    return SimpleNamespace(_preparation_source_key=b'bytes', part_body_index={'part': 'body'}, objects={'mesh': object()})


def test_source_handoff_rebases_inactive_ids_and_merges_bounded_assembly_records():
    from beamxp.optional_preview_cache import FITMENT_VERSION, INVENTORY_VERSION
    first, final = source_context(), source_context()
    first._inactive_mesh_inventory = (INVENTORY_VERSION, id(first.part_body_index), 1, id(first.objects), ('config',)), {'meshes': ('mesh',)}
    first._inactive_fitment_inventory = (FITMENT_VERSION, id(first.part_body_index), 1, id(first.objects), ('config',), ('mesh',), 1024, 256, True), 'witnesses'
    first._preview_source_assemblies = 'source', OrderedDict({b'latest': b'nodes'})
    final._preview_source_assemblies = 'source', OrderedDict((str(i).encode(), b'nodes') for i in range(16))
    cached = capture_placements(first)
    adopt_placements(final, cached)
    assert final._inactive_mesh_inventory[0][1:4] == (id(final.part_body_index), 1, id(final.objects))
    assert final._inactive_fitment_inventory[0][1:4] == (id(final.part_body_index), 1, id(final.objects))
    assert final._inactive_fitment_inventory[1] == 'witnesses'
    assert len(final._preview_source_assemblies[1]) == 16
    assert b'0' not in final._preview_source_assemblies[1] and b'latest' in final._preview_source_assemblies[1]
    assert b'0' not in cached['assemblies'][1]
    assert first._inactive_fitment_inventory[0][1] == id(first.part_body_index)


@pytest.mark.parametrize('fingerprint', [None, b'other-source'])
def test_source_handoff_rejects_different_or_unqualified_source(fingerprint):
    first, final = source_context(), source_context()
    first._preview_source_assemblies = 'source', OrderedDict({b'pc': b'nodes'})
    final._preparation_source_key = fingerprint
    adopt_placements(final, capture_placements(first))
    assert not hasattr(final, '_preview_source_assemblies')
