"""2026-11-19: Resident pose edits preserve textures and match rebuilt geometry."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp import mesh_preview
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin
from beamxp.preview_pose import mirror_scene, needs_preparation, transform_scene


def snapshot(mode='skip', *, inactive=False, hand='RHD', offsets=None):
    return json.dumps({'config': 'base', 'inactive': inactive, 'extra': [], 'conversion': {
        'fixJbeamStructures': False,
        'variants': {'base': {'sourceHandOverride': 'LHD' if hand == 'RHD' else 'RHD'}},
        'parts': {'part': {'mode': mode, **(offsets or {})}}}})


def fixture(*, inactive=False, hand='RHD', kind='flex', offsets=None):
    vertices = np.array([[0.3, 0.1, 0.4], [1.2, 0.7, 0.2], [0.4, 1.1, 0.9]], dtype=np.float32)
    geometry = mesh_preview.DaeGeometry(
        geoms={'g': (vertices, np.array([[0, 1, 2]], dtype=np.int32))},
        nodes={'node': [(np.eye(4), 'g')]}, node_matrices={'node': np.eye(4)})
    rows = []
    for mesh, x in [('part', 2), ('part', -3), ('untouched', 4)]:
        world = np.array([[0, -1, 0, x], [1, 0, 0, -2], [0, 0, 1, 0.6], [0, 0, 0, 1]], dtype=float)
        rows.append({'mesh': mesh, 'node': 'node', 'dae': 0, 'kind': kind, 'mode': 'skip',
                     'instance_ref': f'{mesh}@@{x}', 'matrix': world.reshape(-1).tolist(),
                     'stock_matrix': world.reshape(-1).tolist()})
    payload = {'target_hand': hand, 'pose_auto_delta_magnitude': 1.4,
               'dae_files': [{'geometry': geometry}], 'instances': rows}
    scene = mesh_preview.build_scene(payload)
    scene.texture_payload = payload
    scene.preview_snapshot = snapshot(inactive=inactive, hand=hand, offsets=offsets)
    scene.texture_sources = ('resident materials',)
    scene.texture_work_identity = ('same pixel work',)
    return scene


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("mounts", ["display_layout_meshes", "projector_mount_meshes"])
def test_host_edit_refreshes_its_fitted_overlay_or_light(draft, mounts):
    from beamxp.preview_pose_draft import draft_scene

    scene = fixture()
    scene.texture_payload[mounts] = ["part", "untouched"]
    update = draft_scene if draft else transform_scene
    assert update(core, SimpleNamespace(), scene, snapshot("mirror")) is None


@pytest.mark.parametrize('draft', [False, True])
def test_plate_winding_tracks_resident_mirror_and_skip(draft):
    from beamxp.preview_pose_draft import draft_scene

    scene = fixture()
    payload = scene.texture_payload
    payload['instances'][0]['plate_side'] = 'rear'
    geometry = payload['dae_files'][0]['geometry']
    geometry.symbols = {'g': [(0, 1, 'plate')]}
    geometry.nodes['node'] = [(np.diag([-1., 1., 1., 1.]), 'g')]
    scene = mesh_preview.build_scene(payload)
    scene.texture_payload, scene.preview_snapshot = payload, snapshot()
    update = draft_scene if draft else transform_scene
    assert scene.plate_winding == {0: (True, True)}
    mirrored = update(core, SimpleNamespace(), scene, snapshot('mirror'))
    assert mirrored.plate_winding == {0: (False, True)}
    assert scene.plate_winding == {0: (True, True)}
    restored = update(core, SimpleNamespace(), mirrored, snapshot('skip'))
    assert restored.plate_winding == mesh_preview.build_scene(restored.texture_payload).plate_winding


@pytest.mark.parametrize('inactive', [False, True])
@pytest.mark.parametrize('hand', ['LHD', 'RHD'])
@pytest.mark.parametrize('kind', ['prop', 'flex'])
def test_resident_mirror_matches_rebuild_and_repeated_toggles_do_not_drift(monkeypatch, inactive, hand, kind):
    offsets = {'translateOffset': .3, 'translateOffsetY': -.1, 'translateOffsetZ': .2}
    scene = fixture(inactive=inactive, hand=hand, kind=kind, offsets=offsets)
    original = scene.verts_converted.copy()
    encoded = snapshot('mirror', inactive=inactive, hand=hand, offsets=offsets)
    rebuild = mesh_preview.build_scene
    monkeypatch.setattr(mesh_preview, 'build_scene', Mock(side_effect=AssertionError('Must not rebuild')))
    monkeypatch.setattr(core, 'full_vehicle_preview_payload', Mock(side_effect=AssertionError('Must not resolve vehicle')))
    changed = mirror_scene(core, SimpleNamespace(), scene, encoded)
    assert changed is not None
    expected = rebuild(changed.texture_payload)
    for name in ('verts_converted', 'normals_converted', 'color_ids'):
        np.testing.assert_allclose(getattr(changed, name), getattr(expected, name), atol=1e-6)
    for name in ('verts_stock', 'normals_stock', 'uvs', 'uvs1', 'triangles', 'surfaces', 'texture_sources'):
        assert getattr(changed, name) is getattr(scene, name)
    np.testing.assert_array_equal(scene.verts_converted, original)
    assert changed.incremental_base() is scene
    assert changed.incremental_meshes == {'part', 'part@@2', 'part@@-3'}
    assert changed.texture_work_identity == scene.texture_work_identity
    for _ in range(10):
        changed = mirror_scene(core, SimpleNamespace(), changed, scene.preview_snapshot)
        np.testing.assert_array_equal(changed.verts_converted, original)
        changed = mirror_scene(core, SimpleNamespace(), changed, encoded)
        np.testing.assert_allclose(changed.verts_converted, expected.verts_converted, atol=1e-6)


@pytest.mark.parametrize('change', ['texture', 'corrected', 'relocated', 'replacement', 'pipe',
                                    'view', 'config', 'missing', 'stale', 'source'])
def test_dependent_or_unavailable_geometry_cannot_use_raw_mirror(change):
    scene = fixture()
    before, after = json.loads(scene.preview_snapshot), json.loads(snapshot('mirror'))
    if change == 'texture':
        for value in (before, after): value['conversion']['parts']['part']['textureCorrection'] = True
    elif change == 'corrected': scene.corrected_geometry_meshes = ('part',)
    elif change == 'relocated': scene.texture_payload['instances'][0]['relocated'] = True
    elif change == 'replacement': scene.texture_payload['instances'][0]['row_mesh'] = 'twin'
    elif change == 'pipe':
        for value in (before, after): value['conversion']['exhaustReroute'] = {'enabled': True, 'pipes': [{'mesh': 'part'}]}
    elif change == 'view': scene.texture_payload['instances'][0]['view'] = 'converted'
    elif change == 'config': after['config'] = 'different'
    elif change == 'missing': scene.texture_payload['instances'] = []
    elif change == 'stale': scene.texture_payload['instances'][0]['mode'] = 'translate'
    elif change == 'source': after['conversion']['parts']['part']['mirrorSource'] = 'other'
    scene.preview_snapshot = json.dumps(before)
    assert mirror_scene(core, SimpleNamespace(), scene, json.dumps(after)) is None


def test_ui_applies_edit_without_uploading_textures_or_rebuilding_scene():
    scene = fixture()
    renderer = SimpleNamespace(_update_scene_buffers=Mock(return_value=True))
    viewer = SimpleNamespace(scene=scene, renderer=renderer, request_render=Mock(), _texture_upload_generation=7)
    viewer.update_scene_pose = lambda value: mesh_preview.MeshPreview.update_scene_pose(viewer, value)
    app = SimpleNamespace(viewer=viewer, context=SimpleNamespace(), _preview_pending_meshes=frozenset())
    assert BuildAndPreviewMixin._try_preview_pose_update(app, snapshot('mirror'))
    assert renderer._update_scene_buffers.call_count == 1
    assert viewer._texture_upload_generation == 7
    assert viewer.scene is not scene
    viewer.request_render.assert_called_once()
    app._preview_pending_meshes = {'part'}
    assert BuildAndPreviewMixin._try_preview_pose_update(app, snapshot())


@pytest.mark.parametrize('mode', ['translate', 'mirrorPosition'])
def test_mirroring_an_already_moved_mesh_uses_stock_positions(mode):
    scene = fixture()
    scene.preview_snapshot = snapshot(mode)
    for row in scene.texture_payload['instances']:
        if row['mesh'] == 'part':
            row['mode'] = mode
    scene.verts_converted = scene.verts_converted + 12
    changed = mirror_scene(core, SimpleNamespace(), scene, snapshot('mirror'))
    assert changed is not None
    for _t0, _t1, start, end in scene.groups['part']:
        expected = scene.verts_stock[start:end] * [-1, 1, 1]
        np.testing.assert_array_equal(changed.verts_converted[start:end], expected)


def test_immediate_mirror_keeps_resident_maps_visible_during_dependent_checks():
    scene = fixture()
    changed = mirror_scene(core, SimpleNamespace(), scene, snapshot('mirror'))
    viewer = SimpleNamespace(scene=changed, set_texture_correction_pending=Mock(), set_texture_pending=Mock())
    context = object()
    app = SimpleNamespace(context=context, viewer=viewer, worker_running=False,
        _preview_update_key=(id(context), scene.preview_snapshot), _preview_pending_meshes=frozenset(),
        _set_texture_activity=Mock())
    TexturePreparationMixin._begin_preview_update(app, changed.preview_snapshot)
    assert app._preview_pending_meshes == frozenset()
    viewer.set_texture_pending.assert_called_once_with(False)
    assert app._preview_geometry_pending


def test_return_to_inflight_recipe_updates_display_before_same_hash_shortcut():
    scene = fixture()
    changed = mirror_scene(core, SimpleNamespace(), scene, snapshot('mirror'))
    viewer = SimpleNamespace(scene=changed)
    def update(value):
        viewer.scene = value
        return True
    viewer.update_scene_pose = update
    app = SimpleNamespace(context=SimpleNamespace(), viewer=viewer, viewer_supports_scene=True,
        variant_detection_complete=True, mesh_scene_hash=scene.preview_snapshot, mesh_scene_running=True,
        conversion={'fixJbeamStructures': True},
        _mesh_scene_snapshot=lambda: scene.preview_snapshot, _begin_preview_update=Mock())
    BuildAndPreviewMixin._schedule_mesh_scene(app)
    np.testing.assert_array_equal(viewer.scene.verts_converted, scene.verts_converted)
    assert viewer.scene.preview_snapshot == scene.preview_snapshot


def test_independent_mirror_finishes_without_dispatching_preview_or_texture_work():
    scene = fixture(inactive=True)
    viewer = SimpleNamespace(scene=scene)
    def update(value):
        viewer.scene = value
        return True
    viewer.update_scene_pose = update
    encoded = snapshot('mirror', inactive=True)
    app = SimpleNamespace(context=SimpleNamespace(), viewer=viewer, viewer_supports_scene=True,
        variant_detection_complete=True, mesh_scene_hash=scene.preview_snapshot, mesh_scene_running=False,
        mesh_scene_seq=10, conversion=json.loads(encoded)['conversion'],
        _mesh_scene_snapshot=lambda: encoded, _begin_preview_update=Mock(), _start_mesh_scene=Mock(),
        _schedule_texture_preparation=Mock())
    BuildAndPreviewMixin._schedule_mesh_scene(app, immediate=True)
    assert app.mesh_scene_hash == encoded and not app.mesh_scene_running
    assert 'physical_preparation_pending' not in viewer.scene.texture_payload
    app._begin_preview_update.assert_not_called()
    app._start_mesh_scene.assert_not_called()
    app._schedule_texture_preparation.assert_not_called()


@pytest.mark.parametrize('dependency', ['physics', 'pipe', 'trigger', 'texture', 'job', 'corrected'])
def test_dependent_companions_still_get_completion_checks(dependency):
    scene = fixture()
    conversion = json.loads(scene.preview_snapshot)['conversion']
    if dependency == 'physics': conversion['fixJbeamStructures'] = True
    elif dependency == 'pipe': conversion['exhaustReroute'] = {'enabled': True, 'pipes': [{'mesh': 'other'}]}
    elif dependency == 'trigger': scene.texture_payload['trigger_boxes'] = [{'follow': {'host': 'part'}}]
    elif dependency == 'texture': conversion['parts']['other'] = {'textureCorrection': True}
    elif dependency == 'job': scene.texture_payload['texture_correction_jobs'] = [{'source': 'other.dae'}]
    elif dependency == 'corrected': scene.corrected_geometry_meshes = ('other',)
    assert needs_preparation(core, conversion, scene)


def rebuilt_pose(scene, encoded):
    payload = {**scene.texture_payload, 'instances': copy.deepcopy(scene.texture_payload['instances'])}
    recipe = json.loads(encoded)['conversion']
    for row in payload['instances']:
        settings = recipe['parts'].get(row['mesh'], {})
        mode = settings.get('mode', 'skip')
        world = np.asarray(row['stock_matrix']).reshape(4, 4).copy()
        if mode != 'skip':
            default = (abs(recipe['delta']['magnitude']) if recipe.get('delta', {}).get('manual')
                       else payload['pose_auto_delta_magnitude']) if mode == 'translate' else 0.
            magnitude = settings.get('translateOffset')
            delta = (default if magnitude in (None, '') else float(magnitude))
            if payload['target_hand'] == 'RHD': delta = -delta
            if mode == 'mirror': world[0] *= -1
            elif mode == 'mirrorPosition': world[0, 3] *= -1
            world[:3, 3] += [delta, float(settings.get('translateOffsetY') or 0),
                            float(settings.get('translateOffsetZ') or 0)]
        row.update(mode=mode, matrix=world.reshape(-1).tolist())
    expected = mesh_preview.build_scene(payload)
    expected.texture_payload = payload
    expected.preview_snapshot = encoded
    return expected


@pytest.mark.parametrize('hand', ['LHD', 'RHD'])
@pytest.mark.parametrize('mode', ['skip', 'translate', 'mirror', 'mirrorPosition'])
@pytest.mark.parametrize('offsets', [{}, {'translateOffset': -.3, 'translateOffsetY': .2, 'translateOffsetZ': -.1}])
def test_all_rigid_transitions_match_full_builder_without_source_io(monkeypatch, hand, mode, offsets):
    scene = fixture(hand=hand)
    # 2026-11-19: Exercise ordinal names as well as explicit instance references.
    for row in scene.texture_payload['instances']: row.pop('instance_ref')
    scene = rebuilt_pose(scene, snapshot(hand=hand))
    for previous in ('skip', 'translate', 'mirror', 'mirrorPosition'):
        before = snapshot(previous, hand=hand, offsets={'translateOffset': .7})
        original = rebuilt_pose(scene, before)
        encoded = snapshot(mode, hand=hand, offsets=offsets)
        expected = rebuilt_pose(original, encoded)
        with monkeypatch.context() as guard:
            for name in ('full_vehicle_preview_payload', 'auto_delta_magnitude'):
                guard.setattr(core, name, Mock(side_effect=AssertionError('No source resolution on Tk')))
            guard.setattr(mesh_preview, 'build_scene', Mock(side_effect=AssertionError('No scene rebuild')))
            changed = transform_scene(core, SimpleNamespace(), original, encoded)
        assert changed is not None
        for field in ('verts_stock', 'verts_converted', 'normals_stock', 'normals_converted', 'color_ids'):
            np.testing.assert_allclose(getattr(changed, field), getattr(expected, field), atol=1e-6)
        assert changed.modes == expected.modes
        for actual, wanted in zip(changed.texture_payload['instances'], expected.texture_payload['instances']):
            np.testing.assert_allclose(actual['matrix'], wanted['matrix'], atol=1e-12)
        assert changed.uvs is original.uvs and changed.triangles is original.triangles


@pytest.mark.parametrize('offset', [None, 0., .6])
def test_shared_delta_and_per_axis_edits_reuse_geometry(offset):
    scene = fixture()
    original = json.loads(snapshot('translate', offsets={'translateOffset': offset}))
    current = rebuilt_pose(scene, json.dumps(original))
    for value in (-2.3, .5, 0.):
        updated = copy.deepcopy(original)
        updated['conversion']['delta'] = {'manual': True, 'magnitude': value}
        for axis in ('Y', 'Z'):
            updated['conversion']['parts']['part'][f'translateOffset{axis}'] = value / 3
        encoded = json.dumps(updated)
        changed = transform_scene(core, SimpleNamespace(), current, encoded)
        assert changed is not None
        expected = rebuilt_pose(scene, encoded)
        np.testing.assert_allclose(changed.verts_converted, expected.verts_converted, atol=1e-6)
        current = changed
    restored = transform_scene(core, SimpleNamespace(), current, json.dumps(original))
    np.testing.assert_allclose(restored.verts_converted, rebuilt_pose(scene, json.dumps(original)).verts_converted, atol=1e-6)


def test_dormant_texture_checkbox_does_not_block_skip_move_changes():
    scene = fixture(offsets={'textureCorrection': True})
    changed = transform_scene(core, SimpleNamespace(), scene, snapshot('translate', offsets={'textureCorrection': True}))
    assert changed is not None
    moved = transform_scene(core, SimpleNamespace(), changed, snapshot('translate', offsets={
        'textureCorrection': True, 'translateOffsetY': .7}))
    assert moved is not None
    assert transform_scene(core, SimpleNamespace(), moved, snapshot('mirror', offsets={'textureCorrection': True})) is None


@pytest.mark.parametrize('split', [False, True])
def test_corrected_and_adopted_geometry_nudges_keep_layout_without_drift(split):
    raw = rebuilt_pose(fixture(kind='prop'), snapshot('mirror', offsets={'textureCorrection': True}))
    rendered = {**raw.texture_payload, 'instances': []}
    for row in raw.texture_payload['instances']:
        if row['mesh'] != 'part':
            rendered['instances'].append(row)
            continue
        matrix = np.asarray(row['matrix']).reshape(4, 4).copy()
        # 2026-11-19: Model an adopted local rotation and translation, which
        # must survive nudges instead of being replaced with mirrored stock.
        correction = np.array([[1, 0, 0, .1], [0, 0, -1, .2], [0, 1, 0, -.3], [0, 0, 0, 1.]])
        matrix = (matrix @ correction).reshape(-1).tolist()
        if split:
            rendered['instances'].append({**row, 'view': 'stock'})
        rendered['instances'].append({**row, 'matrix': matrix,
            **({'stock_matrix': matrix, 'view': 'converted'} if split else {})})
    scene = mesh_preview.build_scene(rendered)
    scene.texture_payload = raw.texture_payload
    scene.pose_instances = rendered['instances']
    scene.corrected_geometry_meshes = ('part',)
    scene.preview_snapshot = raw.preview_snapshot
    current = scene
    for _ in range(4):
        for offsets in ({'translateOffset': .3, 'translateOffsetY': -.7, 'translateOffsetZ': .9}, {}):
            encoded = snapshot('mirror', offsets={'textureCorrection': True, **offsets})
            changed = transform_scene(core, SimpleNamespace(), current, encoded)
            assert changed is not None
            expected_payload = {**rendered, 'instances': copy.deepcopy(rendered['instances'])}
            shift = [-offsets.get('translateOffset', 0), offsets.get('translateOffsetY', 0), offsets.get('translateOffsetZ', 0)]
            for row in expected_payload['instances']:
                if row['mesh'] != 'part' or row.get('view') == 'stock': continue
                matrix = np.asarray(row['matrix']).reshape(4, 4)
                matrix[:3, 3] += shift
                row['matrix'] = matrix.reshape(-1).tolist()
                if split: row['stock_matrix'] = row['matrix']
            expected = mesh_preview.build_scene(expected_payload)
            for field in ('verts_stock', 'verts_converted', 'normals_converted', 'color_ids'):
                np.testing.assert_allclose(getattr(changed, field), getattr(expected, field), atol=1e-6)
            assert changed.uvs is scene.uvs and changed.triangles is scene.triangles
            assert changed.pose_basis is scene
            current = changed
        np.testing.assert_array_equal(current.verts_converted, scene.verts_converted)


def trigger_fixture():
    raw = fixture()
    vertices, faces = core.trigger_shape_mesh((.2, .3, .4), np.eye(3), {'x': 1., 'y': 2., 'z': 3.}, 'box')
    box = {'id': 'switch', 'at': [.2, .3, .4], 'vertices': vertices, 'vertices_stock': vertices,
           'faces': faces, 'mode': 'skip', 'action': 'skip'}
    payload = {**raw.texture_payload, 'trigger_boxes': [box]}
    scene = mesh_preview.build_scene(payload)
    scene.texture_payload = payload
    before = json.loads(raw.preview_snapshot)
    before['conversion']['triggers'] = [{'id': 'switch', 'at': box['at'], 'mode': 'skip'}]
    scene.preview_snapshot = json.dumps(before)
    return scene


@pytest.mark.parametrize('hand', ['LHD', 'RHD'])
@pytest.mark.parametrize('offsets', [{}, {'offset': -.4, 'offsetY': .8, 'offsetZ': -.2},
                                    {'offset': 0., 'offsetY': .8, 'offsetZ': -.2}])
def test_trigger_pose_edits_retain_meshes_and_finish_without_preparation(hand, offsets):
    current = original = trigger_fixture()
    original.texture_payload['target_hand'] = hand
    for mode in ('translate', 'mirror', 'skip', 'translate'):
        after = json.loads(current.preview_snapshot)
        after['conversion']['triggers'][0].update(mode=mode, **offsets)
        encoded = json.dumps(after)
        changed = transform_scene(core, SimpleNamespace(), current, encoded)
        assert changed is not None
        box = copy.deepcopy(original.texture_payload['trigger_boxes'][0])
        x = offsets.get('offset', 1.4 if mode == 'translate' else 0)
        delta = [x if hand == 'LHD' else -x, offsets.get('offsetY', 0), offsets.get('offsetZ', 0)]
        box.update(mode=mode, action=mode, vertices=core.converted_trigger_corners(box['vertices_stock'], mode, delta))
        expected = mesh_preview.build_scene({**original.texture_payload, 'trigger_boxes': [box]})
        for field in ('verts_converted', 'normals_converted', 'color_ids'):
            np.testing.assert_allclose(getattr(changed, field), getattr(expected, field), atol=1e-6)
        assert changed.modes == expected.modes
        assert changed.uvs is original.uvs and changed.triangles is original.triangles
        assert not needs_preparation(core, {'fixJbeamStructures': True}, changed)
        changed.texture_payload.pop('physical_preparation_pending')
        current = changed


def test_trigger_updates_do_not_finish_an_earlier_mesh_update():
    scene = trigger_fixture()
    scene.texture_payload['physical_preparation_pending'] = True
    after = json.loads(scene.preview_snapshot)
    after['conversion']['triggers'][0]['mode'] = 'mirror'
    changed = transform_scene(core, SimpleNamespace(), scene, json.dumps(after))
    assert needs_preparation(core, after['conversion'], changed)


def test_cached_follow_tracks_host_and_reuses_proven_attachment():
    scene = trigger_fixture()
    record = json.loads(scene.preview_snapshot)
    record['conversion']['triggers'][0].update(mode='follow', host='part')
    scene.preview_snapshot = json.dumps(record)
    scene.texture_payload['trigger_boxes'][0].update(mode='follow', action='follow', follow={
        'host': 'part', 'mode': 'skip', 'matrix': np.eye(4).tolist(), 'transform': np.eye(4).tolist()})
    for mode in ('translate', 'mirror', 'skip'):
        record['conversion']['parts']['part'].update(mode=mode, translateOffsetY=.2)
        changed = transform_scene(core, SimpleNamespace(), scene, json.dumps(record))
        assert changed is not None
        box = changed.texture_payload['trigger_boxes'][0]
        expected = core.converted_trigger_corners(box['vertices_stock'], mode, (-1.4 if mode == 'translate' else 0, .2, 0))
        np.testing.assert_allclose(box['vertices'], expected, atol=1e-6)
        scene = changed
    record['conversion']['triggers'][0]['host'] = 'unknown'
    assert transform_scene(core, SimpleNamespace(), scene, json.dumps(record)) is None


def test_stationary_frame_follow_only_rechecks_its_meshes_and_restored_answers():
    from beamxp.preview_trigger_pose import trigger_edits

    scene = trigger_fixture()
    old = json.loads(scene.preview_snapshot)['conversion']
    old['triggers'][0]['mode'] = 'follow'
    box = scene.texture_payload['trigger_boxes'][0]
    attachment = {'host': None, 'kind': 'frame', 'mode': 'skip', 'transform': np.eye(4).tolist(),
                  'frame_meshes': ['panel', 'badge']}
    box.update(action='follow', mode='follow', follow=attachment)
    def edits(meshes, previous=old):
        return trigger_edits(core, SimpleNamespace(), scene, previous, old, meshes, False)
    assert edits({'unrelated'}) == []
    for mesh in ('panel', 'badge', 'badge@@["part","/trim","flexbodies",1]'):
        assert edits({mesh}) is None
    box.update(mode='skip', action='skip', pose_follow=box.pop('follow'))
    disabled = copy.deepcopy(old)
    disabled['triggers'][0]['mode'] = 'skip'
    assert edits(set(), disabled) is None
    box.pop('pose_follow')
    box.update(mode='follow', action='skip', follow_unresolved=True)
    assert edits({'badge'}) is None
    legacy = copy.deepcopy(old)
    legacy['triggers'][0]['at'][0] += .1
    assert trigger_edits(core, SimpleNamespace(), scene, legacy, legacy, {'badge'}, False) is None


def test_swapped_follow_rechecks_edits_at_both_ends_and_restored_answers():
    from beamxp.preview_trigger_pose import trigger_edits

    scene = trigger_fixture()
    conversion = json.loads(scene.preview_snapshot)['conversion']
    conversion['triggers'][0]['mode'] = 'follow'
    box = scene.texture_payload['trigger_boxes'][0]
    box.update(action='follow', mode='follow', follow={'host': 'left', 'swap_receiver': 'right'})
    for mesh in ('left', 'right', 'right@@["part","/door","flexbodies",2]'):
        assert trigger_edits(core, None, scene, conversion, conversion, {mesh}, False) is None
    assert trigger_edits(core, None, scene, conversion, conversion, {'other'}, True) == []
    box.update(action='skip', mode='skip', pose_follow=box.pop('follow'))
    old = copy.deepcopy(conversion)
    old['triggers'][0]['mode'] = 'skip'
    assert trigger_edits(core, None, scene, old, conversion, set(), False) is None


def test_independent_trigger_edit_skips_scene_and_texture_workers_even_with_physics():
    scene = trigger_fixture()
    viewer = SimpleNamespace(scene=scene)
    def update(value):
        viewer.scene = value
        return True
    viewer.update_scene_pose = update
    after = json.loads(scene.preview_snapshot)
    after['conversion']['triggers'][0]['mode'] = 'mirror'
    after['conversion']['fixJbeamStructures'] = True
    before = json.loads(scene.preview_snapshot)
    before['conversion']['fixJbeamStructures'] = True
    scene.preview_snapshot = json.dumps(before)
    encoded = json.dumps(after)
    app = SimpleNamespace(context=SimpleNamespace(), viewer=viewer, viewer_supports_scene=True,
        variant_detection_complete=True, mesh_scene_hash=scene.preview_snapshot, mesh_scene_running=False,
        mesh_scene_seq=10, conversion=after['conversion'], _preview_pending_meshes=None,
        _mesh_scene_snapshot=lambda: encoded, _begin_preview_update=Mock(), _start_mesh_scene=Mock(),
        _schedule_texture_preparation=Mock())
    BuildAndPreviewMixin._schedule_mesh_scene(app, immediate=True)
    assert app.mesh_scene_hash == encoded
    app._begin_preview_update.assert_not_called()
    app._start_mesh_scene.assert_not_called()
    app._schedule_texture_preparation.assert_not_called()


def test_corrected_scene_keeps_identity_for_later_direct_edits():
    from beamxp.corrected_preview_scene import apply_corrections

    scene = fixture()
    scene.texture_uv_scope = ()
    scene.preview_identity = (42, 'source')
    corrected, _materials = apply_corrections(scene, (), [])
    assert corrected.preview_snapshot == scene.preview_snapshot
    assert corrected.preview_identity == scene.preview_identity
    assert corrected.pose_instances == scene.texture_payload['instances']
    assert transform_scene(core, SimpleNamespace(), corrected, snapshot('translate')) is not None


def test_texture_completion_preserves_newer_trigger_pose_without_restarting_work():
    scene = trigger_fixture()
    scene.texture_sources = scene.texture_uv_scope = ()
    after = json.loads(scene.preview_snapshot)
    after['conversion']['triggers'][0]['mode'] = 'mirror'
    changed = transform_scene(core, SimpleNamespace(), scene, json.dumps(after))
    changed.texture_payload.pop('physical_preparation_pending')
    context = object()
    key = (id(context), (), id(scene), 1)
    viewer = SimpleNamespace(scene=changed, set_correction_status=Mock(), show_scene=Mock(), set_texture_materials=Mock())
    app = SimpleNamespace(context=context, viewer=viewer, _texture_preparation_key=key,
        _refresh_preview_dependent_part_cells=Mock(), _refresh_viewer=Mock(), _schedule_mesh_scene=Mock())
    from beamxp.corrected_preview_scene import apply_corrections
    completed, _materials = apply_corrections(scene, (), [])
    result = {'scene': completed, 'errors': [], 'render_materials': ()}
    TexturePreparationMixin._handle_texture_preparation_done(app, (key, result, None))
    shown = viewer.show_scene.call_args.args[0]
    np.testing.assert_array_equal(shown.verts_converted, changed.verts_converted)
    assert shown.preview_snapshot == changed.preview_snapshot
    assert result['scene'] is completed and completed.preview_snapshot == scene.preview_snapshot
    app._schedule_mesh_scene.assert_not_called()


def test_follow_trigger_keeps_corrected_placement_when_host_is_nudged():
    scene = trigger_fixture()
    initial = json.loads(scene.preview_snapshot)
    initial['conversion']['parts']['part'].update(mode='mirror', textureCorrection=True)
    initial['conversion']['triggers'][0].update(mode='follow', host='part')
    box = scene.texture_payload['trigger_boxes'][0]
    box.update(mode='follow', action='follow', follow={'host': 'part', 'mode': 'mirror',
               'matrix': np.eye(4).tolist(), 'transform': np.diag([-1., 1., 1., 1.]).tolist()})
    scene = rebuilt_pose(scene, json.dumps(initial))
    scene.corrected_geometry_meshes = ('part',)
    scene.pose_instances = scene.texture_payload['instances']
    # 2026-11-19: Stand in for a corrected host's accepted trigger placement.
    name = scene.trigger_names[0]
    start, end = scene.groups[name][0][2:]
    scene.verts_converted[start:end] += [.3, -.1, .8]
    after = copy.deepcopy(initial)
    after['conversion']['parts']['part'].update(translateOffset=.2, translateOffsetY=.1, translateOffsetZ=-.2)
    current = scene
    for _ in range(4):
        changed = transform_scene(core, SimpleNamespace(), current, json.dumps(after))
        assert changed is not None
        np.testing.assert_allclose(changed.verts_converted[start:end], scene.verts_converted[start:end] + [-.2, .1, -.2], atol=1e-6)
        current = transform_scene(core, SimpleNamespace(), changed, json.dumps(initial))
        np.testing.assert_array_equal(current.verts_converted[start:end], scene.verts_converted[start:end])
    # Follow cannot guess a new attachment when the current one is removed.
    after['conversion']['triggers'] = []
    assert transform_scene(core, SimpleNamespace(), changed, json.dumps(after)) is None


def test_trigger_shared_delta_uses_captured_default_and_explicit_xyz():
    scene = trigger_fixture()
    original = json.loads(scene.preview_snapshot)
    original['conversion']['triggers'][0]['mode'] = 'translate'
    scene = transform_scene(core, SimpleNamespace(), scene, json.dumps(original))
    scene.texture_payload.pop('physical_preparation_pending')
    after = copy.deepcopy(original)
    after['conversion']['delta'] = {'manual': True, 'magnitude': 2.5}
    changed = transform_scene(core, SimpleNamespace(), scene, json.dumps(after))
    box = changed.texture_payload['trigger_boxes'][0]
    np.testing.assert_allclose(box['vertices'], np.asarray(box['vertices_stock']) + [-2.5, 0, 0])
    restored = transform_scene(core, SimpleNamespace(), changed, json.dumps(original))
    np.testing.assert_array_equal(restored.verts_converted, scene.verts_converted)
