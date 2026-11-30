"""2026-11-15: Focused worker isolation, retained GPU ranges and nonblocking teardown."""

import os
import pickle
import time
import weakref
from concurrent.futures import CancelledError, Future
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from beamxp.core.temporary_work import clean, temporary_directory
from beamxp.preview_process import (
    PreviewProcess,
    pack_scene,
    prepare_preview,
    unpack_scene,
)
from beamxp.preview_scene_cache import ARRAY_FIELDS


def work(context, request, cancelled, progress):
    context.calls = getattr(context, 'calls', 0)+1
    if request.get('progress'):
        progress('Checking a companion')
    if request.get('block'):
        with temporary_directory(dir=context.directory) as path:
            (path/'source.dae').write_bytes(b'temporary source')
            Path(context.directory, 'ready.txt').write_text(str(path))
            # 2026-11-15: Deliberately uncooperative native-style work exercises
            # the parent-owned force-stop and one-time-file cleanup path.
            time.sleep(30)
    return {'pid': os.getpid(), 'calls': context.calls}


def test_suggestions_use_completion_process_and_deliver_progress(tmp_path):
    worker = PreviewProcess(work)
    progress = []
    context = SimpleNamespace(directory=str(tmp_path))
    try:
        first = worker.submit(context, {'kind': 'structure'}, Event()).result(timeout=15)
        result = worker.submit(context, {'kind': 'suggestions', 'progress': True}, Event(),
                               on_progress=progress.append).result(timeout=15)
        assert result['pid'] == first['pid'] != os.getpid()
        assert progress == ['Checking a companion']
        assert worker._baseline is None
    finally:
        worker.close()
        assert worker.closed.wait(10)


def test_focused_jobs_share_child_but_not_ui_context(tmp_path):
    context = SimpleNamespace(directory=str(tmp_path))
    worker = PreviewProcess(work)
    try:
        first = worker.submit(context, {'kind': 'structure'}, Event()).result(timeout=15)
        second = worker.submit(context, {'kind': 'structure'}, Event()).result(timeout=15)
        assert first['pid'] != os.getpid() and second['pid'] == first['pid']
        assert second['calls'] == 2 and not hasattr(context, 'calls')
    finally:
        worker.close()
        assert worker.closed.wait(10)


def test_close_does_not_wait_on_tk_and_reclaims_child_temporary_files(tmp_path):
    worker = PreviewProcess(work)
    cancelled = Event()
    future = worker.submit(SimpleNamespace(directory=str(tmp_path)), {'kind': 'structure', 'block': True}, cancelled)
    try:
        deadline = time.monotonic()+15
        while not (tmp_path/'ready.txt').exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert (tmp_path/'ready.txt').exists()
        directory = Path((tmp_path/'ready.txt').read_text())
        assert directory.exists()
        start = time.monotonic()
        worker.close()
        assert time.monotonic()-start < .15
        assert cancelled.is_set()
        assert worker.closed.wait(10)
        assert not directory.exists()
        with pytest.raises(CancelledError):
            future.result()
    finally:
        worker.close()
        assert worker.closed.wait(10)


def test_cancelled_request_does_not_block_latest_revision(tmp_path):
    worker = PreviewProcess(work)
    obsolete = Event(); obsolete.set()
    context = SimpleNamespace(directory=str(tmp_path))
    try:
        old = worker.submit(context, {'kind': 'structure', 'block': True}, obsolete)
        latest = worker.submit(context, {'kind': 'structure'}, Event())
        with pytest.raises(CancelledError):
            old.result(timeout=10)
        assert latest.result(timeout=15)['calls'] == 1
    finally:
        worker.close()
        assert worker.closed.wait(10)


class Scene(SimpleNamespace):
    pass


def scene():
    return Scene(**{name: np.zeros((3, 3)) for name in ARRAY_FIELDS},
                           triangles=np.array([[0, 1, 2]]), preview_identity=(99, 'config', ()))


def test_transport_restores_only_matching_incremental_base():
    original = scene()
    owner = scene()
    original._assembly_cache = weakref.ref(owner)
    packed = pack_scene(original, ('worker1', 1))
    parent = unpack_scene(pickle.loads(pickle.dumps(packed)), None, 10)
    assert not hasattr(parent, '_assembly_cache')
    assert parent.preview_identity[0] == 10
    updated = scene()
    updated.incremental_base = weakref.ref(original)
    updated.incremental_ranges = {'verts_converted': ((0, 1),)}
    updated.incremental_meshes = {'pipe'}
    updated.verts_converted[0, 0] = 3
    payload = pickle.dumps(pack_scene(updated, ('worker1', 2)))
    received = unpack_scene(pickle.loads(payload), parent, 10)
    assert received.incremental_base() is parent
    assert received.triangles is parent.triangles
    assert received.verts_stock is parent.verts_stock
    assert received.verts_converted[0, 0] == 3
    parent._preview_process_token = ('worker2', 1)
    stale = unpack_scene(pickle.loads(payload), parent, 10)
    assert not hasattr(stale, 'incremental_base') and not hasattr(stale, 'incremental_ranges')


def test_child_keeps_original_alive_until_successor_is_packed(monkeypatch):
    from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin

    def build(_context, _conversion, _config, _extra, _actions, _progress, _cancelled, _inactive, assembler):
        result = scene()
        if assembler._previous is not None:
            result.incremental_base = weakref.ref(assembler._previous)
            result.incremental_ranges = {}
        assembler._previous = result
        return result

    monkeypatch.setattr(BuildAndPreviewMixin, '_mesh_scene_worker', build)
    context = SimpleNamespace()
    request = {'kind': 'scene', 'conversion': {}, 'config': 'trim', 'extra_meshes': (),
               'trigger_actions': {}, 'inactive': False}
    first, _ = prepare_preview(context, request, Event(), lambda _: None)
    second, base_token = prepare_preview(context, request, Event(), lambda _: None)
    assert base_token == first._preview_process_token
    assert second._preview_process_token != base_token


def test_cleanup_never_sweeps_unregistered_or_redirected_targets(tmp_path):
    keep = tmp_path/'live-project'; keep.mkdir()
    (keep/'source.dae').write_text('keep')
    clean([(keep, tmp_path.resolve()), (keep, tmp_path.parent.resolve())])
    assert (keep/'source.dae').read_text() == 'keep'


def progressive_work(context, request, cancelled, progress):
    result = scene()
    result.texture_payload = {'phase': 'complete'}
    if request.get('previous') is not None:
        assert request['previous'][1]['phase'] == 'complete'
    if request.get('visual_only'):
        result.texture_payload = {'phase': 'pending'}
        result.reused_previous = request.get('previous') is not None
    elif request.get('block'):
        Path(context.directory, 'physical.txt').write_text(str(os.getpid()))
        time.sleep(30)
    return pack_scene(result, (os.getpid(), 1))


def diagnostic_or_scene(context, request, cancelled, progress):
    if request['kind'] == 'scene':
        return progressive_work(context, request, cancelled, progress)
    return work(context, request, cancelled, progress)


def test_blocked_jbeam_diagnostic_does_not_queue_mesh_or_texture_scene(tmp_path):
    worker = PreviewProcess(diagnostic_or_scene)
    cancelled = Event()
    context = SimpleNamespace(directory=str(tmp_path))
    try:
        diagnostic = worker.submit(context, {'kind': 'structure', 'block': True}, cancelled)
        deadline = time.monotonic() + 12
        while not (tmp_path / 'ready.txt').exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert (tmp_path / 'ready.txt').exists()
        shown = []
        latest = worker.submit(context, {'kind': 'scene', 'config': 'trim', 'conversion': {}},
                               Event(), on_preview=shown.append)
        assert latest.result(timeout=12).texture_payload['phase'] == 'complete'
        assert shown and not diagnostic.done()
    finally:
        cancelled.set()
        worker.close()
        assert worker.closed.wait(10)


def test_resident_pose_skips_duplicate_visual_build_and_keeps_completion_isolated(tmp_path):
    worker = PreviewProcess(progressive_work)
    context = SimpleNamespace(directory=str(tmp_path))
    request = {'kind': 'scene', 'config': 'trim', 'conversion': {'parts': {'cab': {'mode': 'skip'}}}}
    try:
        first = worker.submit(context, request, Event()).result(timeout=15)
        preview = []
        edit = {**request, 'conversion': {'parts': {'cab': {'mode': 'mirror'}}}, 'pose_visible': True}
        completed = worker.submit(context, edit, Event(), on_preview=preview.append).result(timeout=15)
        assert not preview
        assert completed.texture_payload['phase'] == 'complete'
        assert completed._preview_process_token[0] != first._preview_process_token[0]
        assert worker._baseline[1] == edit
    finally:
        worker.close()
        assert worker.closed.wait(10)


def test_edit_cancels_after_early_display_without_adopting_unfinished_baseline(tmp_path):
    worker = PreviewProcess(progressive_work)
    context = SimpleNamespace(directory=str(tmp_path))
    cancelled, displayed = Event(), Event()
    request = {'kind': 'scene', 'config': 'trim', 'conversion': {'parts': {'cab': {'mode': 'mirror'}}}}
    try:
        first = worker.submit(context, request, Event()).result(timeout=15)
        edited = {**request, 'conversion': {'parts': {'cab': {'mode': 'skip'}}}, 'block': True}
        pending = worker.submit(context, edited, cancelled,
                                on_preview=lambda scene: displayed.set())
        assert displayed.wait(10)
        assert not pending.done()
        assert worker._previous.texture_payload['phase'] == 'pending'
        assert worker._baseline[2] is first.texture_payload
        deadline = time.monotonic()+10
        while not (tmp_path/'physical.txt').exists() and time.monotonic() < deadline:
            time.sleep(.02)
        assert (tmp_path/'physical.txt').exists()
        assert int((tmp_path/'physical.txt').read_text()) != first._preview_process_token[0]
        cancelled.set()
        previews = []
        latest = worker.submit(context, request, Event(), on_preview=previews.append)
        with pytest.raises(CancelledError):
            pending.result(timeout=10)
        assert latest.result(timeout=10).texture_payload['phase'] == 'complete'
        assert len(previews) == 1
        assert previews[0]._preview_process_token[0] == first._preview_process_token[0]
    finally:
        cancelled.set()
        worker.close()
        assert worker.closed.wait(10)


@pytest.mark.parametrize('inactive', [False, True])
def test_cold_preview_is_published_before_blocked_corrections(tmp_path, inactive):
    worker = PreviewProcess(progressive_work)
    context = SimpleNamespace(directory=str(tmp_path))
    cancelled, displayed = Event(), Event()
    request = {'kind': 'scene', 'config': 'trim', 'conversion': {}, 'inactive': inactive, 'block': True}
    shown = []
    def show(scene):
        shown.append(scene)
        displayed.set()
    try:
        future = worker.submit(context, request, cancelled, on_preview=show)
        assert displayed.wait(15)
        assert not future.done() and worker._baseline is None
        assert shown[0].texture_payload['phase'] == 'pending'
        assert not shown[0].reused_previous
        cancelled.set()
        with pytest.raises(CancelledError):
            future.result(timeout=10)
        assert worker._baseline is None
    finally:
        cancelled.set()
        worker.close()
        assert worker.closed.wait(10)


def test_config_inactive_and_source_changes_cannot_reuse_previous_corrections(tmp_path):
    worker = PreviewProcess(progressive_work)
    context = SimpleNamespace(directory=str(tmp_path))
    request = {'kind': 'scene', 'config': 'trim', 'conversion': {'parts': {'cab': {'mode': 'mirror'}}}}
    try:
        worker.submit(context, request, Event()).result(timeout=15)
        requests = [
            {**request, 'config': 'other'},
            {**request, 'config': 'other', 'inactive': True},
            {**request, 'conversion': {'parts': {'cab': {'mode': 'mirrorStructural', 'mirrorSource': 'twin'}}}},
        ]
        for next_request in requests:
            shown = []
            result = worker.submit(context, next_request, Event(), on_preview=shown.append).result(timeout=15)
            assert len(shown) == 1 and not shown[0].reused_previous
            assert result.texture_payload['phase'] == 'complete'
            assert worker._baseline[1] == next_request
    finally:
        worker.close()
        assert worker.closed.wait(10)


def test_initial_pass_uses_source_worker_and_transfers_only_source_placements(monkeypatch):
    from unittest.mock import Mock

    from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin

    build = Mock(side_effect=lambda *_args, **_kwargs: scene())
    monkeypatch.setattr(BuildAndPreviewMixin, '_mesh_scene_worker', build)
    context = SimpleNamespace(_preparation_source_key=b'same-source', _inactive_mesh_inventory=None)
    request = {'kind': 'scene', 'conversion': {}, 'config': 'trim', 'extra_meshes': (),
               'trigger_actions': {}, 'inactive': False, 'visual_only': True}
    first, _ = prepare_preview(context, request, Event(), lambda _: None)
    assert build.call_args.kwargs == {'source_only': True}
    assert first._source_placements['source'] == b'same-source'
    assert set(first._source_placements) == {'source', 'inventory', 'fitments', 'assemblies'}


@pytest.mark.parametrize('cancel', [True, False])
def test_source_mesh_precedes_pending_trigger_actions(tmp_path, cancel):
    worker = PreviewProcess(progressive_work)
    cancelled, displayed, actions = Event(), Event(), Future()
    request = {'kind': 'scene', 'config': 'trim', 'conversion': {}}
    try:
        result = worker.submit(SimpleNamespace(directory=str(tmp_path)), request, cancelled,
                               trigger_actions_ready=actions, on_preview=lambda _: displayed.set())
        assert displayed.wait(15) and not result.done()
        if cancel:
            cancelled.set()
            with pytest.raises(CancelledError):
                result.result(timeout=5)
        else:
            actions.set_result({'switch': 'mirror'})
            assert result.result(timeout=15).texture_payload['phase'] == 'complete'
            assert worker._baseline[1]['trigger_actions'] == {'switch': 'mirror'}
    finally:
        worker.close()
        assert worker.closed.wait(10)
