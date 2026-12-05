"""2026-11-14: Switching loads and cancelling builds stop work, not just its UI."""

import errno
import os
import zipfile
from concurrent.futures import CancelledError, Future
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp import hand_drive_core as core
from beamxp.build_cancellation import cancelled_outputs
from beamxp.core.files import make_zip
from beamxp.hand_drive_ui.conversion_preparation import _PreparationLeases
from beamxp.hand_drive_ui.foreground_jobs import begin
from beamxp.hand_drive_ui.vehicle_browser import VehicleBrowserMixin
from beamxp.hand_drive_ui.vehicle_workflow import VehicleWorkflowMixin
from tests.test_foreground_jobs import Harness
from tests.test_plate_xp import PlateXpTests


def test_model_choice_stays_available_during_analysis():
    app = SimpleNamespace(model_load_busy=True, vehicle_combo=Mock())
    app.vehicle_combo.cget.return_value = ('first', 'second')
    VehicleBrowserMixin._update_model_combo_state(app)
    app.vehicle_combo.configure.assert_called_once_with(state='readonly')


def test_switching_during_source_read_stops_before_project_analysis(monkeypatch):
    from beamxp.hand_drive_ui import vehicle_workflow

    app = SimpleNamespace(vehicle_load_seq=1, worker_queue=Queue())

    def load(*args, cancel_check, **kwargs):
        cancel_check()
        app.vehicle_load_seq = 2
        cancel_check()

    monkeypatch.setattr(core, 'load_vehicle_context', load)
    plate = Mock()
    monkeypatch.setattr(vehicle_workflow.plate_generator, 'prepare_native_plate_designs', plate)
    VehicleWorkflowMixin._vehicle_load_worker(app, Path('first.zip'), 'first', False, 1)
    plate.assert_not_called()
    assert app.worker_queue.empty()


def test_cancel_button_signals_job_and_ignores_late_progress():
    app = Harness()
    app.install_button = Mock()
    job = begin(app, app.context, cancellable=True)
    app._refresh_build_button()
    app.install_button.configure.assert_called_with(text='Cancel', state='normal')
    app._start_build(install=True)
    assert job.cancelled.is_set()
    app.install_button.configure.assert_called_with(text='Cancelling…', state='disabled')
    job.publish(app.worker_queue, 'status', 'late progress')
    job.publish(app.worker_queue, 'build_progress', {'stage': 4})
    job.publish(app.worker_queue, 'build_cancelled', None)
    app.drain()
    app.status_var.set.assert_called_with('Build cancelled')
    app._show_error.assert_not_called()
    app._handle_build_progress.assert_not_called()
    app._refresh_build_button()
    app.install_button.configure.assert_called_with(text='Build + Install')


def test_cancellation_releases_only_its_adopted_preparation():
    leases = _PreparationLeases()
    first, second = Future(), Future()
    services = [Mock(), Mock()]
    for service, future in zip(services, (first, second)):
        leases.adopt(service, future, Queue(), 'request')
    leases.cancel(first)
    services[0].close.assert_called_once()
    services[1].close.assert_not_called()


def test_cancel_while_waiting_never_enters_build(monkeypatch):
    app = Harness()
    ready = Event()

    class Waiting(Future):
        def result(self, timeout=None):
            ready.set()
            return super().result(timeout)

    future = Waiting()
    job = begin(app, app.context, cancellable=True, preparation=future)
    build = Mock()
    monkeypatch.setattr(core, 'build_batch', build)
    worker = Thread(target=app._build_worker, args=(app.context, {}, True, None, future, job))
    worker.start()
    try:
        assert ready.wait(3)
        assert job.cancel()
        future.set_exception(CancelledError())
        worker.join(3)
        assert not worker.is_alive()
        app.drain()
        build.assert_not_called()
        app.status_var.set.assert_called_with('Build cancelled')
        app._show_error.assert_not_called()
    finally:
        if not future.done():
            future.set_result(None)
        worker.join(3)


def test_cancel_at_build_checkpoint_is_not_an_error(monkeypatch):
    app = Harness()
    job = begin(app, app.context, cancellable=True)

    def build(*args, cancel_check, **kwargs):
        job.cancel()
        cancel_check()
        pytest.fail('cancelled build continued')

    monkeypatch.setattr(core, 'build_batch', build)
    app._build_worker(app.context, {}, True, None, None, job)
    app.drain()
    app.status_var.set.assert_called_with('Build cancelled')
    app._show_error.assert_not_called()


@pytest.mark.parametrize('compression', [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_chunked_packaging_preserves_exact_archive_bytes(tmp_path, compression):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'file.dae').write_bytes(b'vehicle' * 300000)
    original, cancellable = tmp_path / 'old.zip', tmp_path / 'new.zip'
    make_zip(source, original, compression=compression)
    make_zip(source, cancellable, compression=compression, cancel_check=lambda: None)
    assert original.read_bytes() == cancellable.read_bytes()


def test_cancel_inside_zip_entry_preserves_previous_package_and_removes_partial(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'large.dds').write_bytes(b'x' * (3 * 1024 * 1024))
    target = tmp_path / 'package.zip'
    target.write_bytes(b'previous package')
    calls = 0

    def check():
        nonlocal calls
        calls += 1
        if calls == 4:
            raise CancelledError()

    with pytest.raises(CancelledError):
        make_zip(source, target, cancel_check=check)
    assert target.read_bytes() == b'previous package'
    assert not target.with_name(target.name + '.tmp').exists()


@pytest.mark.parametrize('phase', ['prepare_output', 'write_original_configs', 'package', 'install'])
def test_cancelled_build_keeps_installed_mod_and_can_be_retried(tmp_path, monkeypatch, phase):
    context = PlateXpTests._context(SimpleNamespace(root=tmp_path))
    conversion = core.base_conversion_config(context)
    core.set_variant_build_mode(conversion['variants']['base'], core.BUILD_ORIGINAL)
    conversion['variants']['base']['registration'] = 'TEST'
    monkeypatch.setattr(core.plate_generator, 'export_all_plate_sets', lambda: None)
    mods = tmp_path / 'mods'
    mods.mkdir()
    installed = mods / core.package_name_for_context(context)
    installed.write_bytes(b'previous installed mod')
    stopped = Event()

    def check():
        if stopped.is_set():
            raise CancelledError()

    def progress(event):
        if event['phase'] == phase:
            stopped.set()

    with pytest.raises(CancelledError):
        core.build_batch(context, conversion, install=True, mods_folder=mods,
                         cancel_check=check, progress_events=progress)
    assert installed.read_bytes() == b'previous installed mod'
    assert not (context.project_dir / 'unpacked_output').exists()
    assert not list(context.project_dir.rglob('*.installing*'))
    assert list(mods.iterdir()) == [installed]
    result = core.build_batch(context, conversion, install=True, mods_folder=mods)
    assert result.installed_zip == installed
    with zipfile.ZipFile(installed) as archive:
        assert 'vehicles/test/base_plates.pc' in archive.namelist()


def test_build_installs_across_drives_and_preserves_old_mod_when_locked(tmp_path, monkeypatch):
    context = PlateXpTests._context(SimpleNamespace(root=tmp_path))
    conversion = core.base_conversion_config(context)
    core.set_variant_build_mode(conversion['variants']['base'], core.BUILD_ORIGINAL)
    conversion['variants']['base']['registration'] = 'TEST'
    monkeypatch.setattr(core.plate_generator, 'export_all_plate_sets', lambda: None)
    mods = tmp_path / 'external-drive' / 'mods'
    mods.mkdir(parents=True)
    installed = mods / core.package_name_for_context(context)
    installed.write_bytes(b'previous installed mod')
    final_replace = os.replace
    locked = True

    def replace(source, target):
        source_external = 'external-drive' in Path(source).parts
        target_external = 'external-drive' in Path(target).parts
        if source_external != target_external:
            raise OSError(errno.EXDEV, 'Cannot rename across drives', source)
        if target_external and Path(target).name == installed.name:
            assert installed.read_bytes() == b'previous installed mod'
            with zipfile.ZipFile(source) as archive:
                assert archive.testzip() is None
            if locked:
                raise PermissionError(errno.EACCES, 'Installed mod is locked', target)
        return final_replace(source, target)

    monkeypatch.setattr(os, 'replace', replace)
    with pytest.raises(PermissionError, match='Installed mod is locked'):
        core.build_batch(context, conversion, install=True, mods_folder=mods)
    assert installed.read_bytes() == b'previous installed mod'
    assert list(mods.iterdir()) == [installed]

    locked = False
    result = core.build_batch(context, conversion, install=True, mods_folder=mods)
    assert result.installed_zip == result.package_zip == installed
    assert list(mods.iterdir()) == [installed]
    assert not list(context.project_dir.rglob('*.installing*'))
    with zipfile.ZipFile(installed) as archive:
        assert 'vehicles/test/base_plates.pc' in archive.namelist()


def test_commit_rejects_late_cancel_but_prior_cancel_prevents_commit():
    app = Harness()
    first = begin(app, app.context, cancellable=True)
    first.commit_install()
    assert not first.cancel()
    assert not first.cancelled.is_set()
    second = begin(app, app.context, cancellable=True)
    assert second.cancel()
    with pytest.raises(CancelledError):
        second.commit_install()


def test_cancel_cleanup_refuses_path_outside_project(tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    outside = tmp_path / 'keep'
    outside.write_text('keep')
    with pytest.raises(OSError, match='escaped'), cancelled_outputs(project) as owned:
        owned.append(outside)
        raise CancelledError()
    assert outside.read_text() == 'keep'
