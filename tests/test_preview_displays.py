"""Regression coverage for controller selection, parked frames and display UV ownership."""

import json
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from beamxp.core.texture_cache import DecodedTextureCache
from beamxp.preview_display_browser import browser_path, display_pixels
from beamxp.preview_display_uv import display_reflections
from beamxp.preview_displays import selected_displays
from beamxp.preview_surfaces import Surface
from beamxp.preview_vehicle_state import RENDER_STATES, state_values


def test_display_profile_retries_until_windows_releases_the_database(tmp_path, monkeypatch):
    from beamxp import preview_display_browser as browser
    temporary = browser.tempfile.TemporaryDirectory(dir=tmp_path)
    clean = temporary.cleanup
    retries = []

    def cleanup():
        if len(retries) < 3:
            error = PermissionError("Profile in use")
            error.winerror = 32
            raise error
        clean()

    monkeypatch.setattr(temporary, 'cleanup', cleanup)
    monkeypatch.setattr(browser.tempfile, 'TemporaryDirectory', lambda **_: temporary)
    monkeypatch.setattr(browser.time, 'sleep', retries.append)
    with browser._display_profile() as directory:
        (directory / 'database').touch()
    assert not directory.exists()
    assert len(retries) == 3


def test_endpoint_waits_for_private_port_file_to_unlock_and_finish(tmp_path, monkeypatch):
    from beamxp import preview_display_browser as browser

    endpoint = '/devtools/browser/34ea9fb6-9654-40d6-9bea-d527c11dfbcf'
    read = Mock(side_effect=[FileNotFoundError(), PermissionError(), '9222', '9222\n' + endpoint[:28],
                             '9222\n' + endpoint])
    monkeypatch.setattr(Path, 'read_text', read)
    monkeypatch.setattr(browser.time, 'sleep', lambda _: None)
    check = Mock()
    assert browser._display_endpoint(tmp_path, lambda: 0, check) == (9222, endpoint)
    assert check.call_count == 5
    with pytest.raises(CancelledError):
        browser._display_endpoint(tmp_path, lambda: None, Mock(side_effect=CancelledError))


@pytest.mark.skipif(os.name != 'nt', reason='Windows Edge launcher hands off its profile')
def test_display_process_closes_child_even_if_launcher_exits_before_endpoint(tmp_path):
    import _winapi

    from beamxp.preview_display_browser import _display_process

    pid_file = tmp_path / 'browser.pid'
    child = [sys.executable, '-c', 'import time; time.sleep(15)']
    launcher = ('import pathlib, subprocess, sys; '
                f'p = subprocess.Popen({child!r}); pathlib.Path(sys.argv[1]).write_text(str(p.pid))')
    with _display_process([sys.executable, '-c', launcher, str(pid_file)]) as poll:
        deadline = time.monotonic() + 6
        while poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert poll() == 0
        handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, int(pid_file.read_text()))
    try:
        assert _winapi.WaitForSingleObject(handle, 5000) == _winapi.WAIT_OBJECT_0
    finally:
        _winapi.CloseHandle(handle)


@pytest.mark.skipif(os.name != 'nt', reason='Windows private browser job')
def test_terminating_worker_also_terminates_its_private_display(tmp_path):
    import _winapi

    started = tmp_path / 'browser.pid'
    display = [sys.executable, '-c',
               ('import os, pathlib, sys, time; p=pathlib.Path(sys.argv[1]); '
                'tmp=p.with_suffix(".tmp"); tmp.write_text(str(os.getpid())); tmp.replace(p); time.sleep(30)'),
               str(started)]
    worker_code = ('import time\nfrom beamxp.preview_display_browser import _display_process\n'
                   f'with _display_process({display!r}):\n    time.sleep(30)\n')
    with subprocess.Popen([sys.executable, '-c', worker_code]) as worker:
        try:
            deadline = time.monotonic() + 8
            while not started.is_file() and time.monotonic() < deadline:
                time.sleep(.02)
            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, int(started.read_text()))
        finally:
            worker.kill()
    try:
        assert _winapi.WaitForSingleObject(handle, 5000) == _winapi.WAIT_OBJECT_0
    finally:
        _winapi.CloseHandle(handle)


def test_resolve_active_controller_configuration_and_lua_literals(tmp_path):
    source = tmp_path / 'vehicle.zip'
    with zipfile.ZipFile(source, 'w') as z:
        z.writestr('vehicles/car/lua/controller/custom.lua', """
            local settings = { tag = "@own", w = 640, h = 200 }
            local page = "local://local/vehicles/car/own.html"
            htmlTexture.create(settings.tag, page, settings.w, settings.h, 30)
        """)
    bodies = {
        'dash': {'controller': [['fileName', 'name'], ['gauges/genericGauges', 'main'], ['custom', 'extra']],
                 'main': {'configuration': {'materialName': '@cluster', 'htmlPath': 'local://local/vehicles/car/a.html',
                                             'displayWidth': 800, 'displayHeight': 400}}},
        'trim': {'main': {'configuration_trim': {'displayHeight': 200}}},
        'inactive': {'controller': [['fileName'], ['beamNavigator', {'screenMaterialName': '@inactive'}]]},
    }
    context = SimpleNamespace(source_zip=source, vehicle_path='vehicles/car', jbeam_texts={},
                              part_body_index={name: (json.dumps({name: body}), 'car.jbeam') for name, body in bodies.items()})
    displays = selected_displays(context, {'parts': {'dash', 'trim'}, 'parts_order': ['dash', 'trim']})
    assert set(displays) == {'@cluster', '@own'}
    assert displays['@cluster']['size'] == [800, 200]
    assert displays['@own']['page'] == 'vehicles/car/own.html'
    assert displays['@own']['size'] == [640, 200]


def test_ignition_and_light_presets_supply_parked_engine_signals():
    assert RENDER_STATES == ('Untextured', 'Ignition off', 'Ignition on', 'Sidelights', 'Headlights', 'High beam')
    for state in RENDER_STATES:
        values = state_values(state)
        powered = state not in ('Ignition off', 'Untextured')
        assert (values['engineRunning'], values['running'], values['rpm']) == (powered, powered, 800 * powered)
        assert values['wheelspeed'] == 0


def test_dimmed_dashboard_materials_share_the_running_screen_in_every_light_preset(tmp_path, monkeypatch):
    from beamxp.core import constants
    from beamxp.preview_materials import match_surface, prepare_materials
    from beamxp.texture_preparation import TextureSource
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

    monkeypatch.setattr(constants, 'USER_DATA_DIR', tmp_path)
    path = tmp_path / 'car.zip'
    definitions = {'off': {'name': 'off', 'mapTo': 'off', 'version': 1.5}}
    for name, nits in [('day', 1000), ('dim', 150)]:
        definitions[name] = {'name': name, 'mapTo': name, 'version': 1.5, 'Stages': [
            {'emissiveMap': '@cluster', 'emissiveFactor': [1, 1, 1], 'emissiveIntensityNits': nits}]}
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('vehicles/car/car.dae', '<COLLADA/>')
        z.writestr('vehicles/car/main.materials.json', json.dumps(definitions))
    archive = assets.scan_vehicle_archive(path, tmp_path / 'assets', include_surface_materials=True)
    monkeypatch.setattr(assets, '_material_alias_groups_for_part', lambda *_: (('cluster',),))
    capture = Mock(return_value=np.full((2, 2, 4), 255, np.uint8))
    monkeypatch.setattr('beamxp.preview_display_browser.display_pixels', capture)
    spec = {'controller': 'gauges/genericGauges', 'page': 'vehicles/car/cluster.html', 'size': [2, 2], 'config': {}}
    view = {'displays': {'@cluster': spec}, 'glow_maps': {'cluster': {
        'simpleFunction': {'ignitionLevel': .1, 'lowhighbeam': 1}, 'off': 'off', 'on': 'day', 'on_intense': 'dim'}}}
    part = SimpleNamespace(key='panel', node_id='panel', node_name='panel')
    source = TextureSource(str(path), 'vehicles/car/car.dae', ('panel',))
    materials = prepare_materials(archive, None, [part], source, DecodedTextureCache(tmp_path / 'pixels'),
                                  lambda: None, appearance={'converted': view, 'stock': view})
    capture.assert_called_once()
    assert capture.call_args.args[0]['running'] is True
    surface = Surface(str(path), source.dae_member, 'panel', 'cluster', 'cluster', 0, 2, 'panel')
    expected = dict.fromkeys(RENDER_STATES[1:], 'dim')
    expected.update({'Ignition off': 'off', 'Ignition on': 'day'})
    for state, screen_material in expected.items():
        material = match_surface(surface, materials, state)
        assert material['recipe']['material_key'] == screen_material
        for plan in (material['layers'], material['stock_layers']):
            assert bool(plan.get('display_slots')) == (state != 'Ignition off')


@pytest.mark.skipif(browser_path() is None, reason='requires a local Chromium browser')
def test_browser_uses_authored_page_parked_state_and_validates_cached_assets(tmp_path, monkeypatch):
    from beamxp import preview_display_browser as browser

    file = tmp_path / 'car.zip'
    page = 'vehicles/car/gauge.html'
    js = 'vehicles/car/screen.js'
    def write(color):
        with zipfile.ZipFile(file, 'w') as z:
            z.writestr(page, '<html><body style="margin:0;background:black"><div style="width:50%;height:100vh" '
                             'id="dial"></div><script src="screen.js"></script></body></html>')
            z.writestr(js, 'window.updateData = data => dial.style.background = '
                       f'data.electrics.engineRunning && data.running && data.electrics.rpm ? "blue" : "{color}"')
    write('red')
    archive = SimpleNamespace(archive_paths=[file], member_by_lower={page: page, js: js}, member_source_zips={page: file, js: file})
    cache = DecodedTextureCache(tmp_path / 'cache' / 'pixels')
    spec = {'page': page, 'size': [128, 32], 'config': {}, 'controller': 'gauges/genericGauges'}
    off = display_pixels(spec, archive, cache, lambda: None)
    assert off.shape == (32, 128, 4)
    np.testing.assert_array_equal(off[16, 10], [255, 0, 0, 255])
    np.testing.assert_array_equal(off[16, 100], [0, 0, 0, 255])
    with monkeypatch.context() as m:
        m.setattr(browser, '_capture', lambda *_: pytest.fail('Warm display relaunched Chromium'))
        np.testing.assert_array_equal(display_pixels(spec, archive, cache, lambda: None), off)
    write('lime')
    np.testing.assert_array_equal(display_pixels(spec, archive, cache, lambda: None)[16, 10], [0, 255, 0, 255])
    np.testing.assert_array_equal(display_pixels({**spec, 'running': True}, archive, cache, lambda: None)[16, 10], [0, 0, 255, 255])


def test_missing_page_and_cancellation_do_not_publish_frames(tmp_path, monkeypatch):
    from beamxp import preview_display_browser as browser

    monkeypatch.setattr(browser, 'browser_path', lambda: Path(__file__))
    archive = SimpleNamespace(archive_paths=[], member_by_lower={}, member_source_zips={})
    cache = DecodedTextureCache(tmp_path / 'cache' / 'pixels')
    spec = {'page': 'vehicles/car/a.html', 'size': [128, 32], 'config': {}, 'controller': 'gauge'}
    with pytest.raises(FileNotFoundError, match='a.html'):
        display_pixels(spec, archive, cache, lambda: None)
    archive.member_by_lower[spec['page']] = spec['page']
    archive.member_source_zips[spec['page']] = Path(__file__)
    def cancelled():
        raise CancelledError()
    with pytest.raises(CancelledError):
        display_pixels(spec, archive, cache, cancelled)


def test_display_reflection_uses_original_crop_and_respects_repaired_geometry():
    uv = np.array([[.2, 0], [.6, 0], [.2, 1]])
    xyz = np.array([[0., 0, 0], [1., 0, 0], [0, 1., 0]])
    mirrored = xyz * [-1., 1, 1]
    scene = SimpleNamespace(uvs=np.tile(uv, (2, 1)), uvs1=None, triangles=np.arange(6).reshape(2, 3),
                            verts_stock=np.vstack((xyz, xyz * 0)), verts_converted=np.vstack((xyz * 0, mirrored)),
                            normals_stock=np.tile([0., 0, 1], (6, 1)), normals_converted=np.tile([0., 0, 1], (6, 1)))
    a, b = (Surface('car.zip', 'car.dae', 'panel', 'screen', 'screen', i, i+1, 'panel') for i in (0, 1))
    material = {'layers': {'display_slots': [(0, 7, 0)]}}
    flips = display_reflections(scene, [(a, material), (b, material)])
    assert list(flips) == [b] and flips[b][0] == pytest.approx(.8)
    scene.uvs[3:, 0] = .8 - scene.uvs[3:, 0]
    assert not display_reflections(scene, [(a, material), (b, material)])
    assert not display_reflections(scene, [(a, {'layers': {}})])
