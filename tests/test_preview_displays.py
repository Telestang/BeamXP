"""Regression coverage for controller selection, parked frames and display UV ownership."""

import json
import zipfile
from concurrent.futures import CancelledError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from beamxp.core.texture_cache import DecodedTextureCache
from beamxp.preview_display_browser import browser_path, display_pixels
from beamxp.preview_display_uv import display_reflections
from beamxp.preview_displays import selected_displays
from beamxp.preview_surfaces import Surface
from beamxp.preview_vehicle_state import RENDER_STATES, state_values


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
            z.writestr(js, f'window.updateData = data => dial.style.background = data.electrics.rpm ? "blue" : "{color}"')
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
