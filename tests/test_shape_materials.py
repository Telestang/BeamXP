import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock
from xml.etree import ElementTree as ET

import pytest
from PIL import Image
from test_cached_dts import static_dts

from beamxp import shape_materials
from beamxp.core import dae, shape_source
from beamxp.texture_preparation import TextureSource, prepare_preview_textures
from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd


def test_cached_dts_source_texture_uses_persisted_materials_without_geometry(tmp_path, monkeypatch):
    monkeypatch.setattr(shape_materials, 'USER_DATA_DIR', tmp_path)
    monkeypatch.setattr(shape_source, 'CACHE_DIR', tmp_path / 'recovered')
    source = tmp_path / 'car.zip'
    member = 'vehicles/car/display.cached.dts'
    with zipfile.ZipFile(source, 'w') as archive:
        archive.writestr(member, static_dts())
        archive.writestr('vehicles/car/main.materials.json',
                         '{"panel": {"mapTo": "panel", "Stages": [{"baseColorFactor": [1,0,0,1]}]}}')
    check = lambda: None
    tree = dae.parse_dae(source, member)
    full = assets.load_dae_tree(tmp_path / 'shape.dae', tree)
    shape_materials.seed_shape_materials(tree, check)
    monkeypatch.setattr(dae, 'parse_dae', Mock(side_effect=AssertionError('read source shape')))
    monkeypatch.setattr(rhd, 'extract_archive_member', Mock(side_effect=AssertionError('extracted shape')))
    shape_materials._MEMORY.clear()
    light = shape_materials.load_shape_materials(source, member, check)
    assert light.tree.find('.//{*}float_array') is None and light.tree.find('.//{*}p') is None
    assert assets._material_alias_groups_for_part(light, light.parts[0]) == (
        assets._material_alias_groups_for_part(full, full.parts[0]))
    binding = SimpleNamespace(dae_material='panel', material_key='panel')
    assert rhd.material_symbols_for_binding(light, binding) == rhd.material_symbols_for_binding(full, binding)
    from beamxp.core import texture_cache
    cache = texture_cache.DecodedTextureCache(tmp_path / 'pixels')
    monkeypatch.setattr(texture_cache, 'decoded_texture_cache', lambda: cache)
    for nodes in [('display',), ('display', 'missing')]:
        result = prepare_preview_textures(object(), (TextureSource(str(source), member, nodes, nodes),),
                                          Event(), asset_archives=[], prepare_glyphs=False)
        assert not result['errors']
        assert any(row['material'] == 'panel' for row in result['render_materials'])


def test_old_context_backfill_and_archive_replacement(tmp_path, monkeypatch):
    monkeypatch.setattr(shape_materials, 'USER_DATA_DIR', tmp_path)
    member = 'vehicles/car/trim.dae'
    source = tmp_path / 'car.zip'

    def write(symbol):
        xml = f'''<COLLADA><library_geometries><geometry id="g"><mesh>
          <triangles material="{symbol}" count="1"/><triangles material="stale" count="0"/>
          </mesh></geometry></library_geometries><library_visual_scenes><visual_scene>
          <node name="group"><node name="child"><instance_geometry url="#g">
          <bind_material><technique_common><instance_material symbol="{symbol}" target="#surface"/>
          <instance_material symbol="stale" target="#stale"/></technique_common></bind_material>
          </instance_geometry></node></node></visual_scene></library_visual_scenes></COLLADA>'''
        with zipfile.ZipFile(source, 'w') as archive:
            archive.writestr(member, xml)
        return assets.load_dae_tree(tmp_path / 'expected.dae', ET.ElementTree(ET.fromstring(xml)))

    counted = Mock(wraps=dae.parse_dae)
    monkeypatch.setattr(dae, 'parse_dae', counted)
    for i, symbol in enumerate(('originalA', 'originalB')):
        old_stat = source.stat() if source.exists() else None
        expected = write(symbol)
        if old_stat:
            os.utime(source, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
            assert source.stat().st_size == old_stat.st_size
        for _ in range(2):
            shape_materials._MEMORY.clear()
            actual = shape_materials.load_shape_materials(source, member, lambda: None)
            assert actual.parts[0].key == expected.parts[0].key == 'group/child'
            assert assets._material_alias_groups_for_part(actual, actual.parts[0]) == (('surface', symbol),)
        assert counted.call_count == i + 1


@pytest.mark.parametrize('seeded', [False, True])
def test_unwritable_material_cache_keeps_the_completed_in_memory_view(tmp_path, monkeypatch, seeded):
    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("shape.dae", "<COLLADA/>")
    blocked = tmp_path / "file"
    blocked.write_text("directory unavailable")
    monkeypatch.setattr(shape_materials, "USER_DATA_DIR", blocked)
    if seeded:
        shape_materials.seed_shape_materials(dae.parse_dae(source, "shape.dae"), lambda: None)
    counted = Mock(wraps=dae.parse_dae)
    monkeypatch.setattr(dae, "parse_dae", counted)
    first = shape_materials.load_shape_materials(source, "shape.dae", lambda: None)
    assert shape_materials.load_shape_materials(source, "shape.dae", lambda: None) is first
    assert counted.call_count == (0 if seeded else 1)


def test_concurrent_old_context_requests_share_one_shape_parse(tmp_path, monkeypatch):
    monkeypatch.setattr(shape_materials, "USER_DATA_DIR", tmp_path)
    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("shape.dae", "<COLLADA/>")
    counted = Mock(wraps=dae.parse_dae)
    monkeypatch.setattr(dae, "parse_dae", counted)
    with ThreadPoolExecutor(4) as pool:
        requests = [pool.submit(shape_materials.load_shape_materials, source, "shape.dae", lambda: None)
                    for _ in range(4)]
        views = [future.result() for future in requests]
    assert all(view.parts == [] for view in views)
    assert counted.call_count == 1


def test_racing_texture_visibility_receives_original_uvs_and_placed_parts(tmp_path, monkeypatch):
    from beamxp.core import texture_cache
    from beamxp.core.racing_texture_sources import COLOUR, DIRECTORY, INTERIOR

    monkeypatch.setattr(shape_materials, 'USER_DATA_DIR', tmp_path)
    monkeypatch.setattr(shape_source, 'CACHE_DIR', tmp_path / 'recovered')
    cache = texture_cache.DecodedTextureCache(tmp_path / 'pixels')
    monkeypatch.setattr(texture_cache, 'decoded_texture_cache', lambda: cache)
    source = tmp_path / 'car.zip'
    member = 'vehicles/car/display.cached.dts'
    texture = DIRECTORY + INTERIOR + COLOUR
    pixels = io.BytesIO()
    Image.new('RGBA', (2, 2), (255, 0, 0, 255)).save(pixels, 'DDS')
    with zipfile.ZipFile(source, 'w') as archive:
        archive.writestr(member, static_dts())
        archive.writestr(texture, pixels.getvalue())
        archive.writestr('vehicles/car/main.materials.json', json.dumps(
            {'panel': {'mapTo': 'panel', 'Stages': [{'baseColorMap': '/' + texture}]}}))

    def inspect(archive, loaded, bindings, source, **options):
        part, _ = bindings[texture][0]
        assert part is loaded.parts[0] and part.matrix[0, 3] == 2
        assert loaded.tree.find('.//{*}p') is not None
        return (), set()

    racing = SimpleNamespace(prepare=Mock(side_effect=inspect))
    result = prepare_preview_textures(object(), (TextureSource(str(source), member, ('display',), ('display',)),),
                                      Event(), asset_archives=[], prepare_glyphs=False, racing_preview=racing)
    assert not result['errors']
    racing.prepare.assert_called_once()


def test_live_preview_reads_equipped_liveries_and_keeps_other_atlas_dependencies(tmp_path, monkeypatch):
    from beamxp.core import texture_cache

    monkeypatch.setattr(shape_materials, 'USER_DATA_DIR', tmp_path)
    monkeypatch.setattr(shape_source, 'CACHE_DIR', tmp_path / 'recovered')
    cache = texture_cache.DecodedTextureCache(tmp_path / 'pixels')
    monkeypatch.setattr(texture_cache, 'decoded_texture_cache', lambda: cache)
    source = tmp_path / 'car.zip'
    mesh = 'vehicles/car/display.cached.dts'
    names = ('panel', 'panel.skin.blue', 'panel.skin.green')
    members = {name: f'vehicles/car/skins/{name}.png' for name in names}
    with zipfile.ZipFile(source, 'w') as archive:
        archive.writestr(mesh, static_dts())
        archive.writestr('vehicles/car/main.materials.json', json.dumps({
            name: {'mapTo': 'panel', 'Stages': [{'baseColorMap': '/' + member}]}
            for name, member in members.items()}))
        for name, colour in zip(names, ('red', 'blue', 'green')):
            data = io.BytesIO()
            Image.new('RGBA', (2, 2), colour).save(data, 'PNG')
            archive.writestr(members[name], data.getvalue())
    opened = set()
    original = zipfile.ZipFile.open

    def track(archive, name, *args, **kwargs):
        if archive.filename == str(source):
            opened.add(getattr(name, 'filename', name))
        return original(archive, name, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, 'open', track)
    for skin in ('blue', 'green'):
        opened.clear()
        result = prepare_preview_textures(None, (TextureSource(str(source), mesh, ('display',), ('display',)),),
            Event(), asset_archives=[], prepare_glyphs=False, warm_correction_maps=False,
            appearance={'stock': {}, 'converted': {'skins': ['.skin.' + skin]}})
        assert not result['errors']
        assert set(result['part_textures'][0]['members']) == set(members.values())
        assert opened.intersection(members.values()) == {members['panel'], members['panel.skin.' + skin]}
        assert {item['member'] for item in result['assets']} == opened.intersection(members.values())
        material, = result['render_materials']
        assert material['layers']['keys'] != material['stock_layers']['keys']


def test_missing_material_and_missing_map_use_their_own_game_textures(tmp_path, monkeypatch):
    from beamxp import preview_warning_textures as warning
    from beamxp.core import texture_cache

    folder = tmp_path / "content" / "vehicles"
    folder.mkdir(parents=True)
    source = folder / "car.zip"
    member = "vehicles/car/panel.dae"
    xml = """<COLLADA><library_geometries><geometry id="g"><mesh>
      <triangles count="1"/><triangles count="1" material="unknown"/>
      <triangles count="1" material="lost"/><triangles count="1" material="solid"/>
      </mesh></geometry></library_geometries><library_visual_scenes><visual_scene>
      <node name="panel"><instance_geometry url="#g"/></node>
      </visual_scene></library_visual_scenes></COLLADA>"""
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr(member, xml)
        archive.writestr("vehicles/car/main.materials.json", json.dumps({
            "lost": {"Stages": [{"baseColorMap": "absent.png", "diffuseMapUseUV": 1}]},
            "solid": {"Stages": [{"baseColorFactor": [0, 1, 0, 1]}]},
        }))
    with zipfile.ZipFile(tmp_path / "gameengine.zip", "w") as archive:
        for path, color in ((warning.MISSING_TEXTURE, "orange"), (warning.WARNING_MATERIAL, "red")):
            data = io.BytesIO()
            Image.new("RGBA", (8, 8), color).save(data, "DDS")
            archive.writestr(path, data.getvalue())
    monkeypatch.setattr(shape_materials, "USER_DATA_DIR", tmp_path)
    cache = texture_cache.DecodedTextureCache(tmp_path / "pixels")
    monkeypatch.setattr(texture_cache, "decoded_texture_cache", lambda: cache)
    result = prepare_preview_textures(None, (TextureSource(str(source), member, ("panel",)),),
                                      Event(), asset_archives=[], prepare_glyphs=False)
    assert not result["errors"]
    by_alias = {row["material"]: row for row in result["render_materials"]}
    assert by_alias.keys() == {"", "unknown", "lost", "solid"}
    assert by_alias[""]["key"] == by_alias["unknown"]["key"]
    assert tuple(cache.cached_pixels(by_alias[""]["key"])[0, 0]) == (255, 0, 0, 255)
    lost = by_alias["lost"]
    assert tuple(cache.cached_pixels(lost["key"])[0, 0]) == (255, 165, 0, 255)
    assert lost["layers"]["layers"][0]["uv"][0] == 1
    assert tuple(cache.cached_pixels(by_alias["solid"]["key"])[0, 0]) == (0, 255, 0, 255)
