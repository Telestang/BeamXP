"""2026-11-21: Published assets stay portable without changing runtime geometry."""
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pytest

from beamxp.core.dae import parse_dae
from beamxp.core.files import make_zip
from beamxp.core.mod_privacy import (
    CONVERSION_RECORD,
    ModPrivacyError,
    contains_local_path,
)


def write(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.mark.parametrize('path', [
    r'C:\Users\Private Name\texture.png', '/D:/work/texture.png',
    'file:///C:/Users/Private%20Name/a.png', r'\\workstation\share\a.png',
    '//workstation/share/a.png', '/home/private/a.png', '/Users/private/a.png',
    '/Volumes/private/a.png', '/mnt/private/a.png', '/tmp/private/a.png',
    'C://Users/private/a.png', 'C&#58;&#92;Users&#92;private&#92;a.png',
])
def test_unknown_runtime_paths_block_atomic_publication(tmp_path, path):
    root = tmp_path / 'unpacked'
    local = json.dumps({'texture': path}).encode()
    original = write(root, 'vehicles/demo/main.materials.json', local)
    target = tmp_path / 'mod.zip'
    target.write_bytes(b'previous installed version')
    with pytest.raises(ModPrivacyError, match='main.materials.json'):
        make_zip(root, target)
    assert target.read_bytes() == b'previous installed version'
    assert not target.with_name('mod.zip.tmp').exists()
    assert original.read_bytes() == local


def test_reports_remain_local_and_portable_recipe_and_runtime_survive(tmp_path):
    root = tmp_path / 'unpacked'
    recipe = {
        'configFormat': 2, 'parts': {'dash': {'mode': 'mirror'}},
        'plates': {'font': '{fonts}/font.otf', 'art': '/home/private/art.png'},
        'build': {'private': r'C:\private\cache', 'vertices': [1, 2, 3]},
        'builtAt': '2026-11-21',
    }
    raw = json.dumps(recipe).encode()
    local = write(root, CONVERSION_RECORD, raw)
    for vehicle in ('first', 'second'):
        for name in ('exhaust_reroute', 'conversion_family', 'structure_fixes', 'texture_correction'):
            write(root, f'vehicles/{vehicle}/{name}.report.json', b'private diagnostic')
    runtime = {
        'vehicles/demo/main.materials.json': b'{"texture":"/vehicles/common/texture.dds"}',
        'vehicles/demo/main.jbeam': b'{"part":{"slotType":"main"}}',
        'vehicles/demo/info.json': b'{"Author":"Public Author"}',
        'vehicles/demo/font.png': b'bitmap atlas',
        'vehicles/demo/screen.html': b'<img src="local://local/vehicles/demo/a.png"><a href="https://example.com/docs">Docs</a>',
    }
    for name, data in runtime.items():
        write(root, name, data)
    target = tmp_path / 'mod.zip'
    make_zip(root, target)
    with zipfile.ZipFile(target) as archive:
        assert set(archive.namelist()) == {CONVERSION_RECORD, *runtime}
        public = json.loads(archive.read(CONVERSION_RECORD))
        assert public['parts'] == recipe['parts']
        assert public['plates']['font'] == recipe['plates']['font']
        assert 'build' not in public and 'builtAt' not in public
        assert not contains_local_path(json.dumps(public))
        for name, data in runtime.items():
            assert archive.read(name) == data
    assert local.read_bytes() == raw
    assert len(list(root.rglob('*.report.json'))) == 8


@pytest.mark.parametrize('encoding', ['utf-8', 'utf-16'])
def test_dae_source_metadata_removed_and_texture_resolved_without_geometry_changes(tmp_path, encoding):
    root = tmp_path / 'unpacked'
    private = '<author>Workstation login</author><source_data>file:///C:/private/model.blend</source_data>'
    old = '/D:/BeamNG/vehicles/common/panel.color.png'
    dae = ('<COLLADA><asset><contributor>' + private + '<authoring_tool>Blender</authoring_tool>'
           '</contributor><unit meter="0.01"/><up_axis>Z_UP</up_axis></asset>'
           '<library_images><image><init_from>' + old + '</init_from></image></library_images>'
           '<library_geometries><float_array>1.0 -2 3e-4</float_array></library_geometries></COLLADA>')
    local = write(root, 'vehicles/demo/model.DAE', dae.encode(encoding))
    stock = tmp_path / 'common.zip'
    with zipfile.ZipFile(stock, 'w') as archive:
        archive.writestr('vehicles/common/panel.color.dds', b'not copied')
    target = tmp_path / 'mod.zip'
    make_zip(root, target, asset_archives=[stock])
    with zipfile.ZipFile(target) as archive:
        assert archive.read('vehicles/demo/model.DAE').decode(encoding) == dae.replace(private, '').replace(
            old, '/vehicles/common/panel.color.dds')
    assert local.read_bytes() == dae.encode(encoding)


def test_source_dae_authoring_images_survive_packaging_with_portable_uris(tmp_path):
    model = "vehicles/demo/source.dae"
    source = tmp_path / "source.zip"
    uris = {
        "nested": "file:///C:/Artist/Project/textures/Dial%20A.png",
        "alongside": r"D:\art\somewhere\swatch.jpg",
        "absent": "/home/artist/Project/textures/Author%20Only.png",
        "share": "//workstation/share/old/Logo.png",
        "vfs": "C:/Game/vehicles/demo/dashboard.png",
        "relative": "art/keep.png",
    }
    images = "".join(f'<image id="{key}"><init_from>{uri}</init_from></image>' for key, uri in uris.items())
    effects = '<library_effects><effect id="dash"><surface><init_from>absent</init_from></surface></effect></library_effects>'
    doc = f'<COLLADA xmlns="urn:collada"><library_images>{images}</library_images>{effects}</COLLADA>'
    with zipfile.ZipFile(source, "w") as z:
        z.writestr(model, doc)
        for name in ("Textures/Dial A.dds", "Dial A.png", "swatch.jpg", "dashboard.dds"):
            z.writestr("vehicles/demo/" + name, b"pixels")
        z.writestr("vehicles/other/Author Only.png", b"unrelated")

    def bindings(root):
        return {image.get("id"): image.findtext("{*}init_from") for image in root.findall("{*}library_images/{*}image")}

    assert bindings(parse_dae(source, model).getroot()) == uris
    tree = parse_dae(source, model, portable_images=True)
    dest = tmp_path / "out"
    generated = write(dest, "vehicles/demo/model.dae", ET.tostring(tree.getroot(), encoding="utf-8"))
    package = tmp_path / "result.zip"
    make_zip(dest, package, asset_archives=[source])
    with zipfile.ZipFile(package) as z:
        xml = ET.fromstring(z.read("vehicles/demo/model.dae"))
        assert bindings(xml) == {
            "nested": "/vehicles/demo/Textures/Dial%20A.dds", "alongside": "/vehicles/demo/swatch.jpg",
            "absent": "Author%20Only.png", "share": "Logo.png", "vfs": "/vehicles/demo/dashboard.dds",
            "relative": "art/keep.png",
        }
        assert xml.findtext(".//{*}surface/{*}init_from") == "absent"
    prior = package.read_bytes()
    generated.write_bytes(generated.read_bytes().replace(b"Author%20Only.png", b"C:/workspace/leaked.png"))
    with pytest.raises(ModPrivacyError, match="no game asset path"):
        make_zip(dest, package, asset_archives=[source])
    assert package.read_bytes() == prior


def test_missing_game_image_in_source_dae_still_blocks_publication(tmp_path):
    member = "vehicles/demo/model.dae"
    source = tmp_path / "artist.zip"
    with zipfile.ZipFile(source, "w") as z:
        z.writestr(member, "<COLLADA><library_images><image>"
                   "<init_from>C:/installed/vehicles/demo/missing.png</init_from>"
                   "</image></library_images></COLLADA>")
    tree = parse_dae(source, member, portable_images=True)
    write(tmp_path / "out", member, ET.tostring(tree.getroot()))
    with pytest.raises(ModPrivacyError, match="vehicles/demo/missing.png was not found"):
        make_zip(tmp_path / "out", tmp_path / "result.zip", asset_archives=[source])


def test_game_relative_paths_need_no_source_archive_scan(tmp_path):
    root = tmp_path / 'unpacked'
    dae = b'<COLLADA><init_from>/vehicles/demo/texture.dds</init_from></COLLADA>'
    write(root, 'vehicles/demo/model.dae', dae)
    make_zip(root, tmp_path / 'mod.zip', asset_archives=[tmp_path / 'does-not-exist.zip'])


def test_namespaced_dae_encoded_uri_uses_actual_game_file(tmp_path):
    root = tmp_path / 'unpacked'
    write(root, 'vehicles/demo/texture.dds', b'pixels')
    write(root, 'vehicles/demo/model.dae', b'<c:COLLADA xmlns:c="urn:collada">'
          b'<c:init_from>file:///C&#58;/Users/Private%20Name/vehicles/demo/texture.png</c:init_from>'
          b'</c:COLLADA>')
    make_zip(root, tmp_path / 'mod.zip')
    with zipfile.ZipFile(tmp_path / 'mod.zip') as archive:
        assert b'<c:init_from>/vehicles/demo/texture.dds</c:init_from>' in archive.read('vehicles/demo/model.dae')


def test_jbeam_comments_are_not_unc_paths_but_private_comments_are_redacted(tmp_path):
    root = tmp_path / 'unpacked'
    source = (b'{//limiter/damping\n"value": "kept", /* source C:/Users/private/a.blend */\n'
              b'// asset //nas/private/a.blend\n//10x4/6 twin steer\n"other": true}')
    write(root, 'vehicles/demo/test.jbeam', source)
    make_zip(root, tmp_path / 'mod.zip')
    with zipfile.ZipFile(tmp_path / 'mod.zip') as archive:
        assert archive.read('vehicles/demo/test.jbeam') == source.replace(
            b'/* source C:/Users/private/a.blend */', b'/* local path omitted */').replace(
            b'// asset //nas/private/a.blend', b'// local path omitted')


def test_multiple_local_images_share_one_archive_directory_read(tmp_path, monkeypatch):
    root = tmp_path / 'unpacked'
    stock = tmp_path / 'stock.zip'
    for name in ('one', 'two'):
        write(root, f'vehicles/demo/{name}.dae',
              f'<COLLADA><init_from>C:/author/vehicles/demo/{name}.png</init_from></COLLADA>'.encode())
    with zipfile.ZipFile(stock, 'w') as archive:
        for name in ('one', 'two'):
            archive.writestr(f'vehicles/demo/{name}.dds', b'pixels')
    reads = []
    original = zipfile.ZipFile.namelist

    def record(archive):
        reads.append(Path(archive.filename))
        return original(archive)

    monkeypatch.setattr(zipfile.ZipFile, 'namelist', record)
    make_zip(root, tmp_path / 'mod.zip', asset_archives=[stock])
    assert reads == [stock]


def test_plate_export_cache_includes_packaging_revision(monkeypatch):
    from beamxp.core import mod_privacy
    from beamxp.plates.generator import _plate_export_fingerprint

    old = _plate_export_fingerprint([])
    monkeypatch.setattr(mod_privacy, 'PACKAGING_VERSION', mod_privacy.PACKAGING_VERSION + 1)
    assert _plate_export_fingerprint([])['fingerprint'] != old['fingerprint']
