import io
import json
import os
import shutil
import struct
import zipfile
from concurrent.futures import CancelledError, ThreadPoolExecutor
from copy import copy
from pathlib import Path
from unittest.mock import Mock
from xml.etree import ElementTree as ET

import msgpack
import numpy as np
import pytest
import zstandard
from PIL import Image

from beamxp.core import cached_collada, shape_source
from beamxp.core.archive_extraction import extract_member
from beamxp.core.dae import load_common_dae_objects, parse_dae
from beamxp.core.files import vehicle_catalog_entries_in_zip, vehicle_shape_members
from beamxp.mesh_preview import geometry_from_root

MEMBER = 'vehicles/fixture/cab/assembly.dae'


def compiled_shape(*, compress=False, name='dashboard', sequences=0):
    def vector(dtype, width, entries=()):
        array = np.array(entries, dtype=dtype).reshape(-1, width)
        return [len(array), array.itemsize * width, array.tobytes()]

    empty = vector('<i4', 1)
    nodes = vector('<i4', 5, [[0, -1, 0, 0, 0], [1, 0, 0, 0, 0]])
    objects = vector('<i4', 6, [[1, 1, 0, 1, 0, 0]])
    rotations = vector('<i2', 4, [[0, 0, 0, 32767], [0, 0, 0, 32767]])
    translations = vector('<f4', 3, [[1, 2, 3], [0, 1, 0]])
    positions = vector('<f4', 3, [[0, 0, 0], [0, 1, 0], [1, 0, 0]])
    uv = vector('<f4', 2, [[0, .75], [0, .25], [1, .75]])
    colors = vector('u1', 4, [[255, 0, 0, 255]] * 3)
    normals = vector('<f4', 3, [[0, 0, 1]] * 3)
    primitives = vector('<u4', 3, [[0, 3, 0x20000000]])
    indices = vector('<u4', 1, [0, 1, 2])
    mesh = [0, 1, 1, -1, 0, 0, 0, *positions, *uv, *uv, *colors, *normals,
            *empty, *primitives, *indices, *empty, 3, 0]
    values = [0] * 6 + nodes + objects + empty * 4 + rotations + translations + empty * 11
    values.extend([2, 'root', name, 1, *mesh, sequences, 1, 'instrument', *([0] * 6)])
    body = b''.join(msgpack.packb(v) for v in values)
    if compress:
        body = zstandard.ZstdCompressor().compress(body)
    header = msgpack.packb({'bodysize': len(body), 'compression': compress})
    return struct.pack('<II', 31, len(header)) + header + body


def write_archive(path, source, compiled=None):
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr(MEMBER, source)
        if compiled is not None:
            z.writestr(MEMBER[:-4] + '.CDAE', compiled)


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(shape_source, 'CACHE_DIR', tmp_path / 'cache')


@pytest.mark.parametrize('can_link', [True, False])
def test_private_uv_worker_uses_prepared_shape_after_binary_discovery(tmp_path, monkeypatch, can_link):
    from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
        extract_archive_member,
        scan_vehicle_archive,
    )

    source = tmp_path / 'vehicle.zip'
    member = MEMBER[:-4] + '.cached.dts'
    with zipfile.ZipFile(source, 'w') as archive:
        archive.writestr(member, compiled_shape())
    parse_dae(source, member)
    prepared, = shape_source.CACHE_DIR.glob('*.dae')
    expected = prepared.read_bytes()
    monkeypatch.setattr(shape_source, '_decode_compiled', Mock(side_effect=AssertionError('decoded twice')))
    if not can_link:
        monkeypatch.setattr(os, 'link', Mock(side_effect=OSError('different volume')))

    archive = scan_vehicle_archive(source, tmp_path / 'private')
    path = extract_archive_member(archive, member, private_shape=True)
    assert path.samefile(prepared) == can_link
    assert extract_archive_member(archive, member, private_shape=True) == path
    editable = extract_archive_member(archive, member)
    assert not editable.samefile(prepared)
    if can_link:
        editable.write_bytes(b'edited separately')
    prepared.unlink()
    assert path.read_bytes() == expected


@pytest.mark.parametrize('compress,damage_crc', [(False, False), (True, True)])
def test_recovery_keeps_geometry_and_attributes_for_load_and_extraction(tmp_path, compress, damage_crc):
    path = tmp_path / 'source.zip'
    source = b'<COLLADA>original</COLLADA>' if damage_crc else b'<COLLADA>a & b</COLLADA>'
    write_archive(path, source, compiled_shape(compress=compress))
    if damage_crc:
        path.write_bytes(path.read_bytes().replace(b'original', b'\0' * 8, 1))
    target = extract_member(path, MEMBER, tmp_path / 'preview.dae', tmp_path)
    tree = parse_dae(path, MEMBER)
    assert ET.tostring(tree.getroot()) == ET.tostring(ET.parse(target).getroot())
    scene = geometry_from_root(tree.getroot())
    matrix, gid = scene.nodes['dashboard'][0]
    assert scene.nodes['root'][0][1] == gid
    np.testing.assert_allclose(matrix[:3, 3], [1, 3, 3])
    pos, tri = scene.geoms[gid]
    np.testing.assert_allclose(pos[tri[0]], [[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    for uv in (scene.uvs[gid][0], scene.uvs[gid][1]):
        np.testing.assert_allclose(uv[tri[0]], [[0, .25], [1, .25], [0, .75]])
    assert scene.node_bindings['dashboard'] == [{'instrument-material': ('instrument', 0)}]
    assert tree.find('.//{*}input[@semantic="COLOR"]') is not None
    np.testing.assert_allclose(scene.normals[gid], [[0, 0, 1]] * 3)


def test_healthy_source_is_copied_verbatim_then_supersedes_cached_repair(tmp_path):
    path, target = tmp_path / 'model.zip', tmp_path / 'mesh.dae'
    write_archive(path, b'<a>broken &</a>', compiled_shape())
    extract_member(path, MEMBER, target, tmp_path)
    assert b'dashboard' in target.read_bytes()
    valid = b'<?xml version="1.0"?><COLLADA><!-- authored source --></COLLADA>'
    write_archive(path, valid, b'invalid compiled shape')
    parse_dae(path, MEMBER)
    assert extract_member(path, MEMBER, target, tmp_path).read_bytes() == valid


def test_compiled_only_model_is_selectable_and_mixed_shapes_keep_authored_precedence(tmp_path):
    path = tmp_path / 'model.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('vehicles/fixture/standard.pc', '{}')
        z.writestr('vehicles/fixture/body.CDAE', compiled_shape())
        z.writestr('vehicles/fixture/cab/trim.cdae', compiled_shape())
    assert [e.vehicle_id for e in vehicle_catalog_entries_in_zip(path)] == ['fixture']
    with zipfile.ZipFile(path, 'a') as z:
        z.writestr('vehicles/fixture/cab/TRIM.dae', '<COLLADA/>')
        z.writestr('vehicles/fixture/a/TRIM.DAE', '<COLLADA/>')
        z.writestr('vehicles/fixture/a/trim.CDAE', compiled_shape())
        z.writestr('vehicles/other/body.dae', '<COLLADA/>')
        assert vehicle_shape_members(z, 'fixture', root_first=True) == [
            'vehicles/fixture/body.CDAE', 'vehicles/fixture/a/TRIM.DAE', 'vehicles/fixture/cab/TRIM.dae']


@pytest.mark.parametrize('compressed', [False, True])
def test_shared_compiled_meshes_decode_only_matching_shapes_and_reuse_geometry(tmp_path, monkeypatch, compressed):
    path = tmp_path / 'common.zip'
    member = 'vehicles/common/parts/mounted.CDAE'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('vehicles/common/parts/irrelevant.cdae', compiled_shape(name='other', compress=compressed))
        z.writestr(member, compiled_shape(name='shared_switch', compress=compressed))
    decode = Mock(wraps=shape_source._decode_compiled)
    monkeypatch.setattr(shape_source, '_decode_compiled', decode)
    monkeypatch.setattr(shape_source, '_import_source', Mock(side_effect=AssertionError('native fallback')))
    objects, preview, paths = load_common_dae_objects([path], {'shared_switch'}, {})
    assert paths == [member] and 'shared_switch' in preview
    assert objects['shared_switch'].dae_path == member and objects['shared_switch'].dae_source_zip == path
    assert parse_dae(path, member).find('.//{*}node[@name="shared_switch"]') is not None
    output = extract_member(path, member, tmp_path / 'shared.dae', tmp_path)
    assert 'shared_switch' in geometry_from_root(ET.parse(output).getroot()).nodes
    assert [args.args[1] for args in decode.call_args_list] == [member]


def test_prepared_mesh_lookup_reuses_collada_after_restart_and_invalidates_on_replacement(tmp_path, monkeypatch):
    archive = tmp_path / 'vehicle.zip'
    member = 'vehicles/common/wheel.cached.dts'

    def publish(name):
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr(member, compiled_shape(name=name))
            z.writestr(MEMBER, b'<COLLADA/>')

    publish('wheel')
    with zipfile.ZipFile(archive) as z:
        with shape_source.open_prepared_member(z, MEMBER) as authored:
            assert authored is None
        with shape_source.open_prepared_member(z, member) as prepared:
            first_path = Path(prepared.name)
            assert b'wheel' in prepared.read()
    shape_source._member_state.cache_clear()
    with zipfile.ZipFile(archive) as z, monkeypatch.context() as patch:
        patch.setattr(z, 'open', Mock(side_effect=AssertionError('reopened compiled member')))
        assert shape_source.compiled_alias_candidates(z, member) is None
        assert shape_source.parse_member(z, member).find('.//{*}node[@name="wheel"]') is not None
        assert 'wheel' in shape_source.compiled_alias_candidates(z, member)
        with shape_source.open_prepared_member(z, member) as reopened:
            assert Path(reopened.name) == first_path
    publish('replacement')
    with zipfile.ZipFile(archive) as z:
        candidates = shape_source.compiled_alias_candidates(z, member)
        assert 'replacement' in candidates and 'wheel' not in candidates
        with shape_source.open_prepared_member(z, member) as replaced:
            assert Path(replaced.name) != first_path


def test_repeated_shared_query_skips_previously_rejected_compiled_mesh_without_decoding(tmp_path, monkeypatch):
    archive = tmp_path / 'vehicle.zip'
    member = 'vehicles/common/wheel.cached.dts'
    with zipfile.ZipFile(archive, 'w') as z:
        z.writestr(member, compiled_shape(name='wheel'))
    with zipfile.ZipFile(archive) as z:
        assert 'other' not in shape_source.compiled_alias_candidates(z, member)
    with zipfile.ZipFile(archive) as z:
        monkeypatch.setattr(z, 'open', Mock(side_effect=AssertionError('repeated name probe')))
        assert 'wheel' in shape_source.compiled_alias_candidates(z, member)
    assert not list(shape_source.CACHE_DIR.glob('*.dae'))


@pytest.mark.parametrize('compiled,error', [(b'bad', 'Incomplete CDAE'), (compiled_shape(sequences=1), 'Animated')])
def test_unreadable_compiled_only_member_identifies_shape_without_importing_binary(tmp_path, monkeypatch, compiled, error):
    member = 'vehicles/car/cab.CDAE'
    path = tmp_path / 'source.zip'
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr(member, compiled)
    monkeypatch.setattr(shape_source, '_import_source', Mock(side_effect=AssertionError('native fallback')))
    with pytest.raises(ValueError, match=error) as failure:
        parse_dae(path, member)
    assert member in str(failure.value)
    assert not list(shape_source.CACHE_DIR.glob('*.dae'))


def test_texture_pipeline_reads_compiled_only_shapes_and_respects_mount_order(tmp_path):
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

    path, dependency = tmp_path / 'mod.zip', tmp_path / 'common.zip'
    compiled = MEMBER[:-4] + '.CDAE'
    texture = 'vehicles/fixture/cab/panel.png'
    png = io.BytesIO()
    Image.new('RGB', (2, 2), (10, 80, 170)).save(png, format='PNG')
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr(compiled, compiled_shape(name='mod_switch'))
        z.writestr(texture, png.getvalue())
        z.writestr('vehicles/fixture/cab/main.materials.json', json.dumps({
            'instrument': {'class': 'Material', 'mapTo': 'instrument', 'Stages': [{'baseColorMap': '/' + texture}]}
        }))
    with zipfile.ZipFile(dependency, 'w') as z:
        z.writestr(MEMBER, '<COLLADA/>')
    for mounts in ([], [dependency]):
        scanned = assets.scan_vehicle_archive(path, tmp_path / 'assets', mounts)
        assert scanned.dae_members == (compiled,)
        local = assets.extract_archive_member(scanned, compiled)
        assert local.suffix == '.dae'
        loaded = assets.load_dae(local)
        switch = next(part for part in loaded.parts if part.node_name == 'mod_switch')
        assert 'instrument' in assets.material_names_for_part(loaded, switch)
        binding, = assets.archive_texture_bindings_for_part(scanned, loaded, switch)
        assert binding.texture_member == texture
        with Image.open(assets.extract_archive_member(scanned, binding.texture_member)) as image:
            assert image.getpixel((1, 1)) == (10, 80, 170)
        if mounts:
            authored = assets.extract_archive_member(scanned, MEMBER)
            assert authored != local and authored.read_bytes() == b'<COLLADA/>'
    first = assets.scan_vehicle_archive(dependency, tmp_path / 'reverse', [path])
    assert first.dae_members == (MEMBER,)


def test_concurrent_loads_share_recovery_and_replacement_invalidates_it(tmp_path, monkeypatch):
    path = tmp_path / 'model.zip'
    write_archive(path, b'<broken', compiled_shape())
    write = Mock(wraps=cached_collada.write_collada)
    monkeypatch.setattr(cached_collada, 'write_collada', write)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda _: parse_dae(path, MEMBER), range(2)))
    assert write.call_count == 1
    write_archive(path, b'<broken', compiled_shape(name='replacement'))
    assert parse_dae(path, MEMBER).find('.//{*}node[@name="replacement"]') is not None
    assert write.call_count == 2


def test_companion_replacement_with_unchanged_archive_stamp_changes_tree_identity(tmp_path, monkeypatch):
    path = tmp_path / 'model.zip'
    companion = (MEMBER[:-4] + '.cdae').upper().replace('/', '\\')

    def publish(name):
        with zipfile.ZipFile(path, 'w') as archive:
            archive.writestr(MEMBER, b'<broken')
            archive.writestr(companion, compiled_shape(name=name))

    publish('first')
    stamp = path.stat()
    monkeypatch.setattr(shape_source.os, 'fstat', lambda _fd: stamp)
    keys = []
    for name in ('first', 'other'):
        if keys:
            publish(name)
        with zipfile.ZipFile(path) as archive:
            key = shape_source.member_identity(archive, MEMBER)
            tree = shape_source.parse_member(archive, MEMBER)
            assert tree.shape_source_identity == key
            assert tree.find(f'.//{{*}}node[@name="{name}"]') is not None
            keys.append(key)
    assert keys[0] != keys[1]


def test_failure_identifies_member_and_preserves_previous_extraction(tmp_path, monkeypatch):
    path, target = tmp_path / 'source.zip', tmp_path / 'mesh.dae'
    write_archive(path, b'<COLLADA/>')
    extract_member(path, MEMBER, target, tmp_path)
    write_archive(path, b'<broken')
    monkeypatch.setattr(shape_source, 'APP_SETTINGS_PATH', tmp_path / 'settings.json')
    monkeypatch.setattr(shape_source, 'beamng_game_common_zips', list)
    with pytest.raises(ValueError, match='No readable companion') as error:
        extract_member(path, MEMBER, target, tmp_path)
    assert MEMBER in str(error.value) and path.name in str(error.value)
    assert target.read_bytes() == b'<COLLADA/>'
    assert not list(tmp_path.rglob('*.pending'))


def test_cancelled_repair_publishes_nothing_and_can_retry(tmp_path, monkeypatch):
    path = tmp_path / 'source.zip'
    write_archive(path, b'<broken', compiled_shape())
    with monkeypatch.context() as patch:
        patch.setattr(cached_collada, 'write_collada', Mock(side_effect=CancelledError))
        with pytest.raises(CancelledError):
            parse_dae(path, MEMBER)
    assert not list(shape_source.CACHE_DIR.glob('*.dae'))
    assert not list(shape_source.CACHE_DIR.glob('beamxp-transient-*'))
    assert parse_dae(path, MEMBER).find('.//{*}node') is not None


def test_unsupported_compiled_animation_reports_the_limitation():
    with pytest.raises(ValueError, match='Animated'):
        cached_collada.write_collada(compiled_shape(sequences=1), io.BytesIO())


def test_unusable_companion_retries_the_authored_mesh(tmp_path, monkeypatch):
    path = tmp_path / 'vehicle.zip'
    write_archive(path, b'<broken', b'old compiled shape')

    def native(archive, member, work, output, check):
        assert member == MEMBER
        output.write_bytes(b'<recovered/>')

    monkeypatch.setattr(shape_source, '_import_source', native)
    assert parse_dae(path, MEMBER).getroot().tag == 'recovered'


def test_recovery_keeps_same_stem_dts_independent_of_authored_shape(tmp_path, monkeypatch):
    shared = 'vehicles/common/controls/panel'
    path = tmp_path / 'vehicle.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr(MEMBER, b'<broken')
        archive.writestr(MEMBER[:-4] + '.cdae', b'bad')
        archive.writestr(MEMBER[:-4] + '.CACHED.DTS', compiled_shape(name='local_panel'))
        archive.writestr(shared + '.cdae', b'bad')
        archive.writestr(shared + '.dts', compiled_shape(name='shared_panel'))
    def native(archive, member, work, output, check):
        assert member == MEMBER
        cached_collada.write_collada(compiled_shape(name='authored'), output, check)
    monkeypatch.setattr(shape_source, '_import_source', native)
    assert parse_dae(path, MEMBER).find('.//{*}node[@name="authored"]') is not None
    assert parse_dae(path, MEMBER[:-4] + '.CACHED.DTS').find('.//{*}node[@name="local_panel"]') is not None
    found, _, _ = load_common_dae_objects([path], {'shared_panel'}, {})
    assert 'shared_panel' in found


def test_other_legacy_dts_uses_native_compiler_for_lookup_and_extraction(tmp_path, monkeypatch):
    member = 'vehicles/common/wheel.cached.dts'
    source = tmp_path / 'library.zip'
    with zipfile.ZipFile(source, 'w') as archive:
        archive.writestr(member, struct.pack('<5I', 25, 1, 1, 1, 0) + bytes(4))
    def native(archive, selected, work, output, check):
        assert selected == member
        cached_collada.write_collada(compiled_shape(name='wheel'), output, check)
    compiler = Mock(side_effect=native)
    monkeypatch.setattr(shape_source, '_import_dts', compiler)
    found, _, _ = load_common_dae_objects([source], {'wheel'}, {})
    assert 'wheel' in found
    assert extract_member(source, member, tmp_path / 'wheel.dae', tmp_path).exists()
    compiler.assert_called_once()


def test_shared_lookup_respects_dts_virtual_paths_across_mounts(tmp_path):
    mod, stock = tmp_path / 'mod.zip', tmp_path / 'stock.zip'
    wheel = 'vehicles/common/wheels/alloy.dts'
    with zipfile.ZipFile(mod, 'w') as archive:
        archive.writestr(wheel, compiled_shape(name='mod_wheel'))
    with zipfile.ZipFile(stock, 'w') as archive:
        archive.writestr(wheel.upper(), compiled_shape(name='hidden_wheel'))
        archive.writestr(wheel[:-4] + '.cached.dts', compiled_shape(name='other_wheel'))
    objects, _, _ = load_common_dae_objects([mod, stock], {'mod_wheel', 'hidden_wheel', 'other_wheel'}, {})
    assert set(objects) == {'mod_wheel', 'other_wheel'}


@pytest.mark.parametrize('mode,expected', [
    (1, [[0, 2, 1], [2, 3, 1]]),
    (2, [[0, 2, 1], [0, 3, 2]]),
])
def test_compiled_strip_and_fan_winding(mode, expected):
    faces, material = cached_collada._faces((0, 4, mode << 30), np.empty(0), 4)
    assert material == 0
    np.testing.assert_array_equal(faces, expected)


installed_trucks = pytest.mark.skipif(not (os.getenv('BEAMXP_TEST_TRUCK_ARCHIVE') and os.getenv('BEAMXP_SCRATCH_DIR')),
                                      reason='requires the stock truck archive and scripts/run_in_scratch.py')


@installed_trucks
def test_native_importer_decides_which_malformed_sources_can_load(tmp_path):
    with zipfile.ZipFile(os.environ['BEAMXP_TEST_TRUCK_ARCHIVE']) as stock:
        src = stock.read('vehicles/us_semi/logging/logging.dae')
    assert b'Blender User' in src
    expected = geometry_from_root(ET.fromstring(src))
    package = tmp_path / 'new-name.zip'
    for author in (b'R & D', b'A<x:metadata/>B'):
        write_archive(package, src.replace(b'Blender User', author, 1))
        result = geometry_from_root(parse_dae(package, MEMBER).getroot())
        for name, entries in expected.nodes.items():
            if entries:
                assert name in result.nodes
                assert len(expected.geoms[entries[0][1]][1]) == len(result.geoms[result.nodes[name][0][1]][1])
    write_archive(package, src.replace(b'Blender User', b'<a></b>', 1))
    with pytest.raises(ValueError, match='BeamNG could not import'):
        parse_dae(package, MEMBER)


@installed_trucks
def test_compiled_truck_body_matches_authored_triangle_corners():
    with zipfile.ZipFile(os.environ['BEAMXP_TEST_TRUCK_ARCHIVE']) as stock:
        stem = 'vehicles/us_semi/cargobox/cargobox'
        authored = geometry_from_root(ET.fromstring(stock.read(stem + '.dae')))
        recovered = io.BytesIO()
        cached_collada.write_collada(stock.read(stem + '.cdae'), recovered)
    shape = geometry_from_root(ET.fromstring(recovered.getvalue()))
    assert_same_triangle_corners(authored, shape)


def assert_same_triangle_corners(authored, shape):
    from scipy.spatial import cKDTree

    def material_corners(scene, node):
        (world, gid), = scene.nodes[node]
        points, triangles = scene.geoms[gid]
        positions = points @ world[:3, :3].T + world[:3, 3]
        normals = scene.normals[gid] @ np.linalg.inv(world[:3, :3])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        uv = scene.uvs[gid]
        vertices = np.column_stack([positions, normals, *(uv[i] for i in sorted(uv) if i < 2)])
        result = {}
        for start, end, symbol in scene.symbols[gid]:
            material, _ = scene.node_bindings[node][0][symbol]
            result.setdefault(material, []).append(vertices[triangles[start:end]])
        return {name: np.concatenate(chunks) for name, chunks in result.items()}

    assert set(shape.nodes) == set(authored.nodes)
    for node in shape.nodes:
        before, after = material_corners(authored, node), material_corners(shape, node)
        assert before.keys() == after.keys()
        for material, triangles in before.items():
            actual = after[material]
            assert triangles.shape == actual.shape
            # 2026-11-30: Native draw calls can reorder triangles and cycle
            # their starting corner while retaining the front-face winding.
            for src, dst in [(triangles, actual), (actual, triangles)]:
                cycles = np.concatenate([np.roll(src, i, axis=1) for i in range(3)])
                delta, _ = cKDTree(cycles.reshape(len(cycles), -1)).query(dst.reshape(len(dst), -1))
                assert delta.max() < 1e-4, (node, material)


@installed_trucks
@pytest.mark.parametrize('compiled_only', [False, True], ids=['authored', 'compiled-only'])
def test_stock_truck_previews_exports_and_engine_import(tmp_path, compiled_only):
    from beamxp import hand_drive_core as core
    from beamxp.mesh_preview import build_scene, parse_dae_geometry

    archive = Path(os.environ['BEAMXP_TEST_TRUCK_ARCHIVE'])
    if compiled_only:
        private_zip = tmp_path / archive.name
        with zipfile.ZipFile(archive) as src, zipfile.ZipFile(private_zip, 'w') as dst:
            for info in src.infolist():
                # 2026-11-30: This geometry fixture needs the model, trim and
                # material definitions. The installed truck also has a damaged DDS.
                if info.filename.lower().endswith(('.cdae', '.pc', '.jbeam', '.json', '.lua')):
                    with src.open(info) as source, dst.open(copy(info), 'w') as target:
                        shutil.copyfileobj(source, target, 1024 * 1024)
        archive = private_zip
    for vehicle, trim, dash in [('us_semi', 't82_base', 'longnose_dash'),
                                ('us_semi_tc-series', 'tc82_base', 'cabover_dash')]:
        context = core.load_vehicle_context(archive, vehicle, use_cache=False)
        if compiled_only:
            assert context.objects[dash].dae_path == 'vehicles/us_semi/us_semi.cdae'
        assert context.project_dir.is_relative_to(Path(os.environ['BEAMXP_SCRATCH_DIR']))
        conversion = core.base_conversion_config(context)
        core.set_variant_build_mode(conversion['variants'][trim], core.BUILD_CONVERTED)
        conversion['variants'][trim]['sourceHandOverride'] = core.HAND_LHD
        conversion['parts'][dash]['mode'] = core.MODE_MIRROR
        conversion['fixJbeamStructures'] = False
        payload = core.full_vehicle_preview_payload(context, conversion, trim, tmp_path, source_only=True)
        scene = build_scene(payload)
        assert dash in scene.groups and scene.triangle_count > 10000
        result = core.build_batch(context, conversion, write_zip=False, install=False, save_project_config=False)
        assert result.generated_configs == [trim + '_rhd']
        output, = result.generated_daes
        assert output.suffix == '.dae'
        authored = parse_dae_geometry(output)
        mesh, = [name for name in authored.nodes if dash in name and authored.nodes[name]]

        private = tmp_path / vehicle
        private.mkdir()
        package = private / 'output.zip'
        with zipfile.ZipFile(package, 'w') as z:
            z.write(output, 'verify.dae')
        with zipfile.ZipFile(package) as z:
            shape_source._import_source(z, 'verify.dae', private, private / 'verified.dae', lambda: None)
        compiled = (private / 'current' / 'shape.cdae').read_bytes()
        cached_collada.write_collada(compiled, private / 'in-game.dae')
        game = parse_dae_geometry(private / 'in-game.dae')
        assert mesh in game.nodes
        source_gid, game_gid = authored.nodes[mesh][0][1], game.nodes[mesh][0][1]
        assert len(authored.geoms[source_gid][1]) == len(game.geoms[game_gid][1]) > 0
        assert core.load_vehicle_context(archive, vehicle).loaded_from_cache
