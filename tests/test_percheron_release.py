"""2026-11-21: Release packaging preserves gameplay assets and removes build-only data."""
import copy
import json

import pytest

from scripts import package_percheron_release as release

INFO = 'mod_info/XPTEST/info.json'
MIXER = release.ROOT + 'common_mixer_mixer_handdrive.dae'
STOCK_IMAGE = 'vehicles/common/mixer/mixer_drum_skin_twirl_p.color.dds'


def payload():
    data = {name: b'private build data' for name in release.PRIVATE_FILES}
    data[release.MANIFEST] = release.json_bytes({'version': 3, 'instruments': {'configs': ['truck_rhd']}})
    data[INFO] = release.json_bytes({'tagid': 'XPTEST', 'path': 'XPTEST/', 'discussion_thread_id': 1,
        'title': 'old', 'version': '0.2.1', 'filename': 'percheron_XP_conversion.zip',
        'icon': 'preview.jpg', 'attachments': [{'filename': 'preview.jpg', 'title': 'old'}]})
    data['mod_info/XPTEST/preview.jpg'] = b'old thumbnail'
    data[release.ROOT + 'truck_rhd.pc'] = b'{"parts":{"frame":"converted"}}'
    data[release.ROOT + 'jbeam/handdrive_visual_conversion.jbeam'] = b'{"converted":{"slotType":"frame"}}'
    data['vehicles/common/licenseplates/custom/platefont_d.png'] = b'font image unchanged'
    data['lua/ge/extensions/beamxpPlateLoader.lua'] = b'-- existing plate runtime'
    data[MIXER] = b'''<?xml version="1.0"?><COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema">
<library_images><image id="skin"><init_from>/D:/BeamNG/vehicles/common/mixer/mixer_drum_skin_twirl_p.color.png</init_from></image></library_images>
<library_geometries><geometry id="keep_exactly"/></library_geometries></COLLADA>'''
    return data


def package(data, **kwargs):
    return release.prepare_release(data, author='Telestang', version='1.0', filename='percheron_RHD_UKDM.zip',
        font_credit='Font author (permission pending)', stock_files={STOCK_IMAGE}, timestamp=100, **kwargs)


def test_release_removes_private_data_and_changes_only_metadata_and_image_path():
    data = payload()
    original = copy.deepcopy(data)
    report, overview = package(data)
    assert set(report['removed']) == release.PRIVATE_FILES
    assert not release.PRIVATE_FILES.intersection(data)
    assert set(report['changed']) == {INFO, MIXER}
    for name in set(data) - {INFO, MIXER}:
        assert data[name] == original[name]
    assert data[MIXER] == original[MIXER].replace(
        b'/D:/BeamNG/vehicles/common/mixer/mixer_drum_skin_twirl_p.color.png', ('/' + STOCK_IMAGE).encode())
    info = json.loads(data[INFO])
    assert info['title'] == info['name'] == 'Percheron RHD UKDM'
    assert info['username'] == info['authors'] == 'Telestang'
    assert info['version'] == info['version_string'] == info['current_version_id'] == '1.0'
    assert info['filename'] == 'percheron_RHD_UKDM.zip'
    assert (info['tagid'], info['path'], info['discussion_thread_id']) == ('XPTEST', 'XPTEST/', 1)
    assert info['last_update'] == 100
    assert 'Frame > Cab > Interior > Dashboard > Gauges' in overview
    assert info['description'] == info['message'] == info['text'] == overview
    assert report['fontPermissionPending']


def test_release_replaces_obsolete_preview_and_references_both_screenshots():
    data = payload()
    images = tuple(b'\x89PNG\r\n\x1a\n' + label for label in (b'exterior', b'interior'))
    report, _ = package(data, pictures=images)
    assert 'mod_info/XPTEST/preview.jpg' not in data
    assert report['added'] == ['mod_info/XPTEST/exterior.png', 'mod_info/XPTEST/interior.png']
    info = json.loads(data[INFO])
    assert info['icon'] == 'exterior.png'
    assert len(info['attachments']) == 2
    for name in ('exterior.png', 'interior.png'):
        assert f'[img]/mod_info/XPTEST/{name}[/img]' in info['message']


def test_confirmed_permission_changes_audit_without_changing_game_assets():
    pending, approved = payload(), payload()
    first, _ = package(pending)
    second, _ = package(approved, font_permission_confirmed=True)
    assert first['fontPermissionPending'] and not second['fontPermissionPending']
    assert pending == approved


@pytest.mark.parametrize('member,contents,message', [
    (release.ROOT + 'jbeams/body/percheron_interior.jbeam', b'{}', 'Stock interior override'),
    ('vehicles/percheron/new.report.json', b'{}', 'Unexpected private build files'),
    ('vehicles/percheron/private.json', b'{"path":"C:\\\\Users\\\\someone\\\\asset"}', 'Local filesystem path'),
])
def test_release_rejects_overrides_and_unreviewed_private_content(member, contents, message):
    data = payload()
    data[member] = contents
    with pytest.raises(ValueError, match=message):
        package(data)


def test_missing_image_is_rejected_instead_of_guessing_a_resource():
    with pytest.raises(ValueError, match='Stock DAE image does not exist'):
        release.portable_dae_images(payload()[MIXER], set())


def test_unfinished_and_mismatched_builds_are_rejected():
    data = payload()
    data[release.MANIFEST] = release.json_bytes({'version': 2})
    with pytest.raises(ValueError, match='predates the stock-override fix'):
        package(data)
    data = payload()
    data[release.ROOT + 'extra_rhd.pc'] = b'{}'
    with pytest.raises(ValueError, match='manifest and configurations differ'):
        package(data)


def test_resource_urls_are_not_mistaken_for_workstation_paths():
    assert not release.LOCAL_PATH.search(b'http://www.collada.org/2005/11/COLLADASchema local://local/vehicles/common/analogOdo.html')
