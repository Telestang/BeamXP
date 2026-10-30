"""2026-10-30: Custom sound-only consumers require the audited source bytes."""
import hashlib
import zipfile
from types import SimpleNamespace

from beamxp import jbeam_structure_controllers as controllers


def test_custom_controller_source_is_verified_and_cache_tracks_archive_changes(tmp_path, monkeypatch):
    source = b'local soundNodeId = 0\nreturn {}\n'
    name = 'propAnimation/testLever'
    fields = frozenset({'moveSoundNode:'})
    monkeypatch.setattr(controllers, 'SOUND_ONLY_CONTROLLERS', {name: (hashlib.sha256(source).hexdigest(), fields)})
    archive = tmp_path / 'car.zip'
    context = SimpleNamespace(source_zip=archive, vehicle_path='vehicles/car')
    rows = [SimpleNamespace(section='controller', effective={'fileName': name})]
    with zipfile.ZipFile(archive, 'w') as out:
        out.writestr('vehicles/car/lua/controller/' + name + '.lua', source.replace(b'\n', b'\r\n'))
    assert controllers.verified_sound_fields(context, rows) == {name: fields}
    with zipfile.ZipFile(archive, 'w') as out:
        out.writestr('vehicles/car/lua/controller/' + name + '.lua', source + b'-- different implementation')
    assert controllers.verified_sound_fields(context, rows) == {}


def test_missing_controller_source_does_not_authorize_by_name(tmp_path):
    context = SimpleNamespace(source_zip=tmp_path / 'missing.zip', vehicle_path='vehicles/car')
    rows = [SimpleNamespace(section='controller', effective={'fileName': 'propAnimation/monostableShifter'})]
    assert controllers.verified_sound_fields(context, rows) == {}
