"""Resolve an archived COLLADA source consistently for discovery, preview and export."""

import hashlib
import json
import logging
import os
import subprocess
import threading
import time
import uuid
import zipfile
import zlib
from contextlib import suppress
from functools import lru_cache
from pathlib import Path, PurePosixPath, PureWindowsPath
from xml.etree import ElementTree as ET
from xml.parsers import expat

from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.constants import APP_SETTINGS_PATH, USER_DATA_DIR
from beamxp.core.files import beamng_game_common_zips
from beamxp.core.temporary_work import temporary_directory

RECOVERY_VERSION = 1
CACHE_DIR = USER_DATA_DIR / 'cache' / 'recovered_shapes'
_READ_ERRORS = (ET.ParseError, expat.ExpatError, LookupError, zipfile.BadZipFile, zlib.error, EOFError)
_CHUNK = 1024 * 1024


def _identity(archive, member):
    info = archive.getinfo(member)
    if archive.filename is None:
        # 2026-11-30: An anonymous archive has no stable filesystem stamp.
        # Keep its decisions local to this open ZIP, including sibling changes.
        if not hasattr(archive, '_beamxp_shape_identity'):
            archive._beamxp_shape_identity = uuid.uuid4().hex
        stamp = archive._beamxp_shape_identity
    else:
        stat = os.fstat(archive.fp.fileno())
        stamp = (str(Path(archive.filename).resolve()), stat.st_mtime_ns, stat.st_ctime_ns,
                 stat.st_size, stat.st_ino)
    recipe = [RECOVERY_VERSION, stamp, info.filename, info.file_size, info.CRC]
    return hashlib.sha256(json.dumps(recipe).encode()).hexdigest()


@lru_cache(maxsize=1024)
def _validated(key):
    return threading.Event()


def _copy(source, output, check):
    while chunk := source.read(_CHUNK):
        check()
        output.write(chunk)


def _parse(source, check):
    parser = ET.XMLParser()
    while chunk := source.read(_CHUNK):
        check()
        parser.feed(chunk)
    return ET.ElementTree(parser.close())


def _xml_candidate(source, candidate, check):
    from lxml import etree

    # 2026-11-30: This only proposes an editable representation. The game must
    # compile both the original and this candidate to identical shape data.
    try:
        parser = etree.XMLParser(recover=True, huge_tree=True, resolve_entities=False,
                                 load_dtd=False, no_network=True, remove_comments=True)
        tree = etree.parse(str(source), parser)
        if tree.getroot() is None:
            return False
        candidate.parent.mkdir()
        tree.write(str(candidate), encoding='utf-8', xml_declaration=True)
        validator = expat.ParserCreate(namespace_separator='}')
        with candidate.open('rb') as handle:
            while chunk := handle.read(_CHUNK):
                check()
                validator.Parse(chunk, False)
            validator.Parse(b'', True)
        return True
    except (etree.Error, expat.ExpatError):
        candidate.unlink(missing_ok=True)
        return False


def _read_compiled(path):
    from beamxp.core.cached_collada import MAX_BODY

    if path.stat().st_size > MAX_BODY:
        raise ValueError("Compiled shape exceeds the supported size")
    return path.read_bytes()


def _game_executable():
    folders = []
    try:
        settings = json.loads(APP_SETTINGS_PATH.read_bytes())
        if isinstance(settings, dict) and settings.get('gameVehiclesFolder'):
            folders.append(Path(settings['gameVehiclesFolder']))
    except (OSError, ValueError, TypeError):
        pass
    folders.extend(path.parent for path in beamng_game_common_zips())
    for folder in folders:
        executable = folder.parent.parent / 'Bin64' / 'BeamNG.drive.x64.exe'
        if executable.is_file():
            return executable
    raise ValueError("No readable companion CDAE or installed BeamNG importer was found")


def _import_source(archive, member, work, output, check):
    from beamxp.core.cached_collada import shape_body, write_collada

    # 2026-11-30: ge/extensions/util/worker.lua uses compileCollada to import
    # uncached source shapes. Run that importer against a private DAE and profile.
    # Only the DAE enters the profile; mod scripts are never mounted or executed.
    executable = _game_executable()
    current = work / 'current'
    current.mkdir()
    filename = PurePosixPath(member.replace('\\', '/')).name
    if PureWindowsPath(filename).is_reserved() or any(c in '<>:"|?*' or ord(c) < 32 for c in filename):
        filename = 'input.dae'
    authored = current / 'authored' / filename
    authored.parent.mkdir()
    with archive.open(member) as source, authored.open('wb') as private:
        _copy(source, private, check)
    candidate = current / 'candidate' / filename
    has_candidate = _xml_candidate(authored, candidate, check)
    paths = {'source': '/authored/' + filename, 'candidate': '/candidate/' + filename}
    (current / 'paths.json').write_text(json.dumps(paths), encoding='utf-8')
    check()
    (current / 'compile.lua').write_text(
        """core_jobsystem.create(function(job)
  job.sleep(0.1)
  local paths = jsonReadFile('/paths.json')
  local code = compileCollada(paths.source, '/shape.cdae', '', false)
  local proof
  if code == 0 and FS:fileExists(paths.candidate) then
    proof = compileCollada(paths.candidate, '/proof.cdae', '', false)
  end
  jsonWriteFile('/result.json', {code=code, proof=proof})
  Engine.requestShutdown()
end)
""", encoding='utf-8')
    args = [str(executable), '-headless', '-noui', '-nosfx', '-userpath', str(work),
            '-lua', "dofile('/compile.lua')"]
    with subprocess.Popen(args, cwd=executable.parent.parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc:
        try:
            deadline = time.monotonic() + 120
            while proc.poll() is None:
                check()
                if time.monotonic() > deadline:
                    raise ValueError("BeamNG timed out importing the COLLADA source")
                time.sleep(.1)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    result = current / 'result.json'
    status = json.loads(result.read_bytes()) if result.is_file() else {}
    if status.get('code') != 0:
        raise ValueError("BeamNG could not import the source mesh")
    compiled = _read_compiled(current / 'shape.cdae')
    if has_candidate and status.get('proof') == 0:
        digest = hashlib.sha256(shape_body(compiled)).digest()
        if digest == hashlib.sha256(shape_body(_read_compiled(current / 'proof.cdae'))).digest():
            os.replace(candidate, output)
            return
    write_collada(compiled, output, check)


def _decode_compiled(archive, member, output, check):
    from beamxp.core.cached_collada import MAX_BODY, write_collada

    if archive.getinfo(member).file_size > MAX_BODY:
        raise ValueError("Compiled shape exceeds the supported size")
    check()
    write_collada(archive.read(member), output, check)


def _resolve(archive, member, work, output, check):
    if member.lower().endswith('.cdae'):
        _decode_compiled(archive, member, output, check)
        return
    # 2026-11-30: ge/extensions/util/compileMeshes.lua:work derives the
    # compiled path by replacing the source's extension in the same directory.
    sibling = PurePosixPath(member).with_suffix('.cdae').as_posix().casefold()
    name = next((i for i in archive.infolist() if i.filename.casefold() == sibling), None)
    if name is None:
        _import_source(archive, member, work, output, check)
        return
    try:
        _decode_compiled(archive, name.filename, output, check)
    except (ValueError, zipfile.BadZipFile, zlib.error, EOFError) as exc:
        try:
            _import_source(archive, member, work, output, check)
        except (ValueError, OSError, zipfile.BadZipFile, zlib.error, EOFError) as native:
            raise ValueError(f"{name.filename}: {exc}. Authored mesh: {native}") from native


def _prune(keep):
    entries = []
    for path in CACHE_DIR.glob('*.dae'):
        with suppress(FileNotFoundError):
            stat = path.stat()
            entries.append((stat.st_mtime_ns, path, stat.st_size))
    total = sum(size for _, _, size in entries)
    for _, path, size in sorted(entries):
        if total <= 1024**3:
            break
        if path != keep:
            with preparation_lock(CACHE_DIR, path.stem, blocking=False) as acquired:
                if acquired:
                    with suppress(OSError):
                        path.unlink()
                        total -= size


def _recover(archive, member, key, original, check):
    target = CACHE_DIR / (key + '.dae')
    with preparation_lock(CACHE_DIR, key, check):
        if not target.is_file():
            try:
                with temporary_directory(dir=CACHE_DIR) as work:
                    pending = work / 'recovered.dae'
                    _resolve(archive, member, work, pending, check)
                    check()
                    os.replace(pending, target)
            except (ValueError, OSError, zipfile.BadZipFile, EOFError, zlib.error) as exc:
                reason = f"{original}. Shape recovery failed: {exc}" if original is not None else str(exc)
                raise ValueError(f"{archive.filename} / {member}: {reason}") from exc
            _prune(target)
            logging.getLogger(__name__).info("Prepared COLLADA geometry for %s / %s", archive.filename, member)
        return target.open('rb')


def _prepared_source(archive, member, key, check):
    try:
        return (CACHE_DIR / (key + '.dae')).open('rb')
    except FileNotFoundError:
        if member.lower().endswith('.cdae'):
            return _recover(archive, member, key, None, check)
        return None


def parse_member(archive, member, check=lambda: None, *, data=None):
    check()
    key = _identity(archive, member)
    valid = _validated(key)
    cached = None if valid.is_set() else _prepared_source(archive, member, key, check)
    if cached:
        with cached:
            return _parse(cached, check)
    try:
        if data is not None:
            tree = ET.ElementTree(ET.fromstring(data))
        else:
            with archive.open(member) as source:
                tree = _parse(source, check)
        valid.set()
        return tree
    except _READ_ERRORS as exc:
        with _recover(archive, member, key, exc, check) as source:
            return _parse(source, check)


def copy_member(archive, member, output, check=lambda: None):
    check()
    key = _identity(archive, member)
    valid = _validated(key)
    cached = None if valid.is_set() else _prepared_source(archive, member, key, check)
    if cached:
        with cached:
            _copy(cached, output, check)
        return
    try:
        # 2026-11-30: Extraction can run in its own worker before discovery.
        # Validate while copying, without allocating a second geometry tree.
        parser = None if valid.is_set() else expat.ParserCreate(namespace_separator='}')
        with archive.open(member) as source:
            while chunk := source.read(_CHUNK):
                check()
                if parser is not None:
                    parser.Parse(chunk, False)
                output.write(chunk)
            if parser is not None:
                parser.Parse(b'', True)
        valid.set()
    except _READ_ERRORS as exc:
        with _recover(archive, member, key, exc, check) as source:
            output.seek(0)
            output.truncate()
            _copy(source, output, check)
