"""Resolve archived BeamNG geometry to COLLADA for discovery, preview and export."""

import hashlib
import io
import json
import logging
import os
import struct
import subprocess
import time
import uuid
import zipfile
import zlib
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath, PureWindowsPath
from xml.etree import ElementTree as ET
from xml.parsers import expat

from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.constants import APP_SETTINGS_PATH, USER_DATA_DIR
from beamxp.core.files import beamng_game_common_zips
from beamxp.core.temporary_work import temporary_directory

# 2026-11-30: A companion named .cdae may contain a legacy v26 binary.
RECOVERY_VERSION = 2
CACHE_DIR = USER_DATA_DIR / 'cache' / 'recovered_shapes'
_READ_ERRORS = (ET.ParseError, expat.ExpatError, LookupError, zipfile.BadZipFile, zlib.error, EOFError)
_CHUNK = 1024 * 1024


class ShapeImporterUnavailable(ValueError):
    """The source requires the native importer and this attempt could not run it."""


def _archive_sources(archive):
    inventory = getattr(archive, '_beamxp_shape_sources', None)
    if inventory is not None and len(archive.filelist) == inventory[0]:
        return inventory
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
    companions = {}
    for entry in archive.infolist():
        name = entry.filename
        if name.lower().endswith('.cdae'):
            companions.setdefault(name.replace('\\', '/').casefold()[:-5], name)
    inventory = len(archive.filelist), stamp, companions
    archive._beamxp_shape_sources = inventory
    return inventory


def member_identity(archive, member):
    """Identify this exact source and any companion used to recover it."""
    info = archive.getinfo(member)
    _, stamp, companions = _archive_sources(archive)
    recipe = [RECOVERY_VERSION, stamp, info.filename, info.file_size, info.CRC]
    if member.lower().endswith('.dae'):
        name = companions.get(member.replace('\\', '/').casefold()[:-4])
        if name is not None:
            sibling = archive.getinfo(name)
            recipe.extend((name, sibling.file_size, sibling.CRC))
    return hashlib.sha256(json.dumps(recipe).encode()).hexdigest()


@dataclass
class _MemberState:
    authored_valid: bool = False
    compiled_aliases: frozenset[str] | None = None


@lru_cache(maxsize=1024)
def _member_state(key):
    return _MemberState()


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
    raise ShapeImporterUnavailable("No readable companion CDAE or installed BeamNG importer was found")


def _compile_with_game(executable, current, source_path, check, candidate_path=None):
    # 2026-11-30: ge/extensions/util/worker.lua uses compileCollada for its
    # native shape importer. The profile contains only the isolated mesh inputs.
    paths = {'source': source_path, 'candidate': candidate_path}
    (current / 'paths.json').write_text(json.dumps(paths), encoding='utf-8')
    check()
    (current / 'compile.lua').write_text(
        """core_jobsystem.create(function(job)
  job.sleep(0.1)
  local paths = jsonReadFile('/paths.json')
  local code = compileCollada(paths.source, '/shape.cdae', '', false)
  local proof
  if code == 0 and type(paths.candidate) == 'string' and FS:fileExists(paths.candidate) then
    proof = compileCollada(paths.candidate, '/proof.cdae', '', false)
  end
  jsonWriteFile('/result.json', {code=code, proof=proof})
  Engine.requestShutdown()
end)
""", encoding='utf-8')
    args = [str(executable), '-headless', '-noui', '-nosfx', '-userpath', str(current.parent),
            '-lua', "dofile('/compile.lua')"]
    with subprocess.Popen(args, cwd=executable.parent.parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as proc:
        try:
            deadline = time.monotonic() + 120
            while proc.poll() is None:
                check()
                if time.monotonic() > deadline:
                    raise ShapeImporterUnavailable("BeamNG timed out importing the source mesh")
                time.sleep(.1)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    result = current / 'result.json'
    status = json.loads(result.read_bytes()) if result.is_file() else {}
    if 'code' not in status:
        raise ShapeImporterUnavailable("BeamNG exited without reporting the source mesh import result")
    if status.get('code') != 0 or not (current / 'shape.cdae').is_file():
        raise ValueError("BeamNG could not import the source mesh")
    return _read_compiled(current / 'shape.cdae'), status.get('proof')


def _import_source(archive, member, work, output, check):
    from beamxp.core.cached_collada import shape_body, write_collada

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
    candidate_path = '/candidate/' + filename if _xml_candidate(authored, candidate, check) else None
    compiled, proof = _compile_with_game(executable, current, '/authored/' + filename, check, candidate_path)
    if candidate_path is not None and proof == 0:
        digest = hashlib.sha256(shape_body(compiled)).digest()
        if digest == hashlib.sha256(shape_body(_read_compiled(current / 'proof.cdae'))).digest():
            os.replace(candidate, output)
            return
    write_collada(compiled, output, check)


def _import_dts(archive, member, work, output, check):
    from beamxp.core.cached_collada import MAX_BODY, write_collada

    if archive.getinfo(member).file_size > MAX_BODY:
        raise ValueError("Compiled shape exceeds the supported size")
    check()
    executable = _game_executable()
    # 2026-11-30: The native compiler accepts legacy Torque geometry with a
    # .dts input name, including binaries originally published under .cdae.
    with temporary_directory(dir=work) as profile:
        current = profile / 'current'
        current.mkdir()
        with archive.open(member) as source, (current / 'input.dts').open('wb') as private:
            _copy(source, private, check)
        compiled, _ = _compile_with_game(executable, current, '/input.dts', check)
        write_collada(compiled, output, check)


def _compiled_format(prefix, file_size):
    """Select the binary reader, or defer a packed legacy shape to BeamNG."""
    from beamxp.core.cached_collada import MAX_BODY

    if file_size > MAX_BODY:
        raise ValueError("Compiled shape exceeds the supported size")
    # 2026-11-30: BeamNG shape files carry the format version in the low byte
    # of the first word. Both .dts and .cdae occur with either layout.
    if len(prefix) < 4:
        raise ValueError("Incomplete CDAE/DTS header")
    if prefix[0] == 26:
        from beamxp.core import cached_dts

        return cached_dts
    if prefix[0] == 31:
        from beamxp.core import cached_collada

        return cached_collada
    # 2026-11-30: Torque TSShape::read uses three contiguous packed buffers
    # (offsets in 32-bit words) in legacy versions from 19 onwards.
    if 19 <= prefix[0] < 31 and len(prefix) >= 16:
        words, start16, start8 = struct.unpack_from('<III', prefix, 4)
        if 0 < start16 <= start8 <= words and 16 + 4 * words + 4 <= file_size:
            return None
    raise ValueError(f"Unsupported compiled shape version {prefix[0]}")


def compiled_alias_candidates(archive, member):
    key = member_identity(archive, member)
    state = _member_state(key)
    if state.compiled_aliases is not None:
        return state.compiled_aliases
    if (CACHE_DIR / (key + '.dae')).is_file():
        # 2026-12-01: The next parse obtains the names from prepared COLLADA.
        # A v26 name probe alone would decompress and traverse the whole DTS.
        return None
    info = archive.getinfo(member)
    with archive.open(info) as source:
        decoder = _compiled_format(source.peek(16), info.file_size)
        if decoder:
            state.compiled_aliases = frozenset(decoder.compiled_alias_candidates(source, info.file_size))
    return state.compiled_aliases


def _decode_compiled(archive, member, output, check, work):
    info = archive.getinfo(member)
    with archive.open(info) as source, io.BytesIO() as data:
        decoder = _compiled_format(source.peek(16), info.file_size)
        if decoder:
            _copy(source, data, check)
            decoder.write_collada(data.getvalue(), output, check)
            return
    _import_dts(archive, member, work, output, check)


def _resolve(archive, member, work, output, check):
    if member.lower().endswith(('.cdae', '.dts')):
        _decode_compiled(archive, member, output, check, work)
        return
    # 2026-11-30: compileMeshes.lua:work derives this companion from the DAE.
    # Same-stem DTS files can supply independent flexbodies in the same vehicle.
    stem = member.replace('\\', '/').rsplit('.', 1)[0].casefold()
    _, _, companions = _archive_sources(archive)
    sibling = companions.get(stem)
    if sibling is None:
        _import_source(archive, member, work, output, check)
        return
    try:
        _decode_compiled(archive, sibling, output, check, work)
    except (ValueError, zipfile.BadZipFile, zlib.error, EOFError) as exc:
        try:
            _import_source(archive, member, work, output, check)
        except (ValueError, OSError, zipfile.BadZipFile, zlib.error, EOFError) as native:
            raise ValueError(f"{sibling}: {exc}. Authored mesh: {native}") from native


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
    if _member_state(key).authored_valid:
        return None
    try:
        return (CACHE_DIR / (key + '.dae')).open('rb')
    except FileNotFoundError:
        if member.lower().endswith(('.cdae', '.dts')):
            return _recover(archive, member, key, None, check)
        return None


@contextmanager
def open_prepared_member(archive, member, check=lambda: None):
    """Yield a read-only local COLLADA file, or None for an authored source."""
    check()
    source = _prepared_source(archive, member, member_identity(archive, member), check)
    if source is None:
        yield None
    else:
        with source:
            yield source


def parse_member(archive, member, check=lambda: None, *, data=None):
    check()
    key = member_identity(archive, member)
    state = _member_state(key)
    cached = _prepared_source(archive, member, key, check)
    if cached:
        with cached:
            tree = _parse(cached, check)
        if state.compiled_aliases is None and member.lower().endswith(('.cdae', '.dts')):
            from beamxp.core.dae import dae_node_aliases

            state.compiled_aliases = frozenset(
                alias for node in tree.iterfind('.//{*}node') for alias in dae_node_aliases(node)
            )
    else:
        try:
            if data is not None:
                tree = ET.ElementTree(ET.fromstring(data))
            else:
                with archive.open(member) as source:
                    tree = _parse(source, check)
            state.authored_valid = True
        except _READ_ERRORS as exc:
            with _recover(archive, member, key, exc, check) as source:
                tree = _parse(source, check)
    tree.shape_source_identity = key
    return tree


def copy_member(archive, member, output, check=lambda: None):
    check()
    key = member_identity(archive, member)
    state = _member_state(key)
    cached = _prepared_source(archive, member, key, check)
    if cached:
        with cached:
            _copy(cached, output, check)
        return
    try:
        # 2026-11-30: Extraction can run in its own worker before discovery.
        # Validate while copying, without allocating a second geometry tree.
        parser = None if state.authored_valid else expat.ParserCreate(namespace_separator='}')
        with archive.open(member) as source:
            while chunk := source.read(_CHUNK):
                check()
                if parser is not None:
                    parser.Parse(chunk, False)
                output.write(chunk)
            if parser is not None:
                parser.Parse(b'', True)
        state.authored_valid = True
    except _READ_ERRORS as exc:
        with _recover(archive, member, key, exc, check) as source:
            output.seek(0)
            output.truncate()
            _copy(source, output, check)
