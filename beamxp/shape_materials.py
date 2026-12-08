"""2026-12-01: Persist COLLADA material bindings independently of geometry and trim."""

import hashlib
import zipfile
from collections import OrderedDict
from contextlib import ExitStack
from pathlib import Path
from threading import Lock
from xml.etree import ElementTree as ET

from beamxp.core import shape_source
from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.constants import USER_DATA_DIR
from beamxp.core.work_cache import WorkCache

_MEMORY = OrderedDict()
_MEMORY_LOCK = Lock()


# 2026-12-01: These are the attributes read by the source material resolver.
# Keep ancestor tags so library scopes, nested nodes, document order and
# instance-specific binding tables have their original meaning.
_ATTRIBUTES = {
    "node": ("id", "name"), "geometry": ("id",), "instance_geometry": ("url",),
    "material": ("id", "name"), "instance_material": ("symbol", "target"),
}


def _project(tree, check):
    from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import PRIMITIVE_TAGS

    count = 0

    def visit(node):
        nonlocal count
        count += 1
        if count % 256 == 0:
            check()
        # 2026-12-01: The normal resolver decides which primitives use a
        # material slot; preserve its symbol and face count on any such tag.
        tag = node.tag.rsplit("}", 1)[-1]
        fields = _ATTRIBUTES.get(tag)
        if fields is None and ("material" in node.attrib or tag in PRIMITIVE_TAGS):
            fields = ("material", "count")
        result = None
        if fields is not None:
            result = ET.Element(node.tag, {key: node.attrib[key] for key in fields if key in node.attrib})
        for child in node:
            kept = visit(child)
            if kept is not None:
                if result is None:
                    result = ET.Element(node.tag)
                result.append(kept)
        return result

    root = tree.getroot()
    result = visit(root)
    check()
    return ET.tostring(result if result is not None else ET.Element(root.tag), encoding="unicode")


def _location(identity):
    key = hashlib.sha256(("material-xml-v2:" + identity).encode()).hexdigest()
    # 2026-12-01: A many-shape archive should not rescan every persisted index
    # to enforce the disk budget on each write. Sixteen shards share 256 MiB.
    directory = USER_DATA_DIR / "cache" / "shape_materials" / key[0]
    return directory, key


def _store(directory):
    return WorkCache(directory, max_bytes=16 * 1024**2)


def seed_shape_materials(tree, check):
    """Record material data while discovery already has the parsed source."""
    check()
    # 2026-12-01: A replacement ZIP can appear at the same path after
    # discovery. Publish only under the identity of the open ZIP that supplied this tree.
    identity = getattr(tree, "shape_source_identity", None)
    if identity is None:
        return
    directory, key = _location(identity)
    store = _store(directory)
    try:
        if store.path(key).is_file():
            return
    except OSError:
        pass
    xml = _project(tree, check)
    if not store.store(key, xml):
        _remember(key, xml)


def _load_xml(member, xml):
    from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import load_dae_tree

    return load_dae_tree(Path(member), ET.ElementTree(ET.fromstring(xml)))


def mounted_shape(archive, member):
    from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
        _normalise_archive_member,
    )

    actual = archive.member_by_lower[_normalise_archive_member(member).lower()]
    return archive.member_source_zips.get(actual, archive.path), actual


def load_shape_geometry(archive, member, check):
    """Read canonical geometry for in-process UV inspection."""
    from beamxp.core.dae import parse_dae
    from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import load_dae_tree

    source, actual = mounted_shape(archive, member)
    return load_dae_tree(Path(actual), parse_dae(source, actual, cancel_check=check))


def _remember(key, loaded):
    with _MEMORY_LOCK:
        _MEMORY[key] = loaded
        _MEMORY.move_to_end(key)
        if len(_MEMORY) > 64:
            _MEMORY.popitem(last=False)
    return loaded


def _read(store, key, member):
    with _MEMORY_LOCK:
        cached = _MEMORY.get(key)
        if cached is not None:
            _MEMORY.move_to_end(key)
            if not isinstance(cached, str):
                return cached
    xml = cached if cached is not None else store.load(key)
    if isinstance(xml, str):
        try:
            return _remember(key, _load_xml(member, xml))
        except ET.ParseError:
            pass


def load_shape_materials(source, member, check, *, identity=None):
    """Supply the normal COLLADA material view without retaining vertex or UV data."""
    from beamxp.core.dae import parse_dae

    check()
    if identity is None:
        with zipfile.ZipFile(source) as archive:
            identity = shape_source.member_identity(archive, member)
    directory, key = _location(identity)
    store = _store(directory)
    loaded = _read(store, key, member)
    if loaded is not None:
        return loaded
    with ExitStack() as guard:
        try:
            guard.enter_context(preparation_lock(directory, key[:3], check))
        except OSError:
            # 2026-12-01: A read-only profile can still reuse the in-memory index.
            pass
        if (loaded := _read(store, key, member)) is not None:
            return loaded
        # 2026-12-01: Older contexts and evicted records backfill on first use.
        tree = parse_dae(source, member, cancel_check=check)
        if tree.shape_source_identity != identity:
            raise RuntimeError("Source archive changed while reading material bindings")
        xml = _project(tree, check)
        store.store(key, xml)
        return _remember(key, _load_xml(member, xml))
