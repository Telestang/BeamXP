"""2026-11-09: Exact, portable build inputs shared by preparation and export."""

import dataclasses
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np

# 2026-11-09: Bump when build-scope planning changes independently of source/settings.
# 2026-11-15: Structural fallbacks consume the updated light/latch dependency checks.
# 2026-11-15: Invalidate completed generation containing rejected reference corners.
# 2026-11-16: Recompute plans/generation with section-level node transforms.
# 2026-11-29: Refresh structural fallbacks after verifying retained Swap Mesh cages.
VERSION = 22  # 2026-12-12: Replan equivalent parts that exchange an assembly with a direct fitment.
_REVISION_PREFIX = None


def _identity_bytes(value):
    # 2026-11-18: Selected part scopes share nested component tables. Encode
    # each shared dictionary once while preserving the exact existing key bytes.
    dictionaries = {}

    def encode(item):
        if dataclasses.is_dataclass(item):
            return ["record", type(item).__name__, [(f.name, encode(getattr(item, f.name)))
                                                   for f in dataclasses.fields(item)]]
        if isinstance(item, np.ndarray):
            array = np.ascontiguousarray(item)
            return ["array", array.dtype.str, array.shape, hashlib.sha256(array.view(np.uint8)).hexdigest()]
        if isinstance(item, np.generic):
            return encode(item.item())
        if isinstance(item, Path):
            return ["path", str(item)]
        if isinstance(item, dict):
            cached = dictionaries.get(id(item))
            if cached is not None:
                return cached[1]
            # 2026-11-09: Some source consumers use insertion order to break
            # ties. Preserve it; only unordered sets are sorted for transport.
            encoded = ["dict", [(encode(k), encode(v)) for k, v in item.items()]]
            dictionaries[id(item)] = item, encoded
            return encoded
        if isinstance(item, (tuple, list)):
            return [type(item).__name__, [encode(v) for v in item]]
        if isinstance(item, (set, frozenset)):
            return ["set", sorted((encode(v) for v in item), key=lambda v: json.dumps(v, sort_keys=True))]
        if isinstance(item, bytes):
            return ["bytes", hashlib.sha256(item).hexdigest()]
        if isinstance(item, float):
            return ["float", item.hex()]
        if hasattr(item, "__dict__"):
            return [type(item).__name__, encode(vars(item))]
        return item

    return json.dumps(encode(value), separators=(",", ":")).encode()


def identity(value):
    return hashlib.sha256(_identity_bytes(value)).hexdigest()


def _revision_prefix(context):
    from beamxp.jbeam_preparation import _stamp

    global _REVISION_PREFIX
    names = ([f.name for f in dataclasses.fields(context)] if dataclasses.is_dataclass(context)
             else vars(context))
    source = {name: getattr(context, name) for name in names
              if not name.startswith("_") and not name.endswith("_cache")}
    archives = {context.source_zip}
    archives.update(getattr(obj, "dae_source_zip", None) or context.source_zip
                    for obj in getattr(context, "objects", {}).values())
    value = (VERSION, source, [_stamp(path) for path in sorted(archives, key=str)])
    # 2026-11-18: The portable key includes the whole source vehicle. A cheap
    # content check lets unchanged previews reuse it without normalizing every
    # mesh again. Pickle is only the local reuse guard, never the portable key.
    fingerprint = hashlib.sha256(pickle.dumps(value, protocol=5)).digest()
    cached = _REVISION_PREFIX
    if cached is not None and cached[0] == fingerprint:
        return cached[1]
    # 2026-12-01: Keep the existing portable tuple encoding and its disk
    # keys. Only its final element (the recipe string) varies between edits.
    prefix = hashlib.sha256(_identity_bytes(value)[:-2] + b",")
    _REVISION_PREFIX = fingerprint, prefix
    return prefix


def _recipe_digest(prefix, recipe):
    digest = prefix.copy()
    digest.update(json.dumps(recipe).encode() + b"]]")
    return digest.hexdigest()


def revision_key(context, conversion):
    from beamxp.conversion_preparation import snapshot_key

    return _recipe_digest(_revision_prefix(context), snapshot_key(context, conversion)[1])


def _build_keys(context, conversion):
    from beamxp.conversion_preparation import snapshot_key

    recipe = snapshot_key(context, conversion)[1]
    topology = json.loads(recipe)
    for group in ("parts", "instanceTransforms"):
        for setting in topology.get(group, {}).values():
            if isinstance(setting, dict):
                setting.pop("textureCorrection", None)
                if "islandDefault" in setting:
                    setting["islandDefault"].pop("textureCorrection", None)
                if "islands" in setting:
                    for child in setting["islands"].values():
                        child.pop("textureCorrection", None)
                    setting["islands"] = {k: v for k, v in setting["islands"].items() if v}
    prefix = _revision_prefix(context)
    return _recipe_digest(prefix, recipe), _recipe_digest(prefix, json.dumps(topology, sort_keys=True))


def prune_records(directory, keep, limit):
    # 2026-11-09: These flat hash-named pickle files are app-owned; never
    # recursively remove folders or touch unrelated files in a cache directory.
    entries = []
    for path in directory.glob("*.pickle"):
        if len(path.stem) != 64 or any(c not in "0123456789abcdef" for c in path.stem):
            continue
        try:
            entries.append((path.stat().st_mtime_ns, path))
        except OSError:
            pass
    excess = max(0, len(entries) - limit)
    for _, path in sorted(entries):
        if not excess:
            break
        if path.stem != keep:
            try:
                path.unlink()
                excess -= 1
            except OSError:
                pass


def _load(context, key, directory="build_inputs"):
    path = context.project_dir / "prepared" / directory / f"{key}.pickle"
    try:
        stored_key, inputs = pickle.loads(path.read_bytes())
        if stored_key == key:
            os.utime(path, None)
            context._share_source_graphs = True
            if inputs.object_modes:
                context._prepared_node_mirror_map = (
                    tuple(context.node_positions.items()), pickle.dumps(inputs.node_mirror_map, protocol=5))
            return inputs
    except (OSError, ValueError, TypeError, AttributeError, EOFError, pickle.UnpicklingError):
        pass
    return None


def load_inputs(context, conversion, token):
    if not isinstance(token, dict) or token.get("key") != revision_key(context, conversion):
        return None
    return _load(context, token["key"])


def prepare_inputs(core, context, conversion, check=lambda: None, *, before_fallback=None):
    from beamxp.build_preparation import (
        prepare_build_inputs,
        resolve_build_fallback,
        set_texture_scope,
    )
    from beamxp.instance_transforms import project
    from beamxp.jbeam_preparation import _atomic_write
    context, conversion = project(core, context, conversion, check)
    check()
    context._share_source_graphs = True
    key, topology = _build_keys(context, conversion)
    directory = context.project_dir / "prepared"
    links = directory / "build_topologies"
    link = links / f"{topology}.pickle"
    inputs = _load(context, key)
    remember_topology = inputs is None or not link.exists()
    if inputs is None:
        try:
            previous = link.read_text(encoding="ascii")
            if len(previous) == 64 and all(c in "0123456789abcdef" for c in previous):
                inputs = _load(context, previous)
        except (OSError, UnicodeError):
            pass
        if inputs is not None:
            set_texture_scope(core, conversion, inputs)
        elif (visual := _load(context, topology, "visual_inputs")) is not None:
            set_texture_scope(core, conversion, visual)
            inputs = resolve_build_fallback(core, context, conversion, visual, before_fallback, check)
        else:
            def publish(visual):
                check()
                if revision_key(context, conversion) != key:
                    raise RuntimeError("Vehicle source changed during build preparation; reload the vehicle")
                visual_dir = directory / "visual_inputs"
                _atomic_write(visual_dir / f"{topology}.pickle", pickle.dumps((topology, visual), protocol=5))
                prune_records(visual_dir, topology, 4)
                before_fallback(visual)

            options = {'before_fallback': publish} if before_fallback is not None else {}
            inputs = prepare_build_inputs(core, context, conversion, cancel_check=check, **options)
        check()
        if revision_key(context, conversion) != key:
            raise RuntimeError("Vehicle source changed during build preparation; reload the vehicle")
        builds = directory / "build_inputs"
        _atomic_write(builds / f"{key}.pickle", pickle.dumps((key, inputs), protocol=5))
        prune_records(builds, key, 16)
    if remember_topology:
        # 2026-12-01: The same physical plan can serve a later Texture Fix
        # edit. Full build handoffs continue to require their own exact key.
        _atomic_write(link, key.encode("ascii"))
        prune_records(links, topology, 16)
    check()
    return inputs, {"key": key}
