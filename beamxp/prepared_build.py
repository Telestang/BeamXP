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
VERSION = 15  # 2026-11-29: Recompute equivalent-part plans for mounts accepting a shared mesh owner.


def identity(value):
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

    return hashlib.sha256(json.dumps(encode(value), separators=(",", ":")).encode()).hexdigest()


def revision_key(context, conversion):
    from beamxp.conversion_preparation import snapshot_key
    from beamxp.jbeam_preparation import _stamp

    names = ([f.name for f in dataclasses.fields(context)] if dataclasses.is_dataclass(context)
             else vars(context))
    source = {name: getattr(context, name) for name in names
              if not name.startswith("_") and not name.endswith("_cache")}
    archives = {context.source_zip}
    archives.update(getattr(obj, "dae_source_zip", None) or context.source_zip
                    for obj in getattr(context, "objects", {}).values())
    value = (VERSION, source, [_stamp(path) for path in sorted(archives, key=str)],
             snapshot_key(context, conversion)[1])
    # 2026-11-18: The portable key includes the whole source vehicle. A cheap
    # content check lets unchanged previews reuse it without normalizing every
    # mesh again. Pickle is only the local reuse guard, never the portable key.
    fingerprint = hashlib.sha256(pickle.dumps(value, protocol=5)).digest()
    cached = getattr(context, "_prepared_build_revision", None)
    if cached is not None and cached[0] == fingerprint:
        return cached[1]
    key = identity(value)
    context._prepared_build_revision = fingerprint, key
    return key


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


def _load(context, key):
    path = context.project_dir / "prepared" / "build_inputs" / f"{key}.pickle"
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
    from beamxp.build_preparation import prepare_build_inputs
    from beamxp.jbeam_preparation import _atomic_write

    from beamxp.instance_transforms import project
    context, conversion = project(core, context, conversion, check)
    check()
    context._share_source_graphs = True
    key = revision_key(context, conversion)
    inputs = _load(context, key)
    if inputs is None:
        options = {'before_fallback': before_fallback} if before_fallback is not None else {}
        inputs = prepare_build_inputs(core, context, conversion, cancel_check=check, **options)
        check()
        if revision_key(context, conversion) != key:
            raise RuntimeError("Vehicle source changed during build preparation; reload the vehicle")
        directory = context.project_dir / "prepared" / "build_inputs"
        _atomic_write(directory / f"{key}.pickle", pickle.dumps((key, inputs), protocol=5))
        prune_records(directory, key, 16)
    check()
    return inputs, {"key": key}
