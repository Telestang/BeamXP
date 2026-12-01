"""2026-10-29: Atomic disk records for reusable numerical work; no pickle."""

import dataclasses
import json
import os
import tempfile
import zipfile
import zlib
from pathlib import Path

import numpy as np


class WorkCache:
    def __init__(self, directory, max_bytes=16 * 1024**3):
        self.directory = Path(directory)
        self.max_bytes = max_bytes

    def path(self, key):
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("invalid work cache key")
        return self.directory / f"{key}.npz"

    def load(self, key, classes=()):
        registry = {cls.__name__: cls for cls in classes if dataclasses.is_dataclass(cls)}
        try:
            path = self.path(key)
            with np.load(path, allow_pickle=False) as data:
                references, identifiers = {}, set()

                def decode(item):
                    if not isinstance(item, dict):
                        return item
                    kind, value = item["kind"], item["value"]
                    if kind == "ref":
                        if set(item) != {"kind", "value"} or type(value) is not int or value < 0:
                            raise ValueError("invalid work cache reference")
                        return references[value]
                    identifier = item.get("id")
                    if "id" in item:
                        if type(identifier) is not int or identifier < 0 or identifier in identifiers:
                            raise ValueError("invalid work cache object identifier")
                        identifiers.add(identifier)
                    if kind == "array":
                        result = data[value].copy()
                    elif kind == "record":
                        if not isinstance(value, dict):
                            raise ValueError("invalid work cache record fields")
                        result = registry[item["class"]](**{k: decode(v) for k, v in value.items()})
                    elif kind == "dict":
                        result = {decode(k): decode(v) for k, v in value}
                    elif kind == "strdict":
                        if not isinstance(value, dict):
                            raise ValueError("invalid work cache string dictionary")
                        result = {k: decode(v) for k, v in value.items()}
                    elif kind == "path":
                        result = Path(value)
                    else:
                        result = {"tuple": tuple, "list": list, "set": set, "frozenset": frozenset}[kind](
                            decode(v) for v in value)
                    if "id" in item:
                        references[identifier] = result
                    return result
                result = decode(json.loads(data["manifest"].tobytes()))
            path.touch()
            return result
        except (OSError, ValueError, KeyError, TypeError, EOFError, RecursionError, zipfile.BadZipFile, zlib.error):
            return None

    def store(self, key, value, *, compressed=False):
        arrays = {}
        references, objects, active = {}, [], set()

        def encode(item):
            shared = (isinstance(item, (np.ndarray, dict, list, tuple, set, frozenset, Path))
                      or dataclasses.is_dataclass(item))
            if not shared:
                return item.item() if isinstance(item, np.generic) else item
            identity = id(item)
            if identity in references:
                # 2026-11-07: Preserve sharing without expanding descriptor
                # graphs into millions of temporary JSON containers. Cyclic
                # input remains uncacheable; references target complete values.
                if identity in active:
                    raise ValueError("cyclic work cache value")
                return {"kind": "ref", "value": references[identity]}
            identifier = references[identity] = len(objects)
            objects.append(item)
            active.add(identity)
            result = encode_value(item)
            result["id"] = identifier
            active.remove(identity)
            return result

        def encode_value(item):
            if isinstance(item, np.ndarray):
                if item.dtype.hasobject:
                    raise ValueError("object arrays are not cacheable")
                name = f"a{len(arrays)}"
                arrays[name] = item
                return {"kind": "array", "value": name}
            if dataclasses.is_dataclass(item):
                return {"kind": "record", "class": type(item).__name__,
                        "value": {f.name: encode(getattr(item, f.name)) for f in dataclasses.fields(item)}}
            if isinstance(item, dict):
                # 2026-11-07: Most metadata fields have string keys. A direct
                # object avoids allocating a tracked pair-list for every field.
                if all(isinstance(key, str) for key in item):
                    return {"kind": "strdict", "value": {k: encode(v) for k, v in item.items()}}
                return {"kind": "dict", "value": [[encode(k), encode(v)] for k, v in item.items()]}
            if isinstance(item, (list, tuple, set, frozenset)):
                return {"kind": type(item).__name__, "value": [encode(v) for v in item]}
            if isinstance(item, Path):
                return {"kind": "path", "value": str(item)}
            raise TypeError(f"unsupported work cache object: {type(item).__name__}")

        temporary = None
        try:
            arrays["manifest"] = np.frombuffer(json.dumps(encode(value)).encode(), dtype=np.uint8)
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".pending", delete=False) as stream:
                temporary = Path(stream.name)
                write = np.savez_compressed if compressed else np.savez
                write(stream, **arrays)
            os.replace(temporary, self.path(key))
            self.prune(key)
            return True
        except (OSError, TypeError, ValueError, RecursionError):
            return False
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def prune(self, keep):
        # 2026-10-29: Evict complete records only for disk pressure, never on a
        # config/vehicle switch. Concurrent readers treat removal as a miss.
        entries = []
        for path in self.directory.glob("*.npz"):
            try:
                stat = path.stat()
                entries.append((stat.st_mtime_ns, path, stat.st_size))
            except OSError:
                pass
        total = sum(size for _, _, size in entries)
        for _, path, size in sorted(entries):
            if total <= self.max_bytes:
                break
            if path.stem != keep:
                try:
                    path.unlink()
                    total -= size
                except OSError:
                    pass
