"""2026-10-29: Atomic disk records for reusable numerical work; no pickle."""

import dataclasses
import json
import os
import tempfile
import zipfile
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
                def decode(item):
                    if not isinstance(item, dict):
                        return item
                    kind, value = item["kind"], item["value"]
                    if kind == "array":
                        return data[value].copy()
                    if kind == "record":
                        return registry[item["class"]](**{k: decode(v) for k, v in value.items()})
                    if kind == "dict":
                        return {decode(k): decode(v) for k, v in value}
                    if kind == "path":
                        return Path(value)
                    return {"tuple": tuple, "list": list, "set": set, "frozenset": frozenset}[kind](
                        decode(v) for v in value)
                result = decode(json.loads(data["manifest"].tobytes()))
            path.touch()
            return result
        except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
            return None

    def store(self, key, value):
        arrays = {}

        def encode(item):
            if isinstance(item, np.ndarray):
                if item.dtype.hasobject:
                    raise ValueError("object arrays are not cacheable")
                name = f"a{len(arrays)}"
                arrays[name] = item
                return {"kind": "array", "value": name}
            if isinstance(item, np.generic):
                return item.item()
            if dataclasses.is_dataclass(item):
                return {"kind": "record", "class": type(item).__name__,
                        "value": {f.name: encode(getattr(item, f.name)) for f in dataclasses.fields(item)}}
            if isinstance(item, dict):
                return {"kind": "dict", "value": [[encode(k), encode(v)] for k, v in item.items()]}
            if isinstance(item, (list, tuple, set, frozenset)):
                return {"kind": type(item).__name__, "value": [encode(v) for v in item]}
            if isinstance(item, Path):
                return {"kind": "path", "value": str(item)}
            return item

        temporary = None
        try:
            arrays["manifest"] = np.frombuffer(json.dumps(encode(value)).encode(), dtype=np.uint8)
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".pending", delete=False) as stream:
                temporary = Path(stream.name)
                np.savez(stream, **arrays)
            os.replace(temporary, self.path(key))
            self.prune(key)
            return True
        except (OSError, TypeError, ValueError):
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
