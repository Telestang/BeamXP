"""2026-11-12: Prepared arrays also support the preview's ordinary NPZ reader."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from beamxp.core.texture_cache import pixel_description
from beamxp.core.work_cache import WorkCache
from mesh_segmentation_transform.glyph_evidence_cache import _digest


class PreparedPixelCache(WorkCache):
    def store(self, key, value):
        if not isinstance(value, np.ndarray):
            return super().store(key, value)
        if value.dtype.hasobject:
            return False
        temporary = None
        try:
            target = self.path(key)
            self.directory.mkdir(parents=True, exist_ok=True)
            manifest = np.frombuffer(json.dumps({"kind": "array", "value": "rgba", "id": 0}).encode(), np.uint8)
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".pending", delete=False) as stream:
                temporary = Path(stream.name)
                np.savez(stream, rgba=value, manifest=manifest)
            os.replace(temporary, target)
            return True
        except (OSError, ValueError, TypeError):
            return False
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def preview_readable(self, key):
        with np.load(self.path(key), allow_pickle=False) as data:
            manifest = json.loads(data["manifest"].tobytes())
            return "rgba" in data.files and manifest.get("kind") == "array" and manifest.get("value") == "rgba"


def describe(rgba):
    description = pixel_description(rgba)
    # 2026-11-12: This is exactly _digest's ndarray encoding. Sharing the
    # raw digest preserves existing preparation and encoded-DDS cache keys.
    key = _digest(["array", rgba.dtype.str, rgba.shape, description["sha256"]])
    return key, description
