"""BeamNG's diagnostic artwork for missing preview materials and maps."""

import io
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from beamxp.core.files import beamng_game_common_zips

# 2026-12-05: ge/client/core.lua createCommonMaterials binds warnMat to
# WarningMaterial. The missing bitmap displayed by the engine is missingTexture.
WARNING_MATERIAL = "core/art/warnMat.dds"
MISSING_TEXTURE = "core/art/missingTexture.dds"
MISSING_NORMAL = "core/art/missingNormalTexture.dds"


@lru_cache(maxsize=6)
def _pixels(path, stamp, member):
    if path is not None:
        with zipfile.ZipFile(path) as archive, Image.open(io.BytesIO(archive.read(member))) as image:
            return np.asarray(image.convert("RGBA"))
    if member == MISSING_NORMAL:
        return np.array([[[128, 128, 255, 255]]], dtype=np.uint8)
    label = "NO MATERIAL" if member == WARNING_MATERIAL else "NO TEXTURE"
    tile = Image.new("RGBA", (80, 32), "#e78018")
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, 79, 31), outline="#31271e")
    draw.text((40, 16), label, fill="#201e1e", anchor="mm")
    return np.tile(np.asarray(tile), (4, 2, 1))


def warning_pixels(archive_paths, member=MISSING_TEXTURE):
    folders = (Path(path).parent for path in (*archive_paths, *beamng_game_common_zips()))
    for folder in dict.fromkeys(folders):
        if folder.name.lower() != "vehicles" or folder.parent.name.lower() != "content":
            continue
        engine = folder.parent.parent / "gameengine.zip"
        try:
            stamp = engine.stat()
            return _pixels(engine, (stamp.st_size, stamp.st_mtime_ns), member)
        except (OSError, KeyError, ValueError, NotImplementedError, zipfile.BadZipFile):
            continue
    return _pixels(None, None, member)
