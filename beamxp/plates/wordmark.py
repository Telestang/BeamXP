"""BeamXP dealer imprint shared by the editor, exporter and Cherrier packager."""

import base64
import io
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET


@lru_cache(maxsize=4)
def _ink_mask(height):
    from PIL import Image, ImageChops

    # 2026-11-26: The original wordmark is embedded in the import sticker. The
    # light letters and orange tab print in one ink, with the XP letters cut out.
    sticker = Path(__file__).resolve().parents[2] / "assets" / "beamxp_imported_by_sticker.svg"
    logo = ET.parse(sticker).find("{*}image").attrib["{http://www.w3.org/1999/xlink}href"]
    with Image.open(io.BytesIO(base64.b64decode(logo.split(",", 1)[1]))) as wordmark:
        ink = wordmark.getchannel("R").point(lambda r: (r - 19) * 255 / (242 - 19))
        mask = ImageChops.multiply(ink, wordmark.getchannel("A"))
    width = max(1, round(height * mask.width / mask.height))
    return mask.resize((width, height), Image.Resampling.LANCZOS)


def wordmark_layout(size, center, stroke):
    """Return the ink mask, paste position and gap for a [top, bottom) border stroke."""
    width, height = size
    wide = width > 2 * height
    scale = width / (1024 if wide else 512)
    mark = _ink_mask(max(1, round((17 if wide else 15) * scale)))
    top = height - round(6 * scale) - mark.height
    if stroke is not None:
        top = max(0, min((stroke[0] + stroke[1] - mark.height) // 2, height - mark.height))
    left = center - mark.width // 2
    padding = round(10 * scale)
    gap = None if stroke is None else (left - padding, stroke[0], left + mark.width + padding, stroke[1])
    return mark, (left, top), gap
