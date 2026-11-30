"""Plate fonts shipped as BeamXP application resources."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

UK_FONT_FILE = "UKNumberPlate.ttf"
UK_FONT_SHA256 = "18b9c21fb62e065fe13c84612918c7bdefcf2e917432218ff9895f264dedbb5f"
FONT_DESTINATION = "beamxp/plates/fonts"
UK_FONT_PATH = Path(__file__).with_name("fonts") / UK_FONT_FILE


@lru_cache(maxsize=8)
def _approved(path, stamp):
    return hashlib.sha256(path.read_bytes()).hexdigest() == UK_FONT_SHA256


def bundled_font_files() -> list[Path]:
    try:
        stat = UK_FONT_PATH.stat()
        stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        return [UK_FONT_PATH] if _approved(UK_FONT_PATH, stamp) else []
    except OSError:
        return []


def bundled_font_datas() -> list[tuple[str, str]]:
    """Preserve the module-relative asset path in PyInstaller distributions."""
    if not UK_FONT_PATH.exists():
        # 2026-11-25: The public source checkout can also build with user fonts alone.
        return []
    if not bundled_font_files():
        raise ValueError(f"{UK_FONT_PATH} differs from the approved font.")
    return [(str(UK_FONT_PATH), FONT_DESTINATION)]
