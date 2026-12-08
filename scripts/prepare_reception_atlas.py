"""Bake the opaque frosted panes and uPVC joinery swatches for the reception."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ATLAS = Path(__file__).resolve().parents[1] / "assets/forecourt_materials/reception_joinery.jpg"


def reception_atlas():
    atlas = np.zeros((768, 1024, 3), np.uint8)
    y, x = np.mgrid[:608, :1024] + .5
    # 2026-12-07: A 0.116 m repeat takes 40 by 33 atlas pixels in the fitted
    # joinery UVs. Bake the glass relief into the opaque diffuse-only material.
    with Image.open(ATLAS.with_name("Glass_Frosted_001_normal.jpg")) as source:
        tile = np.asarray(source.convert("RGB").resize((40, 33), Image.Resampling.LANCZOS), dtype=float)
    etched_tile = .24 * (tile[..., 0] - 127.5) + .52 * (tile[..., 1] - 127.5)
    etch = etched_tile[np.arange(608)[:, None] % tile.shape[0], np.arange(1024) % tile.shape[1]]
    tone = etch + 24.0 * np.clip((185.0 - y) / 245.0, -.65, .65)
    # 2026-12-07: Atlas-pixel bounds of the two casement lights and the glazed
    # door panel in reception_joinery.dae. The seals shade the first few mm.
    for left, top, right, bottom in ((77, 60, 199, 271), (243, 48, 461, 284), (689, 73, 927, 334)):
        inset = np.minimum(np.minimum(x - left, right - x), np.minimum(y - top, bottom - y))
        tone -= np.where(inset >= -3., 11.0 * np.exp(-np.maximum(inset, 0.) / 3.0), 0.)
    atlas[:608] = (np.array([160., 173., 173.]) + tone[..., None]).round().clip(0, 255)

    # 2026-12-07: These swatches retain the original fitted joinery's UVs,
    # colours and noise seed from the 6 December author_reception.py recipe.
    swatches = {
        "pvc": (210, 209, 201), "sash": (217, 216, 208), "bead": (198, 198, 191),
        "seal": (46, 49, 47), "paint": (198, 200, 195), "alloy": (149, 157, 159),
        "lever": (224, 222, 214), "key": (93, 100, 99), "joint": (107, 109, 101),
        "shadow": (146, 149, 143),
    }
    rng = np.random.default_rng(93)
    for i, (name, colour) in enumerate(swatches.items()):
        grain = gaussian_filter(rng.normal(0, 1, (160, 100)), (.5, 2)) * 1.9
        if name in ("alloy", "key"):
            grain += np.linspace(-54., 35., 100)
        elif name == "lever":
            grain += np.linspace(-21., 17., 100)
        atlas[608:, i * 100:(i + 1) * 100] = (colour + grain[..., None]).clip(0, 255)
    return Image.fromarray(atlas)


if __name__ == "__main__":
    reception_atlas().save(ATLAS, quality=94, subsampling=0)
