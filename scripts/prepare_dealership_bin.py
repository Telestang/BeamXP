"""Prepare Ikarus's bin for the scene bake: python -m scripts.prepare_dealership_bin <download.glb>."""

import argparse
import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.prepare_dealership_trees import primitives

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "forecourt_materials"


def prepare(path):
    raw = path.read_bytes()
    length, = struct.unpack_from("<I", raw, 12)
    doc = json.loads(raw[20:20+length])
    blob = memoryview(raw)[28+length:]
    credit = doc["asset"]["extras"]
    if not credit["source"].endswith("d4530f7186c4472eb69e166cfa5b4ee3") or "CC-BY-4.0" not in credit["license"]:
        raise ValueError("Expected Ikarus's CC BY 4.0 Litter (trash) bin")
    root, = doc["scenes"][doc["scene"]]["nodes"]
    (material, xyz, uv, faces), = primitives(doc, blob, root, np.eye(4))
    xyz[:, 2] -= xyz[:, 2].min()
    verts = np.column_stack((xyz, uv[:, 0], 1. - uv[:, 1])).astype("f4")
    verts, ids = np.unique(verts, axis=0, return_inverse=True)
    mesh = ASSETS / "litter_bin.npz"
    np.savez_compressed(mesh, vertices=verts, faces=ids[faces].astype(np.min_scalar_type(len(verts)-1)))

    tex = doc["materials"][material]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    image = doc["images"][doc["textures"][tex]["source"]]
    view = doc["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    original = blob[start:start+view["byteLength"]]
    atlas = ASSETS / "litter_bin.jpg"
    with Image.open(io.BytesIO(original)) as source:
        rgb = source.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
    # 2026-12-07: The source uses metallic reflections on very dark paint.
    # Lift the midtones for the static daylight material used by the preview.
    curve = np.rint(255 * (np.arange(256) / 255.) ** .85).astype(int).tolist()
    rgb.point(curve*3).save(atlas, quality=94, subsampling=0)

    receipt = {
        "checked_on": "2026-12-07",
        "downloaded_assets": {"litter_bin": {
            "title": credit["title"], "creator": "Ikarus", "credit_url": "https://skfb.ly/prSKO",
            "licence": "https://creativecommons.org/licenses/by/4.0/", "glb_metadata": credit,
            "files": [{"downloaded_filename": path.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}],
        }},
        "preparation_script": "scripts/prepare_dealership_bin.py",
        "composites": {
            "assets/forecourt_materials/litter_bin.npz": {
                "source": "Applied node transforms, rooted at the base and indexed the original triangles and UVs.",
                "sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(),
            },
            "assets/forecourt_materials/litter_bin.jpg": {
                "source": "Resampled the embedded base colour to 1024 px and lifted midtones for the daylight preview.",
                "embedded_sha256": hashlib.sha256(original).hexdigest(),
                "sha256": hashlib.sha256(atlas.read_bytes()).hexdigest(),
            },
        },
    }
    dest = ASSETS / "provenance" / "2026-12-07-litter-bin.json"
    dest.write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    prepare(parser.parse_args().glb)
