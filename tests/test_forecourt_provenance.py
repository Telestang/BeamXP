import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def test_planted_tree_meshes_match_their_credits():
    from scripts.forecourt_props import TREES

    root = Path(__file__).resolve().parents[1]
    receipt = json.loads((root / "assets/forecourt_materials/provenance/2026-12-07-sketchfab-trees.json").read_bytes())
    notices = (root / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8")
    models = receipt["downloaded_assets"]
    assert set(models) == {name for name, *_ in TREES}
    assert len({model["source"] for model in models.values()}) == len(models)
    for key, model in models.items():
        assert model["credit_url"] in notices and model["licence"] in notices
        assert f'{model["title"]} by {model["creator"]}' in notices
        path = f"assets/forecourt_materials/sketchfab_trees/{key}.npz"
        assert hashlib.sha256((root / path).read_bytes()).hexdigest() == receipt["composites"][path]["sha256"]


def test_every_bundled_forecourt_texture_has_matching_provenance():
    assets = Path(__file__).resolve().parents[1] / "assets"
    inventory = json.loads((assets / "perryngton_forecourt.textures.json").read_bytes())
    digests = inventory["image_input_sha256"]
    outputs = inventory["textures"]
    used = set()
    with np.load(assets / "perryngton_forecourt.npz", allow_pickle=False) as scene:
        assert set(outputs) == {s for s in scene.files if s.startswith("image_")} | {"grass", "road_mask", "weathering", "lighting"}
        for name, entry in outputs.items():
            payload = scene[name].tobytes()
            assert entry["sha256"] == hashlib.sha256(payload).hexdigest(), name
            assert entry["used_on"] and entry["material"]
            if name in ("weathering", "lighting") or entry["material"] == "workshop_props":
                assert entry["image_inputs"] == []
                recipe = (assets.parent / entry["recipe"]).read_text(encoding="utf-8")
                assert hashlib.sha256(recipe.encode()).hexdigest() == entry["recipe_sha256"]
            elif not entry["image_inputs"]:
                with Image.open(io.BytesIO(payload)) as image:
                    assert image.size == (1, 1), name
            used.update(entry["image_inputs"])
    assert used == set(digests)

    documented = set()
    for path in (assets / "forecourt_materials/provenance").glob("*.json"):
        receipt = json.loads(path.read_bytes())
        for asset in receipt.get("downloaded_assets", {}).values():
            documented.update((f["local_path"], f["local_sha256"]) for f in asset["files"] if "local_path" in f)
        documented.update((k, v["sha256"]) for k, v in receipt.get("composites", {}).items() if "sha256" in v)
    for ref, digest in digests.items():
        if ":" in ref:
            assert ref.split(":", 1)[0] in inventory["archives"], ref
        else:
            assert hashlib.sha256((assets.parent / ref).read_bytes()).hexdigest() == digest, ref
            assert (ref, digest) in documented, ref
    for ref, digest in inventory["runtime_texture_sha256"].items():
        assert hashlib.sha256((assets.parent / ref).read_bytes()).hexdigest() == digest, ref
        assert (ref, digest) in documented, ref
