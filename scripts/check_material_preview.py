"""2026-10-28: Scoped real-vehicle GL material/state checks without installing a build."""

import argparse
import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path
from threading import Event

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--meshes", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset-archive", type=Path, action="append", default=[])
    parser.add_argument("--correct", nargs="*", default=[])
    parser.add_argument("--expect-display", action="append", default=[], metavar="MATERIAL",
                        help="Require an authored display on this material in both ignition-on layouts")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["BEAMXP_DATA_DIR"] = str((args.output / "data").resolve())
    import numpy as np

    from beamxp import hand_drive_core as core
    from beamxp import mesh_preview
    from beamxp.corrected_preview import prepare_textured_scene
    from beamxp.preview_appearance import resolve_appearance
    from beamxp.preview_layers import gpu_keys
    from beamxp.preview_map_specs import MAP_SPECS
    from beamxp.preview_vehicle_state import RENDER_STATES
    from beamxp.texture_preparation import (
        prepare_preview_textures,
        sources_from_payload,
    )

    with (args.project / "context.cache").open("rb") as stream:
        context = pickle.load(stream)["context"]
    context.project_dir = args.output / "project"
    conversion = json.loads((args.project / "conversion.json").read_text())
    payload = core.full_vehicle_preview_payload(context, conversion, args.config, args.output / "geometry")
    payload["instances"] = [row for row in payload["instances"] if row["mesh"] in args.meshes]
    assert payload["instances"]
    payload["trigger_boxes"] = []
    scene = mesh_preview.build_scene(payload)
    scene.texture_payload = payload
    scene.texture_sources = sources_from_payload(payload, args.correct)
    scene.texture_uv_scope = core.display_texture_flip_scope(context)
    assets = [context.source_zip, *args.asset_archive]
    print(f"Preparing {args.config}: {len(scene.surfaces)} surfaces", flush=True)
    if args.correct:
        from unittest.mock import patch
        with patch.object(core, "texture_correction_asset_archives", return_value=assets):
            prepared = prepare_textured_scene(context, scene, Event(), on_materials=lambda result: print(
                result.get("correction_status", "Preparing material maps"), flush=True))
        scene = prepared.get("scene", scene)
    else:
        prepared = prepare_preview_textures(context, scene.texture_sources, Event(), asset_archives=assets,
                                            prepare_glyphs=False, appearance=resolve_appearance(payload["appearance"], assets))
    (args.output / "materials.json").write_text(json.dumps(prepared["render_materials"], indent=2))
    renderer = mesh_preview.create_renderer()
    try:
        renderer.upload_scene(scene)
        renderer.set_visible(None)
        lo, hi = scene.verts_stock.min(axis=0), scene.verts_stock.max(axis=0)
        camera = {"target": tuple((lo + hi) / 2), "distance": max(float(np.linalg.norm(hi - lo)) * 1.3, .4),
                  "yaw": 0., "pitch": .15}
        reports, previous, pictures = [], {}, {}
        for state in RENDER_STATES[1:]:
            renderer.textures.state = state
            uploads = renderer.textures.set_materials(prepared["render_materials"])
            common = previous.keys() & renderer.textures.resident.keys()
            assert all(previous[key] is renderer.textures.resident[key] for key in common)
            for key in uploads:
                assert renderer.textures.upload(key), key
            renderer.textures.rebuild()
            assert renderer.ctx.error == "GL_NO_ERROR"
            image = renderer.render(1000, 700, **camera, show_stock=True, show_textures=True)
            image.save(args.output / f"{state}.png")
            pictures[state] = np.asarray(image).astype(float)
            channels = Counter(MAP_SPECS[i][0][0] for _s, m in renderer.textures.matches
                               for layer in m["stock_layers"]["layers"] for i, key in enumerate(layer["maps"]) if key)
            missing = [s.material for s, m in renderer.textures.matches if
                       any(key not in renderer.textures.resident for stock in (False, True) for key in gpu_keys(m, stock))]
            assert not missing, missing
            if args.expect_display and state == "Ignition on":
                for plan in ("stock_layers", "layers"):
                    displayed = {s.material.casefold() for s, m in renderer.textures.matches
                                 if m[plan].get("display_slots")}
                    absent = {name.casefold() for name in args.expect_display} - displayed
                    assert not absent, f"{plan} has no rendered display on {sorted(absent)}"
                renderer.render(1000, 700, **camera, show_stock=False, show_textures=True).save(
                    args.output / "Ignition on converted.png")
            reports.append({"state": state, "uploads": len(uploads), "reused": len(common),
                            "matched_surfaces": len(renderer.textures.matches), "total_surfaces": len(scene.surfaces),
                            "map_channels": dict(channels), "gpu_bytes": renderer.textures.bytes})
            previous = dict(renderer.textures.resident)
        report = {"config": args.config, "states": reports, "errors": prepared["errors"], "warnings": prepared.get("warnings", []),
                  "headlight_pixel_difference": float(np.abs(pictures["Headlights"] - pictures["Ignition off"]).mean())}
        corrected_channels = Counter()
        for material in prepared["render_materials"]:
            if material.get("uncorrected_layers"):
                for before, after in zip(material["uncorrected_layers"]["layers"], material["layers"]["layers"]):
                    corrected_channels.update(MAP_SPECS[i][0][0] for i, (a, b) in enumerate(zip(before["maps"], after["maps"])) if a != b)
        report["corrected_channels"] = dict(corrected_channels)
        if args.correct:
            assert corrected_channels["normalMap"] > 0, "No corrected normals reached the material shader"
        # 2026-10-28: Also inspect one panel close up, without changing the full
        # scene's uploads/budget/state checks above.
        focus = next((name for name in args.meshes if "dashboard" in name), args.meshes[0])
        if focus in scene.groups:
            renderer.set_visible({focus})
            points = np.vstack([scene.verts_stock[v0:v1] for _t0, _t1, v0, v1 in scene.groups[focus]])
            lo, hi = points.min(axis=0), points.max(axis=0)
            close = {"target": tuple((lo + hi) / 2), "distance": max(float(np.linalg.norm(hi - lo)) * .75, .4),
                     "yaw": np.pi, "pitch": .2}
            for stock in (False, True):
                renderer.render(1000, 700, **close, show_stock=stock, show_textures=True).save(args.output / f"panel-{stock}.png")
        (args.output / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)
    finally:
        renderer.ctx.release()


if __name__ == "__main__":
    main()
