"""2026-10-28: Render selected vehicle plates and verify registration edits."""

import argparse
import copy
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--vehicle-id", required=True)
    parser.add_argument("--job-index", type=int, default=0)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original-design", action="store_true")
    parser.add_argument("--incremental", action="store_true")
    parser.add_argument("--asset-archive", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["BEAMXP_DATA_DIR"] = str((args.output / "data").resolve())
    from threading import Event
    from unittest.mock import patch

    import numpy as np
    from PIL import Image

    from beamxp import hand_drive_core as core
    from beamxp import mesh_preview
    from beamxp.core.texture_cache import decoded_texture_cache
    from beamxp.corrected_preview import prepare_textured_scene
    from beamxp.plates import generator
    from beamxp.preview_appearance import resolve_appearance
    from beamxp.preview_bindings import material_override_requests
    from beamxp.preview_layers import gpu_keys
    from beamxp.preview_materials import match_surface
    from beamxp.preview_plate_updates import is_plate
    from beamxp.preview_reuse import archive_stamps, remember_preview
    from beamxp.texture_preparation import (
        prepare_preview_textures,
        sources_from_payload,
    )

    saved = json.loads((args.project / "build/texture_correction/texture_correction.report.json").read_text())["jobs"][args.job_index]
    source = Path(saved["sourceZip"])
    cache_path = core.context_cache_path(source, args.vehicle_id)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.project / "context.cache", cache_path)
    context = core.load_vehicle_context(source, args.vehicle_id)
    context.project_dir = args.output / "project"
    conversion = core.base_conversion_config(context)
    cfg = generator.default_plate_config()
    cfg["eu"]["rearColor"] = "#ffff00"
    conversion["plate"] = ({"mode": "off"} if args.original_design else
                           {"mode": "set", "setId": "preview-test", "config": cfg})
    assets = [source, *args.asset_archive]
    reports, previous = [], {}
    for index, config in enumerate([*args.configs, args.configs[0]]):
        text = "AB12 CDE" if index == 0 else "XY99 ZZZ" if index < len(args.configs) else "EDIT 123"
        conversion.setdefault("variants", {}).setdefault(config, {})["registration"] = text
        print(f"Preparing {config}: {text}", flush=True)
        payload = core.full_vehicle_preview_payload(context, conversion, config, args.output / "geometry")
        assert payload["appearance"]["plates"]["registration"] == text
        # 2026-10-28: Exercise the actual resolved vehicle placement and material
        # bindings, limiting texture preparation to physical plate instances.
        extra = next((row for row in payload["instances"] if not row.get("plate_side")), None) if args.incremental else None
        payload["instances"] = [row for row in payload["instances"] if row.get("plate_side")]
        if extra:
            payload["instances"].append(extra)
        assert payload["instances"], "No physical plate instances in this config"
        scene = mesh_preview.build_scene(payload)
        prepared = prepare_preview_textures(context, sources_from_payload(payload), Event(), asset_archives=assets,
                                            prepare_glyphs=False, appearance=resolve_appearance(payload["appearance"], assets),
                                            material_overrides=material_override_requests(payload))
        assert not prepared["errors"], prepared["errors"]
        matches = [(surface, match_surface(surface, prepared["render_materials"])) for surface in scene.surfaces]
        matches = [(surface, material) for surface, material in matches if material and
                   any(ref.startswith("@licenseplate-") for ref in material["recipe"]["maps"])]
        assert matches, "No dynamic plate textures matched"
        renderer = mesh_preview.create_renderer()
        try:
            renderer.upload_scene(scene)
            renderer.set_visible(None)
            for key in renderer.textures.set_materials(prepared["render_materials"]):
                assert renderer.textures.upload(key)
            renderer.textures.rebuild()
            keys = {}
            for side in {surface.plate_side for surface, _ in matches}:
                surfaces = [(surface, material) for surface, material in matches if surface.plate_side == side]
                material = surfaces[0][1]
                pixels = decoded_texture_cache().cached_pixels(material["key"])
                Image.fromarray(pixels).save(args.output / f"{index}-{side}-texture.png")
                keys[side] = material["key"]
                assert material["stock_key"] == material["key"]
                points = np.vstack([scene.verts_stock[scene.triangles[s.first:s.end]].reshape(-1, 3) for s, _ in surfaces])
                lo, hi = points.min(axis=0), points.max(axis=0)
                renderer.set_visible({s.mesh for s, _ in surfaces})
                camera = {"target": tuple((lo + hi) / 2), "distance": max(float(np.linalg.norm(hi - lo)) * 1.5, .5),
                          "yaw": 0. if side == "front" else np.pi, "pitch": .05}
                for stock in (False, True):
                    renderer.render(900, 500, **camera, show_stock=stock, show_textures=True).save(
                        args.output / f"{index}-{side}-{'original' if stock else 'converted'}.png")
            if config in previous:
                assert all(keys[side] != previous[config][side] for side in keys), "Registration edit reused stale pixels"
            previous[config] = copy.deepcopy(keys)
            report = {"config": config, "registration": text, "keys": keys, "matched_plate_surfaces": len(matches)}
            if args.incremental:
                scene.texture_payload, scene.texture_sources, scene.texture_uv_scope = payload, sources_from_payload(payload), {}
                remember_preview(context, scene, archive_stamps(assets), prepared, prepared, [], [])
                payload["appearance"]["plates"]["registration"] = "NEW 456"
                unrelated_keys = {key for m in prepared["render_materials"] if not is_plate(m)
                                  for stock in (False, True) for key in gpu_keys(m, stock)}
                unrelated = {key: entry for key, entry in renderer.textures.resident.items() if key in unrelated_keys}
                assert unrelated, "The incremental check needs an unrelated resident texture"
                forbidden = AssertionError("Plate edit triggered full texture preparation")
                with patch("beamxp.corrected_preview.prepare_preview_textures", side_effect=forbidden), \
                     patch("beamxp.preview_appearance.resolve_appearance", side_effect=forbidden), \
                     patch("beamxp.corrected_preview.correction_bundle", side_effect=forbidden), \
                     patch("beamxp.hand_drive_core.texture_correction_asset_archives", side_effect=forbidden):
                    updated = prepare_textured_scene(context, scene, Event())
                uploads = renderer.textures.set_materials(updated["render_materials"])
                plate_keys = {key for m in updated["render_materials"] if is_plate(m)
                              for stock in (False, True) for key in gpu_keys(m, stock)}
                assert uploads and set(uploads).issubset(plate_keys)
                assert all(renderer.textures.resident[key] is entry for key, entry in unrelated.items())
                for key in uploads:
                    assert renderer.textures.upload(key)
                renderer.render(900, 500, **camera, show_stock=True, show_textures=True).save(args.output / f"{index}-incremental.png")
                report["plate_uploads"] = len(uploads)
                report["unrelated_resident_textures_preserved"] = len(unrelated)
            reports.append(report)
        finally:
            renderer.ctx.release()
    (args.output / "report.json").write_text(json.dumps(reports, indent=2))
    print("Plate previews and registration edits passed", flush=True)


if __name__ == "__main__":
    main()
