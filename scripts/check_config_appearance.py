"""2026-10-27: Render agreed configs with their paint defaults and active skins."""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--job-index", type=int, required=True)
    parser.add_argument("--vehicle-id", required=True)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--asset-archive", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new scratch directory")
    os.environ["BEAMXP_DATA_DIR"] = str(args.data.resolve())
    from threading import Event

    import numpy as np

    from beamxp import hand_drive_core as core
    from beamxp import mesh_preview
    from beamxp.preview_appearance import resolve_appearance
    from beamxp.preview_bindings import material_override_requests
    from beamxp.preview_layers import material_keys
    from beamxp.texture_preparation import (
        prepare_preview_textures,
        sources_from_payload,
    )

    args.output.mkdir(parents=True)
    saved = json.loads((args.project / "build/texture_correction/texture_correction.report.json").read_text())["jobs"][args.job_index]
    source = Path(saved["sourceZip"])
    target = core.context_cache_path(source, args.vehicle_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    if (args.project / "context.cache").exists() and not target.exists():
        shutil.copy2(args.project / "context.cache", target)
    context = core.load_vehicle_context(source, args.vehicle_id)
    context.project_dir = args.output / "p"
    conversion = core.base_conversion_config(context)
    reports = []
    for config in args.configs:
        print(f"Preparing {config}", flush=True)
        payload = core.full_vehicle_preview_payload(context, conversion, config, args.output / config)
        scene = mesh_preview.build_scene(payload)
        assets = [source, *args.asset_archive]
        appearance = resolve_appearance(payload["appearance"], assets)
        prepared = prepare_preview_textures(context, sources_from_payload(payload), Event(), asset_archives=assets,
                                            prepare_glyphs=False, appearance=appearance, material_overrides=material_override_requests(payload))
        assert not prepared["errors"], prepared["errors"]
        renderer = mesh_preview.create_renderer()
        try:
            renderer.upload_scene(scene)
            renderer.set_visible(None)
            for key in renderer.textures.set_materials(prepared["render_materials"]):
                renderer.textures.upload(key)
            renderer.textures.rebuild()
            lo, hi = scene.verts_stock.min(axis=0), scene.verts_stock.max(axis=0)
            camera = {"target": tuple((lo + hi) / 2), "yaw": mesh_preview.DEFAULT_YAW, "pitch": .3,
                      "distance": max(float(np.linalg.norm(hi - lo)), .5)}
            renderer.render(1000, 750, **camera, show_stock=True, show_textures=True).save(args.output / f"{config}.png")
            used = [{"material": item["material"], "definition": item["recipe"]["material_key"], "key": item["key"]}
                    for item in prepared["render_materials"]]
            report = {"config": config, "appearance": appearance, "errors": prepared["errors"], "materials": used,
                      "matched_surfaces": len(renderer.textures.matches), "surfaces": len(scene.surfaces),
                      "resident_surfaces": sum(all(key in renderer.textures.resident for stock in (False, True)
                                                   for key in material_keys(material, stock))
                                               for _surface, material in renderer.textures.matches)}
            reports.append(report)
            assert report["resident_surfaces"] == report["matched_surfaces"], report
            print(f"Rendered {config}: {appearance['converted']}", flush=True)
        finally:
            renderer.ctx.release()
    (args.output / "report.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
