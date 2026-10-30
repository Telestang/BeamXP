"""2026-10-28: Inspect close-up texture resolution with the entire vehicle resident."""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path
from threading import Event

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--materials", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--legacy-budget", action="store_true", help="Reproduce the previous 256 MiB/global resize policy")
    parser.add_argument("--asset-archive", type=Path, action="append", default=[])
    parser.add_argument("--target", type=float, nargs=3, required=True)
    parser.add_argument("--distance", type=float, required=True)
    parser.add_argument("--yaw", type=float, default=3.14159265)
    parser.add_argument("--pitch", type=float, default=.3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["BEAMXP_DATA_DIR"] = str(args.data.resolve())

    from beamxp import hand_drive_core as core
    from beamxp import mesh_preview, preview_texture_renderer
    from beamxp.corrected_preview import _load_bundle
    from beamxp.corrected_preview_scene import apply_corrections
    from beamxp.preview_appearance import resolve_appearance
    from beamxp.preview_bindings import material_override_requests
    from beamxp.texture_preparation import (
        prepare_preview_textures,
        sources_from_payload,
    )

    with (args.project / "context.cache").open("rb") as stream:
        context = pickle.load(stream)["context"]
    context.project_dir = args.data / "project"
    conversion = json.loads((args.project / "conversion.json").read_text())
    payload = core.full_vehicle_preview_payload(context, conversion, args.config, args.data / "geometry")
    payload["trigger_boxes"] = []
    scene = mesh_preview.build_scene(payload)
    scene.texture_payload = payload
    scene.texture_sources = sources_from_payload(payload)
    scene.texture_uv_scope = core.display_texture_flip_scope(context)
    if args.materials:
        materials = json.loads(args.materials.read_text())
    else:
        print(f"Preparing full vehicle: {len(scene.surfaces)} surfaces", flush=True)
        assets = [context.source_zip, *args.asset_archive]
        prepared = prepare_preview_textures(context, scene.texture_sources, Event(), asset_archives=assets,
                                            prepare_glyphs=False, appearance=resolve_appearance(payload["appearance"], assets),
                                            material_overrides=material_override_requests(payload))
        materials = prepared["render_materials"]
        (args.output / "preparation.json").write_text(json.dumps({"errors": prepared["errors"], "warnings": prepared.get("warnings")}, indent=2))
        (args.output / "materials.json").write_text(json.dumps(materials))
    if args.bundle:
        scene, materials = apply_corrections(scene, materials, [_load_bundle(args.bundle)])
    if args.legacy_budget:
        from dataclasses import replace

        from beamxp.preview_texture_budget import texture_requirements
        preview_texture_renderer.GPU_BYTES = 256 * 1024**2

        def legacy_requirements(_planned, max_size):
            return {key: replace(spec, components=4) for key, spec in texture_requirements(materials, max_size).items()}

        def legacy_allocations(requirements, budget):
            limit = 2048
            while True:
                allocations = {}
                for key, spec in requirements.items():
                    scale = min(1., limit / max(spec.size))
                    allocations[key] = replace(spec, width=max(1, round(spec.width * scale)), height=max(1, round(spec.height * scale)))
                if sum(spec.bytes for spec in allocations.values()) <= budget:
                    return allocations
                limit = max(1, limit // 2)

        preview_texture_renderer.texture_requirements = legacy_requirements
        preview_texture_renderer.allocate_textures = legacy_allocations
    renderer = mesh_preview.create_renderer()
    try:
        renderer.upload_scene(scene)
        renderer.set_visible(None)
        uploads = renderer.textures.set_materials(materials)
        for key in uploads:
            assert renderer.textures.upload(key), key
            if args.legacy_budget:
                renderer.textures.resident[key][0].anisotropy = 1
        renderer.textures.rebuild()
        camera = {"target": args.target, "distance": args.distance, "yaw": args.yaw, "pitch": args.pitch}
        renderer.render(1000, 650, **camera, show_textures=True).save(args.output / "close.png")
        panel_maps = []
        for surface, material in renderer.textures.matches:
            if not any(part in surface.mesh for part in ("console", "dashboard", "shifter")):
                continue
            plan = material.get("layers")
            for layer in plan["layers"] if plan else ():
                for channel in (0, 3, 5, 6):
                    key = layer["maps"][channel]
                    if key and key in renderer.textures.resident:
                        texture = renderer.textures.resident[key][0]
                        panel_maps.append({"mesh": surface.mesh, "channel": channel, "source": plan["sizes"][key],
                                           "uploaded": texture.size, "components": texture.components})
        report = {"gpu_bytes": renderer.textures.bytes, "maps": len(uploads), "surfaces": len(scene.surfaces),
                  "matched_surfaces": len(renderer.textures.matches), "reduced_maps": renderer.textures.reduced_maps,
                  "fallback_triangles": renderer.textures.fallback_count // 3, "panel_maps": panel_maps}
        (args.output / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps({**report, "panel_maps": panel_maps[:4]}), flush=True)
        assert renderer.ctx.error == "GL_NO_ERROR"
    finally:
        renderer.ctx.release()


if __name__ == "__main__":
    main()
