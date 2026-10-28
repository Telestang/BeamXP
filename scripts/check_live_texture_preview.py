"""2026-10-27: Load source pixels with fixes off, then correct without decoding again."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--job-index", type=int, required=True)
    parser.add_argument("--parts", nargs="+")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--asset-archive", type=Path, action="append", default=[])
    parser.add_argument("--reuse-bundle", action="store_true", help="Repeat display checks on an existing scratch bundle")
    parser.add_argument("--worker-cache", action="store_true", help="Check the live process and a second request served from cache")
    args = parser.parse_args()
    if args.output.exists() and not args.reuse_bundle:
        parser.error("output must be a new scratch directory")
    os.environ["BEAMXP_DATA_DIR"] = str(args.data.resolve())
    from dataclasses import asdict
    from threading import Event
    from unittest.mock import patch

    import numpy as np

    from beamxp import mesh_preview as preview
    from beamxp.core.texture_cache import decoded_texture_cache
    from beamxp.corrected_preview import build_bundle, correction_bundle
    from beamxp.corrected_preview_scene import apply_corrections
    from beamxp.texture_preparation import TextureSource, prepare_preview_textures
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    args.output.mkdir(parents=True, exist_ok=args.reuse_bundle)
    report = json.loads((args.project / "build/texture_correction/texture_correction.report.json").read_text())
    saved = report["jobs"][args.job_index]
    selected = tuple(args.parts or [part["key"] for part in saved["selectedParts"]])
    scope = tuple(args.parts or [part["key"] for part in saved["textureScopeParts"]])
    source = TextureSource(saved["sourceZip"], saved["dae"], selected)
    print("Preparing uncorrected source pixels with Texture Fix off", flush=True)
    initial = prepare_preview_textures(None, (source,), Event(), asset_archives=args.asset_archive, prepare_glyphs=False)
    assert not initial["errors"], initial["errors"]
    assert initial["evidence_layers"] == 0
    source = TextureSource(source.source_zip, source.dae_member, selected, scope)
    job = {"source": asdict(source), "dependencies": list(selected), "forced": saved["forceMirroredMeshes"], "uv_flipped": {}}
    decoded_texture_cache().clear_memory()
    print("Enabling correction; the source pixel decoder is forbidden", flush=True)
    if args.reuse_bundle:
        bundle = json.loads((args.output / "bundle/manifest.json").read_text(encoding="utf-8"))
    elif args.worker_cache:
        bundle = correction_bundle(job, args.asset_archive, Event(), lambda message: print(message, flush=True))
        assert bundle["source_pixel_misses"] == 0, "child decoded an unprepared source"
        with patch("beamxp.corrected_preview.multiprocessing.get_context", side_effect=AssertionError("warm request spawned a worker")):
            warm = correction_bundle(job, args.asset_archive, Event())
        assert warm == bundle
    else:
        with patch("beamxp.core.texture_cache.open_texture_image", side_effect=AssertionError("source decoded again")):
            bundle = build_bundle(job, args.asset_archive, args.output / "bundle",
                                  lambda event: print(event.get("message"), flush=True) if event.get("phase") == "sweep_parts" else None)
    reference = json.loads((args.reference / "rhd_preview.report.json").read_text())
    plans = [{key: value for key, value in report.items()
              if key.endswith(("_flips", "_regions")) or key in {"texture", "part_scope", "layer_bindings"}}
             for report in reference["texture_jobs"]]
    assert bundle["plans"] == plans, "correction plans differ from export"
    expected = {entry["source_part"]["key"]: Path(entry["dae_path"]) for entry in reference["dae_exports"]}
    bundle_dir = Path(bundle.get("directory", args.output / "bundle"))
    for entry in bundle["geometry"]:
        assert (bundle_dir / entry["path"]).read_bytes() == expected[entry["names"][0]].read_bytes()
    print("MATCH: export plans and stitched DAE geometry", flush=True)
    archive = rhd.scan_vehicle_archive(Path(source.source_zip), args.output / "assets", args.asset_archive)
    path = rhd.extract_archive_member(archive, source.dae_member)
    payload = {"dae_files": [{"path": str(path), "zip": source.source_zip, "dae_path": source.dae_member}],
               "instances": [{"dae": 0, "node": name, "mesh": name, "kind": "flex", "mode": "mirror",
                              "matrix": np.diag([-1., 1., 1., 1.]).reshape(-1).tolist(),
                              "stock_matrix": np.eye(4).reshape(-1).tolist()} for name in selected]}
    scene = preview.build_scene(payload)
    scene.texture_payload, scene.texture_sources = payload, (source,)
    bundle["directory"] = str(bundle_dir)
    corrected, materials = apply_corrections(scene, initial["render_materials"], [bundle])
    renderer = preview.create_renderer()
    try:
        lo, hi = scene.verts_stock.min(axis=0), scene.verts_stock.max(axis=0)
        camera = {"target": tuple((lo + hi) / 2), "yaw": 2.8, "pitch": .25, "distance": max(float(np.linalg.norm(hi - lo)), .5)}

        def render(current, current_materials, stock):
            renderer.upload_scene(current)
            renderer.set_visible(None)
            for key in renderer.textures.set_materials(current_materials):
                assert renderer.textures.upload(key)
            renderer.textures.rebuild()
            return renderer.render(960, 720, **camera, show_stock=stock, show_textures=True)

        original = render(scene, initial["render_materials"], True)
        unchanged = render(corrected, materials, True)
        # 2026-10-27: Regrouping draws can change the final 8-bit lighting
        # rounding by one unit. Source geometry and cache keys stay unchanged.
        np.testing.assert_allclose(np.asarray(original), np.asarray(unchanged), atol=1, rtol=0)
        off = render(scene, initial["render_materials"], False)
        on = render(corrected, materials, False)
        changed_pixels = int(np.count_nonzero(np.any(np.asarray(off) != np.asarray(on), axis=2)))
        off.save(args.output / "fix-off.png")
        on.save(args.output / "fix-on.png")
        summary = {"matched_export": True, "source_redecode": None if args.reuse_bundle else False,
                   "original_view_max_delta": int(np.abs(np.asarray(original).astype(int) - np.asarray(unchanged)).max()),
                   "changed_render_pixels": changed_pixels, "corrected_atlases": len(bundle["pixels"]),
                   "worker_cache": args.worker_cache,
                   "geometry_hashes": {entry["names"][0]: hashlib.sha256((bundle_dir / entry["path"]).read_bytes()).hexdigest()
                                       for entry in bundle["geometry"]}}
        (args.output / "report.json").write_text(json.dumps(summary, indent=2))
        print(f"PASS: original view unchanged; {changed_pixels} changed pixels in corrected view", flush=True)
    finally:
        renderer.ctx.release()


if __name__ == "__main__":
    main()
