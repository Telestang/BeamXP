"""2026-10-26: Render one explicitly scoped saved texture job without installing it."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--job-index", type=int, required=True)
    parser.add_argument("--parts", nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--asset-archive", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new scratch directory")
    os.environ["BEAMXP_DATA_DIR"] = str(args.data.resolve())
    from threading import Event

    import numpy as np

    from beamxp import mesh_preview as preview
    from beamxp.preview_materials import match_surface
    from beamxp.texture_preparation import TextureSource, prepare_preview_textures
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    args.output.mkdir(parents=True)
    job = json.loads((args.project / "build/texture_correction/texture_correction.report.json").read_text())["jobs"][args.job_index]
    names = tuple(args.parts or sorted({part["key"] for part in job["selectedParts"]}))
    source = TextureSource(job["sourceZip"], job["dae"], names, names)
    started = time.perf_counter()
    progress = []

    def materials_ready(result):
        progress.append(time.perf_counter() - started)
        print(f"materials ready: {len(result['render_materials'])}", flush=True)

    prepared = prepare_preview_textures(None, (source,), Event(), asset_archives=args.asset_archive, on_materials=materials_ready)
    assert not prepared["errors"], prepared["errors"]
    archive = rhd.scan_vehicle_archive(Path(source.source_zip), args.output / "assets", args.asset_archive)
    path = rhd.extract_archive_member(archive, source.dae_member)
    identity, reflection = np.eye(4), np.diag([-1., 1., 1., 1.])
    scene = preview.build_scene({"dae_files": [{"path": str(path), "zip": source.source_zip, "dae_path": source.dae_member}],
                                 "instances": [{"dae": 0, "node": name, "mesh": name, "mode": "mirror",
                                                "matrix": reflection.reshape(-1).tolist(),
                                                "stock_matrix": identity.reshape(-1).tolist()} for name in names]})
    assert not scene.skipped, scene.skipped
    # 2026-10-26: Verify seam splitting did not change the legacy parser's
    # triangle positions, including triangle order and authored coordinates.
    geometry = preview.load_dae_geometry(path)
    for element in preview.ET.parse(path).getroot().iter():
        if preview._local(element.tag) != "geometry":
            continue
        old = preview._geometry_arrays(element)
        new = geometry.geoms.get(element.get("id"))
        if old is not None:
            np.testing.assert_allclose(old[0][old[1]], new[0][new[1]], atol=0, rtol=0)
    matches = sum(match_surface(surface, prepared["render_materials"]) is not None for surface in scene.surfaces)
    assert matches > 0
    renderer = preview.create_renderer()
    try:
        renderer.upload_scene(scene)
        renderer.set_visible(None)
        keys = renderer.textures.set_materials(prepared["render_materials"])
        for key in keys:
            assert renderer.textures.upload(key), key
        renderer.textures.rebuild()
        lo, hi = scene.verts_stock.min(axis=0), scene.verts_stock.max(axis=0)
        camera = {"target": tuple((lo + hi) / 2), "yaw": 2.8, "pitch": .25,
                  "distance": max(float(np.linalg.norm(hi - lo)), .5)}
        plain = renderer.render(960, 720, **camera, show_stock=True)
        stock = renderer.render(960, 720, **camera, show_stock=True, show_textures=True)
        converted = renderer.render(960, 720, **camera, show_textures=True)
        assert np.count_nonzero(np.asarray(plain) != np.asarray(stock)) > 100
        stock.save(args.output / "stock.png")
        converted.save(args.output / "converted.png")
        summary = {"meshes": names, "triangles": scene.triangle_count, "surfaces": len(scene.surfaces),
                   "matched_surfaces": matches, "resident_textures": len(renderer.textures.resident),
                   "gpu_bytes": renderer.textures.bytes, "first_materials_seconds": progress[0],
                   "glyph_cache": prepared["log"], "unchanged_geometry": True}
        summary["unmatched_materials"] = sorted({surface.material for surface in scene.surfaces
                                                  if match_surface(surface, prepared["render_materials"]) is None})
        (args.output / "report.json").write_text(json.dumps(summary, indent=2))
        print(f"PASS: {matches}/{len(scene.surfaces)} surfaces; {len(renderer.textures.resident)} textures", flush=True)
    finally:
        renderer.ctx.release()


if __name__ == "__main__":
    main()
