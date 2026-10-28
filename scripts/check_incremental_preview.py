"""2026-10-27: Check placement reuse against existing production correction bundles."""

import argparse
import copy
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--payload", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--asset-archive", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ["BEAMXP_DATA_DIR"] = str(args.data.resolve())
    from contextlib import ExitStack
    from dataclasses import replace
    from threading import Event
    from unittest.mock import patch

    import numpy as np

    from beamxp import mesh_preview
    from beamxp.core.texture_cache import decoded_texture_cache
    from beamxp.corrected_preview import _load_bundle, request_jobs
    from beamxp.corrected_preview_scene import apply_corrections
    from beamxp.preview_appearance import resolve_appearance
    from beamxp.preview_bindings import material_override_requests
    from beamxp.preview_reuse import (
        archive_stamps,
        job_signature,
        remember_preview,
        reuse_textured_scene,
    )
    from beamxp.texture_preparation import (
        prepare_preview_textures,
        sources_from_payload,
    )
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    bundle = _load_bundle(args.bundle)
    source = bundle["source"]
    assets = [Path(source["source_zip"]), *args.asset_archive]
    if args.payload:
        payload = json.loads(args.payload.read_text())
    else:
        archive = rhd.scan_vehicle_archive(assets[0], args.output / "assets", assets[1:], include_surface_materials=True)
        path = rhd.extract_archive_member(archive, source["dae_member"])
        loaded = rhd.load_dae(path)
        selected = [part for part in loaded.parts if set(source["nodes"]).intersection((part.key, part.node_id, part.node_name))]
        members = set(rhd.texture_bindings_for_parts(archive, loaded, selected))
        unrelated = next(part for part in loaded.parts if part not in selected
                         and not members.intersection(rhd.texture_bindings_for_parts(archive, loaded, [part])))
        payload = {"dae_files": [{"path": str(path), "zip": source["source_zip"], "dae_path": source["dae_member"]}],
                   "instances": [{"dae": 0, "node": name, "mesh": name, "kind": "flex", "mode": "mirror",
                                  "matrix": np.diag([-1., 1., 1., 1.]).reshape(-1).tolist(),
                                  "stock_matrix": np.eye(4).reshape(-1).tolist()}
                                 for name in [*source["nodes"], unrelated.key]]}

    def scene_for(current):
        scene = mesh_preview.build_scene(current)
        scene.texture_payload, scene.texture_uv_scope = current, {}
        scene.texture_sources = tuple(replace(s, glyph_nodes=tuple(source["glyph_nodes"]))
                                      if (s.source_zip, s.dae_member) == (source["source_zip"], source["dae_member"]) else s
                                      for s in sources_from_payload(current))
        return scene

    scene = scene_for(payload)
    assert all(set(s.glyph_nodes).issubset(s.nodes) for s in scene.texture_sources), "bundle corrections belong to a different config"
    context = object()
    print("Preparing source bindings and loading the saved production corrections", flush=True)
    prepared = prepare_preview_textures(context, scene.texture_sources, Event(), asset_archives=assets,
                                        prepare_glyphs=False, appearance=resolve_appearance(payload.get("appearance"), assets)
                                        if payload.get("appearance") else None,
                                        material_overrides=material_override_requests(payload))
    assert not prepared["errors"], prepared["errors"]
    initial, materials = apply_corrections(scene, prepared["render_materials"], [bundle])
    jobs = request_jobs(scene)
    assert len(jobs) == 1
    remember_preview(context, scene, archive_stamps(assets), prepared,
                     {**prepared, "render_materials": materials, "pending": False}, jobs, [bundle])
    renderer = mesh_preview.create_renderer()
    results = []
    try:
        renderer.upload_scene(initial)
        for key in renderer.textures.set_materials(materials):
            assert renderer.textures.upload(key)
        baseline_gpu = dict(renderer.textures.resident)
        glyphs = set(source["glyph_nodes"])
        candidates = [instance for instance in payload["instances"] if instance.get("view") != "stock"
                      and glyphs.intersection(instance.get("node_names") or [instance.get("node")])]
        assert candidates
        moved = copy.deepcopy(payload)
        edited = moved["instances"][payload["instances"].index(candidates[0])]
        matrix = np.asarray(edited["matrix"]).reshape(4, 4)
        matrix[0, 3] += .15
        edited["matrix"] = matrix.reshape(-1).tolist()
        edits = [("corrected_mesh_placement", moved)]
        baseline_signature = job_signature(jobs[0], prepared)
        assert baseline_signature.startswith("["), "source bindings did not resolve the correction dependencies"
        for index, instance in enumerate(payload["instances"]):
            if instance.get("view") == "stock" or glyphs.intersection(instance.get("node_names") or [instance.get("node")]):
                continue
            entry = payload["dae_files"][instance["dae"]]
            if (str(entry["zip"]), str(entry["dae_path"])) != (source["source_zip"], source["dae_member"]):
                continue
            changed = copy.deepcopy(payload)
            changed["instances"][index]["mode"] = "skip" if instance.get("mode") == "mirror" else "mirror"
            changed_scene = scene_for(changed)
            if job_signature(request_jobs(changed_scene)[0], prepared) == baseline_signature:
                edits.append(("uncorrected_mesh_transform", changed))
                break
        assert len(edits) == 2, "no independent uncorrected transform was exercised"
        cache = decoded_texture_cache()
        for label, changed in edits:
            raw = scene_for(changed)
            expected, expected_materials = apply_corrections(raw, prepared["render_materials"], [bundle])
            with ExitStack() as stack:
                for name in ("beamxp.corrected_preview.archive_identity", "beamxp.corrected_preview.correction_bundle",
                             "beamxp.corrected_preview.prepare_preview_textures", "beamxp.preview_materials.compose_material"):
                    stack.enter_context(patch(name, side_effect=AssertionError("unexpected texture work: " + name)))
                stack.enter_context(patch.object(cache, "cached_pixels", side_effect=AssertionError("read pixels again")))
                reused = reuse_textured_scene(context, raw)
                assert hasattr(reused, "prepared_texture_result")
                renderer.upload_scene(reused)
                uploads = renderer.textures.set_materials(reused.prepared_texture_result["render_materials"])
                assert not uploads, uploads
            np.testing.assert_array_equal(reused.verts_converted, expected.verts_converted)
            np.testing.assert_array_equal(reused.verts_stock, expected.verts_stock)
            assert reused.prepared_texture_result["render_materials"] == expected_materials
            assert dict(renderer.textures.resident) == baseline_gpu, "resident GPU objects changed"
            results.append({"edit": label, "texture_uploads": 0, "pixels_read": 0, "geometry_matches_fresh": True})
            print(f"PASS: {label}: no texture preparation, pixel reads or GPU uploads", flush=True)
        (args.output / "report.json").write_text(json.dumps(results, indent=2))
    finally:
        renderer.ctx.release()


if __name__ == "__main__":
    main()
