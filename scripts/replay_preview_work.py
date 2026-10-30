"""2026-10-29: Compare uncached export with a build reusing preview work.

Run baseline, preview and build separately to exercise process restarts. Only
scratch outputs are written; this does not install or alter saved projects.
"""

import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--job-index", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("baseline", "preview", "build", "pipeline"), required=True)
    parser.add_argument("--parts", nargs="+")
    parser.add_argument("--asset-archive", type=Path, action="append", default=[])
    args = parser.parse_args()
    output = args.output.resolve()
    destination = output / args.phase
    destination.mkdir(parents=True, exist_ok=False)
    os.environ["BEAMXP_DATA_DIR"] = str(output / "data")
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from scripts.replay_glyph_cache import snapshot

    job = json.loads((args.project / "build/texture_correction/texture_correction.report.json").read_text())["jobs"][args.job_index]
    archive = rhd.scan_vehicle_archive(Path(job["sourceZip"]), destination / "assets", args.asset_archive)
    loaded = rhd.load_dae(rhd.extract_archive_member(archive, job["dae"]))
    selected = set(args.parts or [p["key"] for p in job["selectedParts"]])
    scope = set(args.parts or [p["key"] for p in job["textureScopeParts"]])
    if selected - {p.key for p in loaded.parts}:
        raise ValueError("unknown selected parts")
    config = replace(rhd.DEFAULT_RHD_CONFIG, detect_on_normal_map=True,
                     write_preview_png=False, write_debug_overlays=False, texture_job_workers=1,
                     enable_correction_work_cache=args.phase != "baseline",
                     enable_glyph_evidence_cache=args.phase != "baseline",
                     enable_decoded_texture_cache=args.phase != "baseline")
    if args.phase in {"build", "pipeline"}:
        def forbidden(*_args, **_kwargs):
            raise AssertionError("Build reran completed preview work")
        rhd.analyse_symmetry_sweep = forbidden
        rhd._compute_texture_correction_task_group = forbidden
    started = time.perf_counter()
    with (destination / "export.log").open("w", encoding="utf-8") as stream:
        def log(line):
            stream.write(str(line) + "\n")
            stream.flush()
        if args.phase == "pipeline":
            from beamxp import hand_drive_core as core

            with (args.project / "context.cache").open("rb") as context_file:
                context = pickle.load(context_file)["context"]
            context.project_dir = destination / "project"
            core.export_texture_correction_artifacts.__globals__["texture_correction_asset_archives"] = (
                lambda _: args.asset_archive)
            original = rhd.export_parts_preview
            captured = []

            def capture(*positional, **kwargs):
                value = original(*positional, **kwargs)
                captured.append(value)
                return value

            rhd.export_parts_preview = capture
            rhd.texture_correction_worker_count = lambda *_: 1
            rhd._timed_write_dds = forbidden
            report = core.export_texture_correction_artifacts(context, destination, selected, progress=log)
            (destination / "pipeline.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            if report["failures"] or report["textureFailures"] or len(captured) != 1:
                raise AssertionError(report)
            result = captured[0]
        else:
            result = rhd.export_parts_preview(
                archive, loaded, [p for p in loaded.parts if p.key in selected], destination, config,
                bake=False, texture_part_scope=[p for p in loaded.parts if p.key in scope],
                force_mirrored_part_keys=set(job["forceMirroredMeshes"]), log=log,
                pixel_sink=(lambda *_args: None) if args.phase == "preview" else None)
    if result.texture_failures or result.failed_parts:
        raise AssertionError((result.texture_failures, result.failed_parts))
    actual = json.loads(json.dumps(snapshot(result)))
    (output / f"{args.phase}.json").write_text(json.dumps(actual, indent=2), encoding="utf-8")
    if args.phase in {"build", "pipeline"}:
        baseline = json.loads((output / "baseline.json").read_text())
        if actual != baseline:
            raise AssertionError("Cached build differs from baseline; inspect snapshots")
    print(f"{args.phase}: {len(result.textures)} textures, {len(result.dae_paths)} meshes, "
          f"{time.perf_counter() - started:.1f}s; passed", flush=True)


if __name__ == "__main__":
    main()
