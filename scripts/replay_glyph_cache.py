"""2026-10-26: Compare uncached, cached and load-prepared exports of one saved job.

Pass an agreed project and job index explicitly. All writes, including the
evidence cache, stay under a new scratch output directory. No mod is installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot(result):
    # 2026-10-26: Key by source texture and exact part/material scope. Timing,
    # worker counters and output paths are observations, not correction plans.
    plans = []
    for texture in result.textures:
        report = texture.report
        plan = {key: value for key, value in report.items()
                if key.endswith(("_flips", "_regions"))}
        plans.append({"texture": report.get("texture"), "parts": report.get("part_scope"),
                      "bindings": report.get("layer_bindings"), "plan": plan,
                      "dds": file_hash(texture.dds_path) if texture.dds_path else None,
                      "png": file_hash(texture.png_path) if texture.png_path else None})
    # 2026-10-26: Per-mesh DAEs contain relative texture references. Comparing
    # their bytes also checks the glyph-qualified surgery and UV edits.
    meshes = {path.name: file_hash(path) for path in result.dae_paths}
    return {"textures": plans, "meshes": meshes,
            "texture_failures": result.texture_failures, "failed_parts": result.failed_parts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--job-index", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset-archive", type=Path, action="append", default=[])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--parts", nargs="+", help="Use explicit mesh keys from this DAE instead of the saved selection")
    parser.add_argument("--phases", nargs="+", choices=("baseline", "cold", "warm", "prepared"),
                        default=["baseline", "cold", "warm"])
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for phase in args.phases:
        if (output / phase).exists():
            parser.error(f"refusing to replace existing output: {output / phase}")
    if "cold" in args.phases and list((output / "data/cache/glyph_evidence").glob("*.npz")):
        parser.error("cold replay requires an empty evidence cache")
    os.environ["BEAMXP_DATA_DIR"] = str(output / "data")
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    project = args.project.resolve()
    job = json.loads((project / "build/texture_correction/texture_correction.report.json").read_text())["jobs"][args.job_index]
    archive = rhd.scan_vehicle_archive(Path(job["sourceZip"]), output / "assets",
                                       asset_archives=args.asset_archive)
    source = rhd.extract_archive_member(archive, job["dae"])
    selected = {p["key"] for p in job["selectedParts"]}
    scope = {p["key"] for p in job["textureScopeParts"]}
    if args.parts:
        requested = set(args.parts)
        available = {p.key for p in rhd.load_dae(source).parts}
        if requested - available:
            parser.error(f"parts absent from source DAE: {sorted(requested - available)}")
        selected = requested
        scope = requested
    summaries = []
    for phase in args.phases:
        destination = output / phase
        destination.mkdir()
        config = replace(rhd.DEFAULT_RHD_CONFIG, detect_on_normal_map=True,
                         write_preview_png=False, write_debug_overlays=False,
                         texture_job_workers=args.workers, enable_glyph_evidence_cache=phase != "baseline",
                         enable_decoded_texture_cache=phase != "baseline",
                         enable_correction_work_cache=False)
        preparation = None
        if phase == "prepared":
            from threading import Event

            from beamxp.texture_preparation import (
                TextureSource,
                prepare_preview_textures,
            )

            preparation = prepare_preview_textures(None, (
                TextureSource(job["sourceZip"], job["dae"], tuple(sorted(selected | scope)), tuple(sorted(scope))),
            ), Event(), asset_archives=args.asset_archive)
            if preparation["errors"]:
                raise AssertionError(f"preparation failures: {preparation['errors']}")
            print(f"prepared: {preparation['textures']} textures, {preparation['evidence_layers']} evidence layers", flush=True)
        loaded = rhd.load_dae(source)
        events, lines = [], []
        started = time.perf_counter()
        print(f"{phase}: {project.name} / {job['dae']}", flush=True)
        with (destination / "export.log").open("w", encoding="utf-8") as log_file:
            def log(message, lines=lines, log_file=log_file):
                lines.append(message)
                log_file.write(message + "\n")
                log_file.flush()
                if "glyph evidence cache" in message or message.lstrip().startswith("timing:"):
                    print(message, flush=True)

            result = rhd.export_parts_preview(
                archive, loaded, [p for p in loaded.parts if p.key in selected], destination,
                config, bake=False, texture_part_scope=[p for p in loaded.parts if p.key in scope],
                force_mirrored_part_keys=set(job["forceMirroredMeshes"]), log=log, progress=events.append,
            )
        summary = {"phase": phase, "seconds": time.perf_counter() - started,
                   "cache": [line for line in lines if "glyph evidence cache" in line],
                   "preparation": preparation,
                   "snapshot": snapshot(result)}
        (output / f"{phase}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (destination / "events.json").write_text(json.dumps(events), encoding="utf-8")
        summaries.append(summary)
        print(f"{phase}: finished in {summary['seconds']:.1f}s; {len(result.textures)} textures", flush=True)
        if result.texture_failures or result.failed_parts:
            raise RuntimeError(f"export failures: {result.texture_failures}, {result.failed_parts}")
    # 2026-10-26: Separate invocations exercise reuse across process restarts.
    summaries = [json.loads(path.read_text()) for phase in ("baseline", "cold", "warm", "prepared")
                 if (path := output / f"{phase}.json").exists()]
    baseline = json.loads((output / "baseline.json").read_text())["snapshot"]
    for summary in summaries:
        actual = json.loads(json.dumps(summary["snapshot"]))
        if actual != baseline:
            raise AssertionError(f"{summary['phase']} differs from uncached export; inspect {output}")
        if summary["phase"] != "baseline" and any("unavailable" in line for line in summary["cache"]):
            raise AssertionError("cache unavailable during replay")
        if summary["phase"] != "baseline":
            counts = [tuple(map(int, match.groups())) for line in summary["cache"]
                      if (match := re.search(r"cache: (\d+)/(\d+) material groups reused", line))]
            if len(counts) != 1 or not counts[0][1]:
                raise AssertionError("missing cache reuse counters")
            hits, total = counts[0]
            if hits != (total if summary["phase"] in {"warm", "prepared"} else 0):
                raise AssertionError(f"unexpected {summary['phase']} cache hits: {hits}/{total}")
    (output / "comparison.json").write_text(json.dumps({
        "matched": True, "phases": [{k: v for k, v in s.items() if k != "snapshot"} for s in summaries],
    }, indent=2), encoding="utf-8")
    print("MATCH: correction plans, DDS pixels/blocks and mesh exports", flush=True)


if __name__ == "__main__":
    main()
