r"""Replay the same saved build with two versions of the texture pipeline.

Both passes use the current build planner and the same source mounts. The
reference supplies glyph_lab and mesh_segmentation_transform. Supply a new
output directory outside scratch to retain the recipe identity, per-job
snapshots, comparison.json and image crops. Differences exit 1 for review.

    python scripts/run_in_scratch.py --parent SCRATCH --peak-gb 22 -- python \
        scripts/check_saved_texture_corrections.py PROJECT --vehicles GAME_VEHICLES \
        --mods MODS --reference RELEASE_COMMIT --output REPORT_DIRECTORY
"""

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import zipfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def capture(project, vehicles, mods, work):
    from beamxp import hand_drive_core as core
    from beamxp.instance_transforms import project as project_instances
    from beamxp.prepared_build import prepare_inputs
    from beamxp.steering_columns import references_for_configs
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    saved = json.loads((project / "conversion.json").read_bytes())
    filename = saved["source"]["fileName"]
    source = next((p for p in (mods / filename, vehicles / filename) if p.is_file()), None)
    if source is None:
        raise FileNotFoundError(f"{filename} is missing from {mods} and {vehicles}")
    data = Path(os.environ["BEAMXP_DATA_DIR"])
    data.mkdir(parents=True, exist_ok=True)
    write_json(data / "hand_drive_tool_settings.json", {"lastVehicleZipFolder": str(vehicles)})
    context = core.load_vehicle_context(source, saved["source"]["vehicleId"])
    conversion = core.merge_with_current_inventory(context, saved)
    context, conversion = project_instances(core, context, conversion)
    inputs, _ = prepare_inputs(core, context, conversion)
    jobs = []
    archives = {}

    def collect(archive, loaded, parts, destination, config, mser, **options):
        archive_id = str(archive.path)
        if archive_id not in archives:
            filename = f"archive-{len(archives)}.pickle"
            with (work / filename).open("wb") as stream:
                pickle.dump(archive, stream, protocol=5)
            archives[archive_id] = filename
        jobs.append(
            {
                "archive": archives[archive_id],
                "source": str(loaded.path),
                "job": str(destination.relative_to(work / "scope")),
                "parts": [p.key for p in parts],
                "scope": [p.key for p in options["texture_part_scope"]],
                "config": config,
                "mser": mser,
                "options": {
                    k: options[k]
                    for k in (
                        "force_mirrored_part_keys",
                        "texture_member_scope",
                        "uv_flipped_materials",
                        "bake",
                        "relief_mser_config",
                    )
                },
            }
        )
        return rhd.PartPreview(destination / "capture.dae")

    # 2026-12-13: Use the game's source mounts. Generated conversions can contain
    # older corrected assets and are excluded from both sides of the comparison.
    mounts = [
        p for p in core.texture_correction_asset_archives(context) if "_xp_conversion" not in p.name.lower()
    ]
    report = core.export_texture_correction_artifacts(
        context,
        work / "scope",
        inputs.texture_correction_source_ids,
        prepared_export=collect,
        asset_archives=mounts,
        extraction_root=work / "src",
        shared_atlas_dependency_targets=inputs.shared_atlas_dependency_targets,
        force_mirrored_dependency_ids=inputs.force_mirrored_dependency_ids,
        whole_mesh_mirror_ids=inputs.whole_mesh_mirror_ids,
        bc7_quality=core.texture_quality_setting(conversion),
        uv_flipped_materials=core.display_texture_flip_scope(context),
        steering_columns=references_for_configs(core, context, conversion, inputs.generated_variant_targets),
    )
    if not jobs or report["failures"] or report["missing"]:
        raise RuntimeError((report["failures"], report["missing"], len(jobs)))
    with (work / "jobs.pickle").open("wb") as stream:
        pickle.dump(jobs, stream, protocol=5)
    return {
        "configs": sorted(inputs.generated_variant_targets),
        "requested": report["requestedMeshes"],
        "jobs": [{"dae": j["dae"], "parts": j["meshes"]} for j in report["jobs"]],
        "source": source.name,
        "source_sha256": digest(source),
        "recipe_sha256": digest(project / "conversion.json"),
    }


def snapshot(phase, work, output, workers, share_geometry=False):
    if phase == "before":
        sys.path.insert(0, str(work / "reference"))
    from glyph_lab import normal_detect
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    expected = work / "reference" if phase == "before" else ROOT
    assert all(Path(m.__file__).is_relative_to(expected) for m in (rhd, normal_detect))
    modules = (rhd, normal_detect, sys.modules.get("mesh_segmentation_transform.surface_reading_frame"))
    pipeline_hashes = {m.__name__: digest(Path(m.__file__)) for m in modules if m is not None}
    if share_geometry:
        # 2026-12-13: The expensive LC500 clearance sweep uses only geometry.
        # Its production cache hashes the DAE, part, settings and steering references.
        # Glyph qualification and all evidence/pixel work still run in both passes.
        uncached_sweep = rhd.sweep_part

        def geometry_sweep(loaded, part, config, *args, **kwargs):
            return uncached_sweep(
                loaded, part, replace(config, enable_correction_work_cache=True), *args, **kwargs
            )

        rhd.sweep_part = geometry_sweep
    jobs = pickle.loads((work / "jobs.pickle").read_bytes())
    rows, meshes, failures = {}, {}, []
    for job in jobs:
        archive = pickle.loads((work / job["archive"]).read_bytes())
        loaded = rhd.load_dae(Path(job["source"]))
        by_key = {p.key: p for p in loaded.parts}
        config = replace(
            job["config"],
            texture_job_workers=workers,
            enable_glyph_evidence_cache=False,
            enable_correction_work_cache=False,
            write_preview_png=False,
            write_debug_overlays=False,
        )
        folder = work / phase / job["job"]
        print(f"{phase} {job['job']} ({len(job['scope'])} texture scope meshes)", flush=True)
        result = rhd.export_parts_preview(
            archive,
            loaded,
            [by_key[k] for k in job["parts"]],
            folder,
            config,
            job["mser"],
            texture_part_scope=[by_key[k] for k in job["scope"]],
            **job["options"],
            log=lambda _: None,
        )
        for err in (*result.texture_failures, *result.failed_parts):
            failures.append([job["job"], err])
        identities = [
            json.dumps([job["job"], r["texture"], r.get("part_scope"), r.get("material_layer_scope")])
            for r in (texture.report for texture in result.textures)
        ]
        counts = Counter(identities)
        for key, texture in zip(identities, result.textures, strict=True):
            r = texture.report
            # 2026-12-13: Separate authored DAE aliases can select the same
            # V60 off/on material and atlas on the same dashboard mesh.
            if counts[key] > 1:
                key = json.dumps([*json.loads(key), r["material_scope"]])
            if key in rows:
                raise ValueError(f"Duplicate texture identity: {key}")
            source_path = Path(r["source_texture_path"])
            if not source_path.is_file():
                source_path = rhd.extract_archive_member(archive, texture.texture_member)
            rows[key] = {
                "source": str(source_path),
                "file": str(texture.dds_path) if texture.dds_path else None,
                "sha": digest(texture.dds_path) if texture.dds_path else None,
                "plan": {
                    k: v
                    for k, v in r.items()
                    if k.endswith(("_regions", "_flips"))
                    or k
                    in ("size", "stage_keys", "layer_kind", "changed_texels", "shared_layer_region_sources")
                },
            }
        for path in result.dae_paths:
            meshes[str(path.relative_to(work / phase))] = digest(path)
        print(f"  {len(result.textures)} plans, {len(result.dae_paths)} mesh exports", flush=True)
    write_json(
        output / f"{phase}.json",
        {
            "rows": rows,
            "meshes": meshes,
            "failures": failures,
            "texture_pipeline_sha256": pipeline_hashes,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--vehicles", required=True, type=Path)
    parser.add_argument("--mods", required=True, type=Path)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--share-geometry",
        action="store_true",
        help="Reuse keyed geometry sweeps within this run for texture-only changes.",
    )
    parser.add_argument("--phase", choices=("before", "after"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if "BEAMXP_SCRATCH_DIR" not in os.environ:
        parser.error("run this command through scripts/run_in_scratch.py")
    work = Path(os.environ["BEAMXP_SCRATCH_DIR"]).resolve()
    output = args.output.resolve()
    if args.phase:
        return snapshot(args.phase, work, output, args.workers, args.share_geometry)
    output.mkdir(parents=True, exist_ok=False)
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{args.reference}^{{commit}}"],
        cwd=ROOT,
        text=True,
    ).strip()
    with (work / "reference.zip").open("wb") as stream:
        subprocess.run(
            ["git", "archive", "--format=zip", commit, "glyph_lab", "mesh_segmentation_transform"],
            cwd=ROOT,
            stdout=stream,
            check=True,
        )
    with zipfile.ZipFile(work / "reference.zip") as archive:
        archive.extractall(work / "reference")
    inputs = capture(args.project, args.vehicles, args.mods, work)
    write_json(output / "inputs.json", dict(reference=commit, **inputs))
    for phase in ("before", "after"):
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--phase", phase], check=True)
    from texture_regression_diff import compare

    compare(output)


if __name__ == "__main__":
    main()
