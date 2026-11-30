"""2026-10-29: Round-trip a saved project's selected configs, without installing."""

import argparse
import hashlib
import json
import os
import pickle
import re
import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs", nargs="+")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["BEAMXP_DATA_DIR"] = str(output / "data")
    from beamxp import hand_drive_core as core
    from beamxp.jbeam_structure_report import write_structure_concerns
    from scripts.check_jbeam_structures import (
        compare,
        generate,
        reload_generated,
        snapshot,
    )

    with (args.project / "context.cache").open("rb") as stream:
        cached = pickle.load(stream)
    context = cached["context"]
    if cached.get("fingerprint") != core.context_cache_fingerprint(context.source_zip):
        context = core.load_vehicle_context(context.source_zip, context.vehicle_id, use_cache=False)
    context.project_dir = output / "project"
    context.project_dir.mkdir()
    for field in fields(context):
        if field.name.endswith("_cache"):
            setattr(context, field.name, {})
    saved_input = (args.project / "conversion.json").read_bytes()
    conversion = core.merge_with_current_inventory(context, json.loads(saved_input))
    if args.configs:
        if set(args.configs) - context.variants.keys():
            raise ValueError("unknown config")
        for config, value in conversion["variants"].items():
            core.set_variant_build_mode(value, core.BUILD_CONVERTED if config in args.configs else core.BUILD_OFF)
    targets, _ = core.selected_variant_targets(context, conversion)
    original = {cfg: snapshot(core, context, cfg) for cfg in targets}
    baseline = {}
    summaries = {}
    for enabled, label in ((False, "off"), (True, "on")):
        conversion["fixJbeamStructures"] = enabled
        vehicle = output / label / context.vehicle_path
        vehicle.mkdir(parents=True)
        written, plan, sources = generate(core, context, conversion, vehicle, many=True)
        fixes = json.loads((vehicle / "jbeam/structure_fixes.report.json").read_text()) if enabled else None
        files = {str(path.relative_to(vehicle)): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in vehicle.rglob("*") if path.is_file()}
        for config, hand in targets.items():
            dest = core.variant_output_name(config, hand)
            if dest not in written:
                raise AssertionError(f"missing generated config {dest}")
            actual = snapshot(core, reload_generated(core, context, vehicle, dest), dest, sources)
            # 2026-10-29: baked_mesh_output_name identifies source/hand/part;
            # its trailing sequence changes when compensation adds a bake.
            placements = {}
            for key, matrices in actual["placements"].items():
                stable = re.sub(r"(_xp_(?:rhd|lhd)__.+__)\d{4,}$", r"\1bake", key)
                placements.setdefault(stable, []).extend(matrices)
            actual["placements"] = placements
            # 2026-10-29: Conditional row sharing emits explicit disable:false;
            # tableSchema.lua gives it the same meaning as an absent disable.
            for row in actual["constraints"]:
                if row["options"].get("disable") is False:
                    row["options"].pop("disable")
            report = {"sourceConfig": config, "sourceZip": str(context.source_zip), "original": original[config],
                      "generated": actual, "plan": plan, "structureFixes": fixes, "files": files}
            if actual["missingParts"] or actual["invalidPropRows"]:
                raise AssertionError((actual["missingParts"], actual["invalidPropRows"]))
            if enabled:
                result = compare(baseline[config], report)
                report["comparison"] = result
                violations = [key for key in ("newUnresolvedNodeReferences", "changedPlacementMatrices",
                                             "constraintLengthViolations", "changedTriggerShapes") if result[key]]
                if any(result["constraintRowViolations"].values()):
                    violations.append("constraintRowViolations")
                if result["movedNodes"] != sorted(fixes["configs"][config]["movedNodes"]):
                    violations.append("movedNodes")
                summaries[config] = {"violations": violations, "movedNodes": len(result["movedNodes"])}
            else:
                baseline[config] = report
            (output / label / f"{config}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(label, config, summaries.get(config, "baseline recorded"), flush=True)
        if enabled:
            write_structure_concerns(vehicle / "jbeam/structure_fixes.report.json", output,
                                     vehicle=context.vehicle_id,
                                     tolerance_percent=core.normalized_symmetry_tolerance_percent(conversion.get("structureSymmetryTolerancePercent")))
    (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    if (args.project / "conversion.json").read_bytes() != saved_input:
        raise AssertionError("Saved conversion changed during regression")
    if any(row["violations"] for row in summaries.values()):
        raise AssertionError("Structure round-trip violations; inspect reports")


if __name__ == "__main__":
    main()
