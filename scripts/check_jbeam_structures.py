"""2026-10-20: Export one saved trim's JBeam in isolation and inspect its resolver output.

No textures, mod installation, or source-project writes. Supply a new scratch output
directory; --compare points to a previous report.json from the same saved conversion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from dataclasses import MISSING, fields, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Trusted local saved project (read only)")
    parser.add_argument("config", help="Single agreed source config")
    parser.add_argument("--output", required=True, type=Path, help="New scratch directory")
    parser.add_argument("--fix-structures", action="store_true")
    parser.add_argument("--compare", type=Path, help="Baseline report.json")
    return parser.parse_args()


def load_project(core, args):
    data = json.loads((args.project / "conversion.json").read_text(encoding="utf-8"))
    with (args.project / "context.cache").open("rb") as stream:
        payload = pickle.load(stream)
    context = payload["context"]
    if payload.get("fingerprint") != core.context_cache_fingerprint(context.source_zip):
        print("Saved context is stale; loading a fresh context under scratch data.", flush=True)
        context = core.load_vehicle_context(context.source_zip, context.vehicle_id, use_cache=False)
    for field in fields(context):
        if not hasattr(context, field.name) and field.default_factory is not MISSING:
            setattr(context, field.name, field.default_factory())
    context.project_dir = args.output / "project"
    context.project_dir.mkdir()
    if args.config not in context.variants:
        raise ValueError(f"Unknown source config: {args.config}")
    context.variants = {args.config: context.variants[args.config]}
    # 2026-10-20: Saved geometry is reusable, but the resolver must run today's code.
    for field in fields(context):
        if field.name.endswith("_cache"):
            setattr(context, field.name, {})
    conversion = core.merge_with_current_inventory(context, data)
    core.set_variant_build_mode(conversion["variants"][args.config], core.BUILD_CONVERTED)
    conversion["fixJbeamStructures"] = args.fix_structures
    return context, conversion


def generate(core, context, conversion, output, *, many=False):
    targets, skipped = core.selected_variant_targets(context, conversion)
    if not targets:
        raise ValueError(f"No conversion target: {skipped}")
    # 2026-11-14: Use production scope/fallback resolution for native replays.
    from beamxp.prepared_build import prepare_inputs

    inputs, _ = prepare_inputs(core, context, conversion)
    authored, slots = inputs.authored_groups, inputs.slot_pair_plans
    flex, props = inputs.flexbody_meshes, inputs.prop_meshes
    modes, sources, magnitudes = inputs.object_modes, inputs.structural_sources, inputs.translate_magnitudes

    def meshes(mode, role):
        return {mesh for mesh, value in modes.items() if value == mode and mesh in role}

    translated_props = meshes(core.MODE_TRANSLATE, props)
    position_props = meshes(core.MODE_MIRROR_POSITION, props)
    bakes = []
    written = core.write_generated_jbeam_and_configs(
        context, output, conversion, modes, sources,
        core.build_node_mirror_map(context.node_positions), targets, magnitudes,
        translated_props, meshes(core.MODE_TRANSLATE, flex) - translated_props,
        meshes(core.MODE_MIRROR, props), position_props,
        meshes(core.MODE_MIRROR_POSITION, flex) - position_props,
        meshes(core.MODE_MIRROR_STRUCTURAL, props) | meshes(core.MODE_REPLACE_SOURCE, props),
        bakes, authored, slots,
    )
    if not many and len(written) != 1:
        raise AssertionError(f"Expected one generated config, got {written}")
    part_sources = {core.generated_variant_part_name(part, hand, config): part
                    for config, hand in targets.items() for part in context.part_body_index}
    if conversion.get("fixJbeamStructures") is True:
        report = json.loads((output / "jbeam/structure_fixes.report.json").read_text(encoding="utf-8"))
        for config_report in report["configs"].values():
            part_sources.update({generated: source for source, generated in config_report["generatedParts"].items()})
    return (written if many else written[0]), {"targets": targets, "modes": modes, "sharedBakes": len(bakes)}, part_sources


def reload_generated(core, source, output, config):
    from beamxp.jbeam_slot_schema import validate_slot_tables

    texts = dict(source.jbeam_texts)
    for path in output.rglob("*.jbeam"):
        text = path.read_text(encoding="utf-8")
        validate_slot_tables(text)
        core.parse_beamng_json(text, label=str(path))
        texts[str(path)] = text
    pc_path = output / f"{config}.pc"
    context = replace(
        source, jbeam_texts=texts, part_body_index=core.build_part_body_index(texts),
        variants={config: core.VariantInfo(config, str(pc_path), None, config)},
    )
    for field in fields(context):
        if field.name.endswith("_cache"):
            setattr(context, field.name, {})
    context.pc_cache[str(pc_path)] = core.parse_beamng_json(
        pc_path.read_text(encoding="utf-8"), label=str(pc_path),
    )
    return context


def rail_constraint_snapshots(records, nodes, unresolved):
    # 2026-10-24: stage2.lua/processRails and processSlidenodes bind a named
    # ordered path to each slider. Include their joint geometry in the round
    # trip, so an unmoved slider cannot pass merely because rail lengths match.
    rails = {name: row.get("links:", []) for _, section, name, row in records if section in {"rails", "rails2"}}
    result = []
    for part, section, name, row in records:
        if section in {"rails", "rails2"}:
            refs = row.get("links:", [])
            options = {key: value for key, value in row.items() if key not in {"id", "links:"}}
            options["railName"] = name
        else:
            rail_name = row.get("railName")
            refs = [row.get("id:", row.get("id:nodes")), *rails.get(rail_name, [])]
            options = {key: value for key, value in row.items() if key not in {"id:", "id:nodes"}}
            if rail_name not in rails:
                unresolved[(section, "railName", str(rail_name))] += 1
        for ref in refs:
            if ref not in nodes:
                unresolved[(section, "mechanism", str(ref))] += 1
        if all(ref in nodes for ref in refs):
            result.append({"part": part, "section": section, "nodes": refs, "options": options,
                           "distances": [round(math.dist(nodes[a], nodes[b]), 9)
                                         for i, a in enumerate(refs) for b in refs[:i]]})
    return result


def snapshot(core, context, config, part_sources=None):
    from beamxp.core import sjson
    from beamxp.jbeam_structures import PHYSICAL_SECTIONS, _node_links, _table_rows

    selected = core.selected_parts_for_config(context, config)
    nodes = core.selected_node_positions_for_config(context, config)
    unresolved = Counter()
    placements = {}
    beams = []
    constraints = []
    triggers = {}
    invalid_prop_rows = []
    rail_records = []
    for instance in core.selected_part_instances(selected):
        part_id = str(instance.get("part_id") or "")
        found = core.part_body_for_context(context, part_id)
        if found is None:
            continue
        body, _ = found
        source_part = (part_sources or {}).get(part_id, part_id)
        variables = core.part_instance_variable_scope(selected, instance)
        options = core.part_instance_options(instance)
        parsed = core.parse_beamng_json("{" + body + "}", label=part_id)[part_id]
        for section, value in parsed.items():
            if section in {"rails", "rails2", "slidenodes"} and isinstance(value, dict):
                resolved = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(value), variables))
                rail_records.extend((source_part, section, name, row) for name, row in resolved.items())
                continue
            if not isinstance(value, list) or not value or not isinstance(value[0], list):
                continue
            if section == "props":
                # 2026-10-22: tableSchema.lua/processJbeamTableRow discards
                # oversized rows before meshs.lua can create the prop. Pose
                # comparisons alone previously accepted these missing needles.
                for index, cells in enumerate(value[1:], 1):
                    if isinstance(cells, list) and len(cells) > len(value[0]) + 1:
                        invalid_prop_rows.append({"part": source_part, "row": index,
                                                  "mesh": cells[1], "columns": len(cells),
                                                  "maximum": len(value[0]) + 1})
            text = core.part_named_array_for_context(context, part_id, section)
            resolved = core.resolve_jbeam_row_strings(text, variables)
            for _, _, _, authored in _table_rows(sjson.decode(resolved), options):
                row = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(authored), variables))
                if row.get("disable") is True or isinstance(row.get("variables"), dict) and row["variables"].get("disable") is True:
                    continue
                links = _node_links(row)
                refs = [ref for values in links.values() for ref in values]
                if section in {"rails", "rails2", "slidenodes"}:
                    rail_records.append((source_part, section, row.get("id"), row))
                if section in PHYSICAL_SECTIONS and refs and all(ref in nodes for ref in refs):
                    constraints.append({"part": source_part, "section": section, "nodes": refs,
                                        "options": {key: value for key, value in row.items() if key not in links},
                                        "distances": [round(math.dist(nodes[a], nodes[b]), 9)
                                                      for i, a in enumerate(refs) for b in refs[:i]]})
                if section in {"triggers", "triggers2"}:
                    normalised = {key.split(":")[0]: value for key, value in row.items()}
                    triad = [normalised.get(key) for key in ("idRef", "idX", "idY")]
                    if not all(ref in nodes for ref in triad):
                        continue
                    points = [nodes[ref] for ref in triad]
                    frame = core.trigger_frame(*points)
                    placement = core.trigger_placement_frame(*points)
                    if frame is None or placement is None:
                        continue

                    def vector(key, row=row):
                        value = row.get(key, {})
                        return tuple(value.get(axis, 0) for axis in ("x", "y", "z"))

                    if "baseTranslationGlobal" in row:
                        anchor = core.pos_after_node_transforms(json.dumps(row), vector("baseTranslationGlobal"), (), variables)
                    else:
                        anchor = core.local_to_world(placement, vector("baseTranslation"))
                    extra = core.local_to_world(placement, vector("translation"))
                    anchor = tuple(anchor[i] + extra[i] - placement[0][i] for i in range(3))
                    axes = core.trigger_box_axes(frame, vector("baseRotation"), vector("rotation"))
                    points, _ = core.trigger_shape_mesh(anchor, axes, row.get("size", {}), row.get("type", "box"))
                    key = f"{source_part}/{section}/{row.get('id')}"
                    triggers.setdefault(key, []).append([[round(value, 8) for value in point] for point in points])
            for row in core.iter_jbeam_table_rows(resolved):
                if row.get("disable") is True or row.get("optional") is True:
                    continue
                # 2026-10-20: links.lua prepareLinksDestructive treats a bare
                # colon suffix as a node reference; bracket names are group links.
                for key, cell in row.items():
                    parts = key.split(":")
                    if len(parts) != 2 or parts[1] not in {"", "nodes"} or "[" in key:
                        continue
                    refs = cell if isinstance(cell, list) else [cell]
                    for ref in refs:
                        if isinstance(ref, str) and ref not in nodes:
                            unresolved[(section, key, ref)] += 1
                if section in {"beams", "hydros"}:
                    a, b = row.get("id1:"), row.get("id2:")
                    if a in nodes and b in nodes:
                        length = sum((x - y) ** 2 for x, y in zip(nodes[a], nodes[b])) ** 0.5
                        beams.append({"section": section, "nodes": [a, b], "length": round(length, 9)})
            if section not in {"flexbodies", "props"}:
                continue
            for row in core.iter_resolved_rows(text, variables):
                mesh = core.flexbody_row_mesh(row) if section == "flexbodies" else core.prop_row_mesh(row)
                if not mesh or mesh == "mesh":
                    continue
                if section == "flexbodies":
                    matrix = core.flexbody_row_source_matrix(row, options, variables)
                else:
                    # 2026-10-21: Use the engine rest rotation (the preview's
                    # analytic model), not the older approximate node triad.
                    rotation, _ = core.prop_rest_rotation_override(row, nodes)
                    matrix = core.prop_row_source_matrix(row, nodes, options, rotation)
                key = f"{section}/{mesh}"
                placements.setdefault(key, []).append(
                    [[round(value, 8) for value in line] for line in matrix] if matrix else None,
                )
    constraints.extend(rail_constraint_snapshots(rail_records, nodes, unresolved))
    return {
        "parts": sorted(selected["parts"]),
        "missingParts": sorted(selected.get("missing_parts", [])),
        "nodes": {key: list(value) for key, value in sorted(nodes.items())},
        "placements": placements,
        "unresolvedNodeReferences": [list(key) + [count] for key, count in sorted(unresolved.items())],
        "beams": beams,
        "constraints": constraints,
        "triggers": triggers,
        "invalidPropRows": invalid_prop_rows,
    }


def compare(baseline, current):
    if baseline["sourceConfig"] != current["sourceConfig"] or baseline["sourceZip"] != current["sourceZip"]:
        raise ValueError("Baseline must use the same vehicle and source config")
    if baseline["original"] != current["original"] or baseline["plan"] != current["plan"]:
        raise ValueError("Source resolver results or mesh conversion plan changed since baseline")
    before, after = baseline["generated"], current["generated"]
    old_nodes, new_nodes = before["nodes"], after["nodes"]
    moved = [key for key in old_nodes.keys() & new_nodes.keys()
             if max(abs(a - b) for a, b in zip(old_nodes[key], new_nodes[key])) > 1e-7]
    old_places, new_places = before["placements"], after["placements"]
    changed_placements = [key for key in old_places.keys() | new_places.keys()
                          if old_places.get(key) != new_places.get(key)]
    old_refs = Counter({tuple(row[:3]): row[3] for row in before["unresolvedNodeReferences"]})
    new_refs = Counter({tuple(row[:3]): row[3] for row in after["unresolvedNodeReferences"]})
    fixes = ((current.get("structureFixes") or {}).get("configs") or {}).get(current["sourceConfig"], {})
    decisions = [d for d in fixes.get("candidates", []) if d["status"] == "fixed"]
    changes = {}
    mounts = {}
    for decision in decisions:
        evidence = decision.get("attachments", {})
        for row in evidence.get("constraints", []):
            changes[(row["part"], row["section"], tuple(row["sourceNodes"]))] = row
        for row in evidence.get("mountingBeams", []):
            mounts[(row["part"], row["section"], tuple(row["sourceNodes"]))] = row
    removed = old_nodes.keys() - new_nodes.keys()
    rider_frames = []
    for name in removed:
        if name in current["original"]["nodes"]:
            raise AssertionError(f"Removed node is not a superseded converted trigger frame: {name}")
        if any(math.dist(old_nodes[name], new_nodes[other]) < 1e-7 for other in fixes.get("movedNodes", [])):
            continue
        # 2026-10-25: a Move child riding on a reflected structure (the
        # Percheron's stalks on its mirrored dash) had its frame node built at
        # the Move position; the reflection puts its source node elsewhere.
        # Only that source node's own copy may go, and the prop/trigger pose
        # checks below still have to pass.
        source = next((node for node in fixes.get("movedNodes", []) if name.startswith(node + "_xp_")), None)
        if source is None:
            raise AssertionError(f"Removed node is not a superseded converted trigger frame: {name}")
        rider_frames.append({"node": name, "source": source})
    if new_nodes.keys() - old_nodes.keys():
        raise AssertionError("Unexpected new physical nodes")
    expected = Counter()
    actual = Counter()

    def identity(row):
        return json.dumps([row["part"], row["section"], row["nodes"], row["options"]], sort_keys=True)

    current_rows = {}
    for row in after["constraints"]:
        key = identity(row)
        actual[key] += 1
        current_rows.setdefault(key, []).append(row)
    length_violations = []
    remounted = []
    rephased = []
    superseded_constraints = 0
    for old in before["constraints"]:
        if removed.intersection(old["nodes"]):
            superseded_constraints += 1
            continue
        key = old["part"], old["section"], tuple(old["nodes"])
        change = changes.get(key)
        desired = {**old}
        if change:
            desired["nodes"] = change["targetNodes"]
            desired["options"] = {**old["options"], **change["optionUpdates"]}
        record = identity(desired)
        expected[record] += 1
        candidates = current_rows.get(record, [])
        if not candidates:
            continue
        new = candidates[min(expected[record] - 1, len(candidates) - 1)]
        if key in mounts:
            mount = mounts[key]
            if len(new["distances"]) != 1 or abs(new["distances"][0] - mount["afterLength"]) > 1e-7 or abs(old["distances"][0] - mount["beforeLength"]) > 1e-7:
                length_violations.append({"before": old, "after": new})
            else:
                remounted.append(mount)
        elif change and "sliderRestShift" in change:
            # 2026-11-29: Independently measure the serialized result. Exactly
            # one node translates along the fixed path; throw and speeds in m/s
            # must still match after converting the hydro's length ratios.
            refs = old["nodes"]
            delta = change["sliderRestShift"]
            moved = [n for n in refs if math.dist(old_nodes[n], new_nodes[n]) > 1e-8]
            valid = len(moved) == 1 and math.dist(
                (old_nodes[moved[0]][0] + delta, *old_nodes[moved[0]][1:]), new_nodes[moved[0]]) < 1e-7
            if old["section"] == "slidenodes":
                valid = valid and moved == refs[:1] and old["options"] == new["options"]
            elif old["section"] == "hydros":
                def travel_rates(row):
                    length, = row["distances"]
                    opts = row["options"]
                    rate = opts.get("inRate", 2)
                    return (opts["extentFactor"] if "extentFactor" in opts else length * opts["factor"],
                            length * rate, length * opts.get("outRate", rate), length * opts.get("autoCenterRate", rate))
                valid = valid and all(abs(a-b) < 1e-7 for a,b in zip(travel_rates(old), travel_rates(new)))
            else:
                valid = False
            if not valid:
                length_violations.append({"before": old, "after": new})
        elif change and (change.get("referenceArmReversed") or change.get("referenceArmReoriented")):
            # 2026-11-14: Independently check the exported moved lever and
            # reoriented stationary reference; cross-arm diagonals legitimately
            # change while the live axis, lever lengths and relative angle do not.
            p = [old_nodes[n] for n in old["nodes"]]
            q = [new_nodes[n] for n in new["nodes"]]
            delta = [q[1][i] - p[1][i] for i in range(3)]
            axis = [p[2][i] - p[1][i] for i in range(3)]
            reference = [p[3][i] - p[2][i] for i in range(3)]
            target_reference = [q[3][i] - q[2][i] for i in range(3)]
            valid = (old["section"] == "torsionHydros" and old["options"] == new["options"]
                     and all(math.dist([p[j][i] + delta[i] for i in range(3)], q[j]) < 1e-8 for j in range(3)))
            if change.get("referenceArmReversed"):
                valid = (valid and math.dist(target_reference, [-v for v in reference]) < 1e-8
                         and abs(sum(a*b for a, b in zip(axis, reference))) < 1e-10)
            else:
                # 2026-11-14: Check exported leverage independently of the
                # planner: the reference can rotate, but neither stretch nor
                # shift along the control axis. Sample its signed response too.
                import numpy as np
                axis_length = math.sqrt(sum(a*a for a in axis))
                valid = valid and axis_length > 1e-8
                if valid:
                    unit = np.asarray(axis) / axis_length
                    arm = np.asarray(p[0]) - p[1]
                    arm -= unit * np.dot(unit, arm)
                    old_ref, new_ref = np.asarray(reference), np.asarray(target_reference)
                    valid = (abs(np.linalg.norm(old_ref) - np.linalg.norm(new_ref)) < 1e-8
                             and abs(np.dot(unit, old_ref - new_ref)) < 1e-8
                             and min(np.linalg.norm(arm), np.linalg.norm(np.cross(unit, old_ref))) > 1e-8)
                    for rotation in (-0.3, 0.0, 0.3):
                        rotated = arm * math.cos(rotation) + np.cross(unit, arm) * math.sin(rotation)
                        responses = []
                        for ref in (old_ref, new_ref):
                            rest = math.atan2(np.dot(unit, np.cross(ref, arm)), np.dot(ref, arm))
                            angle = math.atan2(np.dot(unit, np.cross(ref, rotated)), np.dot(ref, rotated)) - rest
                            responses.append(math.atan2(math.sin(angle), math.cos(angle)))
                        valid = valid and abs(responses[0] - responses[1]) < 1e-10
            if not valid:
                length_violations.append({"before": old, "after": new})
            else:
                rephased.append(change)
        elif old["section"] in {"triangles", "quads"}:
            # 2026-10-25: stage2.lua/processTriangles hands obj:setTriangle node
            # ids with aero, pressure and collision settings; a triangle has no
            # rest shape to keep. Its row identity is still checked above.
            continue
        elif sorted(old["distances"]) != sorted(new["distances"]):
            if len(old["distances"]) != len(new["distances"]) or any(abs(a - b) > max(1e-8, min(0.001, a * 0.002))
                                                                   for a, b in zip(sorted(old["distances"]), sorted(new["distances"]))):
                length_violations.append({"before": old, "after": new})
    constraint_violations = {"missing": list((expected - actual).elements()), "unexpected": list((actual - expected).elements())}
    def same_trigger_shape(old, new):
        if old is None or new is None or len(old) != len(new):
            return False
        # 2026-10-21: The visual converter writes local offsets to six
        # decimals; changing frames can differ below one micrometre at rest.
        for a, b in zip(old, new):
            if len(a) != len(b):
                return False
            # 2026-11-02: Signed trigger extents can permute corner labels
            # after a frame change. Compare the complete corner multiset;
            # each exported corner still needs its own matching source point.
            remaining = list(b)
            for p in a:
                index = min(range(len(remaining)), key=lambda i: math.dist(p, remaining[i]))
                if math.dist(p, remaining.pop(index)) > 1e-6:
                    return False
        return True

    changed_triggers = [key for key in before["triggers"].keys() | after["triggers"].keys()
                        if not same_trigger_shape(before["triggers"].get(key), after["triggers"].get(key))]
    return {
        "movedNodes": sorted(moved),
        "addedNodes": sorted(new_nodes.keys() - old_nodes.keys()),
        "removedNodes": sorted(old_nodes.keys() - new_nodes.keys()),
        "supersededRiderFrames": sorted(rider_frames, key=lambda item: item["node"]),
        "changedPlacementMatrices": sorted(changed_placements),
        "newUnresolvedNodeReferences": [list(key) + [count] for key, count in sorted((new_refs - old_refs).items())],
        "constraintLengthViolations": length_violations,
        "constraintRowViolations": constraint_violations,
        "changedTriggerShapes": sorted(changed_triggers),
        "verifiedRemountedBeams": remounted,
        "verifiedRephasedTorsionFrames": rephased,
        "supersededTriggerConstraints": superseded_constraints,
        "changedGeneratedFiles": sorted(key for key in baseline["files"].keys() | current["files"].keys()
                                        if baseline["files"].get(key) != current["files"].get(key)),
    }


def main():
    args = arguments()
    args.output = args.output.resolve()
    if args.output.exists():
        raise ValueError("Output must be a new scratch directory")
    args.output.mkdir(parents=True)
    os.environ["BEAMXP_DATA_DIR"] = str(args.output / "data")
    from beamxp import hand_drive_core as core

    started = time.perf_counter()
    context, conversion = load_project(core, args)
    original = snapshot(core, context, args.config)
    (args.output / "source.json").write_text(
        json.dumps(original, indent=2, sort_keys=True), encoding="utf-8",
    )
    output = args.output / context.vehicle_path
    output.mkdir(parents=True)
    config, plan, part_sources = generate(core, context, conversion, output)
    generated = snapshot(core, reload_generated(core, context, output, config), config, part_sources)
    structure_report = None
    if args.fix_structures:
        structure_report = json.loads((output / "jbeam/structure_fixes.report.json").read_text(encoding="utf-8"))
    report = {
        "sourceProject": str(args.project.resolve()), "sourceZip": str(context.source_zip),
        "sourceConfig": args.config, "outputConfig": config,
        "fixJbeamStructures": args.fix_structures,
        "structureFixes": structure_report,
        "plan": plan, "original": original, "generated": generated,
        "seconds": round(time.perf_counter() - started, 3),
        "files": {str(path.relative_to(args.output)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in output.rglob("*") if path.is_file()},
    }
    if args.compare:
        report["comparison"] = compare(json.loads(args.compare.read_text(encoding="utf-8")), report)
    path = args.output / "report.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    comparison = report.get("comparison", {})
    print(json.dumps({"report": str(path), "seconds": report["seconds"],
                      "nodes": len(generated["nodes"]), "parts": len(generated["parts"]),
                      "movedNodes": len(comparison.get("movedNodes", [])),
                      "remountedBeams": len(comparison.get("verifiedRemountedBeams", [])),
                      "visualChanges": comparison.get("changedPlacementMatrices", []),
                      "triggerChanges": comparison.get("changedTriggerShapes", []),
                      "constraintRowViolations": {key: len(value) for key, value in comparison.get("constraintRowViolations", {}).items()}}, indent=2), flush=True)
    if generated["missingParts"]:
        raise AssertionError(f"Generated config has missing parts: {generated['missingParts']}")
    if generated["invalidPropRows"]:
        raise AssertionError(f"BeamNG rejects generated prop rows: {generated['invalidPropRows']}")
    if report.get("comparison", {}).get("newUnresolvedNodeReferences"):
        raise AssertionError("Generated conversion introduced missing node references")
    if report.get("comparison", {}).get("changedPlacementMatrices"):
        raise AssertionError("Generated conversion changed visual row placements")
    if report.get("comparison", {}).get("constraintLengthViolations"):
        raise AssertionError("Generated conversion changed constraint rest geometry")
    if any(report.get("comparison", {}).get("constraintRowViolations", {}).values()):
        raise AssertionError("Generated constraint rows differ from the verified physical plan")
    if report.get("comparison", {}).get("changedTriggerShapes"):
        raise AssertionError("Generated conversion changed trigger box placement")
    if args.compare and structure_report:
        planned = structure_report["configs"][args.config]["movedNodes"]
        if sorted(planned) != report["comparison"]["movedNodes"]:
            raise AssertionError("Exported node changes do not match the structure-fix report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
