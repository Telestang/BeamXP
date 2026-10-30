"""2026-10-26: The part of a JBeam structure-fix run a user has to look at.

``structure_fixes.report.json`` records every decision, including the
per-binding rejections a mesh can collect on its way to being fixed through
another binding. This reduces it to concerns only: meshes whose final outcome
in a trim is visual-only, corrections using the wider symmetry tolerance, and
physical corrections which change mounting geometry.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from beamxp.core.constants import (
    MODE_MIRROR,
    MODE_MIRROR_POSITION,
    MODE_MIRROR_STRUCTURAL,
    MODE_REPLACE_SOURCE,
    MODE_TRANSLATE,
)
from beamxp.jbeam_structure_bindings import EXACT_MIRROR_TOLERANCE

# 2026-10-25: "separate" parts are converted by an authored swap, Equivalent
# Parts or a slot move rather than by this pass; they are not a concern here.
PHYSICAL_STATUSES = {"fixed", "existing", "rebound", "separate"}
REPORT_NAME = "structure_fixes_concerns.txt"
# 2026-10-25: the parts table's names for each transform (hand_drive_ui/shared.py
# mode_label), in the order the report lists them.
MODE_LABELS = {
    MODE_MIRROR_STRUCTURAL: "Swap Mesh",
    MODE_MIRROR: "Mirror",
    MODE_TRANSLATE: "Move",
    MODE_MIRROR_POSITION: "Mirror Move",
    MODE_REPLACE_SOURCE: "Replace Source",
}
OTHER_LABEL = "Other"
# 2026-10-25: jbeam_structure_attachments records each mount's distance from
# the exact image; anything past float noise was matched approximately.
REMOUNT_THRESHOLD = 1e-6


def structure_concerns(report: dict) -> dict[str, list[dict]]:
    """Group concerns across trims: identical findings list the trims they hit."""
    visual: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    misses: dict[tuple[str, str, str], float] = {}
    tolerant: dict[tuple[str, str], dict] = {}
    remounted: dict[str, dict] = {}
    props: dict[str, set[str]] = defaultdict(set)
    support_details = {}
    graph_errors = {}
    for config, data in sorted((report.get("configs") or {}).items()):
        for error in data.get("graphErrors", []):
            key = json.dumps(error, sort_keys=True)
            graph_errors.setdefault(key, {**error, "configs": []})["configs"].append(config)
        modes = data.get("meshModes") or {}
        outcomes: dict[str, list[dict]] = defaultdict(list)
        for decision in data.get("candidates", []):
            if decision.get("status") in PHYSICAL_STATUSES:
                _collect_remount(remounted, decision, config)
            for mesh in decision.get("meshes", []):
                outcomes[mesh].append(decision)
        for mesh, decisions in outcomes.items():
            physical = [d for d in decisions if d.get("status") in PHYSICAL_STATUSES]
            if not physical:
                if any(d.get("status") == "prop-visual" for d in decisions):
                    props[mesh].add(config)
                    continue
                key = (MODE_LABELS.get(modes.get(mesh), OTHER_LABEL), mesh, decisions[0].get("reason", ""))
                visual[key].add(config)
                miss = decisions[0].get("mirrorMiss")
                if miss is not None:
                    misses[key] = max(misses.get(key, 0.0), miss)
                for decision in decisions:
                    support = (decision.get("meshSupport") or {}).get(mesh)
                    if support and support.get("maxDistanceChange", 0) >= support_details.get(key, {}).get("maxDistanceChange", 0):
                        support_details[key] = support
                continue
            for decision in physical:
                deviations = decision.get("mirrorDeviations") or {}
                support = decision.get("supportChange")
                if not deviations and support is None:
                    continue
                local = (decision.get("meshSupport") or {}).get(mesh)
                key = (mesh, json.dumps([deviations, support], sort_keys=True))
                entry = tolerant.setdefault(key, {
                    "mesh": mesh, "status": decision["status"],
                    "groups": decision.get("sourceGroups", []), "deviations": deviations, "configs": set(),
                })
                if support is not None:
                    # 2026-10-25: a rider rebound by jbeam_structure_bindings.rider_bindings.
                    entry["supportChange"] = support
                    entry["targetGroups"] = decision.get("targetGroups", [])
                if local is not None:
                    # 2026-10-29: Local context must not split one physical
                    # finding into duplicate warnings across configurations.
                    previous = entry.get("localSupport", {})
                    if (local["maxDistanceChange"], local["vertices"]) >= (previous.get("maxDistanceChange", -1), previous.get("vertices", 0)):
                        entry["localSupport"] = local
                entry["configs"].add(config)
    return {
        "visualOnly": [{"mesh": mesh, "transform": transform, "reason": reason, "configs": sorted(configs),
                        **({"mirrorMiss": misses[key]} if key in misses else {})}
                       for key, configs in sorted(visual.items(), key=lambda item: _visual_order(*item[0]))
                       for transform, mesh, reason in [key]],
        "toleranceUsed": [{**entry, "configs": sorted(entry["configs"])}
                          for _, entry in sorted(tolerant.items())],
        "remounted": [{**entry, "configs": sorted(entry["configs"])}
                      for _, entry in sorted(remounted.items())],
        "propsPreserved": [{"mesh": mesh, "configs": sorted(configs)} for mesh, configs in sorted(props.items())],
        "supportDetails": [{"mesh": mesh, "transform": transform, "reason": reason, **details}
                           for (transform, mesh, reason), details in sorted(support_details.items())],
        "graphErrors": list(graph_errors.values()),
    }


def _collect_remount(remounted: dict[str, dict], decision: dict, config: str) -> None:
    """2026-10-26: Include changed beam lengths even when anchors match exactly."""
    attachments = decision.get("attachments") or {}
    anchors = {f"{a['source']} -> {a['target']}": a["error"] for a in attachments.get("anchors", [])
               if a.get("error", 0) > REMOUNT_THRESHOLD}
    ratios = [beam["ratio"] for beam in attachments.get("mountingBeams", [])]
    if not anchors and not ratios:
        return
    key = json.dumps([decision.get("meshes", []), anchors, ratios], sort_keys=True)
    entry = remounted.setdefault(key, {"meshes": list(decision.get("meshes", [])), "anchors": anchors,
                                       "anchorCount": len(attachments.get("anchors", [])),
                                       "beamRatios": ratios, "configs": set()})
    if attachments.get('passiveRemountImprovement'):
        entry['passiveRemountImprovement'] = attachments['passiveRemountImprovement']
    entry["configs"].add(config)


def _visual_order(transform: str, mesh: str, reason: str) -> tuple:
    labels = list(MODE_LABELS.values())
    return labels.index(transform) if transform in labels else len(labels), reason, mesh


def _trims(configs: list[str], total: int) -> str:
    return f"all {total} trims" if len(configs) == total else f"{len(configs)}/{total} trims: " + ", ".join(configs)


def format_structure_concerns(concerns: dict, *, vehicle: str, tolerance_mm: float, trim_count: int) -> str:
    lines = [
        f"BeamXP JBeam structure fixes - concerns for {vehicle}",
        f"Written {datetime.now(UTC).astimezone().strftime('%Y-%m-%d %H:%M')}",
        f"Symmetry tolerance: {tolerance_mm:g} mm (exact mirror threshold {EXACT_MIRROR_TOLERANCE * 1000:g} mm)",
        "",
    ]
    visual, tolerant = concerns["visualOnly"], concerns["toleranceUsed"]
    remounted = concerns.get("remounted", [])
    props = concerns.get("propsPreserved", [])
    errors = concerns.get("graphErrors", [])
    if errors:
        lines += [f"JBeam graph errors ({len(errors)}):"]
        for error in errors:
            lines.append(f"  Parts: {', '.join(error['parts'])}  ({_trims(error['configs'], trim_count)})")
            if error.get("missingNodes"):
                lines.append("    Missing resolved nodes: " + ", ".join(error["missingNodes"]))
        lines.append("")
    if not visual and not tolerant and not remounted and not errors:
        lines.append("No concerns: physical corrections passed exact checks; verified animated props retain their reference frames.")
    if visual:
        lines.append(f"Fell back to visual only ({len({entry['mesh'] for entry in visual})}):")
        transform = reason = None
        for entry in visual:
            if entry["transform"] != transform:
                transform, reason = entry["transform"], None
                count = len({other["mesh"] for other in visual if other["transform"] == transform})
                lines += ["", f"  {transform} ({count}):"]
            if entry["reason"] != reason:
                reason = entry["reason"]
                lines += ["", f"    {reason}"]
            miss = f"  closest mirror {entry['mirrorMiss'] * 1000:.1f} mm off" if "mirrorMiss" in entry else ""
            lines.append(f"      {entry['mesh']}  ({_trims(entry['configs'], trim_count)}){miss}")
            detail = next((d for d in concerns.get("supportDetails", [])
                           if (d["mesh"], d["transform"], d["reason"]) ==
                           (entry["mesh"], entry["transform"], entry["reason"])), None)
            if detail:
                lines.append(f"          nearest-node support distance changes by up to {detail['maxDistanceChange'] * 1000:.1f} mm; "
                             f"allowed {detail['tolerance'] * 1000:g} mm ({detail['vertices']} vertices checked)")
                if "surfaceOffset" in detail:
                    lines.append(f"          verified symmetric surface correspondence; placement differs from its reflection by "
                                 f"{detail['surfaceOffset'] * 1000:.3f} mm")
        lines.append("")
    if tolerant:
        lines.append(f"Symmetry tolerance findings ({len(tolerant)}):")
        for entry in tolerant:
            if "supportChange" in entry:
                placement = (f"rebound from {', '.join(entry['groups'])} to {', '.join(entry['targetGroups'])}"
                             if entry["status"] == "rebound" else f"{entry['status']} on {', '.join(entry['groups'])}")
                lines.append(f"  {entry['mesh']}  {placement}  ({_trims(entry['configs'], trim_count)})")
                lines.append(f"      vertices sit up to {entry['supportChange'] * 1000:.1f} mm nearer or further "
                             "from their nearest node than before")
                continue
            worst = max(entry["deviations"].values())
            lines.append(f"  {entry['mesh']}  {entry['status']} on {', '.join(entry['groups'])}"
                         f"  max {worst * 1000:.1f} mm  ({_trims(entry['configs'], trim_count)})")
            lines += [f"      {node}: {error * 1000:.1f} mm from its mirror image"
                      for node, error in sorted(entry["deviations"].items(), key=lambda item: -item[1])]
            local = entry.get("localSupport")
            if local:
                lines.append(f"      worst local nearest-node distance change: {local['maxDistanceChange'] * 1000:.3f} mm "
                             f"({local['vertices']} vertices checked); complete-group asymmetry remains recorded")
        lines.append("")
    if remounted:
        lines.append(f"Adjusted mounting geometry ({len(remounted)}):")
        for entry in remounted:
            lines.append(f"  {len(entry['meshes'])} mesh(es)  ({_trims(entry['configs'], trim_count)}):")
            lines.append("      " + ", ".join(entry["meshes"]))
            lines += [f"      {pair}: {error * 1000:.1f} mm from its mirror image"
                      for pair, error in sorted(entry["anchors"].items(), key=lambda item: -item[1])]
            if not entry["anchors"] and entry.get("anchorCount"):
                lines.append(f"      all {entry['anchorCount']} matched anchors are exact; the change is in mounting-beam geometry")
            if entry["beamRatios"]:
                lines.append(f"      {len(entry['beamRatios'])} mount beam(s) re-lengthened to "
                             f"{min(entry['beamRatios']):.3f}-{max(entry['beamRatios']):.3f} of their rest length")
            if entry.get('passiveRemountImprovement'):
                lines.append(f"      {entry['passiveRemountImprovement']['changedBeams']} passive beam(s) use individual supports; "
                             "length, linear spring and damping estimates improved (not an in-game physics test)")
        lines.append("")
    if props:
        lines.append(f"Animated props retained on verified reference frames ({len(props)}):")
        lines.extend(f"  {entry['mesh']}  ({_trims(entry['configs'], trim_count)})" for entry in props)
        lines.append("  Visual placement and animation are preserved; no independent physical structure was claimed.")
        lines.append("")
    return "\n".join(lines) + "\n"


def write_structure_concerns(report_path: Path, project_dir: Path, *, vehicle: str, tolerance_mm: float) -> dict:
    """Write the concerns text next to the project; return the build summary."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    concerns = structure_concerns(report)
    trim_count = len(report.get("configs") or {})
    path = project_dir / REPORT_NAME
    project_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(format_structure_concerns(concerns, vehicle=vehicle, tolerance_mm=tolerance_mm,
                                              trim_count=trim_count), encoding="utf-8")
    return {"path": str(path), "visualOnly": len({entry['mesh'] for entry in concerns["visualOnly"]}),
            "graphErrors": len(concerns.get("graphErrors", [])),
            "toleranceUsed": len(concerns["toleranceUsed"]), "remounted": len(concerns["remounted"]),
            "propsPreserved": len(concerns["propsPreserved"]),
            "trims": trim_count}


def structure_summary_text(summary):
    """2026-10-29: Mount changes include beam lengths, even with exact anchors."""
    visual, tolerant, remounted = (int(summary.get(key) or 0) for key in ("visualOnly", "toleranceUsed", "remounted"))
    props = int(summary.get("propsPreserved") or 0)
    lines = [f"{visual} mesh(es) remain visual-only.",
             f"{tolerant} correction(s) have symmetry tolerance findings.",
             f"{remounted} correction(s) changed mounting geometry (anchors or beam lengths)."]
    if props:
        lines.append(f"{props} animated prop(s) retain verified reference frames.")
    errors = int(summary.get("graphErrors") or 0)
    if errors:
        lines.append(f"{errors} JBeam graph error(s); see the affected parts and nodes in the report.")
    if not (visual or tolerant or remounted or errors):
        lines = ["No physical structure concerns.", *lines[3:]]
    return "\n".join(lines)
