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
    for config, data in sorted((report.get("configs") or {}).items()):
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
                key = (MODE_LABELS.get(modes.get(mesh), OTHER_LABEL), mesh, decisions[0].get("reason", ""))
                visual[key].add(config)
                miss = decisions[0].get("mirrorMiss")
                if miss is not None:
                    misses[key] = max(misses.get(key, 0.0), miss)
                continue
            for decision in physical:
                deviations = decision.get("mirrorDeviations") or {}
                support = decision.get("supportChange")
                if not deviations and support is None:
                    continue
                key = (mesh, json.dumps([deviations, support], sort_keys=True))
                entry = tolerant.setdefault(key, {
                    "mesh": mesh, "status": decision["status"],
                    "groups": decision.get("sourceGroups", []), "deviations": deviations, "configs": set(),
                })
                if support is not None:
                    # 2026-10-25: a rider rebound by jbeam_structure_bindings.rider_bindings.
                    entry["supportChange"] = support
                    entry["targetGroups"] = decision.get("targetGroups", [])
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
                                       "beamRatios": ratios, "configs": set()})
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
    if not visual and not tolerant and not remounted:
        lines.append("No concerns: every transformed mesh was handled physically with exact mirrors.")
        return "\n".join(lines) + "\n"
    if visual:
        lines.append(f"Fell back to visual only ({len(visual)}):")
        transform = reason = None
        for entry in visual:
            if entry["transform"] != transform:
                transform, reason = entry["transform"], None
                count = sum(other["transform"] == transform for other in visual)
                lines += ["", f"  {transform} ({count}):"]
            if entry["reason"] != reason:
                reason = entry["reason"]
                lines += ["", f"    {reason}"]
            miss = f"  closest mirror {entry['mirrorMiss'] * 1000:.1f} mm off" if "mirrorMiss" in entry else ""
            lines.append(f"      {entry['mesh']}  ({_trims(entry['configs'], trim_count)}){miss}")
        lines.append("")
    if tolerant:
        lines.append(f"Corrected only within the wider symmetry tolerance ({len(tolerant)}):")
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
        lines.append("")
    if remounted:
        lines.append(f"Adjusted mounting geometry ({len(remounted)}):")
        for entry in remounted:
            lines.append(f"  {len(entry['meshes'])} mesh(es)  ({_trims(entry['configs'], trim_count)}):")
            lines.append("      " + ", ".join(entry["meshes"]))
            lines += [f"      {pair}: {error * 1000:.1f} mm from its mirror image"
                      for pair, error in sorted(entry["anchors"].items(), key=lambda item: -item[1])]
            if entry["beamRatios"]:
                lines.append(f"      {len(entry['beamRatios'])} mount beam(s) re-lengthened to "
                             f"{min(entry['beamRatios']):.3f}-{max(entry['beamRatios']):.3f} of their rest length")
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
    return {"path": str(path), "visualOnly": len(concerns["visualOnly"]),
            "toleranceUsed": len(concerns["toleranceUsed"]), "remounted": len(concerns["remounted"]),
            "trims": trim_count}
