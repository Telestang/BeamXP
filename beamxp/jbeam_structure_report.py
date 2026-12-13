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
from pathlib import Path

from beamxp.build_report import (
    build_context,
    format_structure_html,
    format_structure_text,
    review_status,
    structure_mesh_sections,
    visual_only_counts,
)
from beamxp.core.constants import (
    MODE_MIRROR,
    MODE_MIRROR_POSITION,
    MODE_MIRROR_STRUCTURAL,
    MODE_REPLACE_SOURCE,
    MODE_TRANSLATE,
)
from beamxp.jbeam_structure_assessment import visual_only_from_decisions
from beamxp.jbeam_structure_tolerance import support_severity

# 2026-12-01: A separate step handles these parts, e.g. Equivalent Parts or a slot move.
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
    visual = defaultdict(set)
    misses = {}
    tolerant: dict[tuple[str, str], dict] = {}
    remounted: dict[str, dict] = {}
    props: dict[str, set[str]] = defaultdict(set)
    support_details = {}
    visual_supported = {}
    graph_errors = {}
    for config, data in sorted((report.get("configs") or {}).items()):
        for error in data.get("graphErrors", []):
            key = json.dumps(error, sort_keys=True)
            graph_errors.setdefault(key, {**error, "configs": []})["configs"].append(config)
        modes = data.get("meshModes") or {}
        outcomes: dict[str, list[dict]] = defaultdict(list)
        candidates = data.get("candidates", [])
        blocked = visual_only_from_decisions(candidates)
        for decision in candidates:
            if decision.get("status") in PHYSICAL_STATUSES:
                _collect_remount(remounted, decision, config)
            for mesh in decision.get("meshes", []):
                outcomes[mesh].append(decision)
        for mesh, decisions in outcomes.items():
            physical = [d for d in decisions if d.get("status") in PHYSICAL_STATUSES]
            if not physical:
                if mesh in blocked and (evidence := data.get('visualSupport', {}).get(mesh)):
                    key = mesh, json.dumps(evidence, sort_keys=True)
                    visual_supported.setdefault(key, {'mesh': mesh, **evidence, 'configs': []})['configs'].append(config)
                    continue
                if any(d.get("status") == "prop-visual" for d in decisions):
                    props[mesh].add(config)
                    continue
                if mesh not in blocked:
                    continue
                reason = decisions[0].get("reason", "")
                # 2026-11-02: Keep the original refusal and expose the more
                # specific consumer found by the connected-assembly attempt.
                attempt = next((d["assemblyAttempt"] for d in decisions if d.get("assemblyAttempt")), None)
                if attempt:
                    reason += f" Connected assembly: {attempt}"
                minimum = data.get("minimumTolerancePercent", {}).get(mesh)
                key = (MODE_LABELS.get(modes.get(mesh), OTHER_LABEL), mesh, reason, minimum)
                visual[key].add(config)
                miss = decisions[0].get("mirrorMiss")
                if miss is not None:
                    misses[key] = max(misses.get(key, 0.0), miss)
                for decision in decisions:
                    support = (decision.get("meshSupport") or {}).get(mesh)
                    if support and support_severity(support) >= support_severity(support_details.get(key, {})):
                        support_details[key] = support
                continue
            for decision in physical:
                deviations = decision.get("mirrorDeviations") or {}
                support = decision.get("supportChange")
                if not deviations and support is None:
                    continue
                local = (decision.get("meshSupport") or {}).get(mesh)
                brace_count = decision.get("retainedBraceCount", 0)
                key = (mesh, json.dumps([deviations, support, brace_count], sort_keys=True))
                entry = tolerant.setdefault(key, {
                    "mesh": mesh, "status": decision["status"],
                    "groups": decision.get("sourceGroups", []), "deviations": deviations, "configs": set(),
                })
                if support is not None:
                    # 2026-10-25: a rider rebound by jbeam_structure_bindings.rider_bindings.
                    entry["supportChange"] = support
                    entry["targetGroups"] = decision.get("targetGroups", [])
                if brace_count:
                    entry["retainedBraceCount"] = brace_count
                if local is not None:
                    # 2026-10-29: Local context must not split one physical
                    # finding into duplicate warnings across configurations.
                    previous = entry.get("localSupport", {})
                    if support_severity(local) >= support_severity(previous):
                        entry["localSupport"] = local
                entry["configs"].add(config)
    return {
        "visualOnly": [{"mesh": mesh, "transform": transform, "reason": reason, "configs": sorted(configs),
                        **({"mirrorMiss": misses[key]} if key in misses else {}),
                        **({"minimumTolerancePercent": minimum} if minimum is not None else {})}
                       for key, configs in sorted(visual.items(), key=lambda item: _visual_order(*item[0]))
                       for transform, mesh, reason, minimum in [key]],
        "toleranceUsed": [{**entry, "configs": sorted(entry["configs"])}
                          for _, entry in sorted(tolerant.items())],
        "remounted": [{**entry, "configs": sorted(entry["configs"])}
                      for _, entry in sorted(remounted.items())],
        "propsPreserved": [{"mesh": mesh, "configs": sorted(configs)} for mesh, configs in sorted(props.items())],
        "visualSupported": list(visual_supported.values()),
        "supportDetails": [{"mesh": mesh, "transform": transform, "reason": reason, **details,
                            **({"minimumTolerancePercent": minimum} if minimum is not None else {})}
                           for (transform, mesh, reason, minimum), details in sorted(
                               support_details.items(), key=lambda item: _visual_order(*item[0]))],
        "graphErrors": list(graph_errors.values()),
    }


def _collect_remount(remounted: dict[str, dict], decision: dict, config: str) -> None:
    """2026-10-26: Include changed beam lengths even when anchors match exactly."""
    attachments = decision.get("attachments") or {}
    anchors = {f"{a['source']} -> {a['target']}": a["error"] for a in attachments.get("anchors", [])
               if a.get("error", 0) > REMOUNT_THRESHOLD}
    ratios = [beam["ratio"] for beam in attachments.get("mountingBeams", [])]
    reviewed = attachments.get("reviewedMounts", [])
    if not anchors and not ratios and not reviewed:
        return
    key = json.dumps([decision.get("meshes", []), anchors, ratios, reviewed], sort_keys=True)
    entry = remounted.setdefault(key, {"meshes": list(decision.get("meshes", [])), "anchors": anchors,
                                       "anchorCount": len(attachments.get("anchors", [])),
                                       "beamRatios": ratios, "configs": set()})
    if reviewed:
        entry["reviewedMounts"] = reviewed
    if attachments.get('passiveRemountImprovement'):
        entry['passiveRemountImprovement'] = attachments['passiveRemountImprovement']
    if attachments.get('retainedAnchors'):
        entry['retainedAnchors'] = attachments['retainedAnchors']
    entry["configs"].add(config)


def _visual_order(transform: str, mesh: str, reason: str, minimum: float | None) -> tuple:
    labels = list(MODE_LABELS.values())
    return labels.index(transform) if transform in labels else len(labels), reason, mesh, minimum or 0


def format_structure_concerns(concerns: dict, *, vehicle: str, tolerance_mm: float | None = None, tolerance_percent: float | None = None, trim_count: int) -> str:
    return format_structure_text(concerns, vehicle=vehicle, tolerance_mm=tolerance_mm, tolerance_percent=tolerance_percent, trim_count=trim_count)


def write_structure_concerns(report_path: Path, project_dir: Path, *, vehicle: str, tolerance_mm: float | None = None,
                             tolerance_percent: float | None = None) -> dict:
    """2026-11-15: Write one section per mesh in both views; return the dialog summary."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if tolerance_mm is None and tolerance_percent is None:
        tolerance_percent = report.get("tolerancePercent")
    concerns = structure_concerns(report)
    trim_count = len(report.get("configs") or {})
    counts = visual_only_counts(concerns, report.get("configs") or {})
    path = project_dir / REPORT_NAME
    project_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(format_structure_text(concerns, vehicle=vehicle, tolerance_mm=tolerance_mm, tolerance_percent=tolerance_percent,
                                          trim_count=trim_count, counts=counts), encoding="utf-8")
    html_path = project_dir / "build_review.html"
    context = build_context(report_path.resolve(), project_dir.resolve(), set(report.get("configs") or {}))
    html_path.write_text(format_structure_html(
        concerns, vehicle=vehicle, tolerance_mm=tolerance_mm, tolerance_percent=tolerance_percent, trim_count=trim_count,
        context=context, report_path=report_path, text_path=path, counts=counts), encoding="utf-8")
    return {"path": str(path), "htmlPath": str(html_path),
            "status": review_status(concerns, trim_count, context),
            "findingGroups": sum(any(f['level'] != 'info' for f in section['findings'])
                                 for section in structure_mesh_sections(concerns)) + len(concerns.get('graphErrors', [])),
            "visualOnly": counts[0], "visualOnlyByConfig": counts[1],
            "graphErrors": len(concerns.get("graphErrors", [])),
            "toleranceUsed": len(concerns["toleranceUsed"]), "remounted": len(concerns["remounted"]),
            "propsPreserved": len(concerns["propsPreserved"]),
            "trims": trim_count}


def structure_summary_text(summary):
    """2026-11-04: Explain outcomes before the counts, with errors first."""
    visual = int(summary.get("visualOnly") or 0)
    errors = int(summary.get("graphErrors") or 0)
    lines = [str(summary.get("status") or "Structure review")]
    if errors:
        lines.append(f"{errors} JBeam graph error(s) need attention.")
    if "visualOnlyByConfig" in summary:
        lines.append(f"Distinct visual-only meshes across the build · {visual}")
        if visual:
            lines.append("BeamXP could not verify the physical correction for these meshes.")
    elif visual:
        subject = "1 mesh was" if visual == 1 else f"{visual} meshes were"
        lines.append(f"{subject} converted visually, but the physical correction could not be verified.")
    if summary.get("remounted"):
        lines.append("Check the reported attachment positions or mount-beam lengths and any tolerance-matched mounts.")
    if summary.get("toleranceUsed"):
        lines.append("Some accepted corrections have measured symmetry or support differences.")
    props = int(summary.get("propsPreserved") or 0)
    if props:
        subject = "1 animated prop retains" if props == 1 else f"{props} animated props retain"
        lines.append(f"{subject} verified reference frames.")
    lines.append("Open the report for affected configs, explanations and checks to make in game.")
    return "\n".join(lines)
