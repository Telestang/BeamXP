"""2026-11-04: Human-readable views of recorded build evidence; no build decisions."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from textwrap import wrap

from beamxp.jbeam_structure_bindings import EXACT_MIRROR_TOLERANCE


def _reason(text: str) -> str:
    first, separator, attempt = text.partition(" Connected assembly: ")
    return first if separator and first == attempt else text


def _finding(kind, title, impact, action, configs, meshes=(), details=(), level="review"):
    return {"kind": kind, "title": title, "impact": impact, "action": action,
            "configs": sorted(set(configs)), "meshes": sorted(set(meshes)),
            "details": list(details), "level": level}


def structure_findings(concerns: dict) -> list[dict]:
    """Group identical evidence, retaining mesh/config membership and measurements."""
    findings = []
    for error in concerns.get("graphErrors", []):
        findings.append(_finding(
            "Graph errors", "Missing JBeam node references", "The physical structure contains unresolved references.",
            "Inspect the named parts and nodes before relying on this configuration.", error["configs"],
            details=["Parts: " + ", ".join(error.get("parts", [])),
                     "Missing resolved nodes: " + ", ".join(error.get("missingNodes", []))], level="error"))

    grouped = defaultdict(list)
    for entry in concerns.get("visualOnly", []):
        grouped[(entry["transform"], _reason(entry["reason"]), tuple(entry["configs"]))].append(entry)
    for (mode, reason, configs), entries in grouped.items():
        details = ["Reason: " + reason]
        for entry in entries:
            mesh = entry["mesh"]
            if "mirrorMiss" in entry:
                details.append(f"{mesh}: closest mirror {entry['mirrorMiss'] * 1000:.1f} mm off")
            for detail in concerns.get("supportDetails", []):
                if (detail["mesh"], detail["transform"], detail["reason"]) != (mesh, mode, entry["reason"]):
                    continue
                details.append(f"{mesh}: nearest-node support distance changes by up to "
                               f"{detail['maxDistanceChange'] * 1000:.1f} mm; allowed "
                               f"{detail['tolerance'] * 1000:g} mm ({detail['vertices']} vertices checked)")
                if "surfaceOffset" in detail:
                    details.append(f"{mesh}: verified symmetric surface correspondence; placement differs "
                                   f"from its reflection by {detail['surfaceOffset'] * 1000:.3f} mm")
        findings.append(_finding(
            "Visual only", f"{mode}: physical correction not applied",
            "The mesh was converted, but this pass could not verify a matching physical structure.",
            "Check placement, movement and deformation in game for the listed meshes. The reason below identifies the blocked correction.",
            configs, [e["mesh"] for e in entries], details))

    grouped_mounts = defaultdict(list)
    for entry in concerns.get("remounted", []):
        key = json.dumps([entry["anchors"], entry.get("anchorCount"), entry["beamRatios"]], sort_keys=True)
        grouped_mounts[key].append(entry)
    for entries in grouped_mounts.values():
        first = entries[0]
        details = [f"{pair}: {distance * 1000:.1f} mm from its mirror image"
                   for pair, distance in sorted(first["anchors"].items(), key=lambda item: -item[1])]
        if not first["anchors"] and first.get("anchorCount"):
            details.append(f"All {first['anchorCount']} matched anchors are exact; the change is in mounting-beam geometry.")
        ratios = first["beamRatios"]
        title = "Attachment positions changed"
        if ratios:
            lo, hi = min(ratios), max(ratios)
            changes = []
            if lo < 1:
                changes.append(f"{(1 - lo) * 100:.1f}% shorter")
            if hi > 1:
                changes.append(f"{(hi - 1) * 100:.1f}% longer")
            title = "Mount beams " + (" / ".join(changes) if changes else "retain their original lengths")
            details.append(f"{len(ratios)} mount beam(s) re-lengthened to {lo:.3f}-{hi:.3f} of their rest length")
        for entry in entries:
            if len(entries) > 1:
                details.append("Mesh membership: " + ", ".join(entry["meshes"]) + " | Configs: " + ", ".join(entry["configs"]))
            improvement = entry.get("passiveRemountImprovement")
            if improvement:
                details.append(f"{improvement['changedBeams']} passive beam(s) use individual supports; "
                               "length, linear spring and damping estimates improved (not an in-game physics test).")
        findings.append(_finding(
            "Changed mounts", title,
            "The physical correction was applied with changed mounting geometry.",
            "Check movement, stiffness and deformation in game; matching attachment points alone does not verify these behaviours.",
            [c for e in entries for c in e["configs"]], [m for e in entries for m in e["meshes"]], dict.fromkeys(details)))

    for entry in concerns.get("toleranceUsed", []):
        details = []
        if "supportChange" in entry:
            placement = (f"rebound from {', '.join(entry['groups'])} to {', '.join(entry['targetGroups'])}"
                         if entry["status"] == "rebound" else f"{entry['status']} on {', '.join(entry['groups'])}")
            details += [placement, (f"Vertices sit up to {entry['supportChange'] * 1000:.1f} mm nearer or further "
                                    "from their nearest node than before.")]
        else:
            details.append(f"{entry['status']} on {', '.join(entry['groups'])}")
            details.extend(f"{node}: {distance * 1000:.1f} mm from its mirror image"
                           for node, distance in sorted(entry["deviations"].items(), key=lambda item: -item[1]))
        local = entry.get("localSupport")
        if local:
            details.append(f"Worst local nearest-node distance change: {local['maxDistanceChange'] * 1000:.3f} mm "
                           f"({local['vertices']} vertices checked); complete-group asymmetry remains recorded.")
        findings.append(_finding(
            "Tolerance findings", "Physical support accepted with measured differences",
            "The physical check accepted this mesh with the differences listed below.",
            "Inspect the fit in game. These distances measure node support or symmetry, not a guaranteed visible gap.",
            entry["configs"], [entry["mesh"]], details))

    prop_groups = defaultdict(list)
    for entry in concerns.get("propsPreserved", []):
        prop_groups[tuple(entry["configs"])].append(entry["mesh"])
    for configs, meshes in prop_groups.items():
        findings.append(_finding(
            "Verified animation", "Animated props retain verified reference frames",
            "Visual placement and animation are preserved; no independent physical structure was claimed.",
            "", configs, meshes, level="info"))
    return findings


def structure_status(concerns: dict, trim_count: int) -> str:
    if concerns.get("graphErrors"):
        return "JBeam errors need attention"
    if any(concerns.get(key) for key in ("visualOnly", "remounted", "toleranceUsed")):
        return "Physical corrections need review"
    return "No concerns recorded by the structure checks" if trim_count else "No structure checks recorded"


def review_status(concerns: dict, trim_count: int, context: dict) -> str:
    if any(level == "error" for _, _, level in context.get("checks", [])):
        return "Build output contains reported errors"
    return structure_status(concerns, trim_count)


def _scope(configs, total):
    return f"all {total} configs" if total and len(configs) == total else f"{len(configs)} of {total} configs"


def format_structure_text(concerns: dict, *, vehicle: str, tolerance_mm: float, trim_count: int) -> str:
    findings = structure_findings(concerns)
    lines = [f"BeamXP structure review - {vehicle}", structure_status(concerns, trim_count),
             f"Report written {datetime.now(UTC).astimezone():%Y-%m-%d %H:%M}",
             f"Coverage: {trim_count} configs. Symmetry tolerance: {tolerance_mm:g} mm.",
             f"Exact mirror threshold: {EXACT_MIRROR_TOLERANCE * 1000:g} mm.",
             "These are export checks, not an in-game physics test.", ""]
    groups = {}
    for number, finding in enumerate(findings, 1):
        configs = tuple(finding["configs"])
        label = groups.setdefault(configs, f"C{len(groups) + 1}")
        lines += [f"{number}. [{finding['level'].upper()}] {finding['title']}",
                  "   Applies to " + _scope(configs, trim_count) + f" [{label}]",
                  *wrap(finding["impact"], 100, initial_indent="   ", subsequent_indent="   ")]
        if finding["action"]:
            lines += wrap("Next: " + finding["action"], 100, initial_indent="   ", subsequent_indent="   ")
        if finding["meshes"]:
            lines += wrap("Meshes: " + ", ".join(finding["meshes"]), 100, initial_indent="   ", subsequent_indent="     ")
        for detail in finding["details"]:
            lines += wrap(detail, 100, initial_indent="   ", subsequent_indent="     ")
        lines.append("")
    if groups:
        lines += ["CONFIG GROUPS (each set listed once)", ""]
        for configs, label in groups.items():
            lines.append(f"{label} - {_scope(configs, trim_count)}")
            lines += ["  " + config for config in configs]
            lines.append("")
    return "\n".join(lines) + "\n"


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def build_context(report_path: Path, project_dir: Path, config_ids: set[str]) -> dict:
    """2026-11-04: Use the exported snapshot, never the user's subsequent edits."""
    output = project_dir / "unpacked_output"
    snapshot_path = output / "handedness_conversion/conversion.json"
    snapshot = _read_json(snapshot_path)
    build = snapshot.get("build") or {}
    outputs = build.get("outputs") or []
    # 2026-11-04: A standalone or older structure report must not inherit a
    # different build's success summary just because it shares a project folder.
    if not report_path.is_relative_to(output) or config_ids != {o["source"] for o in outputs if o.get("kind") == "converted"}:
        return {}
    vehicle_dir = report_path.parent.parent
    labels = {}
    for item in outputs:
        info = _read_json(vehicle_dir / f"info_{item['output']}.json")
        labels[item["source"]] = str(info.get("Configuration") or info.get("Name") or item["source"])
    checks = [("Output", f"{len(build.get('generatedConfigs', []))} configs generated.", "info")]
    texture = build.get("textureCorrection") or {}
    if texture.get("enabled"):
        failures = sum(len(texture.get(key) or []) for key in ("missing", "failures", "textureFailures"))
        message = (f"{failures} missing-target or failure records; inspect texture details." if failures else
                   f"{len(texture.get('requestedMeshes') or [])} requested meshes; no missing targets or failures recorded.")
        checks.append(("Textures", message, "error" if failures else "info"))
    else:
        checks.append(("Textures", "Texture correction was disabled.", "info"))
    plates = build.get("plates") or {}
    if plates.get("configsUpdated"):
        warnings = plates.get("warnings") or []
        message = f"Updated on {plates['configsUpdated']} configs."
        if warnings:
            message += " Warnings: " + "; ".join(map(str, warnings))
        checks.append(("Plates", message, "review" if warnings else "info"))
    exhaust_path = vehicle_dir / "exhaust_reroute.report.json"
    exhaust = _read_json(exhaust_path)
    active_exhaust = {c: e for c, e in exhaust.items() if c in config_ids}
    if active_exhaust:
        errors = sum(len(e.get("physics", {}).get("errors", [])) for e in active_exhaust.values())
        checks.append(("Exhaust", f"Rerouted on {len(active_exhaust)} configs; {errors} recorded physics errors.", "error" if errors else "info"))
    links = [("Exported build settings and texture results", snapshot_path)]
    if active_exhaust:
        links.append(("Exhaust details", exhaust_path))
    return {"builtAt": snapshot.get("builtAt", "Unknown"), "labels": labels, "checks": checks, "links": links}


def _link(label: str, path: Path) -> str:
    return f'<a href="{escape(path.resolve().as_uri(), quote=True)}">{escape(label)}</a>'


def format_structure_html(concerns: dict, *, vehicle: str, tolerance_mm: float, trim_count: int,
                          context: dict, report_path: Path, text_path: Path) -> str:
    findings = structure_findings(concerns)
    status = review_status(concerns, trim_count, context)
    labels = context.get("labels", {})
    configs = sorted({c for finding in findings for c in finding["configs"]} | set(labels))
    options = '<option value="">All configs</option>' + "".join(
        f'<option value="{escape(c, quote=True)}">{escape(labels.get(c, c))}</option>' for c in configs)
    graph_errors = len(concerns.get("graphErrors", []))
    checks_data = list(context.get("checks", []))
    if trim_count:
        checks_data.insert(1 if checks_data else 0, (
            "JBeam", f"{graph_errors} graph errors recorded across {trim_count} configs.", "error" if graph_errors else "info"))
    checks = "".join(f'<li class="{level}"><strong>{escape(name)}</strong><span>{escape(message)}</span></li>'
                     for name, message, level in checks_data)
    cards = []
    for finding in findings:
        names = ", ".join(finding["meshes"])
        short_names = ", ".join(finding["meshes"][:3])
        if len(finding["meshes"]) > 3:
            short_names += f" + {len(finding['meshes']) - 3} more"
        mesh_list = "".join(f"<li><code>{escape(m)}</code></li>" for m in finding["meshes"])
        config_list = "".join(f"<li>{escape(labels.get(c, c))}<small>{escape(c)}</small></li>" for c in finding["configs"])
        details = "".join(f"<li>{escape(detail)}</li>" for detail in finding["details"])
        search = " ".join([finding["title"], finding["kind"], names, *finding["details"],
                           *(labels.get(c, c) for c in finding["configs"]), *finding["configs"]])
        cards.append(f'''<article class="finding {finding['level']}" data-configs="{escape(json.dumps(finding['configs']), quote=True)}" data-search="{escape(search.lower(), quote=True)}">
<div class="eyebrow">{escape(finding['kind'])} · {escape(_scope(finding['configs'], trim_count))}</div>
<h2>{escape(finding['title'])}</h2><p>{escape(finding['impact'])}</p>
<p class="names">{escape(short_names)}</p>
{('<p><strong>Next:</strong> ' + escape(finding['action']) + '</p>') if finding['action'] else ''}
<details><summary>Affected meshes, configs and evidence</summary>
{('<h3>Meshes</h3><ul class="columns">' + mesh_list + '</ul>') if mesh_list else ''}
<h3>Configs</h3><ul class="columns">{config_list}</ul>
{('<h3>Evidence</h3><ul>' + details + '</ul>') if details else ''}</details></article>''')
    links = " · ".join(_link(label, path) for label, path in [
        ("Plain text", text_path), ("Full structure evidence (JSON)", report_path), *context.get("links", [])])
    built_at = str(context.get("builtAt") or "")
    if built_at:
        try:
            built_at = datetime.fromisoformat(built_at).astimezone().strftime("%d %b %Y, %H:%M %Z")
        except ValueError:
            pass
    built = f"Built {escape(built_at)} · " if built_at else ""
    visual = len({e["mesh"] for e in concerns.get("visualOnly", [])})
    review_count = sum(f["level"] != "info" for f in findings)
    return f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BeamXP · {escape(vehicle)} build review</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f5f7;color:#1e293b;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1080px;margin:auto;padding:36px 24px 64px}}h1{{font-size:32px;margin:0 0 12px}}h2{{font-size:20px;margin:6px 0}}h3{{font-size:16px;margin-bottom:6px}}
p{{margin:8px 0}}.eyebrow,small,.meta{{color:#526175;font-size:13px}}.eyebrow{{font-weight:700;text-transform:uppercase;letter-spacing:.06em}}
.summary,.finding{{background:white;padding:22px 26px;border-radius:10px;margin:18px 0;border:1px solid #d9e0e7}}
.finding{{border-left:5px solid #b77912}}.finding.info{{border-left-color:#457384}}.finding.error{{border-left-color:#bd3232}}
.status{{font-size:23px;font-weight:650}}.checks{{list-style:none;padding:0}}.checks li{{display:flex;gap:16px;padding:8px 0;border-top:1px solid #e8edf2}}.checks strong{{min-width:90px}}
.checks .error{{color:#a52626}}.checks .review{{color:#875900}}.names,code{{overflow-wrap:anywhere}}.names{{color:#526175;font-size:14px}}
.filters{{display:flex;flex-wrap:wrap;gap:16px;align-items:end}}label{{flex:1;min-width:220px;font-size:14px;font-weight:600}}input,select{{display:block;width:100%;padding:10px;margin-top:6px;border:1px solid #bac5d0;border-radius:6px;font:inherit}}
details{{border-top:1px solid #e8edf2;margin-top:16px;padding-top:12px}}summary{{cursor:pointer;color:#155b87;font-weight:600}}li{{margin:4px 0;overflow-wrap:anywhere}}small{{display:block}}.columns{{columns:2;column-gap:36px}}.columns li{{break-inside:avoid}}a{{color:#155b87}}footer{{font-size:14px;margin-top:24px}}[hidden]{{display:none!important}}
@media(max-width:650px){{main{{padding:20px 12px}}.columns{{columns:1}}.checks li{{display:block}}.checks strong{{display:block}}}}
@media print{{body{{background:white}}.filters{{display:none}}.finding{{break-inside:avoid}}}}
</style><main><div class="eyebrow">BeamXP / Build review</div><h1>{escape(vehicle)}</h1>
<p class="meta">{built}{trim_count} configs checked · Symmetry tolerance {tolerance_mm:g} mm</p>
<section class="summary"><p class="status">{escape(status)}</p>
<p>{review_count} grouped structure findings to review. {visual} unique meshes have a visual-only outcome in at least one config.</p>
<p>Visual-only means the mesh was converted but this pass could not verify its physical correction. Counts overlap; they are not a success percentage.</p>
{('<ul class="checks">' + checks + '</ul>') if checks else ''}
<p class="meta">Export checks do not establish in-game handling, animation or deformation. Open a finding for its exact scope and evidence.</p></section>
<div class="filters"><label>Configuration<select id="config">{options}</select></label><label>Find mesh or finding<input id="search" type="search" placeholder="e.g. dashboard, battery, mount"></label></div>
<p id="shown" class="meta" aria-live="polite">{len(findings)} groups shown</p>
{''.join(cards)}<p id="empty" hidden>No findings match this filter.</p>
<footer>{links}<p class="meta">Exact mirror threshold: {EXACT_MIRROR_TOLERANCE * 1000:g} mm.</p></footer></main>
<script>
const config = document.getElementById('config'), search = document.getElementById('search');
function filter() {{
  let count = 0;
  document.querySelectorAll('.finding').forEach(card => {{
    const applies = !config.value || JSON.parse(card.dataset.configs).includes(config.value);
    card.hidden = !applies || !card.dataset.search.includes(search.value.trim().toLowerCase());
    if (!card.hidden) count++;
  }});
  document.getElementById('shown').textContent = count + ' groups shown';
  document.getElementById('empty').hidden = count !== 0;
}}
config.addEventListener('change', filter); search.addEventListener('input', filter);
</script></html>'''
