"""2026-11-04: Human-readable views of recorded build evidence; no build decisions."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from textwrap import wrap

from beamxp.jbeam_structure_bindings import EXACT_MIRROR_TOLERANCE
from beamxp.jbeam_structure_tolerance import DEFAULT_TOLERANCE_PERCENT


def _reason(text: str) -> str:
    first, separator, attempt = text.partition(" Connected assembly: ")
    return first if separator and first == attempt else text


def _finding(kind, title, impact, action, configs, meshes=(), details=(), level="review"):
    return {"kind": kind, "title": title, "impact": impact, "action": action,
            "configs": sorted(set(configs)), "meshes": sorted(set(meshes)),
            "details": list(details), "level": level}


def _tolerance_label(tolerance_mm, tolerance_percent):
    if tolerance_percent is not None or tolerance_mm is None:
        value = DEFAULT_TOLERANCE_PERCENT if tolerance_percent is None else tolerance_percent
        return f"Structure tolerance: {value:g}% of original bound JBeam size"
    return f"Symmetry tolerance: {tolerance_mm:g} mm"


def _relative_support(detail):
    if "tolerancePercent" not in detail:
        return ""
    measured = detail.get("distanceChangePercent")
    percent = f"{measured:.2f}%" if measured is not None else "undefined percentage (zero span)"
    return (f"{percent} of the original {detail['structureSize'] * 1000:.1f} mm structure; "
            f"allowed {detail['tolerancePercent']:g}% ({detail['tolerance'] * 1000:.1f} mm)")


def structure_findings(concerns: dict) -> list[dict]:
    """Group identical evidence, retaining mesh/config membership and measurements."""
    findings = []
    for error in concerns.get("graphErrors", []):
        missing = error.get("missingNodes") or []
        details = ["Parts: " + ", ".join(error.get("parts", []))]
        if missing:
            details.append("Missing resolved nodes: " + ", ".join(missing))
        findings.append(_finding(
            "Graph errors", "Missing JBeam node references" if missing else "Could not read selected JBeam parts",
            "BeamXP could not verify the physical structure.",
            "Inspect the listed JBeam parts before relying on this configuration.", error["configs"],
            details=details, level="error"))

    grouped = defaultdict(list)
    for entry in concerns.get("visualOnly", []):
        grouped[(entry["transform"], _reason(entry["reason"]), tuple(entry["configs"]))].append(entry)
    for (mode, reason, configs), entries in grouped.items():
        details = ["Reason: " + reason]
        for entry in entries:
            mesh = entry["mesh"]
            minimum = entry.get("minimumTolerancePercent")
            if minimum is not None:
                details.append(f"{mesh}: Minimum tolerance for physical correction is {minimum:g}% "
                               "(verified to 0.01%).")
            if "mirrorMiss" in entry:
                details.append(f"{mesh}: closest mirror {entry['mirrorMiss'] * 1000:.1f} mm off")
            for detail in concerns.get("supportDetails", []):
                if ((detail["mesh"], detail["transform"], detail["reason"]) != (mesh, mode, entry["reason"])
                        or detail.get("minimumTolerancePercent") != minimum):
                    continue
                details.append(f"{mesh}: nearest-node support distance changes by up to "
                               f"{detail.get('matchedDistanceChange', detail['maxDistanceChange']) * 1000:.1f} mm; allowed "
                               f"{detail['tolerance'] * 1000:g} mm ({detail['vertices']} vertices checked)")
                if relative := _relative_support(detail):
                    details.append(f"{mesh}: {relative}")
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
        key = json.dumps([entry["anchors"], entry.get("anchorCount"), entry["beamRatios"],
                          entry.get("reviewedMounts")], sort_keys=True)
        grouped_mounts[key].append(entry)
    for entries in grouped_mounts.values():
        first = entries[0]
        details = [f"{pair}: {distance * 1000:.1f} mm from its mirror image"
                   for pair, distance in sorted(first["anchors"].items(), key=lambda item: -item[1])]
        if not first["anchors"] and first.get("anchorCount") and not first.get("reviewedMounts"):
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
        if first.get("reviewedMounts"):
            title = "Physical correction applied with a tolerance-matched mount"
            for mount in first["reviewedMounts"]:
                details.append(f"Check {mount['source']} ({mount['sourcePart']}) → "
                               f"{mount['target']} ({mount['targetPart']}) under load in game. "
                               f"Position difference {1000 * mount['error']:.2f} mm, "
                               f"{mount['matchedNeighbours']} matching connections.")
                if mount['sourceWeight'] != mount['targetWeight']:
                    details.append(f"Source mount weighs {mount['sourceWeight']:g} kg. "
                                   f"Destination retains its authored {mount['targetWeight']:g} kg "
                                   f"({mount['weightDifferencePercent']:.2f}% difference, "
                                   f"{mount['tolerancePercent']:g}% allowed).")
        for entry in entries:
            if entry.get('retainedAnchors'):
                details.append('Original fixed mounts retained: ' + ', '.join(entry['retainedAnchors']) + '.')
            if len(entries) > 1:
                details.append("Mesh membership: " + ", ".join(entry["meshes"]) + " | Configs: " + ", ".join(entry["configs"]))
            improvement = entry.get("passiveRemountImprovement")
            if improvement:
                details.append(f"{improvement['changedBeams']} passive beam(s) use individual supports; "
                               "length, linear spring and damping estimates improved (not an in-game physics test).")
        findings.append(_finding(
            "Changed mounts", title,
            ("BeamXP applied the physical correction using the opposite-side mount."
             if first.get("reviewedMounts") else "The physical correction was applied with changed mounting geometry."),
            "Check movement, stiffness and deformation in game.",
            [c for e in entries for c in e["configs"]], [m for e in entries for m in e["meshes"]], dict.fromkeys(details)))

    for entry in concerns.get("toleranceUsed", []):
        details = []
        local = entry.get("localSupport", {})
        if "matchedDistanceChange" in local:
            details.append(f"Across {local['vertices']} matched vertices, nearest-node distance changed by up to "
                           f"{local['matchedDistanceChange'] * 1000:.1f} mm. The translated surface sits "
                           f"{local['surfaceOffset'] * 1000:.1f} mm from its reflected position.")
        elif "supportChange" in entry:
            placement = (f"rebound from {', '.join(entry['groups'])} to {', '.join(entry['targetGroups'])}"
                         if entry["status"] == "rebound" else f"{entry['status']} on {', '.join(entry['groups'])}")
            details += [placement, (f"Vertices sit up to {entry['supportChange'] * 1000:.1f} mm nearer or further "
                                    "from their nearest node than before.")]
        else:
            details.append(f"{entry['status']} on {', '.join(entry['groups'])}")
            details.extend(f"{node}: {distance * 1000:.1f} mm from its mirror image"
                           for node, distance in sorted(entry["deviations"].items(), key=lambda item: -item[1]))
        if local and "matchedDistanceChange" not in local:
            details.append(f"Worst local nearest-node distance change: {local['maxDistanceChange'] * 1000:.3f} mm "
                           f"({local['vertices']} vertices checked); complete-group asymmetry remains recorded.")
        if local and (relative := _relative_support(local)):
            details.append(relative)
        if braces := entry.get("retainedBraceCount"):
            noun = "brace" if braces == 1 else "braces"
            details.append(f"The shared beams provide rigid support on both sides. One side retains "
                           f"{braces} additional stock {noun}.")
        findings.append(_finding(
            "Tolerance findings", "Physical support accepted with measured differences",
            "The physical check accepted this mesh with the differences listed below.",
            "Inspect the fit in game. These distances measure node support or symmetry, not a guaranteed visible gap.",
            entry["configs"], [entry["mesh"]], details))

    prop_groups = defaultdict(list)
    for entry in concerns.get('visualSupported', []):
        from beamxp.jbeam_visual_support import description

        stage = 'proposed' if entry['basis'] == 'proposed' else 'final'
        details = [f"Original / {stage} nearest-node reach: {row['sourceReach'] * 1000:.1f} / "
                   f"{row['supportReach'] * 1000:.1f} mm; three-node reach: "
                   f"{row['sourceThirdReach'] * 1000:.1f} / {row['supportThirdReach'] * 1000:.1f} mm "
                   f"({row['vertices']} vertices checked)." for row in entry['instances']]
        findings.append(_finding('Visual support', 'Flexbody visual support acceptable', description(entry), '',
                                 entry['configs'], [entry['mesh']], [description(entry), *details], level='info'))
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


def structure_mesh_sections(concerns: dict) -> list[dict]:
    """2026-11-15: Keep every mesh's outcomes together without crossing config scopes."""
    sections = {}
    for kind in ('visualOnly', 'remounted', 'toleranceUsed', 'propsPreserved', 'visualSupported'):
        for entry in concerns.get(kind, []):
            for mesh in entry.get('meshes', [entry.get('mesh')]):
                if not mesh:
                    continue
                subset = {kind: [{**entry, 'meshes': [mesh]}]}
                if kind == 'visualOnly':
                    subset['supportDetails'] = [d for d in concerns.get('supportDetails', []) if d['mesh'] == mesh]
                [finding] = structure_findings(subset)
                section = sections.setdefault(mesh, {'mesh': mesh, 'configs': set(), 'unverifiedConfigs': set(), 'findings': []})
                section['configs'].update(finding['configs'])
                if kind == 'visualOnly':
                    section['unverifiedConfigs'].update(finding['configs'])
                # 2026-11-15: Only identical evidence can share a config list.
                # A grouped assembly may contain different meshes in each trim.
                same = next((f for f in section['findings']
                             if all(f[key] == finding[key] for key in ('kind', 'title', 'impact', 'action', 'details', 'level'))), None)
                if same is None:
                    section['findings'].append(finding)
                else:
                    same['configs'] = sorted(set(same['configs']) | set(finding['configs']))
    for section in sections.values():
        section['configs'] = sorted(section['configs'])
        section['unverifiedConfigs'] = sorted(section['unverifiedConfigs'])
    return sorted(sections.values(), key=lambda s: (not s['unverifiedConfigs'], s['mesh'].casefold()))


def _mesh_title(finding):
    # 2026-11-15: A support check may fail even after its assembly was moved.
    return finding['title'].replace('physical correction not applied', 'physical correction unverified')


def _mesh_details(finding, mesh):
    return [detail.removeprefix(mesh + ': ') for detail in finding['details']]


def _config_names(configs, labels=None):
    labels = labels or {}
    return ', '.join(f'{labels[c]} ({c})' if labels.get(c, c) != c else c for c in configs)


def review_status(concerns: dict, trim_count: int, context: dict) -> str:
    if any(level == "error" for _, _, level in context.get("checks", [])):
        return "Build output contains reported errors"
    return structure_status(concerns, trim_count)


def _scope(configs, total):
    return f"all {total} configs" if total and len(configs) == total else f"{len(configs)} of {total} configs"


def visual_only_counts(concerns, configs=()):
    by_config = {config: set() for config in configs}
    meshes = set()
    for entry in concerns.get('visualOnly', ()):
        meshes.add(entry['mesh'])
        for config in entry['configs']:
            by_config.setdefault(config, set()).add(entry['mesh'])
    return len(meshes), {config: len(names) for config, names in sorted(by_config.items())}


def format_structure_text(concerns: dict, *, vehicle: str, tolerance_mm: float | None = None, tolerance_percent: float | None = None, trim_count: int, counts=None) -> str:
    sections = structure_mesh_sections(concerns)
    errors = structure_findings({'graphErrors': concerns.get('graphErrors', [])})
    unresolved, by_config = counts or visual_only_counts(concerns)
    lines = [f"BeamXP structure review - {vehicle}", structure_status(concerns, trim_count),
             f"Report written {datetime.now(UTC).astimezone():%Y-%m-%d %H:%M}",
             f"Coverage: {trim_count} configs. {_tolerance_label(tolerance_mm, tolerance_percent)}.",
             f"Exact mirror threshold: {EXACT_MIRROR_TOLERANCE * 1000:g} mm.",
             "These are export checks, not an in-game physics test.",
             f"Distinct visual-only meshes across the build · {unresolved}", ""]
    if unresolved and trim_count > 1:
        groups = defaultdict(list)
        for config, count in by_config.items():
            groups[count].append(config)
        lines += ["Visual-only meshes by configuration",
                  *(f"  {count} — {', '.join(groups[count])}" for count in sorted(groups)), ""]
    for finding in errors:
        lines += ['[ERROR] ' + finding['title'], 'Configs: ' + _config_names(finding['configs']),
                  *finding['details'], 'Next: ' + finding['action'], '']
    accepted_heading = False
    for number, section in enumerate(sections, 1):
        if not section['unverifiedConfigs'] and not accepted_heading:
            lines += ['ACCEPTED CORRECTIONS AND VISUAL SUPPORT', 'Recorded for reference; these are not visual-only failures.', '']
            accepted_heading = True
        lines += [f"{number}. {section['mesh']}", '-' * 60]
        for finding in section['findings']:
            lines += ['   ' + _mesh_title(finding),
                      *wrap('Configs: ' + _config_names(finding['configs']), 100, initial_indent='   ', subsequent_indent='     ')]
            for detail in _mesh_details(finding, section['mesh']) or [finding['impact']]:
                lines += wrap(detail, 100, initial_indent='   ', subsequent_indent='     ')
        lines.append('')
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


def format_structure_html(concerns: dict, *, vehicle: str, tolerance_mm: float | None = None, tolerance_percent: float | None = None, trim_count: int,
                          context: dict, report_path: Path, text_path: Path, counts=None) -> str:
    sections = structure_mesh_sections(concerns)
    errors = structure_findings({'graphErrors': concerns.get('graphErrors', [])})
    status = review_status(concerns, trim_count, context)
    labels = context.get("labels", {})
    visual, by_config = counts or visual_only_counts(concerns)
    configs = sorted(set(by_config) | {c for section in sections for c in section['configs']}
                     | {c for finding in errors for c in finding['configs']} | set(labels))
    options = '<option value="">All configs</option>' + "".join(
        f'<option value="{escape(c, quote=True)}" data-visual="{by_config.get(c, 0)}">{escape(_config_names([c], labels))}</option>' for c in configs)
    graph_errors = len(concerns.get("graphErrors", []))
    checks_data = list(context.get("checks", []))
    if trim_count:
        checks_data.insert(1 if checks_data else 0, (
            "JBeam", f"{graph_errors} graph errors recorded across {trim_count} configs.", "error" if graph_errors else "info"))
    checks = "".join(f'<li class="{level}"><strong>{escape(name)}</strong><span>{escape(message)}</span></li>'
                     for name, message, level in checks_data)
    checks_open = ' open' if any(level in {'error', 'review'} for _, _, level in checks_data) else ''
    alerts = []
    for finding in errors:
        details = ''.join(f'<li>{escape(detail)}</li>' for detail in finding['details'])
        alerts.append(f'''<aside class="finding error graph-error" data-configs="{escape(json.dumps(finding['configs']), quote=True)}">
<h2>{escape(finding['title'])}</h2><p>Configs: {escape(_config_names(finding['configs'], labels))}</p>
<ul>{details}</ul><p>{escape(finding['action'])}</p></aside>''')
    cards = []
    for section in sections:
        evidence = []
        for finding in section['findings']:
            title = _mesh_title(finding)
            details = _mesh_details(finding, section['mesh']) or [finding['impact']]
            config_names = _config_names(finding['configs'], labels)
            search = ' '.join([title, finding['kind'], config_names, *details]).lower()
            evidence.append(f'''<div class="mesh-evidence" data-configs="{escape(json.dumps(finding['configs']), quote=True)}" data-search="{escape(search, quote=True)}">
<h3>{escape(title)}</h3><p class="config-names">Configs: {escape(config_names)}</p>
<ul>{''.join(f'<li>{escape(detail)}</li>' for detail in details)}</ul></div>''')
        level = 'review' if section['unverifiedConfigs'] else 'info'
        cards.append(f'''<article class="finding mesh-section {level}" data-mesh="{escape(section['mesh'].lower(), quote=True)}" data-configs="{escape(json.dumps(section['configs']), quote=True)}" data-unverified="{escape(json.dumps(section['unverifiedConfigs']), quote=True)}"{'' if section['unverifiedConfigs'] else ' hidden'}>
<h2><code>{escape(section['mesh'])}</code></h2>
{''.join(evidence)}</article>''')
    built_at = str(context.get("builtAt") or "")
    if built_at:
        try:
            built_at = datetime.fromisoformat(built_at).astimezone().strftime("%d %b %Y, %H:%M %Z")
        except ValueError:
            pass
    built = f"Built {escape(built_at)} · " if built_at else ""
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
.checks .error{{color:#a52626}}.checks .review{{color:#875900}}code{{overflow-wrap:anywhere}}
.mesh-evidence + .mesh-evidence{{border-top:1px solid #e8edf2;margin-top:16px;padding-top:6px}}.mesh-evidence ul{{padding-left:22px;margin:10px 0}}.config-names{{color:#526175;font-size:14px}}
.filters{{display:flex;flex-wrap:wrap;gap:16px;align-items:end}}label{{flex:1;min-width:220px;font-size:14px;font-weight:600}}input,select{{display:block;width:100%;padding:10px;margin-top:6px;border:1px solid #bac5d0;border-radius:6px;font:inherit}}
details{{border-top:1px solid #e8edf2;margin-top:16px;padding-top:12px}}summary{{cursor:pointer;color:#155b87;font-weight:600}}li{{margin:4px 0;overflow-wrap:anywhere}}small{{display:block}}.columns{{columns:2;column-gap:36px}}.columns li{{break-inside:avoid}}a{{color:#155b87}}footer{{font-size:14px;margin-top:24px}}[hidden]{{display:none!important}}
@media(max-width:650px){{main{{padding:20px 12px}}.columns{{columns:1}}.checks li{{display:block}}.checks strong{{display:block}}}}
@media print{{body{{background:white}}.filters{{display:none}}.finding{{break-inside:avoid}}}}
</style><main><div class="eyebrow">BeamXP / Build review</div><h1>{escape(vehicle)}</h1>
<p class="meta">{built}{trim_count} configs checked · {_tolerance_label(tolerance_mm, tolerance_percent)}</p>
<section class="summary"><p class="status">{escape(status)}</p>
<p>Distinct visual-only meshes across the build · {visual}</p><p id="config-count" hidden></p>
{('<details' + checks_open + '><summary>Build checks</summary><ul class="checks">' + checks + '</ul></details>') if checks else ''}</section>
<div class="filters"><label>Show<select id="outcome"><option value="unverified">Unverified physical corrections</option><option value="all">All recorded meshes ({len(sections)})</option></select></label><label>Configuration<select id="config">{options}</select></label><label>Find mesh or evidence<input id="search" type="search" placeholder="e.g. dashboard, battery, mount"></label></div>
{''.join(alerts)}<p id="shown" class="meta" aria-live="polite">{visual} meshes shown</p>
{''.join(cards)}<p id="empty"{ ' hidden' if visual else ''}>No meshes with unverified physical corrections match this filter.</p>
<footer><p class="meta">Exact mirror threshold: {EXACT_MIRROR_TOLERANCE * 1000:g} mm. These are export checks, not an in-game physics test.</p></footer></main>
<script>
const config = document.getElementById('config'), search = document.getElementById('search'), outcome = document.getElementById('outcome');
function filter() {{
  let count = 0, query = search.value.trim().toLowerCase();
  const configCount = document.getElementById('config-count');
  configCount.hidden = !config.value;
  if (config.value) configCount.textContent = 'Visual-only meshes in ' + config.value + ' · ' + config.selectedOptions[0].dataset.visual;
  const applies = element => !config.value || JSON.parse(element.dataset.configs).includes(config.value);
  document.querySelectorAll('.graph-error').forEach(alert => {{ alert.hidden = !applies(alert); }});
  document.querySelectorAll('.mesh-section').forEach(card => {{
    const unverified = JSON.parse(card.dataset.unverified);
    let match = card.dataset.mesh.includes(query);
    card.querySelectorAll('.mesh-evidence').forEach(item => {{
      item.hidden = !applies(item);
      if (!item.hidden && item.dataset.search.includes(query)) match = true;
    }});
    const inScope = outcome.value === 'all' || (config.value ? unverified.includes(config.value) : unverified.length > 0);
    card.hidden = !inScope || !applies(card) || !match;
    if (!card.hidden) count++;
  }});
  document.getElementById('shown').textContent = count + (count === 1 ? ' mesh shown' : ' meshes shown');
  document.getElementById('empty').textContent = outcome.value === 'all' ? 'No recorded meshes match this filter.' : 'No meshes with unverified physical corrections match this filter.';
  document.getElementById('empty').hidden = count !== 0;
}}
config.addEventListener('change', filter); search.addEventListener('input', filter); outcome.addEventListener('change', filter);
</script></html>'''
