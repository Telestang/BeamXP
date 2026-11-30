from __future__ import annotations

import json

from beamxp.build_report import (
    build_context,
    format_structure_html,
    format_structure_text,
    structure_findings,
    structure_mesh_sections,
    structure_status,
)
from beamxp.jbeam_structure_report import write_structure_concerns


def visual(mesh, configs, reason="No matching mount."):
    return {"mesh": mesh, "transform": "Mirror", "reason": reason, "configs": configs}


def test_grouping_keeps_different_config_scopes_and_reasons_separate():
    concerns = {"visualOnly": [visual("dash", ["a", "b"]), visual("buttons", ["a", "b"]),
                               visual("stalk", ["a"]), visual("dash", ["c"], "Shared binding.")]}
    groups = structure_findings(concerns)
    assert len(groups) == 3
    assert groups[0]["meshes"] == ["buttons", "dash"] and groups[0]["configs"] == ["a", "b"]
    assert groups[1]["configs"] == ["a"] and groups[2]["configs"] == ["c"]


def test_duplicate_assembly_reason_is_displayed_once_but_different_reason_survives():
    concerns = {"visualOnly": [visual("a", ["x"], "No matching mount. Connected assembly: No matching mount."),
                               visual("b", ["x"], "No matching mount. Connected assembly: Conflicting axle.")]}
    groups = structure_findings(concerns)
    assert groups[0]["details"] == ["Reason: No matching mount."]
    assert "Conflicting axle." in groups[1]["details"][0]


def test_remount_groups_preserve_mesh_membership_when_configs_differ():
    mounts = [{"meshes": meshes, "configs": [cfg], "anchors": {}, "anchorCount": 6,
               "beamRatios": [.534, 1.734]} for cfg, meshes in [("auto", ["console", "shifter"]), ("manual", ["console"])]]
    [group] = structure_findings({"remounted": mounts})
    assert group["title"] == "Mount beams 46.6% shorter / 73.4% longer"
    assert group["configs"] == ["auto", "manual"]
    assert "Mesh membership: console, shifter | Configs: auto" in group["details"]
    assert "Mesh membership: console | Configs: manual" in group["details"]


def test_html_escapes_names_evidence_and_filter_values(tmp_path):
    mesh, config = '<img src=x onerror="alert(1)">', 'a"<b'
    concerns = {"visualOnly": [visual(mesh, [config])]}
    html = format_structure_html(concerns, vehicle="<truck>", tolerance_mm=50, trim_count=1,
                                 context={"labels": {config: "Friendly name"}},
                                 report_path=tmp_path/'report.json', text_path=tmp_path/'report.txt')
    assert "<img src=x" not in html and "&lt;img src=x" in html
    assert "<truck>" not in html and "&lt;truck&gt;" in html
    assert "Friendly name" in html and 'id="config"' in html and 'id="search"' in html
    assert 'data-configs="[&quot;a\\&quot;&lt;b&quot;]"' in html
    assert '<a href=' not in html


def test_empty_check_coverage_is_not_presented_as_success():
    assert structure_status({}, 0) == "No structure checks recorded"
    assert "No concerns" not in format_structure_text({}, vehicle="test", tolerance_mm=50, trim_count=0)


def test_graph_errors_come_first_and_do_not_allow_a_clean_headline():
    concerns = {"graphErrors": [{"parts": ["cab"], "missingNodes": ["n1"], "configs": ["a"]}],
                "visualOnly": [visual("dash", ["a"])]}
    assert structure_findings(concerns)[0]["level"] == "error"
    assert structure_status(concerns, 1) == "JBeam errors need attention"


def test_configs_are_in_each_mesh_section_without_a_separate_legend():
    concerns = {"visualOnly": [visual("dash", ["a", "b"]), visual("battery", ["a", "b"], "Shared binding.")]}
    text = format_structure_text(concerns, vehicle="test", tolerance_mm=50, trim_count=2)
    assert 'CONFIG GROUPS' not in text and '[C1]' not in text
    assert '1. battery\n' in text and '2. dash\n' in text
    assert text.count('Configs: a, b') == 2


def test_one_mesh_section_keeps_failure_reasons_and_accepted_outcomes_in_their_configs():
    concerns = {'visualOnly': [visual('dash', ['auto'], 'Missing mount.'),
                                visual('dash', ['manual'], 'Shared binding.')],
                'remounted': [{'meshes': ['dash', 'shifter'], 'configs': ['sport'], 'anchors': {}, 'beamRatios': [1.2]}],
                'propsPreserved': [{'mesh': 'dash', 'configs': ['race']}]}
    sections = structure_mesh_sections(concerns)
    assert [s['mesh'] for s in sections] == ['dash', 'shifter']
    dash, shifter = sections
    assert dash['unverifiedConfigs'] == ['auto', 'manual']
    assert [(f['kind'], f['configs']) for f in dash['findings']] == [
        ('Visual only', ['auto']), ('Visual only', ['manual']), ('Changed mounts', ['sport']), ('Verified animation', ['race'])]
    assert dash['findings'][0]['details'] == ['Reason: Missing mount.']
    assert dash['findings'][1]['details'] == ['Reason: Shared binding.']
    assert shifter['configs'] == ['sport'] and not shifter['unverifiedConfigs']
    text = format_structure_text(concerns, vehicle='test', trim_count=4)
    assert text.count('1. dash\n') == 1
    assert text.index('Missing mount.') < text.index('Shared binding.') < text.index('2. shifter\n')


def test_mesh_sections_do_not_spread_assembly_membership_between_configs():
    mounts = [{'meshes': meshes, 'configs': [cfg], 'anchors': {}, 'beamRatios': [1.2]}
              for cfg, meshes in [('auto', ['console', 'shifter']), ('manual', ['console'])]]
    console, shifter = structure_mesh_sections({'remounted': mounts})
    assert console['mesh'] == 'console' and console['findings'][0]['configs'] == ['auto', 'manual']
    assert shifter['mesh'] == 'shifter' and shifter['findings'][0]['configs'] == ['auto']


def test_writer_uses_exported_build_snapshot_and_produces_both_formats(tmp_path):
    vehicle = tmp_path / "unpacked_output/vehicles/test"
    report = vehicle / "jbeam/structure_fixes.report.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({"configs": {"a": {"candidates": []}}}))
    snapshot = tmp_path / "unpacked_output/handedness_conversion/conversion.json"
    snapshot.parent.mkdir()
    snapshot.write_text(json.dumps({"builtAt": "2026-11-04T19:52:32+00:00", "build": {
        "generatedConfigs": ["a_rhd"], "outputs": [{"source": "a", "output": "a_rhd", "kind": "converted"}],
        "propOriginRepairs": {"splitter_switch": [.3, -2.4, 2.1]},
        "textureCorrection": {"enabled": True, "requestedMeshes": ["dash"], "failures": ["failed job"]}}}))
    (vehicle / "info_a_rhd.json").write_text(json.dumps({"Configuration": "Friendly trim"}))
    (tmp_path / "conversion.json").write_text("not valid JSON: unsaved edits are irrelevant")
    summary = write_structure_concerns(report, tmp_path, vehicle="test", tolerance_mm=50)
    assert summary["findingGroups"] == 0
    html = (tmp_path / "build_review.html").read_text(encoding="utf-8")
    assert "04 Nov 2026" in html and "Friendly trim" in html
    assert "1 missing-target or failure records" in html
    assert "Rebased to declared JBeam pivots" not in html
    assert "Prop origins" not in html
    assert summary["status"] == "Build output contains reported errors"
    assert (tmp_path / "structure_fixes_concerns.txt").is_file()
    assert summary["htmlPath"] == str(tmp_path / "build_review.html")
    assert build_context(tmp_path / "older_report.json", tmp_path, {"a"}) == {}
    assert build_context(report, tmp_path, {"different"}) == {}
