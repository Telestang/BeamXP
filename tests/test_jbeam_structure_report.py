from __future__ import annotations

from beamxp.core.constants import MODE_MIRROR, MODE_TRANSLATE
from beamxp.jbeam_structure_report import (
    format_structure_concerns,
    structure_concerns,
    write_structure_concerns,
)


def report():
    return {"configs": {
        "a": {"candidates": [
            # Rejected on a broad binding, fixed through its own group: not a concern.
            {"meshes": ["stalk"], "status": "visual-only", "reason": "Binding is shared with an unchanged or differently transformed mesh."},
            {"meshes": ["stalk", "column"], "status": "fixed", "reason": "Verified attachments."},
            {"meshes": ["exhaust_box"], "status": "visual-only", "reason": "Attachment has no unique equivalent node at its destination."},
            {"meshes": ["wiper"], "status": "existing", "reason": "Verified existing physical groups support the transformed mesh.",
             "sourceGroups": ["cab"], "targetGroups": ["cab"], "mirrorDeviations": {"c21ll": 0.028, "c21rr": 0.028}},
            {"meshes": ["fender"], "status": "existing", "reason": "Verified existing physical groups support the transformed mesh.",
             "sourceGroups": ["fenders"], "targetGroups": ["fenders"]},
        ], "meshModes": {"exhaust_box": MODE_MIRROR}},
        "b": {"candidates": [
            {"meshes": ["exhaust_box"], "status": "visual-only", "reason": "Attachment has no unique equivalent node at its destination."},
            {"meshes": ["dashboard"], "status": "visual-only", "reason": "Binding is shared with an unchanged or differently transformed mesh."},
        ], "meshModes": {"exhaust_box": MODE_MIRROR, "dashboard": MODE_TRANSLATE}},
    }}


def test_only_final_visual_outcomes_and_tolerance_uses_are_concerns():
    concerns = structure_concerns(report())
    assert concerns["visualOnly"] == [
        {"mesh": "exhaust_box", "transform": "Mirror", "reason": "Attachment has no unique equivalent node at its destination.",
         "configs": ["a", "b"]},
        {"mesh": "dashboard", "transform": "Move", "reason": "Binding is shared with an unchanged or differently transformed mesh.",
         "configs": ["b"]},
    ]
    [tolerant] = concerns["toleranceUsed"]
    assert tolerant["mesh"] == "wiper" and tolerant["configs"] == ["a"]


def test_the_text_names_trims_and_deviations(tmp_path):
    path = tmp_path / "structure_fixes.report.json"
    import json
    path.write_text(json.dumps(report()), encoding="utf-8")
    summary = write_structure_concerns(path, tmp_path / "project", vehicle="percheron", tolerance_mm=30)
    assert summary["visualOnly"] == 2 and summary["toleranceUsed"] == 1 and summary["trims"] == 2
    text = (tmp_path / "project" / "structure_fixes_concerns.txt").read_text(encoding="utf-8")
    assert "Applies to all 2 configs [C1]" in text
    assert text.index("Mirror: physical correction not applied") < text.index("exhaust_box") < text.index("Move: physical correction not applied") < text.index("dashboard")
    assert "Applies to 1 of 2 configs [C2]" in text
    assert "C2 - 1 of 2 configs\n  b" in text
    assert "c21ll: 28.0 mm from its mirror image" in text
    assert "stalk" not in text and "fender" not in text


def test_a_clean_run_says_so():
    text = format_structure_concerns({"visualOnly": [], "toleranceUsed": []}, vehicle="v", tolerance_mm=0, trim_count=1)
    assert "No concerns" in text


def test_assembly_refusal_exposes_the_conflicting_consumer():
    data = {"configs": {"trim": {"candidates": [{"meshes": ["differential"], "status": "visual-only",
        "reason": "Shared binding.", "assemblyAttempt": "Assembly changes vertex support for axle (0.010903 m)."}]}}}
    concerns = structure_concerns(data)
    text = format_structure_concerns(concerns, vehicle="v", tolerance_mm=0, trim_count=1)
    assert "Shared binding." in text
    assert "Connected assembly: Assembly changes vertex support for axle" in text


def test_a_refused_swap_reports_how_far_off_its_twin_is():
    reason = "Swap Mesh twin's physical groups are not a mirror image of this row's own."
    concerns = structure_concerns({"configs": {
        "a": {"candidates": [{"meshes": ["mirror_L"], "status": "visual-only", "reason": reason, "mirrorMiss": 0.146}]},
        "b": {"candidates": [{"meshes": ["mirror_L"], "status": "visual-only", "reason": reason, "mirrorMiss": 0.155}]},
    }})
    [entry] = concerns["visualOnly"]
    assert entry["mirrorMiss"] == 0.155
    text = format_structure_concerns(concerns, vehicle="v", tolerance_mm=50, trim_count=2)
    assert "Applies to all 2 configs" in text
    assert "mirror_L: closest mirror 155.0 mm off" in text


def test_a_report_without_transforms_still_lists_its_meshes():
    concerns = structure_concerns({"configs": {"a": {"candidates": [
        {"meshes": ["m"], "status": "visual-only", "reason": "r"}]}}})
    assert concerns["visualOnly"][0]["transform"] == "Other"


def test_distinct_failure_reasons_do_not_double_count_meshes(tmp_path):
    import json
    data = {'configs': {cfg: {'meshModes': {'m': MODE_MIRROR}, 'candidates': [
        {'meshes': ['m'], 'status': 'visual-only', 'reason': reason}]}
        for cfg, reason in [('a', 'first cause'), ('b', 'second cause')]}}
    path = tmp_path / 'report.json'
    path.write_text(json.dumps(data))
    summary = write_structure_concerns(path, tmp_path, vehicle='test', tolerance_mm=0)
    assert summary['visualOnly'] == 1
    text = (tmp_path / 'structure_fixes_concerns.txt').read_text()
    assert 'Mirror: physical correction not applied' in text
    assert 'first cause' in text and 'second cause' in text


def test_graph_errors_name_the_missing_nodes_once():
    data = {'configs': {'trim': {'candidates': [], 'graphErrors': [
        {'parts': ['roof'], 'missingNodes': ['rail_node']}]}}}
    concerns = structure_concerns(data)
    text = format_structure_concerns(concerns, vehicle='test', tolerance_mm=0, trim_count=1)
    assert 'Parts: roof' in text and 'Missing resolved nodes: rail_node' in text
    assert 'No concerns' not in text


def test_a_correction_onto_near_mirror_mounts_is_reported():
    attachments = {"anchors": [{"source": "c21ll", "target": "c21rr", "error": 0.0309},
                               {"source": "c11l", "target": "c11r", "error": 0.0}],
                   "mountingBeams": [{"ratio": 0.991}, {"ratio": 1.032}]}
    concerns = structure_concerns({"configs": {"a": {"candidates": [
        {"meshes": ["dashboard", "button"], "status": "fixed", "reason": "Verified.", "attachments": attachments}]}}})
    [entry] = concerns["remounted"]
    assert entry["anchors"] == {"c21ll -> c21rr": 0.0309}
    text = format_structure_concerns(concerns, vehicle="v", tolerance_mm=0, trim_count=1)
    assert "c21ll -> c21rr: 30.9 mm from its mirror image" in text
    assert "2 mount beam(s) re-lengthened to 0.991-1.032 of their rest length" in text


def test_a_rider_rebound_within_the_tolerance_is_reported():
    concerns = structure_concerns({"configs": {"a": {"candidates": [
        {"meshes": ["gauges_cluster"], "status": "rebound", "reason": "Rebound onto an existing group that moved with its art.",
         "sourceGroups": ["dashboard"], "targetGroups": ["column"], "supportChange": 0.0032}]}}})
    assert len(concerns["toleranceUsed"]) == 1
    text = format_structure_concerns(concerns, vehicle="v", tolerance_mm=50, trim_count=1)
    assert "gauges_cluster" in text and "rebound from dashboard to column" in text
    assert "Applies to all 1 configs" in text
    assert "Vertices sit up to 3.2 mm nearer or further from their nearest node than before" in " ".join(text.split())


def test_changed_mount_lengths_are_reported_with_exact_anchors():
    attachments = {"anchors": [{"source": "cab_l", "target": "cab_r", "error": 0.0}],
                   "movingAnchors": ["dashboard"], "mountingBeams": [{"ratio": 0.65}, {"ratio": 1.49}]}
    concerns = structure_concerns({"configs": {"manual": {"candidates": [
        {"meshes": ["shifter", "boot"], "status": "fixed", "attachments": attachments}]}}})
    [entry] = concerns["remounted"]
    assert entry["anchors"] == {} and entry["configs"] == ["manual"]
    text = format_structure_concerns(concerns, vehicle="v", tolerance_mm=0, trim_count=1)
    assert "Mount beams 35.0% shorter / 49.0% longer" in text
    assert "boot, shifter" in text
    assert "All 1 matched anchors are exact; the change is in mounting-beam geometry" in text
    assert "2 mount beam(s) re-lengthened to 0.650-1.490 of their rest length" in text
