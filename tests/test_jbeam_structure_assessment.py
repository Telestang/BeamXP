"""2026-10-29: Reporting evidence cannot bypass physical or animation checks."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_jbeam_structure_visuals import POSITIONS, PROP_HEADER

from beamxp import hand_drive_core as core
from beamxp.jbeam_structure_assessment import assess_support
from beamxp.jbeam_structure_report import (
    format_structure_concerns,
    structure_concerns,
    structure_summary_text,
)
from beamxp.jbeam_structures import SHARED_BINDING_REASON, StructurePlan, StructureRow


def nodes_for(points):
    return {name: SimpleNamespace(position=point, groups=("body",)) for name, point in points.items()}


@pytest.mark.parametrize("problem", [None, "special", "degenerate", "consumer", "flexbody"])
def test_only_verified_prop_frames_leave_the_physical_fallback_list(problem):
    values = ["steering", "lever", "a", "b", "c", {"x": 0, "y": 0, "z": 0},
              {"x": 0, "y": 0, "z": 1}, {"x": 0, "y": 0, "z": 0}, -1, 1, 0, 1]
    effective = dict(zip(PROP_HEADER, values))
    if problem == "special":
        effective["baseTranslationGlobalElastic"] = {"x": 1}
    row = StructureRow("part", "props", 1, PROP_HEADER, values, effective, ("a", "b", "c"), effective)
    reason = "Unsupported node consumer: unknown." if problem == "consumer" else SHARED_BINDING_REASON
    plan = StructurePlan(decisions=[{"meshes": ["lever"], "status": "visual-only", "reason": reason}])
    if problem == "degenerate":
        plan.positions = dict.fromkeys(POSITIONS, (0, 0, 0))
    rows = [row]
    if problem == "flexbody":
        rows.append(StructureRow("part", "flexbodies", 1, ["mesh", "[group]:"], ["lever", ["body"]],
                                 {"mesh": "lever", "[group]:": ["body"]}, (), {}))
    assess_support(core, nodes_for(POSITIONS), rows, plan, lambda _: (1, -.7), set(), lambda _: None, .05)
    assert plan.decisions[0]["status"] == ("prop-visual" if problem is None else "visual-only")
    concerns = structure_concerns({"configs": {"trim": {"candidates": plan.decisions}}})
    assert len(concerns["propsPreserved"]) == (1 if problem is None else 0)
    assert len(concerns["visualOnly"]) == (0 if problem is None else 1)


@pytest.mark.parametrize("supported", [True, False])
def test_local_vertex_evidence_preserves_global_deviations_and_failed_support(supported):
    nodes = nodes_for({"a": (1., 0, 0), "b": (-1., 0, 0), "rear_a": (.5, 10, 0), "rear_b": (-.4, 10, 0)})
    row = StructureRow("part", "flexbodies", 1, ["mesh", "[group]:"], ["panel", ["body"]],
                       {"mesh": "panel", "[group]:": ["body"]}, (), {})
    decision = {"meshes": ["panel"], "status": "existing" if supported else "visual-only", "reason": SHARED_BINDING_REASON}
    if supported:
        decision.update(mirrorDeviations={"rear_a": .1}, sourceGroups=["body"], targetGroups=["body"])
    plan = StructurePlan(decisions=[decision])
    assess_support(core, nodes, [row], plan, lambda _: (-1, 0) if supported else (1, -.6), set(),
                   lambda _: np.array([[1., 0, 0]]), .05)
    assert plan.positions == {} and plan.edits == {}
    assert decision["meshSupport"]["panel"]["maxDistanceChange"] == (0 if supported else .6)
    concerns = structure_concerns({"configs": {"trim": {"candidates": plan.decisions}}})
    text = format_structure_concerns(concerns, vehicle="example", tolerance_mm=50, trim_count=1)
    if supported:
        assert decision["mirrorDeviations"] == {"rear_a": .1}
        assert len(concerns["toleranceUsed"]) == 1
        assert "100.0 mm from its mirror image" in text
        assert "local nearest-node distance change: 0.000 mm" in text
    else:
        assert len(concerns["visualOnly"]) == 1
        assert "600.0 mm; allowed 50 mm" in text


def test_summary_distinguishes_props_and_beam_length_changes():
    summary = structure_summary_text({"visualOnly": 1, "toleranceUsed": 6, "remounted": 1, "propsPreserved": 7})
    assert "1 mesh was converted visually" in summary
    assert "physical correction could not be verified" in summary
    assert "attachment positions or mount-beam lengths" in summary
    assert "near-mirror mounts" not in summary
    assert "7 animated props retain verified reference frames" in summary


def test_local_measurements_do_not_duplicate_one_physical_warning_across_trims():
    configs = {}
    for config, distance in (("a", .001), ("b", .002)):
        configs[config] = {"candidates": [{
            "meshes": ["panel"], "status": "existing", "mirrorDeviations": {"rear": .03},
            "meshSupport": {"panel": {"maxDistanceChange": distance, "vertices": 20}},
        }]}
    [finding] = structure_concerns({"configs": configs})["toleranceUsed"]
    assert finding["configs"] == ["a", "b"]
    assert finding["localSupport"]["maxDistanceChange"] == .002
