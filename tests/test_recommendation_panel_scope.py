"""2026-11-05: Panel seeds need a consistent host pose in every fitted trim."""

from beamxp.hand_drive_ui.recommendation_assemblies import (
    AssemblyDeclaration,
    AssemblyEvidence,
    ControlPanel,
)
from beamxp.hand_drive_ui.recommendation_placement import seed_control_panels


def evidence(*, split_panels=False, wrong_parent=False):
    panel = AssemblyDeclaration("panel", "controls", "flexbodies", 0, groups=("dash",), configs=frozenset({"one", "two"}))
    panels = tuple(ControlPanel("controls", frozenset({"panel"}), ("dash",), frozenset({"common:toggle_headlights"}), configs)
                   for configs in ((frozenset({"one"}), frozenset({"two"})) if split_panels else (frozenset({"one", "two"}),)))
    return AssemblyEvidence(
        declarations_by_mesh={
            "panel": (panel,),
            "fascia_one": (AssemblyDeclaration("fascia_one", "parent_one", "flexbodies", 0, groups=("dash",), configs=frozenset({"one"})),),
            "fascia_two": (AssemblyDeclaration("fascia_two", "other" if wrong_parent else "parent_two", "flexbodies", 0,
                                               groups=("dash",), configs=frozenset({"two"})),),
        },
        meshes_by_part={"parent_one": frozenset({"fascia_one"}), "parent_two": frozenset({"fascia_two"})},
        parents_by_config={("one", "controls"): frozenset({"parent_one"}), ("two", "controls"): frozenset({"parent_two"})},
        control_panels=panels,
    )


def rows(second="mirror", **extras):
    return [{"kind": "single", "object_id": "fascia_one", "mode": "mirror", **extras},
            {"kind": "single", "object_id": "fascia_two", "mode": second, **extras}]


def test_one_reflecting_trim_does_not_seed_a_shared_panel_globally():
    recommendations = rows(second="skip")
    seed_control_panels(None, {"panel"}, recommendations, evidence())
    assert len(recommendations) == 2


def test_panel_preserves_unanimous_parent_xyz_correction():
    recommendations = rows(offset=.1, offsetY=-.04, offsetZ=.02)
    seed_control_panels(None, {"panel"}, recommendations, evidence())
    panel = recommendations[-1]
    assert panel["object_id"] == "panel"
    assert [panel[field] for field in ("offset", "offsetY", "offsetZ")] == [.1, -.04, .02]


def test_conflicting_parent_offsets_do_not_seed_a_global_pose():
    recommendations = rows(offset=.1)
    recommendations[1]["offsetY"] = .2
    seed_control_panels(None, {"panel"}, recommendations, evidence())
    assert len(recommendations) == 2


def test_split_action_records_must_collect_complete_panel_configuration_coverage():
    recommendations = rows()
    seed_control_panels(None, {"panel"}, recommendations, evidence(split_panels=True))
    assert [row["object_id"] for row in recommendations].count("panel") == 1


def test_parent_part_and_declared_configuration_must_both_match():
    recommendations = rows()
    seed_control_panels(None, {"panel"}, recommendations, evidence(wrong_parent=True))
    assert len(recommendations) == 2


def test_default_and_explicit_zero_offsets_agree_without_losing_zero_x():
    recommendations = rows(offsetY=.1)
    recommendations[1]["offset"] = 0
    seed_control_panels(None, {"panel"}, recommendations, evidence())
    assert recommendations[-1]["offset"] == 0
    assert recommendations[-1]["offsetY"] == .1
