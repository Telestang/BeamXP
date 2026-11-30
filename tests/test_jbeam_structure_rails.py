"""2026-10-24: Rigid rail mechanisms preserve travel and reject partial ownership."""

import copy
import math
from collections import Counter

import pytest
from test_jbeam_structures import planned, reasons, rewritten, window_net

from beamxp import hand_drive_core as core
from scripts.check_jbeam_structures import rail_constraint_snapshots


def rail_net(*, table=False, looped=False):
    documents = window_net()
    rail = {"links:": ["n1", "n2", "n4", "n1"] if looped else ["n1", "n2"],
            "broken:": ["n2"], "looped": looped, "capped": True}
    documents["net"]["rails2" if table else "rails"] = (
        [["id", "links:"], ["guide", rail.pop("links:"), rail]] if table else {"guide": rail})
    documents["net"]["slidenodes"] = [
        ["id:", "railName", "attached", "fixToRail", "tolerance", "spring", "strength", "capStrength"],
        ["n3", "guide", True, True, 0.03, 12000, 500, 250],
    ]
    return documents


@pytest.mark.parametrize("table", [False, True])
@pytest.mark.parametrize("looped", [False, True])
@pytest.mark.parametrize("mode,magnitude", [(core.MODE_MIRROR, 0), (core.MODE_TRANSLATE, 2)])
def test_complete_rail_preserves_authored_links_settings_and_slider_travel(table, looped, mode, magnitude):
    documents = rail_net(table=table, looped=looped)
    original = copy.deepcopy(documents)
    plan, context = planned(documents, modes={"net_mesh": mode}, magnitudes={"net_mesh": magnitude})
    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}
    result = rewritten(plan, context)
    for section in ("rails2" if table else "rails", "slidenodes"):
        assert result[section] == original["net"][section]
    fixed = next(d for d in plan.decisions if d["status"] == "fixed")
    assert fixed["attachments"]["rails"][0]["sliders"] == ["n3"]
    before = plan.before_positions
    after = plan.positions
    # 2026-10-24: Check travel at interior and extrapolated points, not just
    # the authored slider position; the complete line/slider geometry is rigid.
    for t in (-0.5, 0, 0.25, 0.75, 1, 1.5):
        old = tuple((1-t)*a + t*b for a, b in zip(before["n1"], before["n2"]))
        new = tuple((1-t)*a + t*b for a, b in zip(after["n1"], after["n2"]))
        assert math.dist(old, before["n3"]) == pytest.approx(math.dist(new, after["n3"]))
    assert documents == original


@pytest.mark.parametrize("problem", ["external_link", "external_slider", "missing_rail", "duplicate_rail",
                                    "unknown_link", "unknown_slider", "broken_marker", "degenerate", "extra_consumer",
                                    "malformed_table", "malformed_name", "duplicate_id_alias"])
def test_unsafe_rail_mechanisms_are_atomic_noops(problem):
    documents = rail_net()
    rail = documents["net"]["rails"]["guide"]
    if problem == "external_link":
        rail["links:"][1] = "a"
    elif problem == "external_slider":
        documents["frame"]["slidenodes"] = [["id:", "railName"], ["a", "guide"]]
    elif problem == "missing_rail":
        del documents["net"]["rails"]
    elif problem == "duplicate_rail":
        documents["frame"]["rails2"] = [["id", "links:"], ["guide", ["a", "b"]]]
    elif problem == "unknown_link":
        rail["links:"][1] = "missing"
    elif problem == "unknown_slider":
        documents["net"]["slidenodes"][1][0] = "missing"
    elif problem == "broken_marker":
        rail["broken:"] = ["n4"]
    elif problem == "degenerate":
        rail["links:"] = ["n1", "n1"]
        rail["broken:"] = []
    elif problem == "extra_consumer":
        rail["directionNode:"] = "n4"
    elif problem == "malformed_table":
        documents["net"]["rails"] = ["guide", ["n1", "n2"]]
    elif problem == "malformed_name":
        documents["net"]["slidenodes"][1][1] = ["guide"]
    else:
        documents["net"]["slidenodes"][1].append({"id:nodes": "a"})
    plan, context = planned(documents)
    assert not plan.positions, reasons(plan)
    assert not plan.edits
    assert rewritten(plan, context) == documents["net"]


def test_disabled_external_slider_does_not_block_complete_mechanism():
    documents = rail_net()
    documents["frame"]["slidenodes"] = [["id:", "railName"], ["a", "guide", {"disable": True}]]
    plan, _ = planned(documents)
    assert plan.positions, reasons(plan)


def test_moving_slider_reports_the_hydro_on_its_fixed_rail_endpoint():
    documents = rail_net()
    documents["net"]["rails"]["guide"].update({"links:": ["a", "b"], "broken:": []})
    documents["net"]["hydros"] = [["id1:", "id2:"], ["n3", "a", {"inputSource": "lever", "factor": .08}]]
    plan, context = planned(documents)
    assert "slider on rail guide is driven by a hydro attached to a." in reasons(plan)
    assert not plan.positions and rewritten(plan, context) == documents["net"]


@pytest.mark.parametrize("table", [False, True])
def test_rail_name_can_equal_a_node_id_without_becoming_a_node_dependency(table):
    documents = rail_net(table=table)
    if table:
        documents["net"]["rails2"][1][0] = "n1"
    else:
        documents["net"]["rails"]["n1"] = documents["net"]["rails"].pop("guide")
    documents["net"]["slidenodes"][1][1] = "n1"
    original = copy.deepcopy(documents)
    plan, context = planned(documents)
    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}, reasons(plan)
    output = rewritten(plan, context)
    for section in ("rails2" if table else "rails", "slidenodes"):
        assert output[section] == original["net"][section]
    # A real node-valued option still requires its own supported semantics.
    documents["net"]["slidenodes"][1].append({"directionNode:": "n1"})
    rejected, _ = planned(documents)
    assert not rejected.positions


def test_unrelated_rail_named_after_moving_node_does_not_join_the_assembly():
    documents = window_net()
    documents["frame"]["rails"] = {"n1": {"links:": ["a", "b"], "broken:": []}}
    documents["frame"]["slidenodes"] = [["id:", "railName"], ["c", "n1"]]
    plan, _ = planned(documents)
    assert set(plan.positions) == {"n1", "n2", "n3", "n4"}, reasons(plan)


@pytest.mark.parametrize("mode", [core.MODE_MIRROR, core.MODE_SKIP, core.MODE_TRANSLATE])
def test_separately_owned_slider_merges_only_with_same_transform(mode):
    documents = rail_net()
    documents["slider"] = {
        "slotType": "slider", "nodes": [["id", "posX", "posY", "posZ"],
                                          ["slide_point", 1, 0.2, 0.1, {"group": "slider"}]],
        "flexbodies": [["mesh", "[group]:"], ["slider_mesh", ["slider"]]],
        "slidenodes": [["id:", "railName"], ["slide_point", "guide"]],
    }
    plan, _ = planned(documents, modes={"net_mesh": core.MODE_MIRROR, "slider_mesh": mode})
    if mode == core.MODE_MIRROR:
        assert set(plan.positions) == {"n1", "n2", "n3", "n4", "slide_point"}
    else:
        assert not plan.positions
        assert "same moving assembly" in reasons(plan)


def test_relocated_rail_definition_is_not_treated_as_a_stationary_dependency():
    documents = rail_net()
    documents["definition"] = {"slotType": "definition", "rails": documents["net"].pop("rails")}
    plan, _ = planned(documents, excluded_parts={"definition"})
    assert not plan.positions
    assert "separately relocated" in reasons(plan)


def test_regression_snapshot_detects_slider_left_behind_on_an_unchanged_length_rail():
    documents = rail_net()
    plan, _ = planned(documents)
    records = [("net", "rails", "guide", documents["net"]["rails"]["guide"]),
               ("net", "slidenodes", None, {"id:": "n3", "railName": "guide"})]
    unresolved = Counter()
    before = rail_constraint_snapshots(records, plan.before_positions, unresolved)
    after = rail_constraint_snapshots(records, plan.positions, unresolved)
    assert before == after
    wrong = {**plan.positions, "n3": plan.before_positions["n3"]}
    broken = rail_constraint_snapshots(records, wrong, unresolved)
    assert broken[0] == before[0]
    assert broken[1]["distances"] != before[1]["distances"]
    assert not unresolved


def test_regression_snapshot_tracks_order_caps_and_unknown_rail_names():
    nodes = {"a": (0, 0, 0), "b": (1, 0, 0), "s": (0.5, 0, 0)}
    records = [("part", "rails", "guide", {"links:": ["a", "b"], "capped": True}),
               ("part", "slidenodes", None, {"id:": "s", "railName": "missing"})]
    unresolved = Counter()
    result = rail_constraint_snapshots(records, nodes, unresolved)
    assert result[0]["nodes"] == ["a", "b"]
    assert result[0]["options"] == {"capped": True, "railName": "guide"}
    assert unresolved == {("slidenodes", "railName", "missing"): 1}
