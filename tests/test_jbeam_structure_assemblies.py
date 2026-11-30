"""2026-11-02: Shared-support reflection is atomic and independent of naming."""

import copy

import numpy as np
import pytest
from test_jbeam_structure_rails import rail_net
from test_jbeam_structures import (
    BEAM_HEADER,
    mock_surface_cloud,
    planned,
    rewritten,
    window_net,
)

from beamxp import hand_drive_core as core
from beamxp.core import sjson


def geometry(monkeypatch):
    mock_surface_cloud(monkeypatch, lambda *args, **kwargs: [(1, .1, .1), (1, .3, .1), (1, .3, .3), (1, .1, .3)])


def anchored_rail(table=False):
    documents = rail_net(table=table)
    section = "rails2" if table else "rails"
    if table:
        documents["net"][section][1][1] = ["n1", "a"]
        documents["net"][section][1][2]["broken:"] = ["a"]
    else:
        documents["net"][section]["guide"].update({"links:": ["n1", "a"], "broken:": ["a"]})
    return documents


@pytest.mark.parametrize("table", [False, True])
def test_rail_rebinds_stationary_endpoint_and_preserves_break_marker(monkeypatch, table):
    geometry(monkeypatch)
    documents = anchored_rail(table)
    original = copy.deepcopy(documents)
    plan, context = planned(documents)
    assert plan.positions["n1"] == (-1, .1, .1)
    assert "a" not in plan.positions and "a_target" not in plan.positions
    output = rewritten(plan, context)
    rail = output["rails2"][1] if table else output["rails"]["guide"]
    assert (rail[1] if table else rail["links:"]) == ["n1", "a_target"]
    assert (rail[2] if table else rail)["broken:"] == ["a_target"]
    assert output["slidenodes"] == original["net"]["slidenodes"]
    fixed = next(d for d in plan.decisions if d["status"] == "fixed")
    constraints = fixed["attachments"]["constraints"]
    slider = next(r for r in constraints if r["section"] == "slidenodes")
    assert slider["sourceNodes"] == ["n3", "n1", "a"]
    assert slider["targetNodes"] == ["n3", "n1", "a_target"]
    assert documents == original


@pytest.mark.parametrize("problem", ["missing", "ambiguous", "unknown_controller", "unchanged_consumer", "excluded", "missing_group"])
def test_connected_assembly_still_refuses_unproven_dependencies(monkeypatch, problem):
    geometry(monkeypatch)
    documents = anchored_rail()
    excluded = set()
    if problem == "missing":
        documents["net"]["rails"]["guide"]["links:"][1] = "missing"
    elif problem == "ambiguous":
        documents["frame"]["nodes"].append(["duplicate", -1, 0, 0])
    elif problem == "unknown_controller":
        documents["net"]["unrecognisedControl"] = {"node": "n3"}
    elif problem == "unchanged_consumer":
        documents["net"]["flexbodies"].append(["stationary_cover", ["net"]])
    elif problem == "missing_group":
        documents["net"]["flexbodies"][1][1].append("absent_group")
    else:
        excluded.add("frame")
    plan, context = planned(documents, excluded_parts=excluded)
    assert not plan.positions
    assert rewritten(plan, context) == documents["net"]


def test_hidden_brace_is_adopted_with_its_assembly(monkeypatch):
    geometry(monkeypatch)
    documents = anchored_rail()
    documents["net"]["nodes"].append(["brace", .9, .2, .18, {"group": ""}])
    documents["net"]["beams"].extend([["brace", n] for n in ["n1", "n2", "n3", "a"]])
    plan, _ = planned(documents)
    assert plan.positions["brace"] == (-.9, .2, .18)


@pytest.mark.parametrize("tolerance,problem,expected", [
    (.041, None, "existing"), (.039, None, "visual-only"),
    (.041, "asymmetric_panel", "visual-only"), (.041, "unpaired_node", "visual-only"),
])
def test_translated_panel_on_reflected_assembly(monkeypatch, tolerance, problem, expected):
    documents = anchored_rail()
    groups = ["net"]
    if problem == "unpaired_node":
        groups.append("extra_support")
        documents["frame"]["nodes"].append(["offset", .5, .8, .7, {"group": "extra_support"}])
    documents["instruments"] = {"slotType": "instruments", "flexbodies": [
        ["mesh", "[group]:"], ["panel", groups]]}
    geometry(monkeypatch)
    original_reader = core.surface_triangles_for_resolved_placement
    corners = np.array([[.8, .1, .2], [1., .1, .2], [1., .3, .2], [.8, .3, .2]])
    if problem == "asymmetric_panel":
        corners[0, 1] += .01

    def triangles(context, mesh, placement):
        if mesh == "panel":
            return corners[[[0, 1, 2], [0, 2, 3]]]
        return original_reader(context, mesh, placement)

    monkeypatch.setattr(core, "surface_triangles_for_resolved_placement", triangles)
    plan, _ = planned(documents, modes={"net_mesh": core.MODE_MIRROR, "panel": core.MODE_TRANSLATE},
                      magnitudes={"panel": 1.84}, symmetry_tolerance=tolerance)
    decision, = [d for d in plan.decisions if d["meshes"] == ["panel"]]
    assert decision["status"] == expected
    support = decision["meshSupport"]["panel"]
    if problem:
        assert "correspondence" not in support
        assert support["maxDistanceChange"] > tolerance
    else:
        assert support["correspondence"] == "verified surface symmetry"
        assert support["vertexIdentityChange"] == pytest.approx(.11590, abs=1e-5)
        assert support["matchedDistanceChange"] == pytest.approx(.03493, abs=1e-5)
        assert support["maxDistanceChange"] == pytest.approx(.04)
        assert support["surfaceOffset"] == pytest.approx(.04)


def test_reflected_mesh_rebinds_its_entirely_stationary_support_group(monkeypatch):
    geometry(monkeypatch)
    documents = anchored_rail()
    for row in documents["frame"]["nodes"][2:]:
        if row[0] in {"a", "b", "c"}:
            row.append({"group": ["frame", "stationary_support"]})
    documents["net"]["flexbodies"][1][1].append("stationary_support")
    plan, context = planned(documents)
    output = rewritten(plan, context)
    binding = output["flexbodies"][1][1][1]
    assert binding != "stationary_support"
    source = context.part_body_index["frame"][0]
    frame = sjson.decode(plan.rewrite("frame", source))["frame"]
    rebound = {row[0] for row in frame["nodes"][2:]
               if isinstance(row[-1], dict) and binding in row[-1].get("group", [])}
    assert rebound == {"a_target", "b_target", "c_target"}
    assert not {"a", "b", "c", *rebound} & plan.positions.keys()


def weighted_mount():
    documents = window_net()
    documents["frame"]["nodes"][3].append({"nodeWeight": 12})
    documents["frame"]["nodes"].extend([["d", 1, .5, .5], ["d_target", -1, .5, .5]])
    documents["frame"]["beams"] = [BEAM_HEADER, *[["a", n] for n in ["b", "c", "d"]],
                                   *[["a_target", n] for n in ["b_target", "c_target", "d_target"]]]
    return documents


@pytest.mark.parametrize("neighbours", [2, 3])
def test_mass_difference_requires_geometric_connectivity_proof(monkeypatch, neighbours):
    geometry(monkeypatch)
    documents = weighted_mount()
    if neighbours == 2:
        documents["frame"]["beams"].pop()
    plan, context = planned(documents)
    if neighbours == 2:
        assert not plan.positions
    else:
        assert plan.positions
        assert "a" not in plan.positions and "a_target" not in plan.positions
        fixed = next(d for d in plan.decisions if d["status"] == "fixed")
        assert fixed["attachments"]["mountMassDifferences"] == [
            {"source": "a", "target": "a_target", "sourceWeight": 10, "targetWeight": 12}]
        source = context.part_body_index["frame"][0]
        frame = sjson.decode(plan.rewrite("frame", source))["frame"]
        assert frame["nodes"] == documents["frame"]["nodes"]


def test_unrecognised_replacement_is_not_treated_as_stationary(monkeypatch):
    geometry(monkeypatch)
    documents = anchored_rail()
    documents["net"]["flexbodies"].append(["replacement", ["net"]])
    plan, _ = planned(documents, modes={"net_mesh": core.MODE_MIRROR, "replacement": core.MODE_REPLACE_SOURCE})
    assert not plan.positions


@pytest.mark.parametrize("problem", [None, "stationary_surface", "unmirrored_cage", "unknown_consumer"])
def test_asymmetric_parent_mount_pair_follows_mirrored_cage(monkeypatch, problem):
    documents = weighted_mount()
    documents["frame"]["nodes"][3][1] = -1.02
    documents["frame"]["flexbodies"].append(["stationary_cover", ["frame"]])
    if problem == "unknown_consumer":
        documents["frame"]["unverifiedController"] = {"anchor": "a"}
    def cloud(context, mesh, *args, **kwargs):
        if mesh == "frame_mesh":
            return [(1, 0, 0), (-1.02, 0, 0), (1, 0, .5), (-1, 0, .5)]
        if mesh == "stationary_cover":
            return [(1, 0, 0)] if problem == "stationary_surface" else [(1, 0, .5)]
        return [(1, .1, .1), (1, .3, .1), (1, .3, .3), (1, .1, .3)]
    mock_surface_cloud(monkeypatch, cloud)
    modes = {"net_mesh": core.MODE_MIRROR}
    if problem != "unmirrored_cage":
        modes["frame_mesh"] = core.MODE_MIRROR
    plan, context = planned(documents, modes=modes)
    if problem and problem != "stationary_surface":
        assert "a" not in plan.positions
        assert "a_target" not in plan.positions
    else:
        assert plan.positions["a"] == (-1, 0, 0)
        assert plan.positions["a_target"] == (1.02, 0, 0)
        assert not any(d.get("attachments", {}).get("mountingBeams") for d in plan.decisions)
        frame = rewritten(plan, context, "frame")
        assert frame["nodes"][3][-1]["nodeWeight"] == 12
        if problem == "stationary_surface":
            # 2026-11-09: Two corrected meshes outweigh one newly unsupported
            # stationary cover; its support warning must remain in the report.
            from beamxp.jbeam_structure_assessment import visual_only_meshes
            assert visual_only_meshes(plan) == {"stationary_cover"}
