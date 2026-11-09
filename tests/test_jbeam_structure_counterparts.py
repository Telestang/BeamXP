"""2026-11-06: Source support matches preserve ownership and physical proof."""

from types import SimpleNamespace

import pytest

from beamxp.jbeam_structure_counterparts import StationaryCounterparts


def node(x, y=0, z=0, *, part="carrier", weight=1, **properties):
    return SimpleNamespace(position=(x, y, z), part=part,
                           effective={"nodeWeight": weight, "nodeMaterial": "metal",
                                      "collision": True, "selfCollision": False,
                                      "fixed": False, **properties})


def beam(a, b, part="carrier"):
    return SimpleNamespace(section="beams", refs=(a, b), part=part, effective={})


def mounts():
    nodes = {"mount": node(1, weight=5), "opposite": node(-1, weight=4)}
    rows = []
    for index in range(3):
        source, target = f"a{index}", f"b{index}"
        nodes[source], nodes[target] = node(1, index + 1), node(-1, index + 1)
        rows.extend([beam("mount", source), beam("opposite", target)])
    return nodes, rows


def test_mass_difference_is_stationary_only_with_three_paired_neighbours():
    nodes, rows = mounts()
    matches = StationaryCounterparts(nodes, rows)
    assert matches.opposite("mount") == "opposite"
    proof = matches.proof("mount", "opposite")
    assert proof["kind"] == "stationary-mount"
    assert len(proof["neighbourPairs"]) == 3
    assert nodes["mount"].effective["nodeWeight"] == 5
    assert nodes["opposite"].effective["nodeWeight"] == 4
    assert StationaryCounterparts(nodes, rows[:-1]).opposite("mount") is None


@pytest.mark.parametrize("change", ["material", "position", "neighbour_weight", "duplicate_neighbour"])
def test_mount_proof_rejects_non_equivalent_properties_and_connections(change):
    nodes, rows = mounts()
    if change == "material":
        nodes["opposite"].effective["nodeMaterial"] = "rubber"
    elif change == "position":
        nodes["opposite"].position = (-1, .001, 0)
    elif change == "neighbour_weight":
        nodes["b2"].effective["nodeWeight"] = 2
    else:
        nodes["duplicate"] = node(-1, 3)
        rows.append(beam("opposite", "duplicate"))
    assert StationaryCounterparts(nodes, rows).opposite("mount") is None


def test_same_owner_signature_match_is_unique_and_respects_occupied_and_excluded():
    nodes = {"a": node(1), "b": node(-1)}
    index = StationaryCounterparts(nodes, [])
    assert index.opposite("a") == "b"
    assert index.proof("a", "b")["kind"] == "same-owner"
    assert index.opposite("a", {"b"}) is None
    assert StationaryCounterparts(nodes, [], {"carrier"}).opposite("a") is None
    nodes["c"] = node(-1)
    assert StationaryCounterparts(nodes, []).opposite("a") is None


def test_cross_owner_needs_complete_physical_owner_equivalence():
    nodes = {"a": node(1, part="left"), "b": node(-1, part="right"),
             "a2": node(1, 1, part="left"), "b2": node(-1, 1, part="right")}
    rows = [beam("a", "a2", "left"), beam("b", "b2", "right")]
    index = StationaryCounterparts(nodes, rows)
    assert index.opposite("a") == "b"
    assert index.proof("a", "b")["kind"] == "equivalent-owner"
    assert StationaryCounterparts(nodes, rows[:1]).opposite("a") is None
    nodes["b2"].effective["nodeWeight"] = 2
    assert StationaryCounterparts(nodes, rows).opposite("a") is None


def test_same_owner_is_preferred_over_a_proven_other_owner():
    nodes = {"a": node(1), "b": node(-1), "other": node(-1, part="other")}
    index = StationaryCounterparts(nodes, [])
    index._owners[("carrier", "other")] = True
    assert index.opposite("a") == "b"


def test_empty_or_unknown_source_has_no_counterpart():
    index = StationaryCounterparts({}, [])
    assert index.opposite("absent") is None
    assert index.proof("absent", "missing") is None
    assert index.mount_equivalent("absent", "missing") is False


def test_nonfinite_or_excluded_mount_cannot_supply_the_callback_proof():
    nodes, rows = mounts()
    assert not StationaryCounterparts(nodes, rows, {"carrier"}).mount_equivalent("mount", "opposite")
    nodes["mount"].position = (float("nan"), 0, 0)
    index = StationaryCounterparts(nodes, rows)
    assert index.opposite("mount") is None
    assert not index.mount_equivalent("mount", "opposite")
