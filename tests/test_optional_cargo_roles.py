"""2026-11-05: Cargo exclusions require independent source structure, not names."""
import copy
import json

import pytest

from beamxp import hand_drive_core as core
from beamxp.optional_cargo_roles import neutral_cargo
from tests.cabin_fixtures import mesh_context


def cargo(**extra):
    return {"slotType": "accessory", "cargoStorage": [["groupId", "cargoTypes"], ["payload", ["parcel"]]],
            "nodes": [["id", "posX", "posY", "posZ", "group"],
                      ["mass", 0, 0, 0, "", {"cargoGroup": "payload"}],
                      ["shell", 1, 0, 0, "shell"], ["strap", 0, 1, 0, "strap"]],
            "beams": [["id1:", "id2:"], ["mass", "shell"], ["shell", "strap"]],
            "flexbodies": [["mesh", "[group]:"], ["shape", ["shell"]], ["companion", ["strap"]]], **extra}


def classify(parts, owners=None):
    context = mesh_context({"shape": (0, 0, 0), "companion": (0, 0, 0)},
                           parts={name: '"' + name + '":' + json.dumps(body) for name, body in parts.items()})
    before = copy.deepcopy(context.part_body_index)
    result = neutral_cargo(core, context, {"graph": dict.fromkeys(parts, ()), "owners": owners or {"shape": set(parts), "companion": set(parts)}},
                           {"shape", "companion"})
    assert context.part_body_index == before
    return result


def test_cargo_and_companion_follow_same_owner_local_mass_structure():
    found = classify({"ordinary_unlabelled_part": cargo()})
    assert set(found) == {"shape", "companion"}
    assert found["shape"]["role"] == "self_contained_cargo"
    assert found["companion"]["owners"][0]["connectedNodeCount"] == 3


def test_external_mount_cannot_be_declared_hand_neutral():
    body = cargo()
    body["beams"].append(["shell", "seat_anchor"])
    assert not classify({"load": body})


def test_cargo_marker_does_not_donate_role_to_disconnected_owner_geometry():
    body = cargo()
    body["beams"] = [["id1:", "id2:"], ["mass", "shell"]]
    found = classify({"load": body})
    assert set(found) == {"shape"}


def test_passenger_storage_is_not_payload_exclusion():
    assert not classify({"load": cargo(cargoStorage=[["groupId", "cargoTypes"], ["payload", ["passenger"]]])})


@pytest.mark.parametrize("section,value", [
    ("triggers2", [["id"], ["control"]]), ("hydros", [["id1:", "id2:"], ["mass", "shell"]]),
    ("torsionHydros", [["id1:"], ["mass"]]), ("controller", {"name": "mechanism"}),
    ("mirrors", [["mesh"], ["shape"]]), ("camerasInternal", [["type"], ["driver"]]),
])
def test_functional_owner_needs_equipped_analysis(section, value):
    assert not classify({"load": cargo(**{section: value})})


def test_every_declaring_owner_requires_independent_cargo_proof():
    other = cargo()
    del other["cargoStorage"]
    assert not classify({"first": cargo(), "second": other})


def test_group_cannot_include_unconnected_nodes():
    body = cargo()
    body["nodes"].append(["unrelated", 2, 0, 0, "shell"])
    found = classify({"load": body})
    assert set(found) == {"companion"}


@pytest.mark.parametrize("section,value", [
    ("beams", [["id1:", "id2:"], ["shell", "parent"]]),
    ("triangles", [["id1:", "id2:", "id3:"], ["shell", "parent", "other"]]),
    ("rails", {"track": {"links:": ["shell", "parent"]}}),
    ("slidenodes", [["id:", "railName"], ["shell", "track"]]),
])
def test_parent_owned_mount_invalidates_child_isolation(section, value):
    parts = {"load": cargo(), "parent": {"slotType": "main", section: value}}
    assert not classify(parts, {"shape": {"load"}, "companion": {"load"}})


def test_identical_node_ownership_alternatives_do_not_look_like_external_mounts():
    assert set(classify({"first": cargo(), "second": cargo()})) == {"shape", "companion"}


def test_external_triangle_or_coupler_is_not_self_contained():
    assert not classify({"load": cargo(triangles=[["id1:", "id2:", "id3:"], ["mass", "shell", "foreign"]])})
    body = cargo()
    body["nodes"][1].append({"couplerTag": "attach"})
    assert not classify({"load": body})


def test_partial_foreign_node_override_cannot_look_like_an_identical_alternative():
    parts = {"load": cargo(), "parent": {"slotType": "main", "nodes": [["id", "posX", "posY", "posZ"], ["shell", 5, 0, 0]]}}
    assert not classify(parts, {"shape": {"load"}, "companion": {"load"}})
