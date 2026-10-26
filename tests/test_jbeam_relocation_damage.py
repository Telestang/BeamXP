import json

import pytest

from beamxp.core import sjson
from beamxp.jbeam_relocation_damage import isolate_relocated_damage_groups


def fixture():
    return {"part": {
        "beams": [["id1:", "id2:"], {"breakGroup": "hinge", "beamStrength": 12000},
                  ["n1", "n2"], ["n2", "mount", {"breakGroupType": 1}]],
        "triangles": [["id1:", "id2:", "id3:", "breakGroup"], ["n1", "n2", "n3", "hinge"]],
        "props": [["func", "mesh"], ["signal", "lens", {"breakGroup": ["hinge", "shared"]}]],
        "flexbodies": [["mesh", "[group]:"], ["panel", ["support"], {"deformGroup": "glass"}]],
        "slots2": [["name", "allowTypes", "denyTypes", "default"],
                   ["bulb", ["bulb"], [], "bulb", {"variables": {"$deformGroup": "glass"}}]],
    }}


def test_private_groups_keep_local_consumers_together_and_clones_independent():
    source = json.dumps(fixture())
    external = [json.dumps({"other": {"controller": {"breakGroup": "shared"}}})]
    converted = isolate_relocated_damage_groups(source, "clone_R", external)
    doc = sjson.decode(converted)["part"]
    hinge = doc["beams"][1]["breakGroup"]
    glass = doc["flexbodies"][1][2]["deformGroup"]
    assert hinge != "hinge" and glass != "glass" and hinge != glass
    assert doc["triangles"][1][3] == hinge
    assert doc["props"][1][2]["breakGroup"] == [hinge, "shared"]
    assert doc["slots2"][1][4]["variables"]["$deformGroup"] == glass
    assert doc["beams"][2:] == fixture()["part"]["beams"][2:]
    assert doc["beams"][1]["beamStrength"] == 12000
    assert isolate_relocated_damage_groups(source, "clone_R", external) == converted
    assert sjson.decode(isolate_relocated_damage_groups(source, "clone_L", external))["part"]["beams"][1]["breakGroup"] != hinge


@pytest.mark.parametrize("reference", ["hinge", "$='hinge'", {"hinge": True}])
def test_shared_or_opaque_references_are_not_severed(reference):
    source = json.dumps({"part": {"beams": [["id1:", "id2:"], ["n", "m", {"breakGroup": "hinge"}]]}})
    external = json.dumps({"other": {"controller": {"releaseGroup": reference}}})
    assert isolate_relocated_damage_groups(source, "clone", [external]) == source
    doc = sjson.decode(source)
    doc["part"]["controller"] = {"releaseGroup": reference}
    local = json.dumps(doc)
    assert isolate_relocated_damage_groups(local, "clone", []) == local


def test_unresolved_groups_and_unreadable_ownership_are_preserved():
    source = json.dumps({"part": {"beams": [["id1:", "id2:"], ["n", "m", {"breakGroup": "$group"}]]}})
    assert isolate_relocated_damage_groups(source, "clone", []) == source
    source = json.dumps(fixture())
    assert isolate_relocated_damage_groups(source, "clone", ['{"broken":']) == source


def test_comment_quotes_do_not_hide_damage_references():
    comment = '// An unmatched " and a group name\n/* "hinge" */\n'
    source = comment + json.dumps(fixture())
    result = isolate_relocated_damage_groups(source, "clone", [])
    assert result.startswith(comment)
    assert sjson.decode(result)["part"]["beams"][1]["breakGroup"] != "hinge"
