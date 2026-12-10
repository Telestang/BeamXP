"""2026-10-23: Equivalent copies share; physical or child differences survive."""
import json
from dataclasses import replace

import pytest

from beamxp.core.models import BakedMeshSpec
from beamxp.generated_part_sharing import replace_references, share_equivalent_parts


def body(name, **contents):
    return json.dumps({name: {"slotType": "dashboard", **contents}})[1:-1]


def test_sharing_propagates_from_children_to_parents_and_config_references():
    bodies = [body("dash_a", slots=[["type", "default"], ["wheel", "wheel_a"]]),
              body("dash_b", slots=[["type", "default"], ["wheel", "wheel_b"]]),
              body("wheel_a", nodes=[["id", "posX"], ["n", -1]]),
              body("wheel_b", nodes=[["id", "posX"], ["n", -1]])]
    identities = {name: (name.split("_")[0], "rhd")
                  for name in ("dash_a", "dash_b", "wheel_a", "wheel_b")}
    retained, aliases = share_equivalent_parts(bodies, identities, [])
    assert aliases == {"wheel_b": "wheel_a", "dash_b": "dash_a"}
    assert len(retained) == 2
    assert replace_references({"parts": {"dash": "dash_b", "wheel": "wheel_b"}}, aliases) == {
        "parts": {"dash": "dash_a", "wheel": "wheel_a"}}


def test_different_physics_and_child_defaults_prevent_sharing():
    bodies = [body("dash_a", child="wheel_a"), body("dash_b", child="wheel_b"),
              body("wheel_a", nodes=[["n", -1]]), body("wheel_b", nodes=[["n", -2]])]
    identities = {name: (name.split("_")[0], "rhd")
                  for name in ("dash_a", "dash_b", "wheel_a", "wheel_b")}
    retained, aliases = share_equivalent_parts(bodies, identities, [])
    assert retained == bodies
    assert not aliases


def test_only_equivalent_baked_geometry_can_share_a_part():
    matrix = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    first = BakedMeshSpec("button", "button", "button_a", "rhd", "mirror", matrix, False, True)
    second = replace(first, output_mesh="button_b")
    bodies = [body("dash_a", props=[["nop", "button_a"]]),
              body("dash_b", props=[["nop", "button_b"]])]
    identities = {name: ("dash", "rhd") for name in ("dash_a", "dash_b")}
    retained, aliases = share_equivalent_parts(bodies, identities, [first, second])
    assert retained == bodies[:1]
    assert aliases == {"dash_b": "dash_a"}
    changed = replace(second, placement_matrix=[[1, 0, 0, 1], *matrix[1:]])
    assert share_equivalent_parts(bodies, identities, [first, changed]) == (bodies, {})


@pytest.mark.parametrize("difference", [
    None, "baked placement", "geometry frame", "source mesh", "row position", "highlight target", "external highlight",
])
def test_optional_flexbodies_compare_drawn_geometry_and_preserve_row_identity(difference):
    # 2026-12-10: Percheron's XL cab raises the optional beacon slot by 0.37 m.
    # Both cabs use the same local rows for a pair of independently bound lamps.
    identity = ("beacons", "rhd")
    specs = []
    bodies = []
    for cab, mount_z in (("cab_l", 0), ("cab_xl", 0.37)):
        rows = [["mesh", "[group]:"]]
        for side, x in (("left", 0.65), ("right", -0.65)):
            mesh = f"{cab}_{side}"
            mount = [[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, mount_z], [0, 0, 0, 1]]
            spec = BakedMeshSpec("lamp", "lamp", mesh, "rhd", "mirror", mount, difference == "baked placement")
            if difference == "geometry frame":
                spec = replace(spec, flexbody_geometry_frame=mount)
            if difference == "source mesh" and cab == "cab_xl":
                spec = replace(spec, source_mesh="other_lamp")
            specs.append(spec)
            rows.append([mesh, [side], {"pos": {"x": x, "z": mount_z if difference == "row position" else 0}}])
        highlight = "right" if cab == "cab_xl" and difference == "highlight target" else "left"
        bodies.append(body(cab, flexbodies=rows, triggers2=[["mesh"], [f"{cab}_{highlight}"]]))
    ids = dict.fromkeys(("cab_l", "cab_xl"), identity)
    variables = {}
    options = {
        "selected_ids": set(), "counterpart_names": {identity: "beacons_rhd"}, "selected_uses": {},
        "configuration_variables": variables, "linked_bakes": {"cab_xl_left"} if difference == "external highlight" else (),
    }
    if difference:
        with pytest.raises(ValueError, match="lacks selected-use provenance"):
            share_equivalent_parts(bodies, ids, specs, **options)
        return
    retained, aliases = share_equivalent_parts(bodies, ids, specs, **options)
    assert aliases == dict.fromkeys(ids, "beacons_rhd") and variables == {}
    assert retained == [bodies[0].replace('"cab_l"', '"beacons_rhd"', 1)]


def test_distinct_source_parts_and_hands_are_never_combined():
    bodies = [body("a"), body("b"), body("c")]
    identities = {"a": ("dash", "rhd"), "b": ("dash", "lhd"), "c": ("other", "rhd")}
    assert share_equivalent_parts(bodies, identities, []) == (bodies, {})


def test_canonical_target_can_change_without_leaving_alias_chains():
    bodies = [body("parent_a", child="leaf_a"), body("parent_b", child="leaf_b"),
              body("parent_c", child="leaf_b"), body("leaf_a"), body("leaf_b")]
    identities = {name: (name.split("_")[0], "rhd") for name in
                  ("parent_a", "parent_b", "parent_c", "leaf_a", "leaf_b")}
    retained, aliases = share_equivalent_parts(bodies, identities, [])
    assert len(retained) == 2
    assert aliases["parent_c"] == aliases["parent_b"] == "parent_a"


def test_references_change_without_rewriting_comments_or_id_prefixes():
    parent = '"parent": {\n// An unmatched quote: "child_b\n"child":"child_b", "mesh":"child_b_mesh"}'
    retained, aliases = share_equivalent_parts(
        [parent, body("child_a"), body("child_b")],
        {"child_a": ("child", "rhd"), "child_b": ("child", "rhd")}, [],
    )
    assert aliases == {"child_b": "child_a"}
    assert retained[0] == parent.replace('"child":"child_b"', '"child":"child_a"')


def test_empty_radio_default_does_not_multiply_dashboard_or_frame_choices():
    # 2026-10-23: Stock Percheron shares its dashboard/radio across cabs;
    # the XL PC answers the radio slot with "", not a different radio part.
    bodies = [body("radio_default", nodes=[["r", 1]]),
              body("radio_fitted", nodes=[["r", -1]]),
              body("dash_xl", slots=[["type", "default"], ["radio", "radio_default"]]),
              body("dash_l", slots=[["type", "default"], ["radio", "radio_fitted"]]),
              body("frame_xl", child="dash_xl"), body("frame_l", child="dash_l")]
    identities = {name: (name.split("_")[0], "rhd") for name in
                  ("radio_default", "radio_fitted", "dash_xl", "dash_l", "frame_xl", "frame_l")}
    targets = {identity: identity[0] + "_rhd" for identity in identities.values()}
    retained, aliases = share_equivalent_parts(
        bodies, identities, [], selected_ids=set(identities) - {"radio_default"},
        counterpart_names=targets,
    )
    document = json.loads("{" + ",".join(retained) + "}")
    assert set(document) == {"radio_rhd", "dash_rhd", "frame_rhd"}
    assert document["radio_rhd"]["nodes"] == [["r", -1]]
    assert document["dash_rhd"]["slots"][1][1] == "radio_rhd"
    assert document["frame_rhd"]["child"] == "dash_rhd"
    assert replace_references({"parts": {"dashboard": "dash_xl", "radio": ""}}, aliases) == {
        "parts": {"dashboard": "dash_rhd", "radio": ""}}
    assert replace_references({"parts": {"dashboard": "dash_l", "radio": "radio_fitted"}}, aliases) == {
        "parts": {"dashboard": "dash_rhd", "radio": "radio_rhd"}}


def test_incompatible_active_physics_cannot_silently_win_or_create_extra_options():
    with pytest.raises(ValueError, match="selected uses require different nodes"):
        share_equivalent_parts(
            [body("a", nodes=[["n", -1]]), body("b", nodes=[["n", -2]])],
            {"a": ("radio", "rhd"), "b": ("radio", "rhd")}, [],
            selected_ids={"a", "b"}, counterpart_names={("radio", "rhd"): "radio_rhd"},
        )


def test_a_single_physical_copy_uses_the_stable_counterpart_name():
    retained, aliases = share_equivalent_parts(
        [body("scoped_copy", nodes=[["n", -1]])], {"scoped_copy": ("radio", "rhd")}, [],
        selected_ids={"scoped_copy"}, counterpart_names={("radio", "rhd"): "radio_rhd"},
    )
    assert json.loads("{" + retained[0] + "}")["radio_rhd"]["nodes"] == [["n", -1]]
    assert aliases == {"scoped_copy": "radio_rhd"}
