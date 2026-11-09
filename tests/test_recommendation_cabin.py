"""2026-11-06: Cabin attachment evidence stays within the authored assembly."""

from __future__ import annotations

import json
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.recommendation_assemblies import assembly_evidence
from beamxp.hand_drive_ui.recommendation_cabin import (
    _link_value,
    refine_cabin_attachments,
)
from beamxp.hand_drive_ui.recommendation_evidence import VehicleEvidence
from tests.cabin_fixtures import mesh_context


def box(low, high):
    x0, y0, z0 = low
    x1, y1, z1 = high
    points = np.asarray([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                         [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], dtype=float)
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
             [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return points[np.asarray(faces)]


def parts():
    return {
        "shell": {"slotType": "main", "nodes": [["id", "posX", "posY", "posZ", "group"],
                  *[[f"h{i}", -.9 + (i % 5) * .45, -.9 + ((i // 5) % 4) * .6,
                     (i // 20) * 2., "cabin"] for i in range(40)]]},
        "lining": {"slotType": "lining", "flexbodies": [["mesh", "[group]:"], ["host", ["cabin"]]]},
        "device": {"slotType": "device", "nodes": [["id", "posX", "posY", "posZ", "group"],
                   ["b0", .4, -.5, 2.1, "private"], ["b1", .6, -.5, 2.1, "private"],
                   ["b2", .5, -.5, 1.9, "private"]],
                   "flexbodies": [["mesh", "[group]:"], ["radio", ["cabin"]],
                                  ["cable", ["cabin", "private"]]],
                   "beams": [["id1:", "id2:"], ["b0", "b1"], ["b1", "b2"],
                             ["b0", "h0"], ["b0", "h1"], ["b1", "h2"],
                             ["b2", "h3", {"beamType": "|BOUNDED", "beamSpring": 15}]]},
    }


def selected(*names):
    return {"parts": set(names), "part_instances": [
        {"instance_id": str(index), "part_id": name,
         "parent_instance_id": "0" if index else None, "inherited_options": ()}
        for index, name in enumerate(names)
    ]}


def seed(mesh="host", **extras):
    return {"kind": "single", "object_id": mesh, "source_id": "", "mode": core.MODE_MIRROR,
            "cabin_candidate": True, "reason": "asymmetric cabin structure", **extras}


def fixture(source=None, *, asymmetric=True, scopes=None):
    source = source or parts()
    shapes = {"host": box((-1, -1, 0), (1, 1, 2)),
              "radio": box((.35, -.65, 2.01), (.65, -.45, 2.14)),
              "cable": box((.47, -.54, 1.85), (.53, -.46, 2.12))}
    if asymmetric:
        shapes["host"] = np.concatenate([shapes["host"], box((.25, -.7, 2.), (.75, -.2, 2.4))])
    meshes = {row[0] for part in source.values() for row in part.get("flexbodies", [])[1:]
              if isinstance(row, list)}
    meshes.update(row[1] for part in source.values() for row in part.get("props", [])[1:]
                  if isinstance(row, list))
    for mesh in meshes - shapes.keys():
        shapes[mesh] = shapes["radio"].copy()
    ctx = mesh_context({mesh: tuple(points.reshape(-1, 3).mean(axis=0)) for mesh, points in shapes.items()},
                       parts={name: json.dumps(body) for name, body in source.items()})
    for mesh, triangles in shapes.items():
        points = triangles.reshape(-1, 3)
        ctx.preview_by_id[mesh].update(bounds=(points.min(axis=0), points.max(axis=0)),
                                       center=(points.min(axis=0) + points.max(axis=0)) * .5)
    geometry = {mesh: {"triangles": triangles, "points": triangles.reshape(-1, 3)}
                for mesh, triangles in shapes.items()}
    ctx._recommendation_geometry_provider = lambda ids, **_kwargs: {m: geometry[m] for m in ids if m in geometry}
    scopes = scopes or {"trim": selected(*source)}
    return ctx, scopes


def refine(ctx, scopes, initial=None, *, target_ids=None, evidence=None):
    rows = deepcopy(initial if initial is not None else [seed()])
    with patch.object(core, "selected_parts_for_config", side_effect=lambda _ctx, name: scopes[name]):
        assembly = assembly_evidence(ctx, tuple(scopes))
        refine_cabin_attachments(ctx, set(ctx.objects), rows, assembly,
                                 evidence or VehicleEvidence(), target_ids=target_ids)
    return {row["object_id"]: row for row in rows}


def test_cabin_host_carries_mixed_binding_companions_with_complete_pose():
    ctx, scopes = fixture()
    result = refine(ctx, scopes, [seed(offset=.02, offsetY=-.11, offsetZ=.03)])
    for mesh in ("radio", "cable"):
        assert result[mesh]["mode"] == core.MODE_MIRROR
        assert tuple(result[mesh][key] for key in ("offset", "offsetY", "offsetZ")) == (.02, -.11, .03)
        proof = result[mesh].get("evidence")
        assert result[mesh].get("seed_id") == "host" or isinstance(proof, dict) and "host" in proof.get("seeds", ())


def test_independent_owned_support_is_not_adopted_from_boundary_beams():
    source = parts()
    source["device"]["flexbodies"] = [["mesh", "[group]:"], ["radio", ["private"]], ["cable", ["private"]]]
    ctx, scopes = fixture(source)
    assert set(refine(ctx, scopes)) == {"host"}


def test_shared_cabin_group_without_private_binding_does_not_propagate():
    source = parts()
    source["device"]["flexbodies"][2][1] = ["cabin"]
    ctx, scopes = fixture(source)
    assert set(refine(ctx, scopes)) == {"host"}


@pytest.mark.parametrize("elsewhere", [False, True])
def test_external_connection_to_another_structure_blocks_assembly(elsewhere):
    source = parts()
    source["other"] = {"slotType": "other", "nodes": [["id", "posX", "posY", "posZ", "group"],
                        ["outside", 0, 3, 0, "other"]]}
    owner = source["other"] if elsewhere else source["device"]
    owner.setdefault("beams", [["id1:", "id2:"]]).append(["b2", "outside"])
    ctx, scopes = fixture(source)
    assert set(refine(ctx, scopes)) == {"host"}


@pytest.mark.parametrize("disabled,adopt", [(False, True), (True, False)])
def test_inherited_disabled_mount_part_cannot_prove_an_attachment(disabled, adopt):
    source = parts()
    beams = source["device"].pop("beams")
    source["mount"] = {"slotType": "mount", "beams": beams}
    scope = selected(*source)
    scope["part_instances"][-1]["inherited_options"] = (json.dumps({"disable": disabled}),)
    ctx, scopes = fixture(source, scopes={"trim": scope})
    result = refine(ctx, scopes)
    assert ("radio" in result) is adopt
    assert ("cable" in result) is adopt


@pytest.mark.parametrize("defect", ["disconnected", "unbound", "unknown_reference"])
def test_incomplete_private_support_is_not_adopted(defect):
    source = parts()
    if defect == "disconnected":
        source["device"]["nodes"].append(["unconnected", .5, -.5, 2, "private"])
    elif defect == "unbound":
        source["device"]["nodes"].append(["unbound", .5, -.5, 2, ""])
        source["device"]["beams"].append(["unbound", "b0"])
    else:
        source["device"]["beams"].append(["b2", "missing"])
    ctx, scopes = fixture(source)
    assert set(refine(ctx, scopes)) == {"host"}


@pytest.mark.parametrize("section,rows", [
    ("hydros", [["id1:", "id2:"], ["b0", "b1"]]),
    ("torsionHydros", [["id1:", "id2:", "id3:", "id4:"], ["b0", "b1", "b2", "h0"]]),
    ("slidenodes", [["id:", "railName"], ["b0", "adjustment"]]),
    ("rails", [["name", "links:"] , ["adjustment", ["b0", "b1"]]]),
    ("controller", [["fileName"], ["fixtureController"]]),
])
def test_adjustable_or_controlled_assembly_keeps_independent_pose(section, rows):
    source = parts()
    source["device"][section] = rows
    ctx, scopes = fixture(source)
    assert set(refine(ctx, scopes)) == {"host"}


def test_occupant_contract_is_not_treated_as_passive_furniture():
    source = parts()
    source["device"]["slots2"] = [["name", "allowTypes", "denyTypes", "default", "description"],
                                  ["person", ["seat_occupant"], [], "", "Occupant",
                                   {"variables": {"$occupant_attachnode" + name: "b0"
                                                  for name in ("FL", "FR", "RL", "RR", "TL", "TR", "Rigifier")}}]]
    ctx, scopes = fixture(source)
    assert set(refine(ctx, scopes)) == {"host"}


def test_functional_prop_in_owner_prevents_partial_assembly_adoption():
    source = parts()
    source["device"]["props"] = [["func", "mesh", "idRef:", "idX:", "idY:"],
                                  ["steering", "wheel", "b0", "b1", "b2"]]
    ctx, scopes = fixture(source)
    assert set(refine(ctx, scopes)) == {"host"}


def test_unindexed_functional_prop_prevents_partial_assembly_adoption():
    source = parts()
    source["device"]["props"] = [["func", "mesh", "idRef:", "idX:", "idY:"],
                                  ["steering", "unindexed_control", "h0", "h1", "h2"]]
    ctx, scopes = fixture(source)
    ctx.objects.pop("unindexed_control")
    ctx.preview_by_id.pop("unindexed_control")
    assert set(refine(ctx, scopes)) == {"host"}


def test_coupler_node_is_not_an_independent_passive_cabin_attachment():
    source = parts()
    source["device"]["nodes"][3].append({"couplerTag": "detachable_accessory"})
    ctx, scopes = fixture(source)
    assert set(refine(ctx, scopes)) == {"host"}


@pytest.mark.parametrize("existing", [
    {"kind": "single", "object_id": "radio", "mode": core.MODE_SKIP},
    {"kind": "single", "object_id": "radio", "mode": core.MODE_TRANSLATE, "offset": .6},
    {"kind": "pair", "object_id": "radio", "source_id": "cable", "mode": core.MODE_MIRROR_STRUCTURAL},
])
def test_existing_independent_choice_is_preserved(existing):
    ctx, scopes = fixture()
    result = refine(ctx, scopes, [seed(), existing])
    assert result["radio"] == existing
    assert "cable" not in result


def test_symmetric_or_unclassified_host_is_not_new_cabin_evidence():
    ctx, scopes = fixture(asymmetric=False)
    assert set(refine(ctx, scopes)) == {"host"}
    ctx, scopes = fixture()
    row = seed()
    row.pop("cabin_candidate")
    assert set(refine(ctx, scopes, [row])) == {"host"}


def test_tiny_surface_detail_does_not_nominate_the_whole_cabin_support():
    ctx, scopes = fixture(asymmetric=False)
    triangles = np.concatenate([box((-1, -1, 0), (1, 1, 2)),
                                box((.5, -.5, 2), (.508, -.492, 2.05))])
    provider = ctx._recommendation_geometry_provider

    def geometry(ids, **kwargs):
        result = provider(ids, **kwargs)
        if "host" in ids:
            result["host"] = {"triangles": triangles, "points": triangles.reshape(-1, 3)}
        return result

    ctx._recommendation_geometry_provider = geometry
    points = triangles.reshape(-1, 3)
    ctx.preview_by_id["host"].update(bounds=(points.min(axis=0), points.max(axis=0)))
    assert set(refine(ctx, scopes)) == {"host"}


def test_target_filter_uses_active_host_without_modifying_other_rows():
    ctx, scopes = fixture()
    root = seed(offsetY=.04)
    result = refine(ctx, scopes, [root], target_ids={"cable"})
    assert set(result) == {"host", "cable"}
    assert result["host"] == root
    assert result["cable"]["mode"] == core.MODE_MIRROR
    assert result["cable"]["offsetY"] == .04


def test_missing_host_in_one_fitted_configuration_prevents_global_choice():
    source = parts()
    scopes = {"first": selected("shell", "lining", "device"),
              "second": selected("shell", "device")}
    ctx, scopes = fixture(source, scopes=scopes)
    assert set(refine(ctx, scopes)) == {"host"}


def test_repeated_device_owner_is_not_one_compact_attachment():
    ctx, scopes = fixture(scopes={"trim": selected("shell", "lining", "device", "device")})
    assert set(refine(ctx, scopes)) == {"host"}


def test_companion_does_not_move_when_only_remote_shell_region_is_asymmetric():
    ctx, scopes = fixture()
    for mesh in ("radio", "cable"):
        low, high = ctx.preview_by_id[mesh]["bounds"]
        ctx.preview_by_id[mesh]["bounds"] = (low + [-1.2, 0, 0], high + [-1.2, 0, 0])
    assert set(refine(ctx, scopes)) == {"host"}


@pytest.mark.parametrize("second_y,adopt", [(.04, True), (-.04, False)])
def test_all_trim_hosts_must_offer_the_same_pose(second_y, adopt):
    source = parts()
    source["second_lining"] = {"slotType": "lining", "flexbodies": [
        ["mesh", "[group]:"], ["second_host", ["cabin"]]]}
    scopes = {"first": selected("shell", "lining", "device"),
              "second": selected("shell", "second_lining", "device")}
    ctx, scopes = fixture(source, scopes=scopes)
    ctx.preview_by_id["second_host"] = deepcopy(ctx.preview_by_id["host"])
    provider = ctx._recommendation_geometry_provider

    def geometry(ids, **kwargs):
        result = provider(ids, **kwargs)
        if "second_host" in ids:
            result["second_host"] = provider(["host"])["host"]
        return result

    ctx._recommendation_geometry_provider = geometry
    result = refine(ctx, scopes, [seed(offsetY=.04), seed("second_host", offsetY=second_y)])
    assert ("radio" in result) is adopt
    assert ("cable" in result) is adopt
    if adopt:
        for mesh in ("radio", "cable"):
            assert set(result[mesh]["evidence"]["seeds"]) == {"host", "second_host"}


def test_agreeing_existing_companion_is_retained_while_cable_is_added():
    ctx, scopes = fixture()
    existing = {"kind": "single", "object_id": "radio", "source_id": "", "mode": core.MODE_MIRROR,
                "offsetY": .04, "reason": "independently justified choice"}
    result = refine(ctx, scopes, [seed(offsetY=.04), existing])
    assert result["radio"] == existing
    assert result["cable"]["mode"] == core.MODE_MIRROR
    assert result["cable"]["offsetY"] == .04


@pytest.mark.parametrize("expression", ["$components.absent", "$= $components.absent", "$missing"])
def test_missing_node_variable_resolves_to_nil(expression):
    assert _link_value(expression, {}) is None


@pytest.mark.parametrize("value,expected", [(None, "h3"), (False, "h3"), ("b2", "b2"), (0, 0), ("", "")])
def test_parenthesized_node_fallback_preserves_lua_truthiness(value, expected):
    assert _link_value("$= $node or ('h' .. $suffix)", {"$node": value, "$suffix": "3"}) == expected


def test_parenthesized_fallback_short_circuits_unsupported_branch():
    expression = "$= $node or (unsupportedNode())"
    assert _link_value(expression, {"$node": "b2"}) == "b2"
    with pytest.raises((TypeError, ValueError, SyntaxError, KeyError)):
        _link_value(expression, {})


@pytest.mark.parametrize("expression,endpoint,adopt", [
    ("$= $components.absent", "h0", True),
    ("$= $components.absent", "b0", False),
    ("$= unsupportedNode()", "h0", False),
])
def test_unknown_link_is_not_confused_with_nil_component(expression, endpoint, adopt):
    source = parts()
    source["unrelated"] = {"slotType": "unrelated", "beams": [["id1:", "id2:"], [expression, endpoint]]}
    ctx, scopes = fixture(source)
    result = refine(ctx, scopes)
    assert ("radio" in result) is adopt
    assert ("cable" in result) is adopt


def test_node_fallback_uses_each_fitted_instances_actual_scope():
    source = parts()
    source["device"]["beams"][2][1] = "$= $components.mount or ('b' .. $suffix)"
    first = selected(*source)
    first["part_instance_variables"] = {"2": {"$suffix": "2"}}
    second = selected(*source)
    second["part_instance_variables"] = {"2": {"$components.mount": "b2", "$suffix": "unknown"}}
    ctx, scopes = fixture(source, scopes={"first": first, "second": second})
    result = refine(ctx, scopes)
    assert result["radio"]["mode"] == result["cable"]["mode"] == core.MODE_MIRROR
