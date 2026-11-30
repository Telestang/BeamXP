import json
from types import SimpleNamespace

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.recommendations_ui import RecommendationsUIMixin
from beamxp.single_seats import recommendation_rows
from tests.test_slot_pairing import context_with_parts


def vehicle(*, twin=False, target=True, ambiguous=False, common=False, occupied=False, bad_beam=False,
            other_name=None, other_x=None):
    nodes = ["id", "posX", "posY", "posZ"]
    slots = [["name", "allowTypes", "denyTypes", "default", "description"]]
    for side, x in [("FL", .4), ("FR", -.4)]:
        if side == "FR" and not target:
            continue
        slot = "seat_" + side
        type_ = "bucket" if common else slot
        choice = "bucket_FL" if side == "FL" else "bucket_FR" if occupied else ""
        slots.append([slot, [type_], [], choice, "Front Seat", {"nodeMove": {"x": x if common else 0}}])
    mounts = [nodes, {"group": "floor"}, ["mountl", .4, 0, 0], ["mountr", -.4, 0, 0]]
    if ambiguous:
        mounts.append(["duplicate", -.4, 0, 0])
    docs = {"car": {"slotType": "main", "slots2": slots, "nodes": mounts}}
    for side, x in [("FL", .4), ("FR", -.4)]:
        if side == "FR" and not twin:
            continue
        if side == "FR" and other_x is not None:
            x = other_x
        own = "bucket" + side
        seat = {"slotType": "bucket" if common else "seat_" + side,
                "nodes": [nodes, {"group": "cushion"}, [own, 0 if common else x, 0, 1]],
                "flexbodies": [["mesh", "[group]:"],
                               ["shell", ["cushion"], {"pos": {"x": 0 if common else x, "y": 0, "z": 0}}]]}
        mount = "mountl" if side == "FL" else "mountr"
        if not common or bad_beam:
            seat["beams"] = [["id1:", "id2:"], [own, mount]]
        docs[other_name if side == "FR" and other_name else "bucket_" + side] = seat
    filename = "vehicles/acme/seats.jbeam"
    texts = {filename: json.dumps(docs)}
    index = core.build_part_body_index(texts)
    ctx = context_with_parts(index, {"demo": {}})
    ctx.jbeam_texts = texts
    ctx.selected_parts_cache.clear()
    ctx.pc_cache["demo.pc"] = {"mainPartName": "car", "parts": {
        "seat_FL": "bucket_FL", "seat_FR": "bucket_FR" if occupied else "",
    }}
    ctx.objects["shell"] = SimpleNamespace(dae_path="seats.dae", x=0, y=0, z=0)
    ctx.node_positions = core.build_node_position_index(texts)
    return ctx


def apply(ctx, rows):
    app = RecommendationsUIMixin()
    app.context, app.conversion = ctx, {}
    app._apply_recommendations(rows)
    return app.conversion


@pytest.mark.parametrize(("options", "action"), [
    ({"twin": True}, "authored"), ({}, "generate"), ({"common": True}, "shared"),
    ({"target": False}, "review"), ({"ambiguous": True}, "review"),
    ({"common": True, "bad_beam": True}, "review"),
])
def test_single_seat_proof_and_persisted_plan(options, action):
    ctx = vehicle(**options)
    rows = recommendation_rows(core, ctx, ["demo"], [])
    assert [r["action"] for r in rows] == [action]
    conversion = apply(ctx, rows)
    if action == "review":
        assert not conversion
        # 2026-11-30: A previously accepted rule rechecks the current fitment.
        core.set_side_pair(conversion, "bucket_FL@@/seat_FL/", "slot:seat_FR", kind="seat_slot")
        assert not core.slot_pair_plans_for_variants(ctx, conversion, ["demo"])
        return
    assert "parts" not in conversion
    core.set_side_pair(conversion, "other_bucket@@/seat_FL/", "slot:seat_FR", kind="seat_slot")
    assert len(core.normalized_side_pairs(json.loads(json.dumps(conversion))["sidePairs"])) == 2
    plan = core.slot_pair_plans_for_variants(ctx, conversion, ["demo"])["demo"]
    assert plan["clears"] == [{"slotId": "seat_FL", "slotPath": "/seat_FL/", "setEmpty": "1"}]
    dest, = plan["relocations"] if action == "generate" else plan["selections"]
    assert dest["slotPath"] == "/seat_FR/"
    assert dest["partId"] == ("bucket_FR" if action == "authored" else "bucket_FL")


def test_fitted_opposite_seat_is_preserved():
    ctx = vehicle(twin=True, occupied=True)
    assert not recommendation_rows(core, ctx, ["demo"], [])
    recipe = {}
    core.set_side_pair(recipe, "bucket_FL@@/seat_FL/", "slot:seat_FR", kind="seat_slot")
    assert not core.slot_pair_plans_for_variants(ctx, recipe, ["demo"])


@pytest.mark.parametrize(("other_x", "expected"), [(-.4, "authored"), (.4, "review")])
def test_compatible_matching_artwork_needs_opposite_placement(other_x, expected):
    ctx = vehicle(twin=True, other_name="alternative", other_x=other_x)
    row, = recommendation_rows(core, ctx, ["demo"], [])
    assert row["action"] == expected
    if expected == "authored":
        plan = core.slot_pair_plans_for_variants(ctx, apply(ctx, [row]), ["demo"])["demo"]
        assert [r["partId"] for r in plan["selections"]] == ["alternative"]
