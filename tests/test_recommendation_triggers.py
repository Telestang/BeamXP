"""2026-11-05: Source identity and resolved control ownership drive suggestions."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.recommendation_triggers import (
    _instance_views,
    _surface_hosts,
    add_trigger_recommendations,
)


def part(meshes=("button",), highlight="button", action="common:toggle_headlights", nodes=False):
    body = {
        "slotType": "controls",
        "flexbodies": [["mesh", "[group]:"], *[[mesh, ["dash"]] for mesh in meshes]],
        "triggers2": [
            ["id", "idRef:", "idX:", "idY:", "type", "size", "baseTranslation"],
            ["switch", "r", "x", "y", "sphere", .03, {"x": 0, "y": 0, "z": 0},
             {"mesh": highlight, "baseTranslationGlobal": {"x": 0, "y": 0, "z": 0}}],
        ],
        "triggerEventLinks2": [["triggerId:triggers2", "triggerInput", "inputAction"], ["switch", "action0", action]],
    }
    if nodes:
        body["nodes"] = [["id", "posX", "posY", "posZ"], ["r", 0, 0, 0]]
    return json.dumps(body)


def context(body):
    return SimpleNamespace(
        part_body_index={"controls": (body, "controls.jbeam")},
        node_positions={"r": (0, 0, 0), "x": (1, 0, 0), "y": (0, 1, 0)},
        preview_by_id={}, variant_dependent_meshes=set(),
    )


def box(at=(0, 0, 0), trigger="switch"):
    return {"key": (trigger, at), "trigger": trigger, "at": at, "centre": at, "parts": ["controls"]}


def recommend(ctx, meshes, rows, boxes=None, configs=(), hosts=None, volume=None, wheel_y=None):
    with patch("beamxp.hand_drive_ui.recommendation_triggers.trigger_hosts", return_value=hosts or {}):
        add_trigger_recommendations(ctx, meshes, configs, rows, boxes or [box()], volume, wheel_y)
    return [row for row in rows if row["kind"] == "trigger"]


@pytest.mark.parametrize("mode", [core.MODE_TRANSLATE, core.MODE_MIRROR])
def test_declared_highlight_recommends_live_follow_instead_of_copying_axes(mode):
    ctx = context(part())
    rows = [{"kind": "single", "object_id": "button", "mode": mode,
             "offset": .58, "offsetY": .12, "offsetZ": -.035},
            {"kind": "single", "object_id": "fascia", "mode": core.MODE_SKIP}]
    result = recommend(ctx, ["button", "fascia"], rows, hosts={0: "fascia"})[0]
    assert result["host_id"] == "button"
    assert result["mode"] == core.MODE_FOLLOW
    assert [result[key] for key in ("offset", "offsetY", "offsetZ")] == [None, None, None]
    assert result["confidence"] == "high"


def test_zero_x_with_y_movement_recommends_live_follow():
    rows = [{"kind": "single", "object_id": "button", "mode": core.MODE_TRANSLATE, "offset": 0, "offsetY": .1}]
    result = recommend(context(part()), ["button"], rows)[0]
    assert result["mode"] == core.MODE_FOLLOW
    assert result["offsetY"] is None


def test_explicit_attachment_on_a_protected_pair_also_recommends_follow():
    body = part().replace('"switch"', '"door_L"')
    result = recommend(context(body), ['button'], [], [{**box(trigger='door_L'), 'twinned': True}])[0]
    assert result['mode'] == core.MODE_FOLLOW
    assert result['host_id'] == 'button'


def test_same_trigger_id_is_joined_after_inherited_instance_placement():
    ctx = context(part(highlight="$controlMesh"))
    views = []
    boxes = []
    for mesh, y in (("button", 2), ("alternate", 5)):
        body = core.trigger_sections_as_instance(
            ctx.part_body_index["controls"][0], {"$controlMesh": mesh},
            [json.dumps({"nodeMove": {"x": 0, "y": y, "z": 0}})],
        )
        views.append(("controls", body))
        anchor, centre = core.authored_trigger_placements(body, ctx.node_positions)["switch"]
        assert anchor[1] == y
        boxes.append({**box(anchor), "centre": centre})
    rows = [{"kind": "single", "object_id": "button", "mode": core.MODE_TRANSLATE, "offset": .7},
            {"kind": "single", "object_id": "alternate", "mode": core.MODE_SKIP}]
    with patch.object(core, "selected_parts_for_config", return_value={}), \
            patch.object(core, "selected_node_positions_for_config", return_value=ctx.node_positions), \
            patch.object(core, "trigger_part_views", return_value=views):
        result = recommend(ctx, ["button", "alternate"], rows, boxes, configs=("trim",))
    assert [(row["trigger_key"][1][1], row["host_id"], row["mode"]) for row in result] == [
        (2, "button", core.MODE_FOLLOW), (5, "alternate", core.MODE_FOLLOW),
    ]


def test_conflicting_highlight_consumers_are_reviewed_not_arbitrarily_inherited():
    ctx = context(part(meshes=("button", "handle"), highlight=["button", "handle"]))
    rows = [{"kind": "single", "object_id": "button", "mode": core.MODE_TRANSLATE, "offset": .7},
            {"kind": "single", "object_id": "handle", "mode": core.MODE_MIRROR}]
    result = recommend(ctx, ["button", "handle"], rows, hosts={0: "button"})[0]
    assert result["review"]
    assert result["mode"] == core.MODE_SKIP
    assert result["host_id"] is None


def test_shared_frame_without_a_nearby_surface_does_not_copy_a_prop_pose():
    body = json.loads(part(highlight=None, nodes=True))
    body["props"] = [["func", "mesh", "idRef:", "idX:", "idY:"], ["steering", "wheel", "r", "x", "y"]]
    ctx = context(json.dumps(body))
    ctx.preview_by_id["wheel"] = {"bounds": ((1, 1, 1), (2, 2, 2))}
    rows = [{"kind": "single", "object_id": "wheel", "mode": core.MODE_TRANSLATE, "offset": .9}]
    result = recommend(ctx, ["wheel"], rows)[0]
    assert result["host_id"] is None
    assert result["offset"] is None
    assert result["confidence"] == "low"


def test_dedicated_panel_actions_can_bridge_a_box_surface_gap():
    ctx = context(part(meshes=("panel", "buttons"), highlight=None))
    for mesh in ("panel", "buttons"):
        ctx.preview_by_id[mesh] = {"bounds": ((-.1, -.1, -.08), (.1, .1, -.06))}
    rows = [{"kind": "single", "object_id": mesh, "mode": core.MODE_TRANSLATE, "offset": .45}
            for mesh in ("panel", "buttons")]
    result = recommend(ctx, ["panel", "buttons"], rows)[0]
    assert result["mode"] == core.MODE_FOLLOW
    assert result["offset"] is None
    assert "dedicated owner" in result["reason"]


def test_physical_dashboard_is_not_a_dedicated_passive_panel():
    ctx = context(part(meshes=("dash",), highlight=None, nodes=True))
    ctx.preview_by_id["dash"] = {"bounds": ((-.1, -.1, -.08), (.1, .1, -.06))}
    rows = [{"kind": "single", "object_id": "dash", "mode": core.MODE_TRANSLATE, "offset": .45}]
    result = recommend(ctx, ["dash"], rows)[0]
    assert result["host_id"] is None
    assert result["offset"] is None


def test_source_owned_surface_wins_over_an_unrelated_overlay():
    ctx = context(part(meshes=("button",), highlight=None, nodes=True))
    triangle = [[[-.02, -.02, 0], [.02, -.02, 0], [0, .02, 0]]]
    ctx.preview_by_id["button"] = {"bounds": ((-.02, -.02, 0), (.02, .02, 0))}
    rows = [{"kind": "single", "object_id": "button", "mode": core.MODE_TRANSLATE, "offset": .3},
            {"kind": "single", "object_id": "other_trim", "mode": core.MODE_MIRROR}]
    with patch("beamxp.hand_drive_ui.recommendation_triggers.geometry_for_ids", return_value={"button": {"triangles": triangle}}):
        result = recommend(ctx, ["button", "other_trim"], rows, hosts={0: "other_trim"})[0]
    assert result["host_id"] == "button"
    assert result["mode"] == core.MODE_FOLLOW


def test_fitted_child_control_beats_parent_fascia_and_unfitted_optional_mesh():
    ctx = context(part(meshes=("fascia",), highlight=None, nodes=True))
    surfaces = {}
    for mesh, width in (("fascia", .2), ("child_control", .02), ("optional_cargo", .01)):
        ctx.preview_by_id[mesh] = {"bounds": ((-width, -width, 0), (width, width, 0))}
        surfaces[mesh] = {"triangles": [[[-width, -width, 0], [width, -width, 0], [0, width, 0]]]}
    rows = [{"kind": "single", "object_id": "fascia", "mode": core.MODE_MIRROR},
            {"kind": "single", "object_id": "child_control", "mode": core.MODE_TRANSLATE, "offset": .4}]
    with patch.object(core, "selected_parts_for_config", return_value={}), \
            patch.object(core, "selected_node_positions_for_config", return_value=ctx.node_positions), \
            patch.object(core, "trigger_part_views", return_value=[("controls", ctx.part_body_index["controls"][0])]), \
            patch.object(core, "used_meshes_for_config", return_value={"fascia", "child_control"}), \
            patch("beamxp.hand_drive_ui.recommendation_triggers.geometry_for_ids", return_value=surfaces):
        result = recommend(ctx, list(surfaces), rows, configs=("trim",), hosts={0: "optional_cargo"})[0]
    assert result["host_id"] == "child_control"
    assert result["mode"] == core.MODE_FOLLOW
    assert result["offset"] is None


def test_unhosted_exterior_switch_stays_while_source_identifies_interior_release():
    ctx = context(part(highlight=None, action="hoodRelease"))
    result = recommend(ctx, [], [], [box(), box((0, 5, 0), "unidentified")], volume=(-1, 1), wheel_y=0)
    assert result[0]["mode"] == core.MODE_MIRROR
    assert result[0]["confidence"] == "high"
    assert result[1]["mode"] == core.MODE_SKIP


def test_sparse_context_and_nonfinite_boxes_are_safe():
    rows = []
    add_trigger_recommendations(object(), [], (), rows, [box(), box((float("nan"), 0, 0))], None, None)
    assert len(rows) == 1
    assert rows[0]["confidence"] == "low"


def test_fallback_search_only_receives_boxes_without_a_source_or_surface_host():
    ctx = context(part())
    rows = [{"kind": "single", "object_id": "button", "mode": core.MODE_TRANSLATE, "offset": .3}]
    boxes = [box(), box((.5, 0, 0), "unknown")]
    with patch("beamxp.hand_drive_ui.recommendation_triggers.trigger_hosts", return_value={0: "other"}) as search:
        add_trigger_recommendations(ctx, ["button", "other"], (), rows, boxes, None, None)
    assert search.call_args.args[2] == [boxes[1]]
    assert [row["host_id"] for row in rows if row["kind"] == "trigger"] == ["button", "other"]
    with patch("beamxp.hand_drive_ui.recommendation_triggers.trigger_hosts") as search:
        add_trigger_recommendations(ctx, ["button"], (), rows[:1], boxes[:1], None, None)
    search.assert_not_called()


def test_instance_cache_preserves_dotted_component_and_dynamic_mesh_changes():
    body = json.loads(part(highlight="$controlMesh"))
    body["triggers2"][1][-1]["disable"] = "$=$components.enabled ~= true"
    ctx = context(json.dumps(body))
    dependencies, resolved = {}, {}
    counts = []
    targets = []
    with patch.object(core, "trigger_sections_as_instance", wraps=core.trigger_sections_as_instance) as resolve:
        for enabled, mesh, unrelated in ((False, "button", 1), (True, "button", 1),
                                         (True, "button", 99), (True, "alternate", 99)):
            selected = {"parts": ["controls"], "part_variables": {"controls": {
                "$components.enabled": enabled, "$controlMesh": mesh, "$unrelated": unrelated,
            }}}
            views = _instance_views(ctx, selected, dependencies, resolved)
            rows = list(core.iter_jbeam_table_rows(core.transform_helpers.extract_named_array(views[0][1], "triggers2")))
            counts.append(len(rows))
            targets.append(rows[0]["mesh"] if rows else None)
        assert resolve.call_count == 3
    assert counts == [0, 1, 1, 1]
    assert targets == [None, "button", "button", "alternate"]


def test_instance_evidence_resolves_action_and_prop_frame_changes_and_disabled_links():
    body = json.loads(part(action="$components.action"))
    body["props"] = [["func", "mesh", "idRef:", "idX:", "idY:"], ["lights", "$controlMesh", "$anchor", "x", "y"]]
    body["triggerEventLinks2"][1].append({"disable": "$=$components.disabled == true"})
    ctx = context(json.dumps(body))
    dependencies, resolved = {}, {}
    results = []
    with patch.object(core, "trigger_sections_as_instance", wraps=core.trigger_sections_as_instance) as resolve:
        for action, anchor, disabled in (("common:horn", "r", False), ("common:parkingbrake", "r", False),
                                         ("common:parkingbrake", "other", False), ("common:parkingbrake", "other", True)):
            selected = {"parts": ["controls"], "part_variables": {"controls": {
                "$components.action": action, "$anchor": anchor, "$controlMesh": "button", "$components.disabled": disabled,
            }}}
            view = _instance_views(ctx, selected, dependencies, resolved)[0][1]
            links = list(core.iter_jbeam_table_rows(core.transform_helpers.extract_named_array(view, "triggerEventLinks2")))
            props = list(core.iter_jbeam_table_rows(core.transform_helpers.extract_named_array(view, "props")))
            results.append((links[0]["inputAction"] if links else None, props[0]["idRef:"], props[0]["mesh"]))
        assert resolve.call_count == 4
    assert results == [("common:horn", "r", "button"), ("common:parkingbrake", "r", "button"),
                       ("common:parkingbrake", "other", "button"), (None, "other", "button")]


def test_surface_cache_separates_scope_and_point_and_reuses_filled_query():
    ctx = context(part())
    surfaces = {}
    for mesh, x in (("one", 0), ("two", .1)):
        ctx.preview_by_id[mesh] = {"bounds": ((x-.02, -.02, 0), (x+.02, .02, 0))}
        surfaces[mesh] = {"triangles": [[[x-.02, -.02, 0], [x+.02, -.02, 0], [x, .02, 0]]]}
    with patch("beamxp.hand_drive_ui.recommendation_triggers.geometry_for_ids", return_value=surfaces) as load:
        requests = {0: ({"one", "two"}, (0, 0, 0)), 1: ({"one", "two"}, (.1, 0, 0))}
        assert _surface_hosts(ctx, requests) == {0: "one", 1: "two"}
        assert load.call_args.args[1] == {"one", "two"}
        assert _surface_hosts(ctx, requests) == {0: "one", 1: "two"}
        assert load.call_count == 1
        assert _surface_hosts(ctx, {0: ({"two"}, (0, 0, 0))}) == {0: None}


@pytest.mark.parametrize(("extra_gap", "host"), [(.005999, "button"), (.006001, "fascia")])
def test_batched_eligible_queries_preserve_six_mm_small_surface_preference(extra_gap, host):
    ctx = context(part())
    surfaces = {}
    for mesh, radius, z in (("fascia", .1, 0), ("button", .02, -extra_gap), ("far", .01, -.021)):
        ctx.preview_by_id[mesh] = {"bounds": ((-radius, -radius, z), (radius, radius, z))}
        surfaces[mesh] = {"triangles": [[[-radius, -radius, z], [radius, -radius, z], [0, radius, z]]]}
    with patch("beamxp.hand_drive_ui.recommendation_triggers.geometry_for_ids", return_value=surfaces) as load:
        requests = {0: (set(surfaces), (0, 0, .02)), 1: ({"fascia"}, (0, 0, .02))}
        assert _surface_hosts(ctx, requests) == {0: host, 1: "fascia"}
        load.assert_called_once_with(ctx, {"button", "fascia"})


def test_surface_host_retries_after_partial_shape_read():
    from beamxp.hand_drive_ui.recommendation_archives import report_shape_failures

    ctx = context(part())
    ctx.preview_by_id["button"] = {"bounds": ((-.02, -.02, 0), (.02, .02, 0))}
    request = {0: ({"button"}, (0, 0, 0))}
    def busy(_ctx, _meshes):
        report_shape_failures({("source.zip", "part.dts")})
        return {}
    with patch("beamxp.hand_drive_ui.recommendation_triggers.geometry_for_ids", busy):
        assert _surface_hosts(ctx, request) == {0: None}
    surface = [[[-.02, -.02, 0], [.02, -.02, 0], [0, .02, 0]]]
    with patch("beamxp.hand_drive_ui.recommendation_triggers.geometry_for_ids", return_value={"button": {"triangles": surface}}):
        assert _surface_hosts(ctx, request) == {0: "button"}
