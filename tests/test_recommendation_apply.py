"""2026-11-05: Applying recommendations preserves the final host's full pose."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.recommendations_ui import RecommendationsUIMixin
from tests.test_preview_payload import context as preview_context

AT = (.2, .3, .4)


def app(parts=None):
    result = SimpleNamespace(conversion={"parts": parts or {}, "triggers": []})
    result._part_settings = lambda mesh: result.conversion["parts"].setdefault(mesh, {})
    result._get_part_setting = lambda mesh, field, default: result.conversion["parts"].get(mesh, {}).get(field, default)
    result._apply_single_part_mode = lambda mesh, mode: result._part_settings(mesh).update(mode=mode)
    return result


def trigger(mode=core.MODE_TRANSLATE, **extras):
    return {"kind": "trigger", "object_id": "switch", "trigger_key": ("switch", AT), "mode": mode, **extras}


def test_outward_wheel_offset_reset_requires_explicit_dialog_selection():
    from tests.test_table_updates import RecommendationHarness

    saved = {"0": {"mode": core.MODE_TRANSLATE, "translateOffset": -.68, "translateOffsetY": .02},
             "1": {"mode": core.MODE_TRANSLATE, "translateOffset": -.3},
             "2": {"mode": core.MODE_TRANSLATE, "translateOffset": .5}}
    ui = app(saved)
    rows = [{"object_id": mesh, "mode": core.MODE_TRANSLATE, "wheel_station_auto": mesh != "1"} for mesh in saved]
    RecommendationsUIMixin._apply_recommendations(ui, rows)
    assert saved["0"]["translateOffset"] == -.68
    dialog = RecommendationHarness()
    dialog._get_part_setting = ui._get_part_setting
    dialog._handle_recommendations_success((1, dialog.context, rows))
    proposal = dialog.recommendation_rows["rec_0"]
    values = dialog._recommendation_row_values["rec_0"]
    assert (values[0], values[6], values[7]) == ("N", "Auto", "Move (-0.680)")
    assert "reset_move_x" not in rows[0]
    assert all("reset_move_x" not in dialog.recommendation_rows[i] for i in ("rec_1", "rec_2"))
    assert saved["0"]["translateOffset"] == -.68
    RecommendationsUIMixin._apply_recommendations(ui, [proposal])
    assert saved["0"] == {"mode": core.MODE_TRANSLATE, "translateOffset": None, "translateOffsetY": .02}
    assert saved["1"]["translateOffset"] == -.3 and saved["2"]["translateOffset"] == .5


def test_follow_saves_attachment_without_freezing_host_offsets():
    ui = app({'control': {'mode': core.MODE_MIRROR, 'translateOffset': .4}})
    RecommendationsUIMixin._apply_recommendations(ui, [trigger(core.MODE_FOLLOW, host_id='control')])
    assert ui.conversion['triggers'][0] == {'id': 'switch', 'at': list(AT), 'mode': core.MODE_FOLLOW, 'host': 'control'}


@pytest.mark.parametrize("mode", [core.MODE_TRANSLATE, core.MODE_MIRROR])
def test_apply_sets_and_clears_all_trigger_axes(mode):
    ui = app()
    RecommendationsUIMixin._apply_recommendations(ui, [trigger(mode, offset=.6, offsetY=.12, offsetZ=-.035)])
    assert ui.conversion["triggers"][0] == {
        "id": "switch", "at": list(AT), "mode": mode, "offset": .6, "offsetY": .12, "offsetZ": -.035,
    }
    RecommendationsUIMixin._apply_recommendations(ui, [trigger(mode)])
    assert ui.conversion["triggers"][0] == {"id": "switch", "at": list(AT), "mode": mode}


@pytest.mark.parametrize("mode", [core.MODE_TRANSLATE, core.MODE_MIRROR])
def test_trigger_inherits_retained_host_axes_with_explicit_override(mode):
    ui = app({"control": {"mode": mode, "translateOffset": .4, "translateOffsetY": .08, "translateOffsetZ": -.03}})
    RecommendationsUIMixin._apply_recommendations(ui, [trigger(mode, host_id="control", offsetY=.12)])
    result = ui.conversion["triggers"][0]
    assert [result[field] for field in ("offset", "offsetY", "offsetZ")] == [.4, .12, -.03]


def test_trigger_does_not_adopt_offsets_from_an_unaccepted_different_host_mode():
    ui = app({"control": {"mode": core.MODE_TRANSLATE, "translateOffset": .8, "translateOffsetY": .2}})
    RecommendationsUIMixin._apply_recommendations(ui, [trigger(core.MODE_MIRROR, host_id="control")])
    assert ui.conversion["triggers"][0] == {"id": "switch", "at": list(AT), "mode": core.MODE_MIRROR}


def test_modal_sort_cannot_apply_trigger_before_final_mesh_pose():
    ui = app({"control": {"mode": core.MODE_TRANSLATE, "translateOffset": .8}})
    rows = [trigger(core.MODE_MIRROR, host_id="control"),
            {"kind": "single", "object_id": "control", "mode": core.MODE_MIRROR,
             "offset": .1, "offsetY": .12, "offsetZ": -.035}]
    RecommendationsUIMixin._apply_recommendations(ui, rows)
    host = ui.conversion["parts"]["control"]
    result = ui.conversion["triggers"][0]
    assert host["mode"] == result["mode"] == core.MODE_MIRROR
    assert [host[field] for field in ("translateOffset", "translateOffsetY", "translateOffsetZ")] == [.1, .12, -.035]
    assert [result[field] for field in ("offset", "offsetY", "offsetZ")] == [.1, .12, -.035]


def test_modal_sort_cannot_apply_texture_fix_before_accepted_mirror():
    ui = app({"control": {"mode": core.MODE_SKIP}})
    ui._texture_correction_editable = lambda mesh: ui._get_part_setting(mesh, "mode", None) == core.MODE_MIRROR
    rows = [{"kind": "texture", "object_id": "control", "mode": core.MODE_MIRROR},
            {"kind": "single", "object_id": "control", "mode": core.MODE_MIRROR}]
    RecommendationsUIMixin._apply_recommendations(ui, rows)
    assert ui.conversion["parts"]["control"][core.PART_TEXTURE_CORRECTION_KEY] is True


def test_zero_x_with_yz_survives_save_and_skip_round_trip_then_cleans_up():
    ui = app()
    RecommendationsUIMixin._apply_recommendations(ui, [trigger(offset=0, offsetY=.12, offsetZ=-.035)])
    assert core.trigger_mode_map(ui.conversion)[("switch", AT)] == core.MODE_TRANSLATE
    assert core.trigger_offset_map(ui.conversion)[("switch", AT)] == 0
    ui.conversion = json.loads(json.dumps(ui.conversion))
    core.set_trigger_mode(ui.conversion, "switch", AT, core.MODE_SKIP)
    core.set_trigger_mode(ui.conversion, "switch", AT, core.MODE_TRANSLATE)
    assert core.trigger_offset_map(ui.conversion)[("switch", AT)] == 0
    core.set_trigger_offset(ui.conversion, "switch", AT, None, "Y")
    assert core.trigger_offset_map(ui.conversion)[("switch", AT)] == 0
    core.set_trigger_offset(ui.conversion, "switch", AT, None, "Z")
    assert core.trigger_offset_map(ui.conversion) == {}
    assert "offset" not in ui.conversion["triggers"][0]
    assert core.trigger_offset_value(0) is None
    RecommendationsUIMixin._apply_recommendations(ui, [trigger(offset=0)])
    assert core.trigger_mode_map(ui.conversion)[("switch", AT)] == core.MODE_SKIP


@pytest.mark.parametrize("hand", [core.HAND_RHD, core.HAND_LHD])
def test_zero_x_recommendation_agrees_in_preview_and_rewritten_jbeam(tmp_path, hand):
    ctx = preview_context(tmp_path)
    nodes = {"r": (0, 0, 0), "x": (1, 0, 0), "y": (0, 1, 0)}
    body = '''"panel_L": {"slotType":"panel_L",
        "nodes":[["id","posX","posY","posZ"],["r",0,0,0],["x",1,0,0],["y",0,1,0]],
        "triggers2":[["id","idRef:","idX:","idY:","type","size","baseTranslation"],
        ["switch","r","x","y","sphere",.03,{"x":.2,"y":.3,"z":.4}]]}'''
    ctx.part_body_index = {**ctx.part_body_index, "panel_L": (body, "controls.jbeam")}
    ctx.node_positions = nodes
    at = core.authored_trigger_positions(body, nodes)["switch"]
    ui = app()
    ui.conversion["delta"] = {"manual": True, "magnitude": .7}
    RecommendationsUIMixin._apply_recommendations(ui, [trigger(trigger_key=("switch", at), offset=0, offsetY=.12, offsetZ=-.035)])
    selected = core.selected_parts_for_config(ctx, "trim")
    preview = core.preview_trigger_boxes(ctx, ui.conversion, selected, hand, node_positions=nodes)[0]
    delta = np.asarray(preview["vertices"]) - np.asarray(preview["vertices_stock"])
    assert delta == pytest.approx(np.broadcast_to([0, .12, -.035], delta.shape))
    follows = core.trigger_modes_for_part(ui.conversion, ctx, body, nodes, hand)
    rewritten = core.rewrite_triggers(core.transform_helpers.extract_named_array(body, "triggers2"), nodes, {}, follows=follows)
    target = core.authored_trigger_positions('"p":{"triggers2":' + rewritten + '}', nodes)["switch"]
    assert target == pytest.approx(np.asarray(at) + [0, .12, -.035])
