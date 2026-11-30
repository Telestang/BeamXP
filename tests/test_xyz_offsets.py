"""2026-11-04: Per-axis edits persist and agree between preview and export."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_preview_payload import context, conversion_with
from test_transform_hotkeys import AT, ROW_ID, Harness, RealTargetsHarness

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.shared import offset_display
from beamxp.hand_drive_ui.windowing import WindowingMixin


def test_typing_into_new_offset_cell_reaches_the_editor_immediately():
    import tkinter as tk
    from tkinter import ttk

    class Editor(RealTargetsHarness, WindowingMixin):
        pass

    mesh = "vivace_pedal_brake"
    app = Editor([mesh])
    app.part_settings[mesh] = {"mode": core.MODE_TRANSLATE, "translateOffset": .8}
    app._tree_combo_editor = app._tree_combo_focus_after_id = None
    root = tk.Tk()
    try:
        root.attributes("-alpha", 0)
        app.part_filter_entry = ttk.Entry(root)
        app.part_filter_entry.pack()
        app.focus_get = root.focus_get
        root.bind_all("<Button-1>", app._clear_part_filter_focus_on_click, add="+")
        tree = app.part_tree = ttk.Treeview(root, columns=("offset",), show="headings")
        tree.pack()
        row = mesh + "@@2"
        tree.insert("", "end", iid=row, values=("0.800000",))
        tree.bind("<Button-1>", app._part_click)
        tree.bind("<Double-1>", app._part_double_click)
        root.update()
        app.part_filter_entry.focus_force()
        root.update()
        x, y, width, height = tree.bbox(row, "offset")
        click = {"x": x + width // 2, "y": y + height // 2}
        for times, keys, draft, finish in (((100,), ("period", "7", "4"), ".74", "Return"),
                                           ((1000, 1100), ("9",), "9", "Escape")):
            app.part_filter_entry.focus_set()
            root.update()
            for when in times:
                tree.event_generate("<ButtonPress-1>", **click, time=when)
                tree.event_generate("<ButtonRelease-1>", **click, time=when + 10)
            if len(times) == 2:
                # 2026-11-26: The app-wide filter click handler used to give
                # focus back to the tree after the double-click opened the cell.
                root.update()
            for key in keys:
                root.event_generate(f"<KeyPress-{key}>")
            assert app._tree_combo_editor.get() == draft
            root.event_generate(f"<KeyPress-{finish}>")
            root.update()
            assert app._tree_combo_editor is None
            assert app.part_settings[mesh]["translateOffset"] == .74
    finally:
        root.destroy()


@pytest.mark.parametrize('mode', [core.MODE_TRANSLATE, core.MODE_MIRROR])
@pytest.mark.parametrize('hand,sign', [(core.HAND_LHD, -1), (core.HAND_RHD, 1)])
def test_preview_xyz_keeps_x_direction_and_original_layout(tmp_path, mode, hand, sign):
    ctx = context(tmp_path)
    conversion = conversion_with({'mesh_L': {'mode': mode, 'translateOffset': .2,
                                           'translateOffsetY': -.08, 'translateOffsetZ': .03}})
    conversion['variants']['trim']['sourceHandOverride'] = hand
    payload = core.full_vehicle_preview_payload(ctx, conversion, 'trim', tmp_path/'preview')
    instance = next(item for item in payload['instances'] if item['mesh'] == 'mesh_L')
    matrix = np.array(instance['matrix']).reshape(4, 4)
    stock = np.array(instance['stock_matrix']).reshape(4, 4)
    assert matrix[:3, 3] == pytest.approx([(.7 if mode == core.MODE_TRANSLATE else -.7)+sign*.2, -.08, .03])
    assert stock[:3, 3] == pytest.approx([.7, 0, 0])


def test_mixed_selection_edits_one_axis_and_preserves_other_axes():
    app = Harness()
    app.add_part('control', core.MODE_MIRROR)
    app.part_settings['control']['translateOffset'] = .2
    app.add_trigger(ROW_ID, 'button', AT)
    core.set_trigger_mode(app.conversion, 'button', AT, core.MODE_MIRROR)
    app._refresh_triggers()
    app.trigger_tree.selection_set([ROW_ID])
    app._apply_offset_to_selection('-.04', 'Y')
    app._apply_offset_to_selection('.01', 'Z')
    assert app.part_settings['control']['translateOffset'] == .2
    assert app.part_settings['control']['translateOffsetY'] == -.04
    assert app.part_settings['control']['translateOffsetZ'] == .01
    assert core.trigger_offset_map(app.conversion, 'Y')[('button', AT)] == -.04
    assert core.trigger_offset_map(app.conversion, 'Z')[('button', AT)] == .01
    app._apply_offset_to_selection('', 'Y')
    assert app.part_settings['control']['translateOffsetY'] is None
    assert not core.trigger_offset_map(app.conversion, 'Y')
    assert core.trigger_offset_map(app.conversion, 'Z')


def test_axis_values_survive_skip_and_sparse_config_round_trip(tmp_path):
    ctx = context(tmp_path)
    conversion = conversion_with({'mesh_L': {'mode': core.MODE_SKIP, 'translateOffsetY': -.1, 'translateOffsetZ': .2}})
    sparse = core.sparse_part_settings(ctx, conversion)
    assert sparse['mesh_L']['translateOffsetY'] == -.1
    merged = core.merge_with_current_inventory(ctx, {**conversion, 'parts': sparse})
    assert merged['parts']['mesh_L']['translateOffsetZ'] == .2
    core.set_trigger_mode(conversion, 'control', (0, 0, 0), core.MODE_MIRROR)
    core.set_trigger_offset(conversion, 'control', (0, 0, 0), -.04, 'Y')
    core.set_trigger_offset(conversion, 'control', (0, 0, 0), .1, 'Z')
    core.set_trigger_mode(conversion, 'control', (0, 0, 0), core.MODE_SKIP)
    core.set_trigger_mode(conversion, 'control', (0, 0, 0), core.MODE_MIRROR)
    assert core.trigger_offset_map(conversion, 'Y') == {('control', (0, 0, 0)): -.04}
    assert core.trigger_offset_map(conversion, 'Z') == {('control', (0, 0, 0)): .1}


@pytest.mark.parametrize('mode', [core.MODE_MIRROR, core.MODE_TRANSLATE])
def test_baked_offsets_are_vehicle_space_under_rotated_placement(mode):
    placement = core.multiply_matrix(core.translation_matrix((.2, .3, .4)), core.rotation_z_matrix(35))
    spec = core.BakedMeshSpec('mesh', 'mesh', 'out', core.HAND_RHD, mode, placement, True)
    identity = core.translation_matrix((0, 0, 0))
    before = np.array(core.baked_dae_matrix(identity, spec, {'mesh': .5}))
    shifted = replace(spec, translation_offset=(0, .12, -.07))
    after = np.array(core.baked_dae_matrix(identity, shifted, {'mesh': .5}))
    before_world, after_world = np.array(placement) @ before, np.array(placement) @ after
    assert after_world[:3, 3]-before_world[:3, 3] == pytest.approx([0, .12, -.07])
    assert after_world[:3, :3] == pytest.approx(before_world[:3, :3])


def test_explicit_trigger_xyz_matches_rewritten_world_position():
    nodes = {'a': (0, 0, 0), 'b': (1, 0, 0), 'c': (0, 1, 0)}
    body = '''"part": {"slotType":"main", "triggers2":[
        ["id", "idRef:", "idX:", "idY:", "type", "size", "baseTranslation"],
        ["control", "a", "b", "c", "box", {"x":.1,"y":.1,"z":.1}, {"x":.2,"y":.3,"z":.4}],
    ]}'''
    pos = core.authored_trigger_positions(body, nodes)['control']
    conversion = {'delta': {'manual': True, 'magnitude': .7}, 'triggers': []}
    core.set_trigger_mode(conversion, 'control', pos, core.MODE_MIRROR)
    core.set_trigger_offset(conversion, 'control', pos, -.08, 'Y')
    core.set_trigger_offset(conversion, 'control', pos, .03, 'Z')
    follows = core.trigger_modes_for_part(conversion, SimpleNamespace(node_positions=nodes), body, nodes, core.HAND_RHD)
    array = core.transform_helpers.extract_named_array(body, 'triggers2')
    rewritten = core.rewrite_triggers(array, nodes, {}, follows=follows)
    target = core.authored_trigger_positions('"p": {"triggers2":'+rewritten+'}', nodes)['control']
    assert target == pytest.approx((-pos[0], pos[1]-.08, pos[2]+.03))


def test_yz_blank_has_no_auto_delta_and_invalid_edits_are_rejected():
    assert offset_display(core.MODE_TRANSLATE, None, manual_delta=True, axis='Y') == 'None'
    assert offset_display(core.MODE_SKIP, .2, manual_delta=False, axis='Z') == 'N/A'
    app = Harness()
    app.add_part('control', core.MODE_MIRROR)
    app._apply_offset_to_selection('nan', 'Y')
    assert app.errors
    assert 'translateOffsetY' not in app.part_settings['control']


def test_disabled_dashboard_control_remains_in_export_scope(tmp_path):
    ctx = context(tmp_path)
    body, path = ctx.part_body_index['panel_L']
    ctx.part_body_index = {**ctx.part_body_index, 'panel_L': (body.replace('"pos":', '"disable":true, "pos":'), path)}
    assert 'mesh_L' not in core.mesh_roles_for_config(ctx, 'trim')[2]
    assert 'mesh_L' in core.generated_mesh_scope(ctx, ['trim'], {})


def test_automatic_trigger_preview_follows_corrected_prop(tmp_path):
    ctx = context(tmp_path)
    body = '''"panel_L": {"slotType":"panel_L",
        "nodes":[["id","posX","posY","posZ"], ["a",0,0,0], ["b",1,0,0], ["c",0,1,0]],
        "props":[["func","mesh","idRef:","idX:","idY:","baseRotation","rotation","translation","min","max","offset","multiplier"],
            ["rpm","mesh_L","a","b","c",{},{},{},0,1,0,1,{"baseTranslationGlobal":{"x":.2,"y":.3,"z":.4}}]],
        "triggers2":[["id","idRef:","idX:","idY:","type","size","baseTranslation"],
            ["control","a","b","c","box",{"x":.1,"y":.1,"z":.1},{"x":.2,"y":.3,"z":-.4}]],
    }'''
    ctx.part_body_index = {**ctx.part_body_index, 'panel_L': (body, 'controls.jbeam')}
    conversion = conversion_with({'mesh_L': {'mode': core.MODE_MIRROR, 'translateOffsetY': -.08, 'translateOffsetZ': .03}})
    selected = core.selected_parts_for_config(ctx, 'trim')
    boxes = core.preview_trigger_boxes(ctx, conversion, selected)
    assert len(boxes) == 1
    box = boxes[0]
    original = np.array(box['vertices_stock'])
    assert box['vertices'] == pytest.approx(original*[-1, 1, 1]+[0, -.08, .03])
