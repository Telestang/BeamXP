"""2026-11-14: Diagnostic changes must not resize the preview canvas."""

import gc
import tkinter as tk
from tkinter import ttk
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp import mesh_preview
from beamxp.hand_drive_ui.exhaust_workflow import ExhaustWorkflowMixin
from beamxp.hand_drive_ui.layout import LayoutMixin
from beamxp.hand_drive_ui.steering_workflow import SteeringWorkflowMixin
from beamxp.hand_drive_ui.vehicle_workflow import VehicleWorkflowMixin


@pytest.fixture
def root():
    # 2026-11-14: Release old widget/variable cycles outside Tcl initialization.
    gc.collect()
    root = tk.Tk()
    ttk.Style(root).theme_use("clam")
    root.attributes("-alpha", 0)
    yield root
    root.destroy()
    gc.collect()


@pytest.mark.parametrize("width", [730, 940])
def test_diagnostics_keep_preview_size_and_long_text_scrolls(width, monkeypatch, root):
    root.geometry(f"{width}x750")
    errors = []
    root.report_callback_exception = lambda *args: errors.append(args)
    app = SimpleNamespace()
    for name in ("preview_output", "auto_delta", "manual_delta", "plate_choice", "steering_ref",
                 "exhaust_mesh", "exhaust_status", "structure_tolerance"):
        setattr(app, f"{name}_var", tk.StringVar(root))
    for name in ("manual_delta_enabled", "rear_window_sticker_var", "fix_jbeam_structures_var", "exhaust_enabled_var"):
        setattr(app, name, tk.BooleanVar(root))
    for name in ("_wire_preview_output_popdown", "_preview_output_selected", "_manual_delta_toggled",
                 "_commit_delta_from_ui", "_main_plate_choice_changed", "_open_plate_library",
                 "_rear_window_sticker_changed", "_structure_tolerance_changed", "_fix_jbeam_structures_changed",
                 "_start_build", "_start_blender_preview", "_start_steering_ref_pick", "_exhaust_changed",
                 "_start_exhaust_pick", "_edit_pipe_list", "_open_jbeam_suggestions"):
        setattr(app, name, Mock())
    app._build_steering_ref_controls = lambda parent: SteeringWorkflowMixin._build_steering_ref_controls(app, parent)
    app._build_exhaust_controls = lambda parent: ExhaustWorkflowMixin._build_exhaust_controls(app, parent)
    monkeypatch.setattr(mesh_preview, "create_renderer", Mock)
    monkeypatch.setattr(mesh_preview.MeshPreview, "request_render", lambda self: None)
    viewer = None
    try:
        root.columnconfigure(0, weight=1)
        LayoutMixin._build_right_panel(app, root)
        viewer = mesh_preview.MeshPreview(app.viewer_holder, diagnostics=app.preview_diagnostics)
        viewer.grid(row=0, column=0, sticky="nsew")
        app.steering_ref_var.set("steeringwheel")
        app.auto_delta_var.set("2.230649")
        app.exhaust_mesh_var.set("exhaust_pipe")
        root.update()
        initial = viewer.canvas.winfo_width(), viewer.canvas.winfo_height()
        controls = app.preview_output_combo.master
        assert controls.winfo_reqheight() < 180
        assert controls.winfo_reqwidth() <= width
        assert app.exhaust_change_button.winfo_rootx() + app.exhaust_change_button.winfo_width() <= root.winfo_rootx() + width
        assert app.rear_window_sticker_check.winfo_rooty() == app.fix_jbeam_structures_check.winfo_rooty()
        assert abs(app.exhaust_enabled_check.winfo_rooty() - app.fix_jbeam_structures_check.winfo_rooty()) <= 2
        viewer.renderer.structures.model = None
        for state, label in [('working', ' (working)'), ('failed', ' (failed)'), ('ready', '')]:
            viewer.set_structure_preview(None, 'Diagnostic status', state=state)
            root.update()
            assert viewer.structure_label_var.get() == 'JBeam / Nodes' + label
            assert (viewer.canvas.winfo_width(), viewer.canvas.winfo_height()) == initial
        viewer.set_structure_preview(None, 'Updating JBeam overlay…', state='working')
        viewer.structure_var.set(False)
        viewer._toggle_structures()
        assert viewer.structure_label_var.get() == 'JBeam / Nodes'
        for message in ("Preparing textures", "A long diagnostic " * 120, "first\nsecond\nthird\nfourth\nfifth", ""):
            viewer.texture_status_var.set(message)
            viewer.structure_status_var.set("Selected mesh: Visual only. " * 20)
            app.exhaust_status_var.set(message)
            viewer.structure_var.set(bool(message))
            viewer._toggle_structures()
            root.update()
            assert (viewer.canvas.winfo_width(), viewer.canvas.winfo_height()) == initial
            assert bool(viewer.proposals_check.winfo_ismapped()) == bool(message)
            if message:
                assert app.preview_diagnostics.text.yview()[1] < 1
                assert "Selected mesh" in app.preview_diagnostics.text.get("1.0", "end")
            else:
                assert app.preview_diagnostics.text.get("1.0", "end").strip() == ""
        viewer.on_structure_toggle = Mock()
        viewer.structure_var.set(True)
        viewer._toggle_structures()
        viewer.proposals_check.invoke()
        assert viewer.show_proposals
        viewer.on_structure_toggle.assert_called_once()
        viewer.structure_var.set(False)
        viewer._toggle_structures()
        assert not viewer.show_proposals
        texture_var = viewer.texture_status_var
        viewer.destroy()
        viewer = None
        texture_var.set("Old vehicle must not report into the new preview")
        root.update()
        assert not app.preview_diagnostics.text.get("1.0", "end").strip()
        assert not errors
    finally:
        if viewer is not None:
            viewer.destroy()


@pytest.mark.parametrize("quality", [None, "fast", "veryfast", "basic"])
def test_loading_old_quality_uses_basic_without_changing_other_settings(quality):
    app = SimpleNamespace(conversion={"textureQuality": quality, "parts": {"cab": {"mode": "mirror"}}})
    VehicleWorkflowMixin._sync_texture_quality_to_ui(app)
    assert app.conversion == {"textureQuality": "basic", "parts": {"cab": {"mode": "mirror"}}}
