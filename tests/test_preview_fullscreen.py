import gc
import sys
import time
import tkinter as tk
from tkinter import ttk
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image
from test_textured_preview import CAMERA
from test_textured_preview import textured_renderer as _textured_renderer

from beamxp import mesh_preview, preview_window
from beamxp.preview_antialias import SUBPIXEL_OFFSETS
from beamxp.preview_vehicle_state import RENDER_STATES

textured_renderer = _textured_renderer


def _test_root():
    # 2026-12-09: Finalize earlier test windows on the Tk thread before the
    # screenshot worker can trigger collection of their widget/variable cycles.
    gc.collect()
    return tk.Tk()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows monitor placement")
@pytest.mark.parametrize("editor_state", ["normal", "zoomed"])
def test_fullscreen_follows_the_conversion_window_across_monitors(monkeypatch, editor_state):
    import ctypes
    from ctypes import wintypes

    monitors = []
    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HANDLE, wintypes.HDC,
                                  ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

    @callback
    def collect(_monitor, _dc, bounds, _data):
        rect = bounds.contents
        monitors.append((rect.left, rect.top, rect.right, rect.bottom))
        return True

    root = _test_root()
    try:
        user32 = ctypes.windll.user32
        assert user32.EnumDisplayMonitors(None, None, collect, 0) and monitors
        user32.GetWindow.restype = wintypes.HWND
        monkeypatch.setattr(mesh_preview, "create_renderer", Mock)
        viewer = mesh_preview.MeshPreview(root)
        viewer.request_render = Mock()
        viewer.grid(row=0, column=0, sticky="nsew")
        preview_window.bind_preview_shortcuts(root, lambda: viewer)
        root.update()
        for left, top, right, bottom in monitors:
            if root.state() == "zoomed":
                root.state("normal")
                root.update()
            root.geometry(f"640x480+{left + 32}+{top + 32}")
            root.update()
            if editor_state == "zoomed":
                root.state("zoomed")
                root.update()
            source_geometry = root.geometry()
            assert preview_window.monitor_bounds(root) == (left, top, right, bottom)
            viewer.canvas.focus_force()
            viewer.canvas.event_generate("<F11>")
            root.update()
            assert (viewer.frame.winfo_rootx(), viewer.frame.winfo_rooty(),
                    viewer.frame.winfo_width(), viewer.frame.winfo_height()) == (
                        left, top, right - left, bottom - top)
            assert (preview_window.monitor_bounds(viewer.frame, native_pixels=True)
                    == preview_window.monitor_bounds(root, native_pixels=True))
            preview_hwnd = int(tk.Wm.frame(viewer.frame), 0)
            assert user32.GetWindow(wintypes.HWND(preview_hwnd), 4) == int(root.wm_frame(), 0)  # GW_OWNER
            assert root.tk.getboolean(root.tk.call("wm", "stackorder", viewer.frame, "isabove", root))
            root.lift()
            root.update()
            assert root.tk.getboolean(root.tk.call("wm", "stackorder", viewer.frame, "isabove", root))
            viewer.canvas.event_generate("<Escape>")
            root.update()
            assert viewer.canvas.winfo_toplevel() is root and root.geometry() == source_geometry
            assert root.state() == editor_state
        viewer.destroy()
    finally:
        root.destroy()


def test_fullscreen_shortcuts_capture_and_restore(tmp_path, monkeypatch):
    try:
        root = _test_root()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    try:
        root.geometry("760x500")
        root.rowconfigure(1, weight=1)
        root.columnconfigure(0, weight=1)
        entry = ttk.Entry(root)
        entry.grid(row=0, column=0)
        renderer = Mock()
        renderer.render.side_effect = lambda w, h, **kw: Image.new("RGB", (w, h), "green")
        monkeypatch.setattr(mesh_preview, "create_renderer", lambda: renderer)
        monkeypatch.setattr(preview_window, "screenshot_directory", lambda: tmp_path)
        viewer = mesh_preview.MeshPreview(root)
        viewer.grid(row=1, column=0, sticky="nsew")
        preview_window.bind_preview_shortcuts(root, lambda: viewer)
        viewer._prepare_forecourt = Mock()
        viewer.set_texture_materials = Mock()
        root.update()
        entry.focus_force()
        entry.event_generate("<KeyPress-5>")
        assert entry.get() == "5" and viewer.render_state_var.get() == "Untextured"
        original_grid = viewer.frame.grid_info()
        entry.event_generate("<F11>")
        root.update()
        assert viewer.presentation.fullscreen and viewer.canvas.winfo_toplevel() is viewer.frame
        assert viewer.renderer is renderer
        assert root.focus_get() is viewer.canvas
        viewer.render_mode.focus_set()
        for i, state in enumerate(RENDER_STATES, 1):
            viewer.render_mode.event_generate(f"<KeyPress-{i}>")
            assert viewer.render_state_var.get() == state
        viewer.canvas.focus_set()
        viewer.canvas.event_generate("<ButtonPress-1>", x=10, y=20)
        viewer.canvas.event_generate("<B1-Motion>", x=75, y=30)
        viewer.canvas.event_generate("<ButtonRelease-1>", x=75, y=30)
        yaw = viewer.yaw
        assert yaw != mesh_preview.DEFAULT_YAW
        original = next(w for w in viewer.presentation.toolbar.winfo_children()
                        if isinstance(w, ttk.Checkbutton) and w.cget("text") == "Original layout")
        original.invoke()
        assert viewer.show_stock
        viewer.scene = object()
        viewer.canvas.event_generate("<F12>")
        deadline = time.monotonic() + 10
        while (viewer.presentation.capture_image is not None or viewer.presentation.save_job is not None):
            assert time.monotonic() < deadline
            root.update()
            time.sleep(.005)
        path, = tmp_path.glob("*High beam original.png")
        left, top, right, bottom = preview_window.monitor_bounds(viewer.frame, native_pixels=True)
        with Image.open(path) as image:
            assert image.format == "PNG" and image.size == (right - left, bottom - top)
            assert image.getpixel((0, 0)) == (0, 128, 0)
        captured = [call for call in renderer.render.call_args_list if call.kwargs["clean"]]
        assert [call.kwargs["refinement_sample"] for call in captured] == list(range(len(SUBPIXEL_OFFSETS) + 1))
        viewer.canvas.event_generate("<Escape>")
        root.update()
        assert viewer.canvas.winfo_toplevel() is root and viewer.frame.grid_info() == original_grid
        assert viewer.presentation.toolbar.grid_info()["row"] == 0
        assert viewer.yaw == yaw and viewer.show_stock and viewer.render_state_var.get() == "High beam"
        assert root.focus_get() is entry
        entry.event_generate("<F12>")
        viewer.canvas.focus_set()
        viewer.canvas.event_generate("<KeyPress-1>")
        assert viewer.render_state_var.get() == "Untextured"
        deadline = time.monotonic() + 10
        while viewer.presentation.save_job is not None:
            assert time.monotonic() < deadline
            root.update()
            time.sleep(.005)
        assert len(list(tmp_path.glob("*High beam original.png"))) == 2
        entry.focus_set()
        entry.event_generate("<F11>")
        root.update()
        viewer.canvas.event_generate("<F11>")
        root.update()
        assert not viewer.presentation.fullscreen
        viewer.destroy()
    finally:
        root.destroy()


def test_clean_capture_omits_inspection_without_changing_view(textured_renderer):
    renderer, upload = textured_renderer
    upload(np.full((16, 16, 4), (240, 100, 40, 255), np.uint8))
    options = dict(CAMERA, show_textures=True, show_dealership=False)
    baseline = np.asarray(renderer.render(245, 151, **options, clean=True))
    renderer.set_selection({"panel"})
    renderer.set_dimmed({"panel"})
    highlighted = np.asarray(renderer.render(245, 151, **options))
    assert np.any(baseline != highlighted)
    clean = renderer.render(245, 151, **options, show_structures=True, show_proposals=True, clean=True)
    np.testing.assert_array_equal(clean, baseline)
    np.testing.assert_array_equal(renderer.render(245, 151, **options), highlighted)
    assert renderer.ctx.error == "GL_NO_ERROR"
