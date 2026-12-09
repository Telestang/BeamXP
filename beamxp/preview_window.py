"""Fullscreen presentation and PNG capture for the live mesh preview."""

import sys
import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tkinter import ttk

from beamxp.preview_antialias import SUBPIXEL_OFFSETS
from beamxp.preview_vehicle_state import RENDER_STATES


def monitor_bounds(widget, *, work_area=False, native_pixels=False):
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class MonitorInfo(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("monitor", wintypes.RECT),
                        ("work", wintypes.RECT), ("flags", wintypes.DWORD)]

        user32 = ctypes.windll.user32
        user32.MonitorFromWindow.restype = wintypes.HANDLE
        handle = user32.MonitorFromWindow(wintypes.HWND(widget.winfo_id()), 2)
        info = MonitorInfo()
        info.size = ctypes.sizeof(info)
        # 2026-12-09: Tk window placement uses its own DPI coordinates. A PNG
        # needs the monitor's physical pixels even when Windows scales the app.
        set_dpi = getattr(user32, "SetThreadDpiAwarenessContext", None) if native_pixels else None
        previous = None
        if set_dpi:
            set_dpi.restype = wintypes.HANDLE
            previous = set_dpi(wintypes.HANDLE(-4))  # per-monitor aware v2
        try:
            if handle and user32.GetMonitorInfoW(wintypes.HANDLE(handle), ctypes.byref(info)):
                rect = info.work if work_area else info.monitor
                return rect.left, rect.top, rect.right, rect.bottom
        finally:
            if previous:
                set_dpi(wintypes.HANDLE(previous))
    left, top = widget.winfo_vrootx(), widget.winfo_vrooty()
    return left, top, left + widget.winfo_vrootwidth(), top + widget.winfo_vrootheight()


def screenshot_directory():
    if sys.platform == "win32":
        import ctypes

        # 2026-12-09: CSIDL_MYPICTURES follows the user's redirected Pictures folder.
        path = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 0x27, None, 0, path) == 0:
            return Path(path.value) / "BeamXP"
    return Path.home() / "Pictures" / "BeamXP"


def _save_png(image, state, layout):
    directory = screenshot_directory()
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H-%M-%S.%f")
    path = directory / f"BeamXP {stamp} {state} {layout}.png"
    output = path.open("xb")
    try:
        with output:
            image.save(output, format="PNG", compress_level=3)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def bind_preview_shortcuts(window, get_viewer, *, fullscreen=False):
    def shortcut(event):
        viewer = get_viewer()
        if viewer is None:
            return
        if event.keysym == "F11":
            viewer.presentation.toggle()
        elif event.keysym == "Escape":
            if not viewer.presentation.fullscreen:
                return
            viewer.presentation.restore()
        elif event.keysym == "F12":
            viewer.presentation.capture()
        else:
            if (event.state & (0x4 | (0x20000 if sys.platform == "win32" else 0x8))
                    or isinstance(event.widget, (tk.Entry, tk.Spinbox, tk.Text, ttk.Entry))
                    and event.widget is not viewer.render_mode):
                return
            state = RENDER_STATES[int(event.keysym) - 1]
            if viewer.render_state_var.get() != state:
                viewer.render_state_var.set(state)
                viewer._set_render_state()
        return "break"

    for key in ("F11", "F12", *map(str, range(1, len(RENDER_STATES) + 1))):
        window.bind(f"<KeyPress-{key}>", shortcut, add="+")
    if fullscreen:
        window.bind("<Escape>", shortcut, add="+")


class PreviewPresentation:
    def __init__(self, viewer, toolbar, button):
        self.viewer = viewer
        self.frame = viewer.frame
        self.root = self.frame.winfo_toplevel()
        self.toolbar = toolbar
        self.button = button
        self.fullscreen = False
        self.capture_timer = None
        self.capture_image = None
        self.save_timer = None
        self.save_job = None
        self.notice = ttk.Label(viewer.canvas, padding=(8, 4))
        self.notice_timer = None
        self.close_command = self.frame.register(self.restore)
        bind_preview_shortcuts(self.frame, lambda: viewer, fullscreen=True)
        self.frame.bind("<Map>", self._fullscreen_mapped, add="+")

    def _fullscreen_mapped(self, event):
        if not self.fullscreen or event.widget is not self.frame:
            return
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            # 2026-12-09: tkWinWm.c/UpdateWrapper makes an override-redirect
            # transient a child of the desktop. Give the borderless popup a
            # native owner after Map, when "wm frame" identifies its wrapper.
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            set_owner = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
            set_owner.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
            set_owner.restype = ctypes.c_ssize_t
            hwnd = int(tk.Wm.frame(self.frame), 0)
            owner = int(self.root.wm_frame(), 0)
            ctypes.set_last_error(0)
            if not set_owner(hwnd, -8, owner) and (error := ctypes.get_last_error()):  # GWLP_HWNDPARENT
                self.restore()
                self._notify(f"Could not open fullscreen preview: {ctypes.WinError(error)}")
                return
        self.frame.lift()
        self.viewer.canvas.focus_set()

    def toggle(self):
        if self.fullscreen:
            self.restore()
            return
        self.previous_focus = self.frame.focus_get()
        self.embedded_grid = self.frame.grid_info()
        left, top, right, bottom = monitor_bounds(self.root)
        # 2026-12-09: Tk can promote a classic Frame to a native window while
        # its canvas, GL context, input bindings and upload callbacks stay live.
        self.root.wm_manage(self.frame)
        self.fullscreen = True
        tk.Wm.title(self.frame, "BeamXP Preview")
        self.frame.tk.call("wm", "protocol", self.frame, "WM_DELETE_WINDOW", self.close_command)
        if sys.platform == "win32":
            # 2026-12-09: Tk 8.6 fullscreen on Windows moves this frame to the
            # primary screen. Size a borderless window to the editor's monitor.
            tk.Wm.overrideredirect(self.frame, True)
            tk.Wm.geometry(self.frame, f"{right - left}x{bottom - top}+{left}+{top}")
        else:
            tk.Wm.transient(self.frame, self.root)
            tk.Wm.geometry(self.frame, f"+{left}+{top}")
            tk.Wm.attributes(self.frame, "-fullscreen", True)
        self.toolbar.grid_remove()
        self.toolbar.place(relx=1., x=-8, y=8, anchor="ne")
        self.toolbar.lift()
        if self.viewer.diagnostics.master is self.frame:
            self.viewer.diagnostics.grid_remove()
        self.button.configure(text="Exit fullscreen")
        self.viewer.request_render()

    def restore(self):
        if not self.fullscreen:
            return
        self.fullscreen = False
        self.root.wm_forget(self.frame)
        self.frame.grid(**self.embedded_grid)
        self.toolbar.place_forget()
        self.toolbar.grid()
        if self.viewer.diagnostics.master is self.frame:
            self.viewer.diagnostics.grid()
        self.button.configure(text="Fullscreen")
        focus = self.previous_focus
        (focus if focus is not None and focus.winfo_exists() else self.viewer.canvas).focus_set()
        self.viewer.request_render()

    def capture(self):
        viewer = self.viewer
        if viewer.scene is None:
            self._notify("Load a vehicle to save a screenshot")
            return
        if self.save_job is not None or self.capture_image is not None:
            return
        try:
            left, top, right, bottom = monitor_bounds(self.frame, native_pixels=True)
            self.capture_image = viewer.render_view(right - left, bottom - top, clean=True)
            self.caption = viewer.render_state_var.get(), "original" if viewer.show_stock else "converted"
            if viewer._render_timer is not None:
                self.frame.after_cancel(viewer._render_timer)
            viewer._render_timer = None
            viewer._render_pending = False
            self.capture_timer = self.frame.after(1, self._refine, 1)
        except Exception as exc:
            self._notify(f"Screenshot failed: {exc}")
            viewer.request_render()

    def _refine(self, sample):
        self.capture_timer = None
        try:
            image = self.viewer.render_view(*self.capture_image.size, clean=True, refinement_sample=sample)
            if sample < len(SUBPIXEL_OFFSETS):
                self.capture_timer = self.frame.after(1, self._refine, sample + 1)
                return
            self.capture_image = image
        except Exception:
            # 2026-12-09: The centred full-resolution frame is still available
            # if the driver cannot allocate the extra AA target.
            pass
        self.viewer.request_render()

    def finish_capture(self):
        # 2026-12-09: An edit between AA samples saves the clean frame from
        # the keypress before the next view or lighting state uses the buffer.
        if self.capture_image is None:
            return
        if self.capture_timer is not None:
            self.frame.after_cancel(self.capture_timer)
            self.capture_timer = None
        image, self.capture_image = self.capture_image, None
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="preview-png")
        try:
            self.save_job = worker.submit(_save_png, image, *self.caption)
        finally:
            worker.shutdown(wait=False)
        self._check_save()

    def _check_save(self):
        self.save_timer = None
        if not self.save_job.done():
            self.save_timer = self.frame.after(40, self._check_save)
            return
        try:
            path = self.save_job.result()
            self._notify(f"Screenshot saved to {path}")
        except Exception as exc:
            self._notify(f"Screenshot failed: {exc}")
        self.save_job = None

    def _notify(self, text):
        if self.notice_timer is not None:
            self.frame.after_cancel(self.notice_timer)
        self.notice.configure(text=text)
        self.notice.place(x=8, rely=1., y=-8, anchor="sw")
        self.notice_timer = self.frame.after(5000, self.notice.place_forget)

    def close(self):
        self.finish_capture()
        if self.save_timer is not None:
            self.frame.after_cancel(self.save_timer)
        if self.notice_timer is not None:
            self.frame.after_cancel(self.notice_timer)
