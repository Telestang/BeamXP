"""2026-11-14: Discover a DAE-capable Blender when preview is requested."""

import re
import shutil
import subprocess
import tkinter as tk
from functools import lru_cache
from pathlib import Path
from tkinter import filedialog, ttk

BLENDER_REQUIREMENT = (
    "Use Blender 4.2–4.5. Blender 4.5 LTS is the latest compatible version.\n"
    "Blender 5.0 and later removed the built-in COLLADA (.dae) importer "
    "used by BeamXP's Blender preview."
)
# 2026-11-14: Blender's 5.0 pipeline release notes confirm COLLADA removal:
# https://developer.blender.org/docs/release_notes/5.0/pipeline_io/


@lru_cache(maxsize=8)
def _probe_version(path, modified, size):
    # 2026-11-14: Cache by executable identity, so replacing Blender is rechecked.
    result = subprocess.run(
        [path, "--version"], capture_output=True, text=True, errors="replace",
        timeout=5, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    match = re.search(r"^Blender (\d+)\.(\d+)(?:\.(\d+))?\b", result.stdout, re.MULTILINE)
    if not match:
        raise ValueError("The selected program did not report a Blender version.")
    return tuple(int(value or 0) for value in match.groups())


def validate_blender(value):
    path = Path(value.strip().strip('"')).expanduser()
    if not path.is_file():
        raise ValueError("Select the Blender executable (blender.exe on Windows).")
    try:
        stat = path.stat()
        version = _probe_version(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Could not run this Blender executable. Check its path and installation.") from exc
    if not (4, 2, 0) <= version < (5, 0, 0):
        raise ValueError(f"Blender {'.'.join(map(str, version))} is not supported. Select Blender 4.2–4.5.")
    return path.resolve()


def find_blender(configured):
    error = "Blender was not found on PATH. Select its executable below."
    for candidate in dict.fromkeys(filter(None, (configured, shutil.which("blender")))):
        try:
            return validate_blender(candidate), ""
        except ValueError as exc:
            error = str(exc)
    return None, error


def choose_blender(app, initial, error):
    modal = tk.Toplevel(app)
    modal.title("Set up Blender Preview")
    modal.transient(app)
    modal.resizable(False, False)
    body = ttk.Frame(modal, padding=12)
    body.pack(fill="both", expand=True)
    body.columnconfigure(0, weight=1)
    ttk.Label(body, text=BLENDER_REQUIREMENT, wraplength=520, justify="left").grid(
        row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
    value = tk.StringVar(master=modal, value=initial)
    message = tk.StringVar(master=modal, value=error)
    entry = ttk.Entry(body, textvariable=value, width=62)
    entry.grid(row=1, column=0, sticky="ew")
    result = None

    def browse():
        current = value.get().strip().strip('"')
        folder = Path(current).expanduser().parent if current else Path(
            app.settings.get("lastBlenderFolder") or Path.home())
        if not folder.is_dir():
            folder = Path(app.settings.get("lastBlenderFolder") or Path.home())
        selected = filedialog.askopenfilename(
            parent=modal, title="Select Blender executable", initialdir=str(folder),
            filetypes=(("Blender executable", "blender.exe"), ("All files", "*.*")),
        )
        if selected:
            value.set(selected)

    def accept():
        nonlocal result
        try:
            result = validate_blender(value.get())
        except ValueError as exc:
            message.set(str(exc))
            return
        modal.destroy()

    ttk.Button(body, text="Browse…", command=browse).grid(row=1, column=1, padx=(6, 0))
    ttk.Label(body, textvariable=message, wraplength=520, foreground="#a33", width=72).grid(
        row=2, column=0, columnspan=2, sticky="w", pady=8)
    buttons = ttk.Frame(body)
    buttons.grid(row=3, column=0, columnspan=2, sticky="e")
    ttk.Button(buttons, text="Cancel", command=modal.destroy).pack(side="right")
    ttk.Button(buttons, text="Use Blender", command=accept).pack(side="right", padx=(0, 6))
    modal.bind("<Escape>", lambda _event: modal.destroy())
    modal.bind("<Return>", lambda _event: accept())
    app._place_modal_on_app_monitor(modal)
    modal.grab_set()
    entry.focus_set()
    app.wait_window(modal)
    return result


def resolve_blender(app):
    configured = app.blender_var.get().strip()
    path, error = find_blender(configured)
    if path is None:
        path = choose_blender(app, configured, error)
    if path is not None:
        app.blender_var.set(str(path))
        app._save_app_settings_from_ui()
    return path
