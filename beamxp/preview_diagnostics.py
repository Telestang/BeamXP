"""2026-11-14: Preview messages share a reserved, scrollable area."""

import tkinter as tk
from tkinter import ttk


class PreviewDiagnostics(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.columnconfigure(0, weight=1)
        self._sources = {}
        self._pending = None
        self._message = None
        self.text = tk.Text(
            self, height=3, width=1, wrap="word", font="TkDefaultFont",
            background=ttk.Style(self).lookup("TFrame", "background"),
            foreground="#666666", borderwidth=0, highlightthickness=0,
            padx=2, pady=3, state="disabled", takefocus=True,
        )
        self.text.grid(row=0, column=0, sticky="ew")
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.text.configure(yscrollcommand=scroll.set)
        self.actions = ttk.Frame(self)
        self.actions.grid(row=0, column=2, padx=(6, 0), sticky='n')

    def add_action(self, text, command):
        button = ttk.Button(self.actions, text=text, command=command, state='disabled')
        button.grid(row=0, column=0, sticky='w')
        return button

    def attach(self, key, variable, *, enabled=None):
        self.detach(key)
        trace = variable.trace_add("write", lambda *_: self.refresh())
        self._sources[key] = (variable, trace, enabled)
        self.refresh()

    def detach(self, key):
        source = self._sources.pop(key, None)
        if source is not None:
            source[0].trace_remove("write", source[1])
            self.refresh()

    def refresh(self):
        if self._pending is None:
            self._pending = self.after_idle(self._render)

    def _render(self):
        self._pending = None
        message = "\n".join(
            value for variable, _trace, enabled in self._sources.values()
            if (enabled is None or enabled()) and (value := variable.get().strip())
        )
        if message == self._message:
            return
        self._message = message
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", message)
        self.text.configure(state="disabled")
        self.text.yview_moveto(0)

    def destroy(self):
        for key in tuple(self._sources):
            self.detach(key)
        if self._pending is not None:
            self.after_cancel(self._pending)
            self._pending = None
        super().destroy()
