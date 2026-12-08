from __future__ import annotations

import tkinter as tk
from concurrent.futures import CancelledError, ThreadPoolExecutor
from queue import Empty, Queue
from threading import Event
from tkinter import messagebox, ttk

from beamxp.core.cache_management import CacheStore


def _size_label(size: int) -> str:
    if size < 1024:
        return f"{size:,} B"
    value = float(size)
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        value /= 1024
        if value < 1024 or unit == "TiB":
            return f"{value:,.2f} {unit}"


class CacheManager(tk.Toplevel):
    def __init__(self, parent, on_close=None, *, store=None, labels=None, deletion_note=None,
                 prepare_clear=None, on_clear_done=None):
        super().__init__(parent)
        self.title("Manage Cache")
        self.transient(parent)
        self.store = store if store is not None else CacheStore()
        self.on_close = on_close
        self.labels = labels or {}
        self.deletion_note = deletion_note
        self.prepare_clear = prepare_clear
        self.on_clear_done = on_clear_done
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="beamxp-cache-manager")
        self.cancelled = Event()
        self.updates = Queue(maxsize=1)
        self.future = None
        self.closing = False
        self.entries = {}
        self.total = tk.StringVar(self, "Measuring cache…")
        self.status = tk.StringVar(self)
        self.selection_size = tk.StringVar(self)

        panel = ttk.Frame(self, padding=12)
        panel.pack(expand=True, fill="both")
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(2, weight=1)
        ttk.Label(panel, textvariable=self.total).grid(sticky="w")
        ttk.Label(panel, text="Use Ctrl-click or Shift-click to select multiple rows. "
                  "Files reusable across vehicles are counted once under Shared cache.", wraplength=550).grid(
                      row=1, column=0, sticky="w", pady=(4, 8))
        table = ttk.Frame(panel)
        table.grid(row=2, column=0, sticky="nsew")
        self.tree = ttk.Treeview(table, columns=("vehicle", "size", "share"), show="headings",
                                 selectmode="extended", height=12)
        self.tree.heading("vehicle", text="Vehicle / mod")
        self.tree.heading("size", text="Cache size", anchor="e")
        self.tree.heading("share", text="Share", anchor="e")
        self.tree.column("vehicle", width=345, minwidth=150)
        self.tree.column("size", width=110, minwidth=95, anchor="e", stretch=False)
        self.tree.column("share", width=65, minwidth=55, anchor="e", stretch=False)
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._update_selection)
        self.tree.bind("<Control-a>", self._select_all)

        ttk.Label(panel, textvariable=self.selection_size).grid(row=3, column=0, sticky="w", pady=(5, 0))
        ttk.Label(panel, textvariable=self.status, wraplength=535).grid(row=4, column=0, sticky="w", pady=(3, 5))
        self.progress = ttk.Progressbar(panel, mode="indeterminate")
        self.progress.grid(row=5, column=0, sticky="ew")
        self.progress.grid_remove()
        buttons = ttk.Frame(panel)
        buttons.grid(row=6, column=0, sticky="ew", pady=(6, 0))
        self.refresh = ttk.Button(buttons, text="Refresh", command=self._scan)
        self.refresh.pack(side="left")
        self.close_button = ttk.Button(buttons, text="Close", command=self.request_close)
        self.close_button.pack(side="right")
        self.delete = ttk.Button(buttons, text="Delete selected cache", command=self._delete)
        self.delete.pack(side="right", padx=6)

        self.protocol("WM_DELETE_WINDOW", self.request_close)
        self.bind("<Escape>", lambda _event: self.request_close())
        self.bind("<Destroy>", self._destroyed)
        self._update_selection()
        if hasattr(parent, "_place_modal_on_app_monitor"):
            parent._place_modal_on_app_monitor(self)
        self.grab_set()
        self.tree.focus_set()
        self._scan()

    def _select_all(self, _event):
        self.tree.selection_set(self.tree.get_children())
        return "break"

    def _update_selection(self, _event=None):
        keys = self.tree.selection()
        size = sum(self.entries[key].size_bytes for key in keys if key in self.entries)
        self.selection_size.set(f"Selected cache  {_size_label(size)}")
        self.delete.state(["!disabled"] if keys and size and self.future is None else ["disabled"])

    def _check_cancelled(self):
        if self.cancelled.is_set():
            raise CancelledError()

    def _progress_update(self, message):
        # 2026-12-05: Bound pending progress to one message while Tk is handling input.
        if self.updates.empty():
            self.updates.put_nowait(message)

    def _start(self, operation, work, *args):
        self.refresh.state(["disabled"])
        self.delete.state(["disabled"])
        self.progress.grid()
        self.progress.start()
        self.status.set("Measuring cache…" if operation == "scan" else "Deleting selected cache…")
        poll = self.after(75, self._poll, operation)
        try:
            self.future = self.executor.submit(work, *args, check_cancelled=self._check_cancelled,
                                               on_progress=self._progress_update)
        except Exception:
            self.after_cancel(poll)
            self.progress.stop()
            self.progress.grid_remove()
            self.refresh.state(["!disabled"])
            self._update_selection()
            raise

    def _poll(self, operation):
        try:
            message = self.updates.get_nowait()
        except Empty:
            pass
        else:
            if not self.closing:
                self.status.set(message)
        if not self.future.done():
            self.after(75, self._poll, operation)
            return
        future, self.future = self.future, None
        self.progress.stop()
        self.progress.grid_remove()
        if operation == "clear" and self.on_clear_done:
            self.on_clear_done()
        if self.closing:
            self._finish_close()
            return
        self.refresh.state(["!disabled"])
        try:
            result = future.result()
        except Exception as error:
            if operation == "scan":
                self._display_entries(())
                self.total.set("Cache size unavailable")
                self.status.set(f"Could not measure cache. {error}")
                return
            result = (str(error),)
        if operation == "clear":
            if result:
                messagebox.showwarning("Some cache could not be deleted", "\n".join(result[:5]), parent=self)
            self._scan()
        else:
            self._display_entries(result)
            self.status.set("" if self.entries else "No cached vehicle or shared files found.")

    def _display_entries(self, entries):
        selected = self.tree.selection()
        self.tree.delete(*self.tree.get_children())
        self.entries = {entry.key: entry for entry in entries if entry.size_bytes}
        size = sum(entry.size_bytes for entry in self.entries.values())
        for entry in sorted(self.entries.values(), key=lambda row: (-row.size_bytes, self._label(row).casefold())):
            share = entry.size_bytes / size
            self.tree.insert("", "end", iid=entry.key, values=(
                self._label(entry), _size_label(entry.size_bytes), f"{share:.1%}" if share >= .001 else "<0.1%"))
        self.tree.selection_set([key for key in selected if key in self.entries])
        self.total.set(f"Total rebuildable cache  {_size_label(size)}")
        self._update_selection()

    def _scan(self):
        if self.future is None and not self.closing:
            self._start("scan", self.store.scan)

    def _label(self, entry):
        return self.labels.get(entry.key) or entry.label

    def _delete(self):
        keys = self.tree.selection()
        if self.future is not None or not keys or self.closing:
            return
        size = sum(self.entries[key].size_bytes for key in keys)
        subject = self._label(self.entries[keys[0]]) if len(keys) == 1 else f"{len(keys)} selected entries"
        prompt = (f"Delete {_size_label(size)} of cached files for {subject}?\n\n"
                  "BeamXP keeps your saved conversions and output mods. "
                  "Future previews and builds regenerate these files as needed.")
        if self.deletion_note and (note := self.deletion_note(keys)):
            prompt += "\n\n" + note
        if not messagebox.askyesno("Delete selected cache", prompt, default="no", parent=self):
            return
        try:
            wait_ready = self.prepare_clear(keys) if self.prepare_clear else None
        except Exception as error:
            messagebox.showwarning("Could not start cache cleanup", str(error), parent=self)
            return
        try:
            self._start("clear", self._clear_selected, keys, wait_ready)
        except Exception as error:
            if self.on_clear_done:
                self.on_clear_done()
            self.status.set(f"Could not start cache cleanup. {error}")

    def _clear_selected(self, keys, wait_ready, *, check_cancelled, on_progress):
        if wait_ready:
            on_progress("Waiting for vehicle tasks to finish…")
            wait_ready(check_cancelled)
        check_cancelled()
        return self.store.clear(keys, check_cancelled=check_cancelled, on_progress=on_progress)

    def request_close(self):
        self.closing = True
        self.cancelled.set()
        if self.future is None:
            self._finish_close()
        else:
            self.status.set("Stopping cache operation…")
            self.close_button.state(["disabled"])

    def _destroyed(self, event):
        if event.widget is self:
            self.cancelled.set()
            self.executor.shutdown(wait=False, cancel_futures=True)

    def _finish_close(self):
        self.destroy()
        if self.on_close:
            self.on_close()


def open_cache_manager(parent, on_close=None, *, store=None, labels=None, deletion_note=None,
                       prepare_clear=None, on_clear_done=None):
    return CacheManager(parent, on_close, store=store, labels=labels,
                        deletion_note=deletion_note, prepare_clear=prepare_clear, on_clear_done=on_clear_done)
