from __future__ import annotations

from .shared import *

# Appended to the heading of the column a table is sorted by. Column fitting
# leaves room for one, so they live here rather than inline.
TREE_SORT_ASCENDING = " ▲"
TREE_SORT_DESCENDING = " ▼"


class WindowingMixin:
    """Window lifecycle, monitor placement, modal helpers, and Treeview sorting."""

    def _on_close(self) -> None:
        from beamxp.preview_process import close as close_preview
        from beamxp.preview_process import closed as preview_closed

        from .file_tasks import close as close_files
        from .workflow_tasks import close

        if getattr(self, "_closing", False):
            return
        if modal := getattr(self, "_cache_modal", None):
            self._close_after_cache_manager = True
            modal.request_close()
            return
        if (wait := getattr(self, "_wait_for_config_save_before_close", None)) and wait():
            return
        self._closing = True
        if job := getattr(self, "_foreground_job", None):
            job.cancel()
        # 2026-11-08: Hide immediately and stop queued UI work before waiting
        # for background process owners to release their Windows handles.
        if hasattr(self, "withdraw"):
            self.withdraw()
        if getattr(self, "tk", None) is not None:
            for callback in self.tk.splitlist(self.tk.call("after", "info")):
                self.after_cancel(callback)
        close_files(self)
        close(self)
        close_preview(self)
        if pool := getattr(self, "_recommendation_executor", None):
            pool.shutdown(wait=False, cancel_futures=True)
        if close_preparation := getattr(self, "_close_conversion_preparation", None):
            close_preparation()
        if getattr(self, "_texture_preparer", None) is not None:
            self._texture_preparer.close()
        if cancelled := getattr(self, "_mesh_scene_cancel", None):
            cancelled.set()
        self._close_tree_combo_editor()
        self.part_resolver.shutdown(wait=False, cancel_futures=True)
        self.part_table_builder.shutdown(wait=False, cancel_futures=True)
        self.variant_detector.shutdown(wait=False, cancel_futures=True)
        # 2026-11-07: The viewer wraps Tk widgets rather than inheriting one;
        # destroying the root alone does not close its upload worker/GL context.
        if getattr(self, "viewer", None) is not None:
            self.viewer.destroy()
            self.viewer = None

        def finish_close():
            prepared = getattr(self, "_conversion_preparation_shutdown_complete", lambda: True)()
            texture_thread = getattr(getattr(self, "_texture_preparer", None), "_thread", None)
            loading = any(thread.is_alive() for thread in getattr(self, "_vehicle_load_threads", ()))
            building = any(thread.is_alive() for thread in getattr(self, "_build_threads", ()))
            reviewing = any(not job.done() for job in getattr(self, "_recommendation_jobs", ()))
            caching = (any(not future.done() for future in getattr(self, "_workflow_futures", ()))
                       or any(t.is_alive() for t in getattr(self, "_closing_cache_texture_threads", ())))
            if not prepared or not preview_closed(self) or loading or building or reviewing or caching or (texture_thread is not None and texture_thread.is_alive()):
                # 2026-11-08: Never join workers on Tk. Let their cancellation
                # finish before mainloop exits and multiprocessing atexit joins
                # the same children; closing handles concurrently races there.
                self.after(25, finish_close)
                return
            self.destroy()

        finish_close()

    def _set_app_icon(self) -> None:
        icon_path = app_icon_path()
        if icon_path is None:
            return
        try:
            if sys.platform == "win32":
                self.iconbitmap(default=str(icon_path))
            else:
                self.iconbitmap(str(icon_path))
        except tk.TclError:
            pass

    @staticmethod
    def _is_widget_or_child(widget: tk.Widget, parent: tk.Widget) -> bool:
        widget_path = str(widget)
        parent_path = str(parent)
        return widget_path == parent_path or widget_path.startswith(parent_path + ".")

    def _clear_part_filter_focus_on_click(self, event: tk.Event) -> None:
        filter_entry = self.part_filter_entry
        if filter_entry is None:
            return
        try:
            if self.focus_get() is not filter_entry:
                return
        except (tk.TclError, KeyError):
            return
        clicked = event.widget
        if clicked is not None and self._is_widget_or_child(clicked, filter_entry):
            return
        try:
            clicked.focus_set()
        except Exception:
            self.focus_set()

    def _part_display_name(self, object_id: str) -> str:
        if hasattr(self, "_part_row_mesh_id"):
            object_id = self._part_row_mesh_id(object_id)
        if self.context is None:
            return object_id
        obj = self.context.objects.get(object_id)
        if obj is not None and not obj.dae_path and obj.name and obj.name != object_id:
            return f"{obj.name} [{object_id}]"
        # 2026-11-07: Selector projects such as vivace_ardente share a source
        # namespace but also have meshes prefixed with their own model name.
        vehicle = self.context.vehicle_id
        source = self.context.source_vehicle_id
        names = {vehicle, source}
        if vehicle.startswith(source + "_"):
            names.add(vehicle[len(source) + 1:])
        for name in sorted(names, key=lambda value: (-len(value), value)):
            prefix = name + "_"
            if object_id.startswith(prefix):
                return object_id[len(prefix):]
        return object_id

    def _part_display_label(self, object_id: str, object_ids: list[str] | tuple[str, ...] | None = None) -> str:
        if hasattr(self, "_part_row_mesh_id"):
            object_id = self._part_row_mesh_id(object_id)
        display = self._part_display_name(object_id)
        if object_ids is None:
            object_ids = tuple(self.resolved_part_ids or self.current_part_ids or [])
        duplicates = [
            candidate
            for candidate in object_ids
            if candidate != object_id
            and self._part_display_name(candidate) == display
        ]
        if not duplicates:
            return display
        ordered = sorted(
            [object_id, *duplicates],
            key=lambda candidate: (
                getattr(self.context.objects.get(candidate), "x", 0.0) if self.context is not None else 0.0,
                candidate,
            ),
        )
        return f"{display} #{ordered.index(object_id) + 1}"

    def _configure_theme(self) -> None:
        self.ttk_style = ttk.Style(self)
        for theme in ("clam", "alt", "default"):
            if theme in self.ttk_style.theme_names():
                self.ttk_style.theme_use(theme)
                return

    def _maximize_on_start(self) -> None:
        try:
            self.state("zoomed")
        except tk.TclError:
            try:
                self.attributes("-zoomed", True)
            except tk.TclError:
                self.geometry(f"{self.winfo_screenwidth()}x{self.winfo_screenheight()}+0+0")

    def _current_monitor_work_area(self) -> tuple[int, int, int, int]:
        if sys.platform == "win32":
            try:
                import ctypes
                from ctypes import wintypes

                class RECT(ctypes.Structure):
                    _fields_ = (
                        ("left", wintypes.LONG),
                        ("top", wintypes.LONG),
                        ("right", wintypes.LONG),
                        ("bottom", wintypes.LONG),
                    )

                class MONITORINFO(ctypes.Structure):
                    _fields_ = (
                        ("cbSize", wintypes.DWORD),
                        ("rcMonitor", RECT),
                        ("rcWork", RECT),
                        ("dwFlags", wintypes.DWORD),
                    )

                monitor = ctypes.windll.user32.MonitorFromWindow(self.winfo_id(), 2)
                info = MONITORINFO()
                info.cbSize = ctypes.sizeof(MONITORINFO)
                if monitor and ctypes.windll.user32.GetMonitorInfoW(monitor, ctypes.byref(info)):
                    work = info.rcWork
                    return work.left, work.top, work.right, work.bottom
            except Exception:
                pass
        left = self.winfo_vrootx()
        top = self.winfo_vrooty()
        return left, top, left + self.winfo_vrootwidth(), top + self.winfo_vrootheight()

    def _place_modal_on_app_monitor(self, modal: tk.Toplevel) -> None:
        self.update_idletasks()
        modal.update_idletasks()

        width = modal.winfo_width()
        height = modal.winfo_height()
        if width <= 1:
            width = modal.winfo_reqwidth()
        if height <= 1:
            height = modal.winfo_reqheight()

        parent_x = self.winfo_rootx()
        parent_y = self.winfo_rooty()
        parent_w = max(self.winfo_width(), 1)
        parent_h = max(self.winfo_height(), 1)
        x = parent_x + (parent_w - width) // 2
        y = parent_y + (parent_h - height) // 2

        work_left, work_top, work_right, work_bottom = self._current_monitor_work_area()
        x = min(max(x, work_left), max(work_left, work_right - width))
        y = min(max(y, work_top), max(work_top, work_bottom - height))
        modal.geometry(f"{width}x{height}+{x}+{y}")

    def _show_error(self, title: str, message: str, *, parent: tk.Widget | None = None) -> None:
        messagebox.showerror(title, message, parent=parent or self)

    def _choose_counterpart_modal(
        self,
        *,
        title: str,
        subject_heading: str,
        subject_text: str,
        choice_heading: str,
        value_by_label: dict[str, str],
        suggested: str = "",
        initial: str = "",
        subject_value: str = "",
        empty_choice_message: str,
        self_choice_message: str,
    ) -> str | None:
        """Name the thing on screen, offer the one that answers it, suggest one.

        2026-09-07: extracted from the Swap Mesh source picker so Equivalent
        Parts asks its question the same way. Both are "this one; which one
        goes with it?", so they are one modal with two sets of words rather
        than two dialogs the user has to learn separately.

        Returns the chosen value, or None if the user cancelled.
        """
        label_by_value = {value: label for label, value in value_by_label.items()}

        modal = tk.Toplevel(self)
        modal.title(title)
        modal.transient(self)
        modal.resizable(False, False)
        modal.columnconfigure(1, weight=1)

        ttk.Label(modal, text=subject_heading).grid(row=0, column=0, sticky="w", padx=10, pady=(10, 4))
        ttk.Label(modal, text=subject_text).grid(
            row=0,
            column=1,
            sticky="w",
            padx=(0, 10),
            pady=(10, 4),
        )
        ttk.Label(modal, text=choice_heading).grid(row=1, column=0, sticky="w", padx=10, pady=4)
        choice_var = tk.StringVar()
        combo = ttk.Combobox(
            modal,
            textvariable=choice_var,
            values=list(value_by_label),
            state="readonly",
            width=52,
            height=min(max(len(value_by_label), 1), 16),
        )
        combo.grid(row=1, column=1, sticky="ew", padx=(0, 10), pady=4)

        suggestion_text = (
            f"Suggested: {label_by_value[suggested]}"
            if suggested and suggested in label_by_value
            else "Suggested: no obvious pair found"
        )
        ttk.Label(modal, text=suggestion_text).grid(
            row=2,
            column=0,
            columnspan=2,
            sticky="w",
            padx=10,
            pady=(0, 8),
        )

        if initial and initial in label_by_value:
            choice_var.set(label_by_value[initial])
        elif suggested and suggested in label_by_value:
            choice_var.set(label_by_value[suggested])

        result: dict[str, str | None] = {"value": None}

        def commit() -> None:
            selected = value_by_label.get(choice_var.get())
            if not selected:
                self._show_error(title, empty_choice_message, parent=modal)
                return
            if subject_value and selected == subject_value:
                self._show_error(title, self_choice_message, parent=modal)
                return
            result["value"] = selected
            modal.destroy()

        buttons = ttk.Frame(modal)
        buttons.grid(row=3, column=0, columnspan=2, sticky="e", padx=10, pady=(0, 10))
        ttk.Button(buttons, text="Cancel", command=modal.destroy).pack(side="right")
        ttk.Button(buttons, text="Apply", command=commit).pack(side="right", padx=(0, 6))

        modal.protocol("WM_DELETE_WINDOW", modal.destroy)
        modal.bind("<Escape>", lambda _event: modal.destroy())
        modal.bind("<Return>", lambda _event: commit())
        self._place_modal_on_app_monitor(modal)
        combo.focus_set()
        modal.grab_set()
        self.wait_window(modal)
        return result["value"]

    def _ask_open_filename(self, **options) -> str:
        return filedialog.askopenfilename(parent=self, **options)

    def _ask_directory(self, **options) -> str:
        return filedialog.askdirectory(parent=self, **options)

    def _configure_tree_rows(self, tree: ttk.Treeview) -> None:
        tree.tag_configure("evenrow", background="#ffffff")
        tree.tag_configure("oddrow", background="#cccccc")

    def _row_tags(self, index: int) -> tuple[str, ...]:
        return ("oddrow",) if index % 2 else ("evenrow",)

    # ----- one-shot column fitting -----------------------------------------

    # Room for the cell padding either side of the text, and for the
    # disclosure area ttk reserves in front of a #0 label.
    TREE_CELL_PADDING = 18
    TREE_INDENT_PADDING = 26

    def _tree_font(self, style_name: str, fallback: str) -> tkfont.Font:
        spec = self.ttk_style.lookup(style_name, "font") or fallback
        try:
            return tkfont.Font(root=self, font=spec)
        except tk.TclError:
            return tkfont.Font(root=self)

    def _fit_tree_columns(self, tree: ttk.Treeview, *, max_width: int = 460) -> None:
        """2026-11-07: Fit all text once, yielding between font/Tcl reads.

        Measure every distinct string and include sort-arrow room as before.
        A width dragged while sizing is pending belongs to the user.
        """
        from .table_updates import TkSteps

        rows = tree.get_children("")
        if not rows:
            return
        tasks = getattr(self, "_tree_fit_tasks", None)
        if tasks is None:
            tasks = self._tree_fit_tasks = {}
        task = tasks.setdefault(tree, TkSteps(self))
        context = getattr(self, "context", None)
        columns = list(tree["columns"])
        widths = {column: tree.column(column, "width") for column in ("#0", *columns)}

        def measure():
            body_font = self._tree_font("Treeview", "TkDefaultFont")
            heading_font = self._tree_font("Treeview.Heading", "TkHeadingFont")
            labels = self._tree_heading_text.get(tree, {})
            raw_show = tree["show"]
            show = {
                str(part)
                for part in (raw_show.split() if isinstance(raw_show, str) else raw_show)
            }
            texts_by_column: dict[str, set[str]] = {column: set() for column in columns}
            if "tree" in show:
                texts_by_column["#0"] = set()
            yield
            for row in rows:
                if not tree.exists(row):
                    yield
                    continue
                values = tree.item(row)
                for column, value in zip(columns, values.get("values", ())):
                    texts_by_column[column].add(str(value))
                if "tree" in show:
                    texts_by_column["#0"].add(str(values.get("text", "")))
                yield
            for column, texts in texts_by_column.items():
                extra = self.TREE_INDENT_PADDING if column == "#0" else self.TREE_CELL_PADDING
                widest = 0
                for text in texts:
                    widest = max(widest, body_font.measure(text))
                    yield
                if "headings" in show:
                    label = labels.get(column) or str(tree.heading(column, "text"))
                    widest = max(widest, heading_font.measure(label + TREE_SORT_DESCENDING))
                minwidth = int(tree.column(column, "minwidth") or 0)
                if tree.column(column, "width") == widths[column]:
                    tree.column(column, width=max(minwidth, min(widest + extra, max_width)))
                yield

        task.start(measure(), valid=lambda: tree.winfo_exists() and getattr(self, "context", None) is context)

    # ----- generic click-to-sort for all table views -----------------------

    def _tree_column_name(self, tree: ttk.Treeview, column_id: str) -> str | None:
        """Map a display column id ('#3') to its logical column name so click
        handlers stay correct no matter how many columns a table has. Returns
        None for the tree column ('#0') or on any mismatch."""
        if not column_id or column_id == "#0":
            return None
        try:
            index = int(column_id[1:]) - 1
        except ValueError:
            return None
        columns = tree["columns"]
        if 0 <= index < len(columns):
            return str(columns[index])
        return None

    def _register_tree_headings(self, tree: ttk.Treeview, headings: dict[str, str]) -> None:
        """Record each heading's plain label and wire its heading button to sort
        the table by that column. `headings` maps a column id ('#0' or a column
        name) to its display label."""
        self._tree_heading_text[tree] = dict(headings)
        if not getattr(tree, "_beamxp_destroy_cleanup", None):
            # 2026-11-07: Dynamic dialogs can close through buttons, Escape,
            # WM_DELETE_WINDOW, or parent destruction. Release every bounded
            # task and its widget reference through their common Destroy event.
            tree._beamxp_destroy_cleanup = tree.bind(
                "<Destroy>", lambda event: self._forget_tree(tree) if event.widget is tree else None, add="+",
            )
        for column in headings:
            tree.heading(column, command=lambda c=column, t=tree: self._sort_tree(t, c))

    def _forget_tree(self, tree) -> None:
        for name in ("_tree_fit_tasks", "_tree_sort_tasks"):
            task = getattr(self, name, {}).pop(tree, None)
            if task is not None:
                task.cancel()
        for name in ("_tree_sort", "_tree_heading_text"):
            getattr(self, name, {}).pop(tree, None)
        for name in ("_part_rows_writer", "_trigger_rows_writer", "_slot_rows_writer", "_recommendation_rows_writer", "_variant_rows_writer"):
            writer = getattr(self, name, None)
            if writer is not None and writer.tree is tree:
                writer.cancel()
                delattr(self, name)

    def _sort_tree(self, tree: ttk.Treeview, column: str) -> None:
        self._close_tree_combo_editor()
        prev_column, prev_descending = self._tree_sort.get(tree, (None, False))
        descending = column == prev_column and not prev_descending
        self._tree_sort[tree] = (column, descending)
        self._apply_tree_sort(tree)

    def _scroll_tree(self, tree: ttk.Treeview, axis: str, *args: object) -> None:
        """Close a cell overlay before moving the rows beneath it."""
        self._close_tree_combo_editor()
        getattr(tree, axis)(*args)

    @staticmethod
    def _sort_key(value: object) -> tuple[int, object]:
        # Numeric-parseable cells sort numerically ahead of text cells, so
        # coordinate/offset columns order by value while Y/N and text columns
        # order alphabetically -- and float is never compared against str.
        text = str(value).strip()
        try:
            return (0, float(text))
        except ValueError:
            return (1, text.lower())

    def _apply_tree_sort(self, tree: ttk.Treeview) -> None:
        """2026-11-07: Reorder retained row IDs within bounded Tk callbacks."""
        from .table_updates import TkSteps

        entry = self._tree_sort.get(tree)
        if not entry or entry[0] is None:
            return
        column, descending = entry
        tasks = getattr(self, "_tree_sort_tasks", None)
        if tasks is None:
            tasks = self._tree_sort_tasks = {}
        task = tasks.setdefault(tree, TkSteps(self))
        context = getattr(self, "context", None)
        writer = next((writer for name in ("_part_rows_writer", "_trigger_rows_writer", "_slot_rows_writer", "_recommendation_rows_writer", "_variant_rows_writer")
                       if (writer := getattr(self, name, None)) is not None and writer.tree is tree), None)

        def reorder():
            while writer is not None and writer.pending:
                yield
            generation = writer.generation if writer is not None else None
            children = list(tree.get_children(""))
            values = {}
            for iid in children:
                if writer is not None and writer.generation != generation:
                    self._apply_tree_sort(tree)
                    return
                if tree.exists(iid):
                    value = tree.item(iid, "text") if column == "#0" else tree.set(iid, column)
                    values[iid] = self._sort_key(value)
                yield
            ordered = sorted(values, key=values.__getitem__, reverse=descending)
            for index, iid in enumerate(ordered):
                if writer is not None and writer.generation != generation:
                    self._apply_tree_sort(tree)
                    return
                if tree.exists(iid):
                    tree.move(iid, "", index)
                    tree.item(iid, tags=self._row_tags(index))
                yield
            if writer is not None:
                writer.invalidate(ordered)

        task.start(reorder(), valid=lambda: tree.winfo_exists()
                   and getattr(self, "context", None) is context and self._tree_sort.get(tree) == entry)
        self._update_sort_indicators(tree)

    def _restore_tree_order(self, tree: ttk.Treeview, previous_order: list[str]) -> None:
        children = list(tree.get_children(""))
        if not children:
            return
        existing = set(children)
        seen: set[str] = set()
        ordered: list[str] = []
        for iid in previous_order:
            if iid in existing and iid not in seen:
                ordered.append(iid)
                seen.add(iid)
        ordered.extend(iid for iid in children if iid not in seen)
        for index, iid in enumerate(ordered):
            tree.move(iid, "", index)
            tree.item(iid, tags=self._row_tags(index))

    def _tree_body_click(self, tree: ttk.Treeview, event: tk.Event) -> bool:
        # 2026-11-12: Early rows can be browsed/scrolled while loading, but
        # editing their provisional transforms would race the final defaults.
        if getattr(self, "model_load_busy", False) is True:
            return False
        return tree.identify_region(event.x, event.y) in {"tree", "cell"}

    def _update_sort_indicators(self, tree: ttk.Treeview) -> None:
        base = self._tree_heading_text.get(tree)
        if not base:
            return
        entry = self._tree_sort.get(tree)
        sort_column, descending = entry if entry else (None, False)
        arrow = TREE_SORT_DESCENDING if descending else TREE_SORT_ASCENDING
        for column, label in base.items():
            tree.heading(column, text=label + arrow if column == sort_column else label)
