"""The Triggers table: the transform for each interaction trigger box.

A trigger box is placed by three jbeam nodes (idRef/idX/idY) plus an offset in
the frame they build, so where it ends up after a conversion depends on what
those nodes are attached to. BeamXP can usually work that out, but not always:
on the scintilla six of sixteen boxes match no rung of the attribution ladder,
including the hood release, which therefore stayed in the left footwell
through a conversion.

Rows are keyed by the box's **authored position**, not by the part that
declares it. That is what keeps the table trim-proof: a switch authored at the
same place in the road dash and the race dash is one row with one answer, and
two boxes that merely share a name are "headlights #1" and "headlights #2".
"""

from __future__ import annotations

from concurrent.futures import CancelledError

from beamxp.core.work_cache import WorkCache
from beamxp.optional_preview_cache import record_key
from beamxp.recommendation_progress import cancel_check
from beamxp.source_analysis_inputs import source_analysis_inputs

from .config_persistence import configuration_locked
from .managed_occupants import is_seat_entry_trigger
from .shared import *
from .trigger_source_evidence import trigger_source_evidence
from .workflow_tasks import track_cache_task

TRIGGER_ROW_PREFIX = "trig"
# Tk reports keyboard modifiers as bits in event.state.
SHIFT_MASK = 0x0001
CONTROL_MASK = 0x0004
TRIGGER_MODE_LABELS = {
    core.MODE_SKIP: "Skip",
    core.MODE_TRANSLATE: "Move",
    core.MODE_MIRROR: "Mirror",
    core.MODE_FOLLOW: "Follow",
}
TRIGGER_MODE_BY_LABEL = {label: mode for mode, label in TRIGGER_MODE_LABELS.items()}
TRIGGER_MODE_OPTIONS = list(TRIGGER_MODE_LABELS.values())


class TriggersWorkflowMixin:
    """Per-trigger transform configuration, keyed by authored position."""

    def _trigger_boxes(self) -> list[dict[str, object]]:
        """2026-09-15: Read completed boxes or request a background scan."""
        if self.context is None:
            return []
        configs = tuple(self._selected_variant_names())
        if not configs:
            return []
        key = (id(self.context), configs)
        cached = getattr(self, "_trigger_box_cache", None)
        if isinstance(cached, tuple) and cached[0] == key:
            return cached[1]

        self._ensure_trigger_data()
        return []

    @staticmethod
    def _collect_trigger_boxes(
        context: core.VehicleContext, configs: tuple[str, ...]
    ) -> list[dict[str, object]]:
        """2026-09-09: Collect the same authored boxes on the UI or load worker."""
        # 2026-09-09: Resolve each trim before merging equal boxes. Shared part
        # ids and node names can have different positions after slot transforms.
        from .recommendation_cache import recommendation_source_key

        check = cancel_check(context)
        check()
        cache = None
        if configs and not getattr(context, "_recommendation_fitment_source", False):
            source = recommendation_source_key(context)
            if source is not None and all(name in context.variants for name in configs):
                # 2026-12-01: Authored trigger rows depend on the fitted trim
                # tree and node frames. Current transform choices affect only
                # the owner prediction computed separately by the table.
                cache = WorkCache(context.project_dir / "prepared" / "trigger_boxes", max_bytes=4 * 1024**2)
                key = record_key(1, source, [(name, context.variants[name].pc_path) for name in configs])
                cached = cache.load(key)
                if isinstance(cached, list):
                    check()
                    return cached
        source_analysis_inputs(context)
        by_key: dict[tuple, dict[str, object]] = {}
        complete = True
        for config_name in configs:
            check()
            try:
                selected = core.selected_parts_for_config(context, config_name)
                positions = core.selected_node_positions_for_config(context, config_name)
            except CancelledError:
                raise
            except Exception:
                complete = False
                continue

            # 2026-10-19: per selected instance, so each seat's occupant
            # contributes its own enter-seat box (see trigger_part_views).
            for part_id, part_body in core.trigger_part_views(context, selected):
                # 2026-11-11: Reuse identical resolved rows/frames across fits;
                # each table entry below still owns its mutable result state.
                twinned, source_refs, placements = trigger_source_evidence(part_body, positions)
                if not source_refs:
                    continue
                refs = dict(source_refs)
                for trigger_id, (anchor, centre) in placements:
                    # Keyed on the anchor -- the raw authored value, so a saved
                    # answer survives corrections to how a shape is read -- but
                    # shown at the shape's middle, which is where it really is.
                    key_at = core.trigger_position_key(trigger_id, anchor)
                    if key_at is None:
                        continue
                    entry = by_key.setdefault(key_at, {
                        "trigger": trigger_id,
                        "at": key_at[1],
                        "centre": centre,
                        "parts": set(),
                        "twinned": False,
                        "ref": "",
                    })
                    entry["parts"].add(part_id)
                    if trigger_id in twinned:
                        entry["twinned"] = True
                    if not entry["ref"]:
                        entry["ref"] = refs.get(trigger_id, "")

        counts: dict[str, int] = {}
        for trigger_id, _at in by_key:
            counts[trigger_id] = counts.get(trigger_id, 0) + 1
        ordinals: dict[str, int] = {}
        boxes: list[dict[str, object]] = []
        for key_at in sorted(by_key, key=lambda item: (item[0].lower(), item[1])):
            trigger_id, at = key_at
            entry = by_key[key_at]
            if counts[trigger_id] > 1:
                ordinals[trigger_id] = ordinals.get(trigger_id, 0) + 1
                label = f"{trigger_id} #{ordinals[trigger_id]}"
            else:
                label = trigger_id
            boxes.append({
                "id": f"{TRIGGER_ROW_PREFIX}|{trigger_id}|{at[0]}|{at[1]}|{at[2]}",
                "key": key_at,
                "trigger": trigger_id,
                "label": label,
                "at": at,
                "centre": entry.get("centre") or at,
                "parts": sorted(entry["parts"]),
                "twinned": bool(entry["twinned"]),
                "ref": str(entry["ref"]),
            })
        check()
        if complete and cache is not None and recommendation_source_key(context) == source:
            cache.store(key, boxes)
        return boxes

    def _auto_action(self, box: dict[str, object], node_transforms) -> str:
        """The transform the build will give this box if left unanswered.

        This has to agree with the build, not merely with the attribution
        ladder: a twinned pair is left alone before attribution is consulted
        at all, so reporting the ladder's verdict for one would promise a
        mirror the build never performs.

        A box the ladder finds no owner for is reported as Skip, because that
        is what the build does with it -- ``part_has_relocatable_trigger``
        finds no transforming owner and leaves the box exactly where it was.
        Naming that outcome after the reason for it said nothing the user
        could act on and named a transform that does not exist.
        """
        if box.get("twinned"):
            return core.MODE_SKIP
        hit = node_transforms.get(str(box.get("ref") or ""))
        return str(hit[0]) if hit is not None else core.MODE_SKIP

    def _trigger_rows(self) -> list[dict[str, object]]:
        """The boxes with the user's answer and the automatic verdict attached.

        Both are cheap to read off the cached scan, so they are layered on
        here rather than baked into it.
        """
        if not self._ensure_trigger_data():
            return []
        boxes = self._trigger_boxes()
        if not boxes:
            return []
        chosen = core.trigger_mode_map(self.conversion)
        offsets = core.trigger_offset_map(self.conversion)
        offsets_y = core.trigger_offset_map(self.conversion, "Y")
        offsets_z = core.trigger_offset_map(self.conversion, "Z")
        owners = self._trigger_auto_owners()
        node_transforms = owners[1] if owners else {}
        rows: list[dict[str, object]] = []
        for box in boxes:
            rows.append({
                **box,
                "mode": chosen.get(box["key"]),
                "offset": offsets.get(box["key"]),
                "offsetY": offsets_y.get(box["key"]),
                "offsetZ": offsets_z.get(box["key"]),
                "auto_action": self._auto_action(box, node_transforms),
            })
        return rows

    @staticmethod
    def _effective_trigger_mode(row: dict[str, object]) -> str:
        """The transform this box will receive: the user's, or the prediction.

        The ladder reports its verdict using the same names the modes carry,
        so an unanswered row needs no translation -- and, since a prediction
        is only ever Skip, Move, Mirror or Mirror Move, the result is always a
        real transform rather than a placeholder for "no answer yet".
        """
        mode = row.get("mode")
        return str(mode) if mode is not None else str(row.get("auto_action") or core.MODE_SKIP)

    def _trigger_actions(self) -> dict[tuple, str]:
        """(trigger id, position) -> the action each box will receive.

        The preview needs this to draw a box where it will end up, and the
        answer costs an attribution-ladder run, so it is taken from the rows
        the table has already resolved rather than worked out again.
        """
        mode_actions = {
            core.MODE_SKIP: "skip",
            core.MODE_TRANSLATE: "translate",
            core.MODE_MIRROR: "mirror",
            core.MODE_FOLLOW: "follow",
        }
        actions: dict[tuple, str] = {}
        for row in self._trigger_rows():
            mode = row.get("mode")
            actions[row["key"]] = (
                mode_actions.get(str(mode), "skip")
                if mode
                else str(row.get("auto_action") or "")
            )
        return actions

    def _trigger_label(self, row: dict[str, object]) -> str:
        """The Trigger cell: the box's name alone.

        Rows are keyed by position, but the position is not shown: two boxes at
        different places are already told apart by the "#1"/"#2" the row label
        carries, and the coordinates only cost the column the width its names
        need. Click a row and the preview says where it is.
        """
        return str(row["label"])

    def _trigger_mode_label(self, row: dict[str, object]) -> str:
        """The Transform cell: what the box will do, chosen or predicted.

        A row the user has not answered reads as the plain transform it will
        get, not as an announcement that nobody has answered it. The table's
        job is to state what the build will do; disagreeing with it is what
        picking a transform is for.
        """
        if (getattr(self, "_vehicle_analysis_seq", None) == getattr(self, "vehicle_load_seq", -1)
                and row["key"] not in self._vehicle_analysis_triggers):
            return "Analysing..."
        return mode_label(self._effective_trigger_mode(row))

    def _trigger_offset_display(
        self, row: dict[str, object], axis: str = "X", *, manual_delta: bool | None = None,
    ) -> str:
        """The box's Move X cell.

        Open on the transforms that move the box -- the whole distance for a
        Move, a nudge over the reflection for a Mirror. A row left on the
        prediction reads "N/A" even where that prediction is one of those,
        because the distance it travels is the owning mesh's: this box has no
        Move X of its own to show, and writing one here would quietly detach it
        from the mesh it was matched to. Choose the transform outright -- which
        is what tells the build to stop following that mesh -- and the column
        opens up.
        """
        mode = str(row.get("mode") or "")
        return offset_display(
            mode if mode in core.TRIGGER_OFFSET_MODES else core.MODE_SKIP,
            row.get("offset" if axis == "X" else "offset" + axis),
            manual_delta=self.manual_delta_enabled.get() if manual_delta is None else manual_delta, axis=axis,
        )

    def _trigger_auto_owners(self):
        """2026-09-15: Read worker-prepared prop/node-group attribution only."""
        if self._trigger_data_key() is None:
            return None
        if not self._ensure_trigger_data():
            return None
        cached = self.trigger_owner_cache
        return cached[1] if cached is not None and cached[0] == self._trigger_data_key() else None

    def _trigger_answers_complete(self, scope) -> bool:
        # 2026-11-08: Explicit answers (including Skip) and twinned boxes do
        # not use mesh attribution. Only a completed source scan proves this.
        cached = self._trigger_box_cache
        if cached is None or cached[0] != scope:
            return False
        chosen = core.trigger_mode_map(self.conversion)
        return all(box.get("twinned") or box["key"] in chosen for box in cached[1])

    def _trigger_data_key(self):
        if self.context is None:
            return None
        configs = tuple(self._selected_variant_names())
        if not configs:
            return None
        modes = core.active_part_modes(self.conversion)
        dependencies = getattr(self, "_trigger_mesh_dependencies", None)
        if dependencies is not None and dependencies[0] == (id(self.context), configs):
            modes = {mesh: mode for mesh, mode in modes.items() if mesh in dependencies[1]}
        return (id(self.context), configs, frozenset(modes.items()))

    def _ensure_trigger_data(self) -> bool:
        """2026-09-15: Coalesce requests; never resolve JBeam on the UI thread."""
        key = self._trigger_data_key()
        if key is None:
            return True
        owners = self.trigger_owner_cache
        boxes = self._trigger_box_cache
        if self._trigger_answers_complete(key[:2]):
            return True
        if owners is not None and owners[0] == key and boxes is not None and boxes[0] == key[:2]:
            return True
        if self.trigger_data_running:
            return False
        self.trigger_data_running = True
        self.trigger_data_seq += 1
        seq = self.trigger_data_seq
        cached_boxes = boxes[1] if boxes is not None and boxes[0] == key[:2] else None
        future = self.part_resolver.submit(
            self._prepare_trigger_data, self.context, key[1], dict(key[2]), cached_boxes)
        track_cache_task(self, future)
        self._trigger_data_future = (key[:2], future)
        future.add_done_callback(lambda completed: self.worker_queue.put(
            ("trigger_data_done", (seq, key, completed))))
        return False

    @classmethod
    def _prepare_trigger_data(cls, context, configs, modes, boxes=None):
        if boxes is None:
            boxes = cls._collect_trigger_boxes(context, configs)
        dependencies = None
        try:
            selected = core.selected_parts_for_config(context, configs[0])
            owners = core.trigger_owners_for_config(
                context,
                selected,
                modes,
                {},
                core.HAND_RHD,
                core.selected_node_positions_for_config(context, configs[0]),
            )
        except Exception:
            owners = ([], {}, [])
        else:
            try:
                from .trigger_dependencies import owner_mesh_dependencies
                dependencies = owner_mesh_dependencies(context, selected)
            except Exception:
                # 2026-11-08: Failed dependency discovery retains the broad
                # modes key; it must not discard valid ownership predictions.
                pass
        return boxes, owners, dependencies

    def _handle_trigger_data_done(self, payload):
        seq, key, completed = payload
        self._trigger_data_future = None
        self.trigger_data_running = False
        if seq != self.trigger_data_seq or key != self._trigger_data_key():
            self._ensure_trigger_data()
            return
        try:
            boxes, owners, dependencies = completed.result()
        except Exception as exc:
            boxes, owners, dependencies = [], ([], {}, []), None
            self.status_var.set(f"Trigger preparation failed: {exc}")
        self._trigger_box_cache = (key[:2], boxes)
        if dependencies is not None:
            self._trigger_mesh_dependencies = (key[:2], dependencies)
        self.trigger_owner_cache = (self._trigger_data_key(), owners)
        pending = getattr(self, '_preview_trigger_actions', None)
        if pending is not None:
            self._preview_trigger_actions = None
            snapshot, future = pending
            from beamxp.plates.settings import layout_snapshot
            if layout_snapshot(self._mesh_scene_snapshot()) == layout_snapshot(snapshot):
                future.set_result(self._trigger_actions())
            else:
                future.cancel()
        self._refresh_triggers_if_needed()
        self._refresh_viewer()
        self._schedule_mesh_scene(immediate=True)

    def _invalidate_trigger_cache(self) -> None:
        # 2026-09-15: Keep the running flag until its callback drains; stale
        # results cannot repopulate caches after a vehicle switch or edit.
        self.trigger_data_seq += 1
        self.trigger_owner_cache = None
        self._trigger_box_cache = None
        self._trigger_mesh_dependencies = None
        self._trigger_refresh_key = None
        self._trigger_table_presentation = None

    def _trigger_presentation_key(self):
        data_key = self._trigger_data_key()
        if data_key is not None and self._trigger_answers_complete(data_key[:2]):
            data_key = data_key[:2]
        return (
            data_key,
            getattr(self, "_vehicle_analysis_seq", None),
            frozenset(getattr(self, "_vehicle_analysis_triggers", ())),
            frozenset(core.trigger_mode_map(self.conversion).items()),
            *(frozenset(core.trigger_offset_map(self.conversion, axis).items()) for axis in "XYZ"),
            self.manual_delta_enabled.get(), self.trigger_filter_var.get().strip().lower(),
        )

    def _refresh_triggers_if_needed(self) -> None:
        """2026-11-08: Mesh-only edits leave unrelated trigger rows untouched."""
        if not hasattr(self, "trigger_tree"):
            return
        if self._trigger_presentation_key() != getattr(self, "_trigger_refresh_key", None):
            self._refresh_triggers()

    def _refresh_triggers(self) -> None:
        with timed_ui("_refresh_triggers"):
            if not hasattr(self, "trigger_tree"):
                return
            writer = getattr(self, "_trigger_rows_writer", None)
            if self.context is None:
                self.trigger_rows_by_iid = {}
                self._trigger_refresh_key = None
                self._trigger_table_scope = None
                self._trigger_table_presentation = None
                if writer is not None:
                    writer.cancel()
                self.trigger_tree.delete(*self.trigger_tree.get_children())
                return
            scope = (id(self.context), tuple(self._selected_variant_names()))
            if not self._ensure_trigger_data():
                # 2026-11-08: A pending prediction is not an empty inventory.
                # Keep rows/selection while a mesh owner's new mode resolves;
                # rows from a different vehicle/config must not remain editable.
                if scope != getattr(self, "_trigger_table_scope", None):
                    if writer is not None:
                        writer.cancel()
                    self.trigger_tree.delete(*self.trigger_tree.get_children())
                    self.trigger_rows_by_iid = {}
                    self._trigger_table_scope = scope
                    self._trigger_table_presentation = None
                    self._trigger_refresh_key = None
                return
            from .table_updates import TreeRowsWriter

            if writer is None:
                writer = self._trigger_rows_writer = TreeRowsWriter(self, self.trigger_tree, self._row_tags)
            context = self.context
            query = self.trigger_filter_var.get().strip().lower()
            manual_delta = self.manual_delta_enabled.get()
            rows_by_iid = {}
            presentation = []
            for row in self._trigger_rows():
                if is_seat_entry_trigger(row.get("trigger")):
                    continue
                label = self._trigger_label(row)
                mode = self._trigger_mode_label(row)
                if query and query not in label.lower() and query not in mode.lower():
                    continue
                row_id = str(row["id"])
                rows_by_iid[row_id] = row
                presentation.append((row_id, "", (
                    label, mode,
                    *(self._trigger_offset_display(row, axis, manual_delta=manual_delta) for axis in "XYZ"),
                )))
            self.trigger_rows_by_iid = rows_by_iid
            self._trigger_refresh_key = self._trigger_presentation_key()
            identity = (scope, presentation)
            if identity == getattr(self, "_trigger_table_presentation", None):
                return
            self._trigger_table_scope = scope
            self._trigger_table_presentation = identity
            writer.submit(presentation, valid=lambda: self.context is context
                          and tuple(self._selected_variant_names()) == scope[1])

    @staticmethod
    def _toggle_tree_selection(tree, item: str) -> None:
        """Ctrl-click semantics for a row picked in the 3D preview: add it to
        the selection, or drop it if it was already there, so a mis-pick is
        undone by picking it again rather than by starting over."""
        current = list(tree.selection())
        if item in current:
            tree.selection_set([row for row in current if row != item])
        else:
            tree.selection_add(item)

    def _note_selection_modifier(self, event: tk.Event) -> None:
        """Record whether the click about to land is holding Ctrl or Shift.

        Bound ahead of the Treeview's own class binding, so the flag is set
        before <<TreeviewSelect>> fires and ``_claim_selection`` reads it.
        """
        try:
            state = int(getattr(event, "state", 0) or 0)
        except (TypeError, ValueError):
            state = 0
        self._selection_accumulating = bool(state & (SHIFT_MASK | CONTROL_MASK))

    def _claim_selection(self, owner: str, item: str = "") -> None:
        """Give the selection to the table being clicked, at click time.

        Deliberately driven by the click and NOT by <<TreeviewSelect>>. Tk
        *queues* that event rather than sending it: a handler runs after the
        call that changed the selection has returned, so any "we are only
        rebuilding" flag set around the change is already back off by the time
        the handler reads it. A rebuild's own re-selection is then
        indistinguishable from a click, and clearing from the handler took the
        other table down with every refresh. Deciding here removes the timing
        question rather than trying to win it.

        A plain click starts fresh, so the other table is cleared: a transform
        must never land on rows still selected in a table the user has stopped
        looking at. Ctrl- and Shift-click say "add to what I have", so both
        tables keep their rows -- which is the point, because a shifter's
        meshes and the boxes that label them want the same Move and the same
        Move X in one edit.

        A click that lands *inside* a selection this table already holds is an
        edit of that selection, not a new one, so it leaves the other table
        alone. That is what lets Move X be typed into one row of a gathered
        set without dropping the rest of it.

        2026-09-07: the ceding table's *focus* row goes with its selection. Tk
        keeps a Treeview's focused item when the selection is cleared, and both
        tables fall back to that item when nothing is selected -- so the mesh
        row clicked just before the user moved to the Triggers table stayed a
        live target, and the next trigger transform landed on it too.
        """
        self._pending_island_pick = None
        if getattr(self, "_selection_accumulating", False):
            return
        own = getattr(self, "part_tree" if owner == "parts" else "trigger_tree", None)
        if own is not None and item and own.exists(item) and item in own.selection():
            return
        other = getattr(self, "trigger_tree" if owner == "parts" else "part_tree", None)
        if other is None:
            return
        if other.selection():
            other.selection_set([])
        other.focus("")

    def _select_row_for_edit(self, owner: str, item: str) -> None:
        """2026-09-09: An unselected cell starts a fresh edit in either table."""
        tree = self.part_tree if owner == "parts" else self.trigger_tree
        if item not in tree.selection():
            # 2026-09-09: Cell handlers bypass Tk's row selection. Replace the
            # whole group here, even with Ctrl/Shift held; those gather via names.
            other = getattr(self, "trigger_tree" if owner == "parts" else "part_tree", None)
            if other is not None:
                if other.selection():
                    other.selection_set([])
                other.focus("")
            tree.selection_set([item])
        tree.focus(item)

    def _clear_all_selection(self) -> None:
        """Nothing selected in either table -- an empty click in the preview.

        No re-entrancy guard needed: neither table's <<TreeviewSelect>> handler
        changes a selection any more, so clearing one cannot come back here.
        """
        for name in ("part_tree", "trigger_tree"):
            tree = getattr(self, name, None)
            if tree is None:
                continue
            if tree.selection():
                tree.selection_set([])
            # Nothing selected has to mean nothing targeted, so the focus row
            # goes too -- the transform fallbacks read it. 2026-09-07.
            tree.focus("")
        self._refresh_trigger_highlight()
        self._update_detail()

    def _trigger_selection_changed(self) -> None:
        # Nothing here decides who owns the selection. Tk queues this event, so
        # it arrives indistinguishable from the one a rebuild's re-selection
        # produces; _claim_selection runs from the click instead.
        self._refresh_trigger_highlight()

    def _refresh_trigger_highlight(self) -> None:
        """Push the trigger selection to the preview without a full rebuild."""
        viewer = getattr(self, "viewer", None)
        if viewer is None or not getattr(self, "viewer_supports_scene", False):
            return
        if not hasattr(viewer, "set_selected_ids"):
            return
        viewer.set_selected_ids(
            set(self._selected_preview_ids()) | self._selected_trigger_scene_ids()
        )

    def _trigger_click(self, event: tk.Event) -> str | None:
        if configuration_locked(self):
            return None
        self._note_selection_modifier(event)
        self._close_tree_combo_editor()
        if not self._tree_body_click(self.trigger_tree, event):
            return None
        item = self.trigger_tree.identify_row(event.y)
        row = getattr(self, "trigger_rows_by_iid", {}).get(item)
        if not item or row is None:
            return None
        self._claim_selection("triggers", item)
        column = self.trigger_tree.identify_column(event.x)
        name = self._tree_column_name(self.trigger_tree, column)
        if name not in {"mode", "offset", "offsetY", "offsetZ"}:
            # The Trigger column is the one you gather rows by, so the click has
            # to reach the Treeview's own class binding -- that binding is what
            # gives Ctrl- and Shift-click their meaning. Returning "break" here
            # swallowed it and left the table single-select whatever its
            # selectmode said.
            return None
        self._select_row_for_edit("triggers", item)
        if name == "mode":
            # Opens on what the cell shows, prediction included, so the list
            # starts from the transform in force rather than from blank.
            current = TRIGGER_MODE_LABELS.get(self._effective_trigger_mode(row), "")

            def commit(value: str) -> None:
                self._set_trigger_mode(row, TRIGGER_MODE_BY_LABEL.get(value, core.MODE_SKIP))

            self._edit_tree_combo(
                self.trigger_tree, item, column, TRIGGER_MODE_OPTIONS, current, commit
            )
        elif name in {"offset", "offsetY", "offsetZ"}:
            axis = {"offset": "X", "offsetY": "Y", "offsetZ": "Z"}[name]
            if str(row.get("mode") or "") not in core.TRIGGER_OFFSET_MODES:
                self.status_var.set(
                    "This box travels with the mesh it was matched to. Pick its transform "
                    f"yourself to give it a Δ{axis} of its own."
                    if row.get("mode") is None
                    else f"Δ{axis} only applies to a box set to Move or Mirror"
                )
                return "break"
            self._edit_tree_entry(
                self.trigger_tree,
                item,
                column,
                offset_label(row.get("offset" if axis == "X" else "offset" + axis)),
                lambda value: self._set_trigger_offset(row, value) if axis == "X" else self._apply_offset_to_selection(value, axis),
            )
        return "break"

    def _set_trigger_mode(self, row: dict[str, object], mode: str) -> None:
        """The Triggers dropdown. Speaks for the whole selection, as the parts
        one does; the row it was opened on is one of the rows it applies to."""
        self._apply_mode_to_selection(mode)

    def _set_trigger_offset(self, row: dict[str, object], value: str) -> None:
        self._apply_offset_to_selection(value)

    def _apply_offset_to_selection(self, value: str, axis: str = "X") -> None:
        """2026-11-04: Set one axis on everything selected in both tables.

        Rows whose transform has no distance to take -- a Skip, or a box left
        on the prediction, which travels with the mesh it was matched to --
        are passed over rather than being quietly given a mode they were never
        set to, and counted in the message so a silent no-op cannot look like
        a change.
        """
        if configuration_locked(self):
            return
        cleaned = value.strip()
        if cleaned:
            try:
                parsed = float(cleaned)
            except ValueError:
                parsed = None
            if parsed is None or parsed != parsed or parsed in (float("inf"), float("-inf")):
                self._show_error(
                    "Invalid offset",
                    f"Δ{axis} must be blank or a finite number in metres.",
                )
                return
            if parsed == 0 and axis == "X":
                # Stored on a mesh this fails the build later with "Delta X
                # magnitude is zero"; on a box it is silently no override. Say
                # so now instead, and point at the two things that mean it.
                self._show_error(
                    "Invalid offset",
                    "ΔX cannot be zero. Leave it blank to use the conversion delta, or set "
                    "the transform to Skip to leave the part exactly where it is.",
                )
                return

        stored = float(cleaned) if cleaned else None
        targets, _rows = self._selected_part_mode_targets()
        meshes = [
            object_id
            for object_id in targets
            if str(self._get_part_setting(object_id, "mode", core.MODE_SKIP)) in OFFSET_MODES
        ]
        trigger_rows = self._selected_trigger_rows()
        boxes = [
            row for row in trigger_rows
            if str(row.get("mode") or "") in core.TRIGGER_OFFSET_MODES
        ]
        if not meshes and not boxes:
            self.status_var.set(f"Δ{axis} applies only to rows set to Move or Mirror")
            return

        for object_id in meshes:
            self._part_settings(object_id)["translateOffset" + (axis if axis != "X" else "")] = stored
        for row in boxes:
            core.set_trigger_offset(self.conversion, str(row["trigger"]), row["at"], stored, axis)
        if boxes:
            self._refresh_triggers()
            self._reselect_trigger_rows(boxes)
        if meshes:
            self._refresh_part_transform_cells(meshes)
            self._refresh_delta_label()
        self._update_detail()
        what = f"Δ{axis} {offset_label(cleaned)}" if cleaned else f"Δ{axis} cleared"
        self.status_var.set(
            self._selection_change_message(
                what, len(meshes), len(boxes), len(trigger_rows) - len(boxes)
            )
        )

    def _selected_trigger_rows(self) -> list[dict[str, object]]:
        """Every selected trigger row, in table order."""
        if not hasattr(self, "trigger_tree"):
            return []
        by_iid = getattr(self, "trigger_rows_by_iid", {})
        return [row for item in self.trigger_tree.selection() if (row := by_iid.get(item))]

    def _set_selected_mode_shortcut(self, _event: tk.Event, mode: str) -> str | None:
        """The Q/W/E/R/T/Y entry point. Stands down for whatever is being typed
        into; the dropdowns reach ``_apply_mode_to_selection`` directly, since
        the combobox committing the edit is itself a typing widget."""
        focus = self.focus_get()
        # Only typing targets swallow the hotkeys; buttons and other focusable
        # widgets don't react to letter keys, so mode setting stays live.
        if focus is not None and focus.winfo_class() in TYPING_WIDGET_CLASSES:
            return None
        return self._apply_mode_to_selection(mode)

    def _apply_mode_to_selection(self, mode: str) -> str | None:
        """Set one transform on everything selected, in both tables at once.

        Q/W/E/R/T/Y run along the parts dropdown. The two tables no longer take
        turns: a Ctrl-click can gather a shifter's meshes and the trigger boxes
        that label them, and one keystroke moves the lot. Where the two
        disagree about a mode -- a box takes only Skip, Move or Mirror -- the
        rows that can take it still do, and the message says what stood out.
        """
        if configuration_locked(self):
            return None
        if self.context is None or getattr(self, "model_load_busy", False) is True:
            return None
        targets, target_rows = self._selected_part_mode_targets()
        trigger_rows = self._selected_trigger_rows()
        if not targets and not trigger_rows:
            if hasattr(self, "part_tree") and any(
                self._part_child_override(row_id) for row_id in self.part_tree.selection()
            ):
                self.status_var.set(
                    "Effective source/replaced rows are controlled by their Replace Source parent"
                )
                return "break"
            return None

        # Swap Mesh and Replace Source are pairings rather than settings: each
        # needs a partner picked for the one row it is set on, so they stay
        # single-target and never reach a trigger box.
        if mode in {core.MODE_MIRROR_STRUCTURAL, core.MODE_REPLACE_SOURCE}:
            if any(target in getattr(self, "_island_rows", {}) for target in targets):
                self.status_var.set("Islands support Skip, Move and Mirror")
                return "break"
            noun = "mesh" if mode == core.MODE_MIRROR_STRUCTURAL else "part"
            if len(targets) != 1 or trigger_rows:
                self.status_var.set(
                    f"Select one {noun} to set {mode_label(mode)}; it needs a source {noun}"
                )
                return "break"
            if mode == core.MODE_MIRROR_STRUCTURAL:
                self._set_part_mode(targets[0], mode)
            else:
                self._set_part_mode(targets[0], mode, row_id=target_rows[0])
            return "break"

        takeable = [row for row in trigger_rows if mode in TRIGGER_MODE_LABELS]
        if mode == core.MODE_EDIT_ISLANDS:
            targets = [target for target, row in zip(targets, target_rows)
                       if mode in self._mode_values_for_part_row(row)]
            if not targets:
                self.status_var.set("Select a mesh with geometry to edit its islands")
                return "break"
        # 2026-11-18: A mixed selection's meshes cannot acquire a trigger mode.
        if mode == core.MODE_FOLLOW:
            targets = []
        if not targets and not takeable:
            self.status_var.set("Select triggers for Follow (F); triggers also take Skip (Q), Move (W) or Mirror (E)")
            return "break"

        if targets:
            self._apply_part_modes(targets, mode)
        for row in takeable:
            core.set_trigger_mode(self.conversion, str(row["trigger"]), row["at"], mode)
        if takeable:
            self._refresh_triggers()
            self._reselect_trigger_rows(takeable)
        if targets:
            self._refresh_part_transform_cells(targets)
            self._refresh_delta_label()
        self._update_detail()
        self.status_var.set(
            self._selection_change_message(
                mode_label(mode), len(targets), len(takeable), len(trigger_rows) - len(takeable)
            )
        )
        return "break"

    @staticmethod
    def _selection_change_message(
        what: str,
        meshes: int,
        triggers: int,
        refused_triggers: int = 0,
    ) -> str:
        parts = []
        if meshes:
            parts.append(f"{meshes} mesh(es)")
        if triggers:
            parts.append(f"{triggers} trigger(s)")
        message = f"{what} on {' and '.join(parts)}" if parts else f"{what}: nothing to change"
        if refused_triggers:
            message += f"; {refused_triggers} trigger(s) cannot take it"
        return message

    def _reselect_trigger_rows(self, rows: list[dict[str, object]]) -> None:
        """Put the selection back after a refresh rebuilt the table's rows."""
        if not hasattr(self, "trigger_tree"):
            return
        wanted = [str(row["id"]) for row in rows if self.trigger_tree.exists(str(row["id"]))]
        if not wanted:
            return
        self.trigger_tree.selection_set(wanted)
        self.trigger_tree.focus(wanted[0])
        self.trigger_tree.see(wanted[0])

    def _selected_trigger_scene_ids(self) -> set[str]:
        """The scene group names of the currently selected trigger rows."""
        if not hasattr(self, "trigger_tree"):
            return set()
        return {
            str(item)
            for item in self.trigger_tree.selection()
            if item in getattr(self, "trigger_rows_by_iid", {})
        }

    def _select_trigger_row(self, row_id: str) -> None:
        if hasattr(self, "trigger_tree") and self.trigger_tree.exists(row_id):
            self.trigger_tree.selection_set([row_id])
            self.trigger_tree.focus(row_id)
            self.trigger_tree.see(row_id)

    def _selected_trigger_row(self) -> dict[str, object] | None:
        """The one box Reset acts on: selected, else focused.

        The focus fallback stands down while the parts table holds the
        selection, for the reason ``_selected_part_mode_targets`` gives: Tk
        keeps this table's focused row after it has ceded the selection, and a
        button must not act on a row the user has stopped looking at.
        2026-09-07.
        """
        if not hasattr(self, "trigger_tree"):
            return None
        selection = self.trigger_tree.selection()
        if selection:
            item = str(selection[0])
        else:
            part_tree = getattr(self, "part_tree", None)
            if part_tree is not None and part_tree.selection():
                return None
            item = str(self.trigger_tree.focus() or "")
        return getattr(self, "trigger_rows_by_iid", {}).get(item)

    def _reset_selected_trigger(self) -> None:
        """Hand one box back to the automatic attribution."""
        row = self._selected_trigger_row()
        if row is None:
            return
        core.clear_trigger_mode(self.conversion, str(row["trigger"]), row["at"])
        self._refresh_triggers()
        self._select_trigger_row(str(row["id"]))
        self._update_detail()
        self.status_var.set(f"{row['label']} back to the recommendation")

    def _toggle_triggers_visible(self) -> None:
        """Show or hide every trigger box in the preview.

        The boxes sit over the cabin geometry they label, so they are worth
        getting out of the way while a mesh underneath is being judged. Only
        the drawing changes: the rows, their transforms and the build are
        untouched, and a hidden box stops being pickable rather than becoming
        an invisible click target.
        """
        self.triggers_visible = not self.triggers_visible
        self._apply_trigger_visibility()
        self.status_var.set(
            "Trigger boxes shown" if self.triggers_visible else "Trigger boxes hidden"
        )

    def _apply_trigger_visibility(self) -> None:
        """Push the toggle to the button label and the viewer."""
        if hasattr(self, "toggle_triggers_button"):
            self.toggle_triggers_button.configure(
                text="Hide" if self.triggers_visible else "Show"
            )
        viewer = getattr(self, "viewer", None)
        # The box-viewer fallback draws no trigger boxes at all, so it has
        # nothing to switch off.
        if viewer is not None and hasattr(viewer, "set_triggers_visible"):
            viewer.set_triggers_visible(self.triggers_visible)

    def _clear_trigger_modes(self) -> None:
        core.clear_trigger_modes(self.conversion)
        self._refresh_triggers()
        self._update_detail()
        self.status_var.set("Cleared every trigger override")

    def _focus_trigger_table_shortcut(self, event: tk.Event) -> str | None:
        focus = self.focus_get()
        if focus is not None and focus.winfo_class() in {"Entry", "TEntry", "TCombobox", "Text"}:
            return None
        if hasattr(self, "trigger_tree"):
            self.trigger_tree.focus_set()
            children = self.trigger_tree.get_children()
            if children and not self.trigger_tree.selection():
                self.trigger_tree.selection_set([children[0]])
                self.trigger_tree.focus(children[0])
        return "break"
