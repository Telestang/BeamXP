"""2026-11-07: Table presentation yields and discards superseded row writes."""

from types import SimpleNamespace
from unittest.mock import Mock

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.part_editing import PartEditingMixin
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin
from beamxp.hand_drive_ui.recommendations_ui import RecommendationsUIMixin
from beamxp.hand_drive_ui.slots_workflow import SlotsWorkflowMixin
from beamxp.hand_drive_ui.table_updates import TkSteps, TreeRowsWriter
from beamxp.hand_drive_ui.triggers_workflow import TriggersWorkflowMixin
from beamxp.hand_drive_ui.windowing import WindowingMixin


class Owner:
    def __init__(self):
        self.callbacks = {}
        self.serial = 0

    def after(self, _delay, callback):
        self.serial += 1
        self.callbacks[self.serial] = callback
        return self.serial

    def after_cancel(self, token):
        self.callbacks.pop(token, None)

    def tick(self):
        token = next(iter(self.callbacks))
        self.callbacks.pop(token)()

    def drain(self):
        while self.callbacks:
            self.tick()


class Tree:
    def __init__(self):
        self.rows = {}
        self.writes = []
        self.selection = set()

    def get_children(self, _parent=""):
        return tuple(self.rows)

    def insert(self, _parent, _index, *, iid, **values):
        assert iid not in self.rows
        self.rows[iid] = values
        self.writes.append(("insert", iid))

    def delete(self, iid):
        del self.rows[iid]
        self.selection.discard(iid)
        self.writes.append(("delete", iid))

    def item(self, iid, option=None, **values):
        if values:
            self.rows[iid].update(values)
            self.writes.append(("update", iid))
        return self.rows[iid] if option is None else self.rows[iid][option]

    def exists(self, iid):
        return iid in self.rows

    def winfo_exists(self):
        return True

    def move(self, iid, _parent, index):
        ids = [row for row in self.rows if row != iid]
        ids.insert(index, iid)
        self.rows = {row: self.rows[row] for row in ids}

    def set(self, iid, _column, value=None):
        if value is not None:
            self.rows[iid]["values"] = (value, *self.rows[iid]["values"][1:])
        return self.rows[iid]["values"][0]


def setup_writer(batch=2):
    owner, tree = Owner(), Tree()
    return owner, tree, TreeRowsWriter(owner, tree, lambda i: (str(i % 2),), batch=batch, budget=10)


def test_rows_yield_and_unchanged_refresh_keeps_selection_without_writes():
    owner, tree, writer = setup_writer()
    rows = [(str(i), str(i), (i,)) for i in range(7)]
    completed = Mock()
    writer.submit(rows, completed=completed)
    assert not tree.rows
    owner.tick()
    assert len(tree.rows) == 2 and writer.pending
    owner.drain()
    completed.assert_called_once_with()
    tree.selection = {"2"}
    tree.writes.clear()
    writer.submit(rows)
    owner.drain()
    assert not tree.writes and tree.selection == {"2"}


def test_latest_request_cancels_queued_and_already_captured_callbacks():
    owner, tree, writer = setup_writer()
    old_complete, new_complete = Mock(), Mock()
    writer.submit([(str(i), "old", ()) for i in range(7)], completed=old_complete)
    owner.tick()
    stale_callback = next(iter(owner.callbacks.values()))
    writer.submit([("1", "latest", ()), ("new", "new", ())], completed=new_complete)
    stale_callback()
    owner.drain()
    assert tuple(tree.rows) == ("1", "new")
    assert tree.rows["1"]["text"] == "latest"
    old_complete.assert_not_called()
    new_complete.assert_called_once_with()


def test_context_guard_cancels_pending_writes_and_completion():
    owner, tree, writer = setup_writer()
    current = [True]
    completed = Mock()
    writer.submit([(str(i), "row", ()) for i in range(7)],
                  valid=lambda: current[0], completed=completed)
    owner.tick()
    current[0] = False
    owner.drain()
    assert len(tree.rows) == 2 and not writer.pending
    completed.assert_not_called()


def test_retained_order_and_selection_survive_removals_and_new_rows():
    owner, tree, writer = setup_writer()
    writer.submit([(str(i), str(i), ()) for i in range(4)])
    owner.drain()
    tree.rows = {key: tree.rows[key] for key in ("2", "3", "1", "0")}
    tree.selection = {"3", "0"}
    order = writer.submit([("3", "changed", ()), ("1", "1", ()), ("2", "2", ()), ("4", "4", ())])
    owner.drain()
    assert order == ["2", "3", "1", "4"]
    assert tuple(tree.rows) == tuple(order) and tree.selection == {"3"}
    assert [row["tags"] for row in tree.rows.values()] == [("0",), ("1",), ("0",), ("1",)]


def test_cancel_prevents_any_future_widget_write():
    owner, tree, writer = setup_writer()
    writer.submit([("a", "row", ())])
    callback = next(iter(owner.callbacks.values()))
    writer.cancel()
    callback()
    assert not tree.rows and not writer.pending


def test_direct_cell_change_invalidates_cached_row():
    owner, tree, writer = setup_writer()
    writer.submit([("a", "row", ("Y",))])
    owner.drain()
    tree.rows["a"]["values"] = ("N",)
    writer.invalidate(["a"])
    writer.submit([("a", "row", ("Y",))])
    owner.drain()
    assert tree.rows["a"]["values"] == ("Y",)


def test_targeted_patches_coalesce_without_visiting_unrelated_rows():
    owner, tree, writer = setup_writer(batch=1)
    writer.submit([(str(i), "row", ("old",)) for i in range(70)])
    owner.drain()
    tree.selection = {"40"}
    tree.writes.clear()
    tree.get_children = Mock(side_effect=AssertionError("unrelated table scan"))
    old_done, new_done = Mock(), Mock()
    writer.patch([("1", "row", ("first",)), ("2", "row", ("second",))], completed=old_done)
    owner.tick()
    stale = next(iter(owner.callbacks.values()))
    writer.patch([("1", "row", ("latest",)), ("3", "row", ("third",))], completed=new_done)
    stale()
    owner.drain()
    assert tree.rows["1"]["values"] == ("latest",)
    assert tree.rows["2"]["values"] == ("second",)
    assert tree.rows["3"]["values"] == ("third",)
    assert {iid for _, iid in tree.writes} == {"1", "2", "3"}
    assert tree.selection == {"40"}
    old_done.assert_not_called()
    new_done.assert_called_once_with()


def test_patch_during_initial_paint_preserves_pending_rows_and_latest_values():
    owner, tree, writer = setup_writer(batch=1)
    writer.submit([(str(i), "row", ("old",)) for i in range(5)])
    owner.tick()
    stale = next(iter(owner.callbacks.values()))
    writer.patch([("0", "row", ("new",)), ("4", "row", ("last",))])
    stale()
    owner.drain()
    assert len(tree.rows) == 5
    assert tree.rows["0"]["values"] == ("new",)
    assert tree.rows["4"]["values"] == ("last",)


def test_island_children_keep_selection_and_collapse_across_superseded_table_writes():
    import tkinter as tk
    from tkinter import ttk

    import pytest

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(str(exc))
    try:
        root.withdraw()
        owner, tree = Owner(), ttk.Treeview(root)
        writer = TreeRowsWriter(owner, tree, lambda index: (), batch=1)
        parent = [("gauges", "Gauges", ())]
        rows = parent + [(iid, iid, ()) for iid in ("cluster", "centre")]
        branches = {iid: "gauges" for iid in ("cluster", "centre")}
        writer.submit(rows, parents=branches)
        owner.drain()
        assert tree.get_children("gauges") == ("cluster", "centre") and tree.item("gauges", "open")
        tree.selection_set("cluster")
        tree.item("gauges", open=False)
        writer.submit(parent)
        owner.tick()
        writer.submit(rows, parents=branches)
        owner.drain()
        assert tree.selection() == ("cluster",) and not tree.item("gauges", "open")
        assert tree.get_children("gauges") == ("cluster", "centre")
        writer.submit(parent)
        owner.drain()
        assert not tree.get_children("gauges")
        writer.submit(rows, parents=branches)
        owner.drain()
        assert tree.item("gauges", "open")
    finally:
        root.destroy()


def test_targeted_patch_rejects_stale_context():
    owner, tree, writer = setup_writer()
    writer.submit([("a", "row", ("old",))])
    owner.drain()
    done = Mock()
    writer.patch([("a", "row", ("new",))], valid=lambda: False, completed=done)
    owner.drain()
    assert tree.rows["a"]["values"] == ("old",)
    done.assert_not_called()


def test_visibility_edit_supersedes_pending_old_values():
    owner, tree, writer = setup_writer(batch=1)
    rows = [(str(i), "row", ("Y",)) for i in range(3)]
    writer.submit(rows)
    owner.tick()
    snapshot = object()
    app = SimpleNamespace(_part_rows_writer=writer, _current_part_table_snapshot=lambda: snapshot,
                          _apply_part_table_snapshot=lambda *_args, **_kwargs: writer.submit(
                              [(iid, text, ("N",)) for iid, text, _ in rows]))
    assert PartEditingMixin._defer_part_cell_rows(app, [("0", "mesh")])
    owner.drain()
    assert all(row["values"] == ("N",) for row in tree.rows.values())


class PartsHarness(Owner, PartEditingMixin, PartsWorkflowMixin):
    def __init__(self):
        super().__init__()
        self.part_tree = Tree()
        self.filter_var = SimpleNamespace(get=lambda: "")
        self.manual_delta_enabled = SimpleNamespace(get=Mock(return_value=False))
        self.context = SimpleNamespace(objects={str(i): object() for i in range(70)},
                                       variant_dependent_meshes=set())
        self.conversion = {"parts": {"1": {"mode": core.MODE_MIRROR}}}
        self.part_table_snapshot = {
            "rows": [{"row_id": str(i), "mesh_id": str(i), "side_ref": str(i)} for i in range(70)],
            "label_universe": list(self.context.objects),
        }
        self._current_part_table_snapshot = lambda: self.part_table_snapshot
        self._preview_active_ids = lambda: {"1"}
        self._part_display_name = str
        self._row_tags = lambda index: (str(index % 2),)
        self._refresh_slots = Mock()
        self._refresh_triggers = Mock()
        self._refresh_triggers_if_needed = Mock()
        self._refresh_viewer = Mock()
        self._fit_part_columns_once = Mock()


def test_mesh_table_formats_once_then_yields_and_updates_only_changed_row():
    app = PartsHarness()
    app._apply_part_table_snapshot(app.part_table_snapshot)
    assert not app.part_tree.rows
    app.manual_delta_enabled.get.assert_called_once_with()
    app.tick()
    assert 0 < len(app.part_tree.rows) <= 32
    app.drain()
    assert len(app.part_tree.rows) == 70
    assert app.part_tree.rows["1"]["values"][2:4] == ("Y", "Mirror")
    app.part_tree.writes.clear()
    app.part_tree.selection = {"1"}
    app.conversion["parts"]["1"]["mode"] = core.MODE_TRANSLATE
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.drain()
    assert app.part_tree.rows["1"]["values"][3] == "Move"
    assert app.part_tree.writes == [("update", "1")]
    assert app.part_tree.selection == {"1"}


def test_new_focus_stops_old_mesh_table_even_before_replacement_is_ready():
    app = PartsHarness()
    app._apply_part_table_snapshot(app.part_table_snapshot)
    app.tick()
    partial = len(app.part_tree.rows)
    app._current_part_table_snapshot = lambda: None
    app.drain()
    assert len(app.part_tree.rows) == partial
    app._refresh_viewer.assert_not_called()


class TriggerHarness(Owner, TriggersWorkflowMixin):
    def __init__(self):
        super().__init__()
        self.trigger_tree = Tree()
        self.context = object()
        self.conversion = {}
        self._trigger_box_cache = None
        self._selected_variant_names = lambda: ("road",)
        self._ensure_trigger_data = lambda: True
        self._trigger_data_key = lambda: (id(self.context), ("road",), frozenset())
        self.trigger_filter_var = SimpleNamespace(get=lambda: "")
        self.manual_delta_enabled = SimpleNamespace(get=Mock(return_value=False))
        self._row_tags = lambda index: (str(index % 2),)
        self.rows = [{"id": str(i), "label": str(i), "mode": core.MODE_MIRROR} for i in range(70)]
        self._trigger_rows = lambda: self.rows


def test_trigger_table_yields_and_preserves_selection_and_axis_values():
    app = TriggerHarness()
    app._refresh_triggers()
    # 2026-11-08: Formatting and presentation identity each read once, never per row.
    assert app.manual_delta_enabled.get.call_count == 2
    app.tick()
    assert 0 < len(app.trigger_tree.rows) <= 32
    app.drain()
    app.trigger_tree.selection = {"1"}
    app.trigger_tree.writes.clear()
    app.rows[1]["offsetY"] = -.04
    app._refresh_triggers()
    app.drain()
    assert app.trigger_tree.rows["1"]["values"] == ("1", "Mirror", "None", "-0.040000", "None")
    assert app.trigger_tree.writes == [("update", "1")]
    assert app.trigger_tree.selection == {"1"}


class SortHarness(Owner, WindowingMixin):
    def __init__(self):
        super().__init__()
        self.context = object()
        self._tree_sort = {}
        self._update_sort_indicators = Mock()


def test_table_sort_yields_and_new_direction_supersedes_pending_order():
    app, tree = SortHarness(), Tree()
    for i in range(100):
        tree.insert("", "end", iid=str(i), text=str(i), values=(str(i),), tags=())
    tree.selection = {"34"}
    app._tree_sort[tree] = ("#0", False)
    app._apply_tree_sort(tree)
    app.tick()
    assert app.callbacks
    app._tree_sort[tree] = ("#0", True)
    app._apply_tree_sort(tree)
    app.drain()
    assert list(tree.rows) == [str(i) for i in range(99, -1, -1)]
    assert tree.selection == {"34"}


def test_sort_waits_for_latest_row_generation_before_reordering():
    app, tree = SortHarness(), Tree()
    writer = app._part_rows_writer = TreeRowsWriter(app, tree, app._row_tags, batch=2)
    writer.submit([(str(i), str(i), ()) for i in range(100)])
    app._tree_sort[tree] = ("#0", True)
    app._apply_tree_sort(tree)
    app.tick()
    app.tick()
    writer.submit([(str(i), str(i), ()) for i in range(40)])
    app.drain()
    assert list(tree.rows) == [str(i) for i in range(39, -1, -1)]


def test_sort_restarts_when_row_presentation_changes_mid_sort():
    app, tree = SortHarness(), Tree()
    writer = app._part_rows_writer = TreeRowsWriter(app, tree, app._row_tags, batch=2)
    writer.submit([(str(i), str(i), ()) for i in range(100)])
    app.drain()
    app._tree_sort[tree] = ("#0", True)
    app._apply_tree_sort(tree)
    app.tick()
    writer.submit([(str(i), str(i), ()) for i in range(20)])
    app.drain()
    assert list(tree.rows) == [str(i) for i in range(19, -1, -1)]


def test_destroyed_dynamic_tree_cancels_tasks_and_releases_registered_state():
    app = SortHarness()
    app._tree_fit_tasks, app._tree_sort_tasks, app._tree_heading_text = {}, {}, {}
    for _ in range(3):
        tree = Tree()
        callbacks = {}
        tree.bind = Mock(side_effect=lambda event, callback, callbacks=callbacks, **_kwargs:
                         callbacks.setdefault(event, callback))
        tree.heading = Mock()
        app._register_tree_headings(tree, {"#0": "Mesh"})
        app._register_tree_headings(tree, {"#0": "Mesh"})
        tree.bind.assert_called_once()
        app._tree_sort[tree] = ("#0", False)
        closed = []

        def steps(name, closed=closed):
            try:
                while True:
                    yield
            finally:
                closed.append(name)

        for name in ("_tree_fit_tasks", "_tree_sort_tasks"):
            task = TkSteps(app, batch=1)
            getattr(app, name)[tree] = task
            task.start(steps(name))
        writer = app._recommendation_rows_writer = TreeRowsWriter(app, tree, app._row_tags, batch=1)
        writer.submit([(str(i), str(i), ()) for i in range(10)])
        for _ in range(3):
            app.tick()
        stale_callbacks = list(app.callbacks.values())
        callbacks["<Destroy>"](SimpleNamespace(widget=object()))
        assert app.callbacks
        callbacks["<Destroy>"](SimpleNamespace(widget=tree))
        assert not app.callbacks
        assert not writer.pending
        assert not hasattr(app, "_recommendation_rows_writer")
        assert set(closed) == {"_tree_fit_tasks", "_tree_sort_tasks"}
        for name in ("_tree_fit_tasks", "_tree_sort_tasks", "_tree_heading_text", "_tree_sort"):
            assert tree not in getattr(app, name)
        written = list(tree.writes)
        for callback in stale_callbacks:
            callback()
        assert tree.writes == written


class RecommendationHarness(PartsHarness, RecommendationsUIMixin):
    def __init__(self):
        super().__init__()
        self.recommendation_tree = Tree()
        self.recommendation_modal = SimpleNamespace(winfo_exists=lambda: True, destroy=Mock())
        self.recommendation_seq = 1
        self.recommendation_status_var = Mock()
        self.resolved_part_ids = list(self.context.objects)
        self.recommendation_select_all_button = Mock()
        self.recommendation_clear_all_button = Mock()
        self.apply_recommendations_button = Mock()
        self._part_option_label = Mock(side_effect=AssertionError("per-row label scan"))
        self.recommendations = [{"object_id": str(i), "mode": core.MODE_MIRROR,
                                 "confidence": "low" if i == 1 else "high"} for i in range(70)]


def test_recommendations_batch_labels_and_apply_latest_pending_checkbox_choices():
    app = RecommendationHarness()
    app._handle_recommendations_success((1, app.context, app.recommendations))
    assert not app.recommendation_tree.rows
    assert app._recommendation_row_values["rec_1"][0] == "N"
    app.tick()
    app._set_all_recommendations(True)
    app.recommendation_tree.identify_row = lambda _y: "rec_1"
    app.recommendation_tree.identify_column = lambda _x: "apply"
    app._tree_body_click = lambda *_: True
    app._tree_column_name = lambda *_: "apply"
    app._recommendation_click(SimpleNamespace(x=0, y=1))
    app._apply_recommendations = Mock(return_value="Applied")
    for name in ("_invalidate_trigger_cache", "_refresh_parts", "_refresh_delta_label",
                 "_refresh_variants", "_schedule_variant_detection", "_update_detail"):
        setattr(app, name, Mock())
    app._tree_sort, app._tree_heading_text = {}, {}
    app.status_var = Mock()
    app._apply_selected_recommendations()
    app._schedule_variant_detection.assert_called_once_with()
    chosen = app._apply_recommendations.call_args.args[0]
    assert len(chosen) == 69 and all(row["object_id"] != "1" for row in chosen)
    app.drain()
    assert not app._recommendation_rows_writer.pending


def test_closed_recommendation_modal_cannot_receive_pending_rows():
    app = RecommendationHarness()
    app._handle_recommendations_success((1, app.context, app.recommendations))
    app.recommendation_modal.winfo_exists = lambda: False
    app.drain()
    assert not app.recommendation_tree.rows


class SlotTree(Tree):
    def __init__(self):
        super().__init__()
        del self.selection
        self.selected = set()
        self.focused = ""

    def selection(self):
        return tuple(self.selected)

    def selection_set(self, ids):
        assert all(iid in self.rows for iid in ids)
        self.selected = set(ids)

    def delete(self, *ids):
        for iid in ids:
            del self.rows[iid]
            self.selected.discard(iid)
            if self.focused == iid:
                self.focused = ""
            self.writes.append(("delete", iid))

    def focus(self, iid=None):
        if iid is not None:
            self.focused = iid
        return self.focused

    def see(self, _iid):
        pass


class SlotsHarness(Owner, SlotsWorkflowMixin, WindowingMixin):
    def __init__(self):
        super().__init__()
        self.context = object()
        self.slot_tree = SlotTree()
        self.query = ""
        self.slot_filter_var = SimpleNamespace(get=lambda: self.query)
        self.conversion = {"sidePairs": [{"left": f"l{i}", "right": f"r{i}", "kind": "part"}
                                         for i in range(70)]}
        self._side_pair_table_context = dict
        self._side_pair_label_for = lambda value, _context: value
        self._explicit_side_pair_label = lambda value, _peers: value
        self._refresh_parts, self._update_detail = Mock(), Mock()
        self._close_tree_combo_editor = Mock()
        self.status_var = Mock()


def test_slot_rows_yield_keep_sorted_order_and_do_not_rewrite_unchanged_pairs():
    app = SlotsHarness()
    app._refresh_slots()
    assert not app.slot_tree.rows
    app.tick()
    assert 0 < len(app.slot_tree.rows) <= 32
    app.drain()
    app._select_side_pair_row("l3", "r3")
    selected = app.slot_tree.selection()
    order = list(reversed(app.slot_tree.rows))
    app.slot_tree.rows = {iid: {**app.slot_tree.rows[iid], "tags": app._row_tags(i)}
                          for i, iid in enumerate(order)}
    app.slot_tree.writes.clear()
    app._refresh_slots()
    app.drain()
    assert list(app.slot_tree.rows) == order
    assert app.slot_tree.selection() == selected
    assert not app.slot_tree.writes


def test_rapid_pair_removals_do_not_retarget_visible_rows_before_paint():
    app = SlotsHarness()
    app._refresh_slots()
    app.drain()
    app._select_side_pair_row("l0", "r0")
    original_ids = list(app.slot_tree.rows)
    app._remove_selected_side_pair()
    assert original_ids[0] not in app.side_pair_rows_by_iid
    assert app.slot_tree.selection() == (original_ids[1],)
    app._remove_selected_side_pair()
    app.drain()
    assert len(app.conversion["sidePairs"]) == 68
    assert set(app.slot_tree.rows) == set(original_ids[2:])
    assert app.slot_tree.selection() == (original_ids[2],)


def test_new_pair_is_selected_after_insertion_and_superseded_pick_is_ignored():
    app = SlotsHarness()
    app._refresh_slots()
    app.drain()
    app._commit_side_pair({"left": "new_L", "right": "new_R", "kind": "part"})
    assert app._slot_pending_selection is not None
    app.drain()
    selected = app.side_pair_rows_by_iid[app.slot_tree.selection()[0]]
    assert selected["left"] == "new_L"
    app._commit_side_pair({"left": "next_L", "right": "next_R", "kind": "part"})
    retained = next(iter(app.slot_tree.rows))
    app.slot_tree.identify_row = lambda _y: retained
    app._tree_body_click = lambda *_: True
    app._slot_click(SimpleNamespace(x=0, y=0))
    app.drain()
    assert app.slot_tree.selection() == (retained,)


def test_slot_filter_and_destroy_cancel_stale_rows_without_losing_row_identity():
    app = SlotsHarness()
    app._refresh_slots()
    app.tick()
    app.query = "l1"
    app._refresh_slots()
    app.drain()
    assert all("l1" in row["values"][0] for row in app.slot_tree.rows.values())
    app.query = ""
    app._refresh_slots()
    written = list(app.slot_tree.writes)
    app._forget_tree(app.slot_tree)
    app.drain()
    assert app.slot_tree.writes == written
    assert not hasattr(app, "_slot_rows_writer")
