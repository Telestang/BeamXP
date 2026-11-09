"""2026-11-08: Mesh edits refresh only dependent trigger predictions."""

import queue
from types import SimpleNamespace
from unittest.mock import Mock

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.triggers_workflow import TriggersWorkflowMixin
from tests.test_table_updates import Owner, Tree
from tests.test_trigger_background import DeferredExecutor


class TriggerTree(Tree):
    def delete(self, *ids):
        for iid in ids:
            super().delete(iid)


class App(Owner, TriggersWorkflowMixin):
    def __init__(self, *, explicit=False, boxes=None):
        Owner.__init__(self)
        self.context = object()
        self.configs = ("road",)
        self.conversion = {"parts": {"dash": {"mode": "mirror"}}}
        self.trigger_tree = TriggerTree()
        self.query = ""
        self.trigger_filter_var = SimpleNamespace(get=lambda: self.query)
        self.manual_delta_enabled = SimpleNamespace(get=lambda: False)
        self.trigger_owner_cache = None
        self._trigger_box_cache = None
        self.trigger_data_running = False
        self.trigger_data_seq = 0
        self.part_resolver = DeferredExecutor()
        self.worker_queue = queue.Queue()
        self.status_var = Mock()
        self._refresh_viewer = Mock()
        self._schedule_mesh_scene = Mock()
        self._row_tags = lambda index: (str(index % 2),)
        self.boxes = boxes if boxes is not None else [
            {"id": name, "label": name, "key": (name, (0, 0, 0)),
             "at": (0, 0, 0), "trigger": name, "ref": ref}
            for name, ref in (("switch", "dash_node"), ("door", "door_node"))
        ]
        if explicit:
            for box in self.boxes:
                core.set_trigger_mode(self.conversion, box["trigger"], box["at"], "mirror")

    def _selected_variant_names(self):
        return self.configs

    def _prepare_trigger_data(self, context, configs, modes, boxes=None):
        return (self.boxes if boxes is None else boxes,
                ([], {"dash_node": (modes.get("dash", "skip"),)}, []),
                frozenset({"dash", "unrelated_prop"}))

    def finish(self, index=0):
        self.part_resolver.finish(index)
        kind, payload = self.worker_queue.get_nowait()
        assert kind == "trigger_data_done"
        self._handle_trigger_data_done(payload)
        self.drain()

    def load(self):
        self._refresh_triggers_if_needed()
        self.finish()
        self.trigger_tree.writes.clear()


def test_unrelated_mesh_mode_offset_and_filter_edits_do_no_trigger_work():
    app = App()
    app.load()
    generation = app._trigger_rows_writer.generation
    rows = app.trigger_rows_by_iid
    app.trigger_tree.selection = {"switch"}
    app.conversion["parts"]["unused_mesh"] = {"mode": "translate"}
    app.conversion["parts"]["dash"]["translateOffsetY"] = .05
    app._refresh_triggers_if_needed()
    app.drain()
    assert len(app.part_resolver.jobs) == 1
    assert app._trigger_rows_writer.generation == generation
    assert app.trigger_rows_by_iid is rows
    assert app.trigger_tree.selection == {"switch"}
    assert not app.trigger_tree.writes


def test_owner_change_preserves_rows_until_ready_then_updates_only_affected_row():
    app = App()
    app.load()
    app.trigger_tree.selection = {"switch"}
    rows = app.trigger_rows_by_iid
    app.conversion["parts"]["dash"]["mode"] = "translate"
    app._refresh_triggers_if_needed()
    app.drain()
    assert len(app.part_resolver.jobs) == 2
    assert app.trigger_rows_by_iid is rows
    assert app.trigger_tree.rows["switch"]["values"][1] == "Mirror"
    assert not app.trigger_tree.writes
    app.finish(1)
    assert app.trigger_tree.writes == [("update", "switch")]
    assert app.trigger_tree.rows["switch"]["values"][1] == "Move"
    assert app.trigger_tree.selection == {"switch"}
    assert app._trigger_actions()[app.boxes[0]["key"]] == "translate"


def test_explicit_answers_skip_owner_work_and_reset_restores_dependency():
    app = App(explicit=True)
    app.load()
    generation = app._trigger_rows_writer.generation
    app.conversion["parts"]["dash"]["mode"] = "translate"
    app._refresh_triggers_if_needed()
    assert app._ensure_trigger_data()
    assert len(app.part_resolver.jobs) == 1
    assert app._trigger_rows_writer.generation == generation
    assert app._trigger_actions()[app.boxes[0]["key"]] == "mirror"
    core.clear_trigger_mode(app.conversion, "switch", (0, 0, 0))
    app._refresh_triggers_if_needed()
    assert not app._ensure_trigger_data()
    assert not app.trigger_tree.writes
    app.finish(1)
    assert app.trigger_tree.writes == [("update", "switch")]
    assert app._trigger_actions()[app.boxes[0]["key"]] == "translate"


def test_changed_owner_with_same_prediction_does_not_schedule_table_writes():
    app = App()
    app.load()
    generation = app._trigger_rows_writer.generation
    app.conversion["parts"]["unrelated_prop"] = {"mode": "mirror"}
    app._refresh_triggers_if_needed()
    app.finish(1)
    assert app._trigger_rows_writer.generation == generation
    assert not app.trigger_tree.writes


def test_manual_trigger_edits_and_filter_still_update():
    app = App(explicit=True)
    app.load()
    core.set_trigger_offset(app.conversion, "switch", (0, 0, 0), -.05, "Y")
    app._refresh_triggers_if_needed()
    app.drain()
    assert app.trigger_tree.writes == [("update", "switch")]
    assert app.trigger_tree.rows["switch"]["values"][3] == "-0.050000"
    app.trigger_tree.writes.clear()
    app.query = "door"
    app._refresh_triggers_if_needed()
    app.drain()
    assert tuple(app.trigger_tree.rows) == ("door",)
    assert len(app.part_resolver.jobs) == 1


def test_stale_prediction_does_not_clear_rows_or_publish_old_mode():
    app = App()
    app.load()
    app.conversion["parts"]["dash"]["mode"] = "translate"
    app._refresh_triggers_if_needed()
    app.conversion["parts"]["dash"]["mode"] = "skip"
    app._refresh_triggers_if_needed()
    app.finish(1)
    assert len(app.part_resolver.jobs) == 3
    assert not app.trigger_tree.writes
    assert app.trigger_tree.rows["switch"]["values"][1] == "Mirror"
    app.finish(2)
    assert app.trigger_tree.writes == [("update", "switch")]
    assert app.trigger_tree.rows["switch"]["values"][1] == "Skip"


def test_source_config_switch_clears_old_rows_while_new_scan_is_pending():
    app = App()
    app.load()
    app.trigger_tree.selection = {"switch"}
    app.configs = ("race",)
    app._refresh_triggers_if_needed()
    assert not app.trigger_tree.rows
    assert not app.trigger_rows_by_iid
    assert not app.trigger_tree.selection
    app.finish(1)
    assert set(app.trigger_tree.rows) == {"switch", "door"}


def test_reloading_same_context_repopulates_externally_cleared_table():
    app = App()
    app.load()
    app.trigger_tree.delete(*app.trigger_tree.get_children())
    app._invalidate_trigger_cache()
    app._refresh_triggers_if_needed()
    app.finish(1)
    assert set(app.trigger_tree.rows) == {"switch", "door"}


def test_returning_to_cached_config_restores_rows_before_old_worker_finishes():
    app = App()
    app.load()
    app.configs = ("race",)
    app._refresh_triggers_if_needed()
    assert not app.trigger_tree.rows
    app.configs = ("road",)
    app._refresh_triggers_if_needed()
    app.drain()
    assert set(app.trigger_tree.rows) == {"switch", "door"}
    app.trigger_tree.writes.clear()
    app.finish(1)
    assert not app.trigger_tree.writes
    assert len(app.part_resolver.jobs) == 2


def test_only_completed_empty_or_twinned_inventory_bypasses_attribution():
    for boxes in ([], [{"id": "door", "label": "door", "key": ("door", (0, 0, 0)),
                       "trigger": "door", "at": (0, 0, 0), "twinned": True}]):
        app = App(boxes=boxes)
        assert not app._ensure_trigger_data()
        app.finish()
        app.conversion["parts"]["dash"]["mode"] = "translate"
        assert app._ensure_trigger_data()
        assert len(app.part_resolver.jobs) == 1
        assert all(action == "skip" for action in app._trigger_actions().values())
