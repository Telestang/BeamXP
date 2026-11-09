"""2026-11-04: Repaired props report and draw their resolved source geometry."""

from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from test_prop_origin_pipeline import PIVOT, POINTS, prop_context

from beamxp import hand_drive_core as core
from beamxp import prop_origin_repair
from beamxp.hand_drive_ui.build_and_preview import BuildAndPreviewMixin
from beamxp.hand_drive_ui.prop_origin_preview import (
    preview_identity,
    repaired_entries,
    scene_entry,
)
from beamxp.hand_drive_ui.variant_workflow import VariantWorkflowMixin


def app_with_scene(monkeypatch):
    monkeypatch.setattr(prop_origin_repair, "automatic_repairs", lambda _core, _ctx: {"switch": (1, 2, 3)}, raising=False)
    app = VariantWorkflowMixin()
    app.context = SimpleNamespace(objects={"switch": SimpleNamespace(x=8, y=8, z=8),
                                           "body": SimpleNamespace(x=9, y=9, z=9)},
                                  variant_dependent_meshes=set(), preview_by_id={})
    app.conversion = {"parts": {}}
    app.box_preview_by_id = {"switch": {"center": (8, 8, 8)}}
    app.part_row_positions = {"switch@@1": ((9, 9, 9), False), "body": ((4, 5, 6), False)}
    app._part_row_mesh_id = lambda row: row.split("@@", 1)[0]
    app._part_row_side_ref = lambda row: "switch@@/cab/" if row == "switch@@1" else row
    app.viewer = SimpleNamespace(show_stock=False, scene=SimpleNamespace(
        verts_converted=np.array([[0, 1, 2], [2, 3, 4], [1, 3, 4], [10, 11, 12], [12, 13, 14], [11, 13, 14]]),
        verts_stock=np.array([[3, 4, 5], [5, 6, 7], [4, 6, 7], [13, 14, 15], [15, 16, 17], [14, 16, 17]]),
        groups={"switch": [(0, 1, 0, 3), (1, 2, 3, 6)], "switch@@/cab/": [(0, 1, 0, 3)]},
        triangles=np.array([[0, 1, 2], [3, 4, 5]]),
        pick_to_row={}))
    app.viewer.scene.origin_repaired_meshes = {"switch"}
    return app


def test_repaired_detail_uses_selected_instance_and_displayed_view(monkeypatch):
    app = app_with_scene(monkeypatch)
    assert app._table_position("switch@@1") == ((1., 2., 3.), False)
    app.viewer.show_stock = True
    assert app._table_position("switch@@1") == ((4., 5., 6.), False)
    assert app._table_position("body") == ((4., 5., 6.), False)


def test_repair_toggle_invalidates_box_preview_without_config_change(monkeypatch):
    monkeypatch.setattr(prop_origin_repair, "automatic_repairs", lambda _core, _ctx: {}, raising=False)
    monkeypatch.setattr(core, "preview_entries_for_config", lambda _ctx, _config: {"body": {"center": (1, 2, 3)}})
    monkeypatch.setattr(prop_origin_repair, "declared_pivot", lambda *_: (1, 2, 3))
    app = VariantWorkflowMixin()
    app.context = SimpleNamespace(variants={"trim": object()}, preview_by_id={}, objects={}, source_zip=None)
    app.conversion = {"parts": {}}
    app.viewer_supports_scene = False
    app.box_preview_by_id = {}
    app._box_preview_config = None
    app._mesh_scene_config = lambda: "trim"
    app.worker_queue = Queue()
    app._refresh_viewer, app._refresh_detail = Mock(), Mock()
    from beamxp.hand_drive_ui.workflow_tasks import close
    try:
        app._refresh_box_preview()
        _kind, payload = app.worker_queue.get(timeout=3)
        app._handle_box_preview_done(payload)
        assert app.box_preview_by_id["body"]["center"] == (1, 2, 3)
        app.box_preview_by_id["body"]["center"] = (9, 9, 9)
        app.conversion["parts"]["switch"] = {"propOriginRepair": True}
        # 2026-11-07: Resolve the repaired fallback on its worker; applying its
        # completion still invalidates the same-config source-bounds cache.
        monkeypatch.setattr("beamxp.hand_drive_ui.variant_workflow.repaired_entries",
                            lambda *_: {"body": {"center": (1, 2, 3)}})
        app._refresh_box_preview()
        _kind, payload = app.worker_queue.get(timeout=3)
        app._handle_box_preview_done(payload)
        assert app.box_preview_by_id["body"]["center"] == (1, 2, 3)
    finally:
        close(app)


def test_hidden_collapsed_instance_does_not_shift_visible_center(monkeypatch):
    scene = app_with_scene(monkeypatch).viewer.scene
    scene.verts_stock[3:6] = (1000, 1000, 1000)
    assert scene_entry(scene, ["switch"], stock=True)["center"] == (4., 5., 6.)


@pytest.mark.parametrize("rotation", [0, 90])
def test_fallback_repairs_source_surface_and_keeps_other_entries(tmp_path, rotation):
    ctx = prop_context(tmp_path)
    body, path = ctx.part_body_index["panel_L"]
    ctx.part_body_index = {**ctx.part_body_index, "panel_L": (body.replace('"baseRotationGlobal":{"x":0,"y":0,"z":0}',
        f'"baseRotationGlobal":{{"x":0,"y":0,"z":{rotation}}}'), path)}
    conversion = {"parts": {"mesh_L": {"mode": core.MODE_MIRROR, "propOriginRepair": True, "translateOffset": .581}}}
    entries = {"mesh_L": {"center": (9, 9, 9)}, "other": {"center": (5, 5, 5)}}
    corrected = repaired_entries(core, ctx, conversion, "trim", entries)
    matrix = np.asarray(core.rotation_z_matrix(rotation))[:3, :3]
    points = (POINTS - PIVOT) @ matrix.T + PIVOT
    assert corrected["mesh_L"]["center"] == pytest.approx((points.min(axis=0) + points.max(axis=0)) / 2, abs=1e-6)
    assert corrected["other"] is entries["other"]
    assert entries["mesh_L"]["center"] == (9, 9, 9)


def test_fallback_identity_changes_when_source_archive_changes(tmp_path):
    ctx = prop_context(tmp_path)
    conversion = {"parts": {"mesh_L": {"propOriginRepair": True}}}
    before = preview_identity(core, ctx, conversion, "trim")
    with ctx.source_zip.open("ab") as output:
        output.write(b"\n")
    assert preview_identity(core, ctx, conversion, "trim") != before


def test_display_completion_and_layout_toggle_refresh_repaired_detail():
    scene = SimpleNamespace(origin_repaired_meshes={"switch"})
    app = Mock()
    app.mesh_scene_seq = 1
    app._mesh_scene_snapshot.return_value = "current"
    app.viewer_supports_scene = True
    app.mesh_scene_reset_pending = False
    app.worker_running = False
    app._texture_progress_running = False
    app.viewer._origin_detail_trace = None
    BuildAndPreviewMixin._handle_mesh_scene_done(app, (1, "current", SimpleNamespace(result=lambda: scene)))
    app._refresh_detail.assert_called_once()
    app._update_detail.assert_not_called()
    event, callback = app.viewer.stock_var.trace_add.call_args.args
    assert event == "write"
    callback()
    app.after_idle.assert_called_once_with(app._refresh_detail)

