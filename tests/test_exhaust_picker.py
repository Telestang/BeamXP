"""2026-11-01: Exhaust table picking must not depend on the current preview."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from beamxp import mesh_preview
from beamxp.hand_drive_ui.exhaust_workflow import ExhaustWorkflowMixin
from beamxp.hand_drive_ui.part_editing import PartEditingMixin


@pytest.mark.parametrize('double_click', [False, True])
@pytest.mark.parametrize('has_scene', [False, True])
def test_table_pick_uses_inventory_even_when_preview_is_empty(double_click, has_scene):
    class Harness(ExhaustWorkflowMixin, PartEditingMixin):
        pass
    app = Harness()
    app.context = SimpleNamespace(objects={'hopper_exhaust': SimpleNamespace(
        dae_path='vehicles/hopper/hopper.dae', dae_source_zip=None, id='hopper_exhaust')}, source_zip=Path('hopper.zip'))
    app.viewer = SimpleNamespace(scene=SimpleNamespace(texture_payload={'instances': []}) if has_scene else None)
    app.conversion = {}
    app._exhaust_picking = True
    app._note_selection_modifier = Mock()
    app._close_tree_combo_editor = Mock()
    app._tree_body_click = Mock(return_value=True)
    app.part_tree = Mock()
    app.part_tree.identify_row.return_value = 'hopper_exhaust@@/slot/'
    app.part_tree.identify_column.return_value = '#1'
    app._part_row_mesh_id = Mock(return_value='hopper_exhaust')
    app._refresh_exhaust_selection = Mock()
    app.exhaust_enabled_var = Mock()
    app.exhaust_status_var = Mock()
    app._schedule_mesh_scene = Mock()
    callback = app._part_double_click if double_click else app._part_click
    assert callback(SimpleNamespace(x=20, y=40)) == 'break'
    assert app.conversion['exhaustReroute']['pipes'][0]['mesh'] == 'hopper_exhaust'
    assert app.conversion['exhaustReroute']['enabled']
    assert not app._exhaust_picking
    app._schedule_mesh_scene.assert_called_once_with(immediate=True)


def test_preview_colour_does_not_change_transform_mode(monkeypatch):
    geometry = mesh_preview.DaeGeometry(
        geoms={'g': (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
                     np.array([[0, 1, 2]], dtype=np.int32))},
        nodes={'pipe': [(np.eye(4), 'g')]}, node_matrices={'pipe': np.eye(4)})
    monkeypatch.setattr(mesh_preview, 'load_dae_geometry', lambda *args: geometry)
    scene = mesh_preview.build_scene({'dae_files': [{'path': 'pipe.dae'}], 'instances': [
        {'dae': 0, 'node': 'pipe', 'mesh': 'pipe', 'mode': 'skip', 'preview_mode': 'exhaustReroute',
         'matrix': np.eye(4).ravel().tolist()}]})
    assert set(scene.color_ids) == {mesh_preview.MODE_PALETTE_INDEX['exhaustReroute']}
    np.testing.assert_array_equal(scene.verts_converted, scene.verts_stock)
    renderer = mesh_preview.create_renderer()
    try:
        renderer.upload_scene(scene)
        renderer.render(100, 100, target=(.3, .3, 0), distance=2, yaw=0, pitch=.8)
        assert renderer.ctx.error == 'GL_NO_ERROR'
    finally:
        renderer.ctx.release()
