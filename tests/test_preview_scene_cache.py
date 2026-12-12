"""2026-11-08: Cached instance assembly matches the complete preview builder."""

import copy
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from beamxp import mesh_preview
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin
from beamxp.preview_scene_cache import SceneAssemblyCache


def payload():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 1.]], np.float32)
    triangles = np.array([[0, 1, 2]], np.int32)
    matrix = np.eye(4)
    matrix[:3, 3] = (0.2, 0.4, 0.6)
    geometry = mesh_preview.DaeGeometry(
        geoms={"g": (points, triangles)}, nodes={"node": [(matrix, "g")]},
        node_matrices={"node": matrix}, uvs={"g": {0: points[:, :2]}},
        symbols={"g": [(0, 1, "paint")]}, node_bindings={"node": [{"paint": ("paint", 0)}]},
    )
    instance = {"dae": 0, "node": "node", "mesh": "panel", "mode": "skip", "kind": "flex",
                "matrix": np.eye(4).reshape(-1).tolist(), "stock_matrix": np.eye(4).reshape(-1).tolist()}
    return {"config_name": "trim", "dae_files": [{"geometry": geometry, "zip": "car.zip", "dae_path": "car.dae"}],
            "instances": [instance, {**copy.deepcopy(instance), "mesh": "other"}],
            "trigger_boxes": [{"id": "switch", "at": [0., 0., 0.], "vertices": points.tolist(),
                               "faces": triangles.tolist(), "action": "skip"}]}


def assert_scene(actual, expected):
    for field in fields(mesh_preview.SceneData):
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
            np.testing.assert_array_equal(left, right, err_msg=field.name)
        else:
            assert left == right, field.name


def test_fitted_replacement_plate_follows_visibility_across_edits():
    source, cache = payload(), SceneAssemblyCache()
    source["instances"][0].update(mesh="replacement", plate_side="rear")
    source["instances"].append({**source["instances"][0], "mesh": "optional", "extra": True})
    app = PartsWorkflowMixin()
    app.context = SimpleNamespace(objects={"other", "stock_plate"})
    app.conversion = {"parts": {}}
    app.resolved_part_ids = app.current_part_ids = ["other", "stock_plate"]
    app.viewer = Mock()
    app.viewer_supports_scene = False
    app.part_table_snapshot = {}
    app.part_table_snapshot_key = "ready"
    app._part_table_snapshot_key = lambda: "ready"
    app._selected_trigger_scene_ids = set

    def visible():
        app._refresh_viewer()
        return set(app.viewer.set_visible_ids.call_args.args[0])

    app.viewer.scene = cache.build(source)
    assert_scene(app.viewer.scene, mesh_preview.build_scene(source))
    assert app.viewer.scene.fitted_plate_meshes == {"replacement"}
    assert visible() == {"replacement", "other", "stock_plate"}
    app.viewer.set_dimmed_ids.assert_called_with(set())
    app.conversion["parts"] = {"replacement": {"viewerVisible": False}}
    assert "replacement" not in visible()
    app.conversion["parts"] = {"other": {"viewerSolo": True}}
    assert visible() == {"other"}
    app.conversion["parts"] = {}
    source["instances"].pop(0)
    app.viewer.scene = cache.build(source)
    assert_scene(app.viewer.scene, mesh_preview.build_scene(source))
    assert visible() == {"other", "stock_plate"}


def test_mode_and_position_edits_reuse_other_instances_and_preserve_published_arrays():
    source, cache = payload(), SceneAssemblyCache()
    first = cache.build(source)
    reference = copy.deepcopy(first)
    assert_scene(first, mesh_preview.build_scene(source))
    source["instances"][0]["mode"] = "mirror"
    source["instances"][0]["matrix"][0] = -1.
    mirrored = cache.build(source)
    assert_scene(mirrored, mesh_preview.build_scene(source))
    assert_scene(first, reference)
    assert mirrored.assembly_stats == {"instances": 3, "built": 1, "reused": 2, "topology_changed": False}
    assert mirrored.incremental_base() is first
    assert mirrored.incremental_ranges["verts_converted"] == ((0, 3),)
    assert mirrored.verts_stock is first.verts_stock
    assert mirrored.triangles is first.triangles and mirrored.uvs is first.uvs
    source["instances"][0]["matrix"][7] = .025
    moved = cache.build(source)
    assert_scene(moved, mesh_preview.build_scene(source))
    assert moved.assembly_stats["built"] == 1
    source["instances"][0]["matrix"][0] = 1.
    source["instances"][0]["matrix"][7] = 0.
    source["instances"][0]["mode"] = "skip"
    restored = cache.build(source)
    assert_scene(restored, reference)
    assert restored.assembly_stats["built"] == 0


def test_trigger_change_rebuilds_only_the_trigger():
    source, cache = payload(), SceneAssemblyCache()
    first = cache.build(source)
    source["trigger_boxes"][0]["vertices"][0][0] = .1
    source["trigger_boxes"][0]["action"] = "mirror"
    changed = cache.build(source)
    assert_scene(changed, mesh_preview.build_scene(source))
    assert changed.assembly_stats["built"] == 1
    assert changed.incremental_ranges["verts_converted"] == ((6, 9),)
    np.testing.assert_array_equal(changed.verts_converted[:6], first.verts_converted[:6])


@pytest.mark.parametrize("change", ["duplicate", "relocated", "alias_collision", "optional", "missing", "far", "prop",
                                   "empty", "invalid_trigger", "missing_extra", "invalid_extra", "far_extra", "empty_name"])
def test_instance_metadata_and_structural_changes_match_full_assembly(change):
    source, cache = payload(), SceneAssemblyCache()
    cache.build(source)
    instance = source["instances"][0]
    if change == "duplicate":
        source["instances"].insert(0, {**instance, "instance_ref": "panel|one"})
    elif change == "relocated":
        instance.update(relocated=True, row_mesh="other", row_parent_mesh="parent", view="converted")
    elif change == "alias_collision":
        source["instances"] = [{**instance, "instance_ref": "panel", "relocated": True, "row_mesh": "opposite"},
                               dict(instance)]
    elif change == "optional":
        instance.update(extra=True, preview_mode="output")
    elif change == "missing":
        source["instances"].insert(0, {**instance, "node": "missing"})
        source["instances"].append({**instance, "dae": 100})
    elif change == "far":
        instance["matrix"][3] = mesh_preview.FAR_LIMIT * 2
        source["instances"].append({**instance, "matrix": np.eye(4).reshape(-1).tolist()})
    elif change == "prop":
        instance.update(kind="prop", mode="mirrorPosition")
    elif change == "missing_extra":
        source["instances"].insert(0, {**instance, "node": "missing", "extra": True})
    elif change == "invalid_extra":
        source["instances"].insert(0, {**instance, "dae": 100, "extra": True})
    elif change == "far_extra":
        far = copy.deepcopy(instance)
        far["matrix"][3] = mesh_preview.FAR_LIMIT * 2
        source["instances"].insert(0, {**far, "extra": True})
    elif change == "empty_name":
        instance.update(mesh="", extra=True)
    elif change == "empty":
        source["instances"] = []
        source["trigger_boxes"] = []
    else:
        source["trigger_boxes"].extend([source["trigger_boxes"][0], {"id": "empty"}])
    assert_scene(cache.build(source), mesh_preview.build_scene(source))


def test_replacing_source_geometry_and_eviction_cannot_reuse_stale_chunks():
    source, cache = payload(), SceneAssemblyCache(max_entries=1)
    cache.build(source)
    geometry = copy.deepcopy(source["dae_files"][0]["geometry"])
    geometry.geoms["g"][0][:, 0] += .5
    source["dae_files"][0]["geometry"] = geometry
    result = cache.build(source)
    assert_scene(result, mesh_preview.build_scene(source))
    assert result.assembly_stats["built"] == 3
    assert len(cache._chunks) <= 1
