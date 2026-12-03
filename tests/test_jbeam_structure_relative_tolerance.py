"""2026-11-10: Relative support uses original bindings at every decision stage."""

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_jbeam_preparation import fixture, prepare
from test_jbeam_structure_assemblies import anchored_rail, geometry
from test_jbeam_structure_bindings import near_symmetric_cab
from test_jbeam_structure_prop_bindings import support_with_prop
from test_jbeam_structures import NODE_HEADER, context_for, planned, window_net

from beamxp import hand_drive_core as core
from beamxp.build_report import format_structure_html, format_structure_text
from beamxp.hand_drive_ui.vehicle_workflow import VehicleWorkflowMixin
from beamxp.jbeam_structure_assessment import assess_support, visual_only_meshes
from beamxp.jbeam_structure_bindings import vertex_support_bindings
from beamxp.jbeam_structure_report import structure_concerns
from beamxp.jbeam_structure_tolerance import StructureTolerance
from beamxp.jbeam_structures import _read_graph, _seed_candidates


@pytest.mark.parametrize("scale", [.01, 1, 20])
@pytest.mark.parametrize("offset,accepted", [(.08, True), (.12, False)])
def test_equivalent_support_scales_with_its_structure(scale, offset, accepted):
    documents = near_symmetric_cab(offset)
    for row in documents["cab"]["nodes"][1:]:
        if isinstance(row, list):
            row[1:4] = [v * scale for v in row[1:4]]
    plan, _ = planned(documents, modes={"trim_mesh": core.MODE_MIRROR}, symmetry_tolerance=StructureTolerance(5))
    supported = any(d["status"] == "existing" and "trim_mesh" in d["meshes"] for d in plan.decisions)
    assert supported == accepted


def scaled_bindings(lengths=(1, 10), errors=(.06, .1)):
    document = {"slotType": "main", "nodes": [NODE_HEADER], "flexbodies": [["mesh", "[group]:"]]}
    after, clouds = {}, {}
    for index, (length, error) in enumerate(zip(lengths, errors)):
        group = f"support{index}"
        origin = (0, 20 * index, 0)
        document["nodes"].append({"group": group})
        for suffix, point in enumerate((origin, (length, origin[1], 0), (0, origin[1], length / 10))):
            name = f"n{index}_{suffix}"
            document["nodes"].append([name, *point])
            after[name] = (point[0] + 1 + error, point[1], point[2])
        document["flexbodies"].append(["panel", [group]])
        clouds[index + 1] = [origin]
    context, selected = context_for({"part": document})
    positions = core.selected_node_positions_for_config(context, "config")
    nodes, rows, *_ = _read_graph(core, context, selected, positions)
    return nodes, rows, after, lambda row: clouds[row.index]


def test_every_mesh_instance_uses_its_own_original_support_size():
    nodes, rows, after, cloud = scaled_bindings()
    edits, decisions = vertex_support_bindings(core, nodes, rows, after, lambda mesh: (1, 1),
                                              {"panel"}, set(), set(), cloud, StructureTolerance(5))
    assert not edits and not decisions
    # 2026-11-10: Both instances have fixed art; only raising the tolerance
    # to cover the smaller structure's 6% difference accepts the whole mesh.
    edits, [decision] = vertex_support_bindings(core, nodes, rows, after, lambda mesh: (1, 1),
                                               {"panel"}, set(), set(), cloud, StructureTolerance(6.1))
    assert not edits
    assert decision["status"] == "existing"
    evidence = decision["meshSupport"]["panel"]
    assert evidence["structureSize"] == 1
    assert evidence["distanceChangePercent"] == pytest.approx(6)


def test_diagnostics_retain_worst_relative_instance_and_its_denominator():
    nodes, rows, after, cloud = scaled_bindings()
    plan = SimpleNamespace(positions=after, edits={}, decisions=[{
        "meshes": ["panel"], "status": "visual-only", "reason": "support differs"}])
    assess_support(core, nodes, rows, plan, lambda mesh: (1, 1), set(), cloud, StructureTolerance(5))
    evidence = plan.decisions[0]["meshSupport"]["panel"]
    assert evidence["maxDistanceChange"] == pytest.approx(.06)
    assert evidence["structureSize"] == 1
    assert evidence["tolerance"] == .05
    assert evidence["tolerancePercent"] == 5
    assert evidence["distanceChangePercent"] == pytest.approx(6)
    larger = copy.deepcopy(plan.decisions)
    larger[0]["meshSupport"]["panel"].update(maxDistanceChange=.1, tolerance=.5, structureSize=10,
                                            distanceChangePercent=1)
    concerns = structure_concerns({"configs": {"small": {"candidates": plan.decisions},
                                               "large": {"candidates": larger}}})
    [detail] = concerns["supportDetails"]
    assert detail["structureSize"] == 1
    assert detail["distanceChangePercent"] == pytest.approx(6)


def test_relative_allowance_cannot_split_a_panel_from_its_props():
    edits, [decision] = support_with_prop(tolerance=StructureTolerance(5))
    assert not edits
    assert decision["targetGroups"] == ["wide"]


def test_percentage_change_invalidates_prepared_physics(tmp_path):
    context, selected = fixture(tmp_path)
    first = prepare(context, selected, symmetry_tolerance=StructureTolerance(5))
    second = prepare(context, selected, symmetry_tolerance=StructureTolerance(6))
    assert first.key != second.key


@pytest.mark.parametrize("legacy", [0, 50, 100])
def test_legacy_millimetres_migrate_to_percent_without_changing_disabled_choice(tmp_path, legacy):
    context, _ = fixture(tmp_path)
    conversion = core.merge_with_current_inventory(context, {
        "fixJbeamStructures": False, "structureSymmetryToleranceMm": legacy})
    assert conversion["structureSymmetryTolerancePercent"] == 10
    assert conversion["fixJbeamStructures"] is False
    assert "structureSymmetryToleranceMm" not in conversion
    core.save_conversion(context, conversion)
    loaded, _ = core.load_or_create_conversion(context)
    assert loaded["structureSymmetryTolerancePercent"] == 10
    assert loaded["fixJbeamStructures"] is False


def test_new_and_imported_percentage_zero_remains_exact(tmp_path):
    context, _ = fixture(tmp_path)
    conversion = core.base_conversion_config(context)
    assert conversion["fixJbeamStructures"] is True
    assert conversion["structureSymmetryTolerancePercent"] == 10
    conversion, _ = core.import_matching_conversion(context, conversion, {"structureSymmetryTolerancePercent": 0})
    core.save_conversion(context, conversion)
    loaded, _ = core.load_or_create_conversion(context)
    assert loaded["structureSymmetryTolerancePercent"] == 0


@pytest.mark.parametrize("difference,accepted", [(.005, True), (.015, False)])
def test_shared_transforms_use_bound_structure_percentage(monkeypatch, difference, accepted):
    documents = window_net()
    documents["net"]["flexbodies"].append(["second_mesh", ["net"]])
    geometry(monkeypatch)
    plan, _ = planned(documents, modes={"net_mesh": core.MODE_TRANSLATE, "second_mesh": core.MODE_TRANSLATE},
                      magnitudes={"net_mesh": 2, "second_mesh": 2 + difference}, symmetry_tolerance=StructureTolerance(5))
    assert bool(plan.positions) == accepted


@pytest.mark.parametrize("percent,expected", [(5, {"cover"}), (15, set())])
def test_assembly_recovery_checks_original_binding_percentage(monkeypatch, percent, expected):
    documents = anchored_rail()
    documents["net"]["flexbodies"].extend([["second_mesh", ["net"]], ["cover", ["net"]]])
    geometry(monkeypatch)
    plan, _ = planned(documents,
        modes={"net_mesh": core.MODE_MIRROR, "second_mesh": core.MODE_MIRROR, "cover": core.MODE_TRANSLATE},
        magnitudes={"cover": 1.98}, symmetry_tolerance=StructureTolerance(percent))
    assert plan.positions
    assert visual_only_meshes(plan) == expected


def test_ui_displays_defaults_and_percent_changes_request_preparation():
    app = SimpleNamespace(conversion={}, _sync_exhaust_to_ui=Mock(), fix_jbeam_structures_var=Mock(),
                          structure_tolerance_var=Mock(get=lambda: "6"),
                          _schedule_conversion_preparation=Mock(), status_var=Mock())
    VehicleWorkflowMixin._sync_fix_jbeam_structures_to_ui(app)
    app.fix_jbeam_structures_var.set.assert_called_once_with(True)
    app.structure_tolerance_var.set.assert_called_once_with("10")
    VehicleWorkflowMixin._structure_tolerance_changed(app)
    assert app.conversion["structureSymmetryTolerancePercent"] == 6
    app._schedule_conversion_preparation.assert_called_once()
    assert "6%" in app.status_var.set.call_args.args[0]


def test_changing_tolerance_refreshes_the_selected_pipe_preview_once():
    app = SimpleNamespace(conversion={'exhaustReroute': {'enabled': True, 'mesh': 'pipe'}},
                          structure_tolerance_var=Mock(get=lambda: '2'),
                          _schedule_mesh_scene=Mock(), status_var=Mock())
    VehicleWorkflowMixin._structure_tolerance_changed(app)
    VehicleWorkflowMixin._structure_tolerance_changed(app)
    assert app.conversion['structureSymmetryTolerancePercent'] == 2
    app._schedule_mesh_scene.assert_called_once()


def test_reports_explain_percentage_and_absolute_allowance(tmp_path):
    nodes, rows, after, cloud = scaled_bindings()
    plan = SimpleNamespace(positions=after, edits={}, decisions=[{
        "meshes": ["panel"], "status": "visual-only", "reason": "support differs"}])
    assess_support(core, nodes, rows, plan, lambda mesh: (1, 1), set(), cloud, StructureTolerance(5))
    concerns = structure_concerns({"configs": {"trim": {"candidates": plan.decisions}}})
    for formatter in (format_structure_text, format_structure_html):
        options = {"context": {}, "report_path": tmp_path / "report.json", "text_path": tmp_path / "report.txt"}
        report = formatter(concerns, vehicle="test", tolerance_percent=5, trim_count=1,
                           **(options if formatter is format_structure_html else {}))
        assert "5% of original bound JBeam size" in report
        assert "6.00% of the original 1000.0 mm structure" in report
        assert "allowed 5% (50.0 mm)" in report


def test_merged_assembly_cannot_expand_a_small_binding_allowance():
    document = {"slotType": "main", "nodes": [NODE_HEADER],
                "flexbodies": [["mesh", "[group]:"]], "beams": [["id1:", "id2:"]]}
    for index, length in enumerate((.2, .2, 4)):
        document["nodes"].extend([{"group": f"g{index}"}, [f"n{index}a", 1, index * 10, 0],
                                  [f"n{index}b", 1, index * 10, length]])
        document["flexbodies"].append([f"mesh{index}", [f"g{index}"]])
        if index:
            document["beams"].append([f"n{index - 1}a", f"n{index}a"])
    context, selected = context_for({"part": document})
    positions = core.selected_node_positions_for_config(context, "config")
    nodes, rows, *_ = _read_graph(core, context, selected, positions)
    seeds, _, _ = _seed_candidates(core, context, "config", nodes, rows,
        {f"mesh{i}": core.MODE_TRANSLATE for i in range(3)}, {"mesh0": 2, "mesh1": 2, "mesh2": 2.1},
        "rhd", tolerance=StructureTolerance(5))
    assert {frozenset(meshes) for meshes, *_ in seeds} == {frozenset({"mesh0", "mesh1"}), frozenset({"mesh2"})}
