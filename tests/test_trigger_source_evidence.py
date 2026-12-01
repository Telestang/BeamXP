"""2026-11-11: Shared trigger evidence follows exact source rows and frames."""

import json
from concurrent.futures import CancelledError
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui import trigger_source_evidence as evidence
from beamxp.hand_drive_ui.triggers_workflow import TriggersWorkflowMixin
from beamxp.source_analysis_inputs import SourceAnalysisInputs
from tests.test_jbeam_structures import context_for
from tests.test_trigger_placement_scope import scoped_context


@pytest.fixture(autouse=True)
def clear_evidence():
    evidence._trigger_sections.cache_clear()
    evidence._trigger_metadata.cache_clear()
    evidence._trigger_placements.cache_clear()


def source(shape="sphere", **options):
    return json.dumps({"triggers2": [["id", "idRef:", "idX:", "idY:", "type", "size", "baseTranslation"],
        ["switch", "r", "x", "y", shape, {"x": .2, "y": .3, "z": .4} if shape == "box" else .02,
         {"x": .1, "y": .2, "z": .3}, options]]})


@pytest.mark.parametrize("body", [source(), source("box", baseRotation={"x": 12, "y": 24, "z": 36}),
                                  source(baseTranslationGlobal={"x": 2, "y": 3, "z": 4})])
def test_shared_positions_match_reader_for_skew_moved_and_absent_frames(body):
    for positions in ({"r": (1, 0, 0), "x": (2, .3, 0), "y": (1.4, 1, .2)},
                      {"r": (2, 3, 4), "x": (3, 3.3, 4), "y": (2.4, 4, 4.2)},
                      {"r": (1, 0, 0), "x": (2, 0, 0)}):
        assert dict(evidence.trigger_source_evidence(body, positions)[2]) == core.authored_trigger_placements(body, positions)


def test_only_referenced_positions_and_trigger_sections_repeat_placement(monkeypatch):
    body = source()
    positions = {"r": (1, 0, 0), "x": (2, 0, 0), "y": (1, 1, 0)}
    expected = evidence.trigger_source_evidence(body, positions)
    reader = core.authored_trigger_placements
    reads = []

    def counted(*args):
        reads.append(args)
        return reader(*args)

    monkeypatch.setattr(core, "authored_trigger_placements", counted)
    unrelated_edit = json.loads(body)
    unrelated_edit["information"] = {"name": "edited label"}
    assert evidence.trigger_source_evidence(json.dumps(unrelated_edit), {**positions, "unrelated": (9, 9, 9)}) == expected
    assert not reads
    moved = evidence.trigger_source_evidence(body, {**positions, "r": (.8, 0, 0)})
    assert moved != expected and len(reads) == 1
    assert evidence.trigger_source_evidence(source(baseTranslationGlobal={"x": 9, "y": 0, "z": 0}), positions) != expected
    assert len(reads) == 2


def test_variable_named_instances_and_inherited_global_anchors_stay_separate():
    body = source(baseTranslationGlobal={"x": 1, "y": 2, "z": 3}).replace('"switch"', '"$=\'switch_\'..$seatID"')
    positions = {"r": (1, 0, 0), "x": (2, 0, 0), "y": (1, 1, 0)}
    results = []
    for seat, shift in (("left", 2), ("right", -2)):
        view = core.trigger_sections_as_instance(body, {"$seatID": seat}, (json.dumps({"nodeMove": {"x": shift}}),))
        actual = dict(evidence.trigger_source_evidence(view, positions)[2])
        assert actual == core.authored_trigger_placements(view, positions)
        assert set(actual) == {f"switch_{seat}"}
        results.append(next(iter(actual.values())))
    assert results[0] != results[1]


def test_returned_table_rows_are_independent_of_reused_evidence():
    context = scoped_context()
    first = TriggersWorkflowMixin._collect_trigger_boxes(context, ("road", "raised"))
    first[0]["parts"].append("edited")
    first[0]["at"] = (99, 99, 99)
    fresh = TriggersWorkflowMixin._collect_trigger_boxes(context, ("road", "raised"))
    assert {row["at"] for row in fresh} == {(1.2, .3, -.4), (1.2, 2.3, -.4)}
    assert all(row["parts"] == ["controls"] for row in fresh)


def test_reopened_trigger_inventory_reuses_complete_source_and_exact_trim_order(tmp_path, monkeypatch):
    archive = tmp_path / "acme.zip"
    fixture = scoped_context()
    with ZipFile(archive, "w") as package:
        for member, value in fixture.jbeam_texts.items():
            package.writestr(member, value)
        for path, pc in fixture.pc_cache.items():
            package.writestr(path, json.dumps(pc))

    def reopen():
        context = scoped_context()
        context.project_dir, context.source_zip = tmp_path, archive
        return context

    collect = TriggersWorkflowMixin._collect_trigger_boxes
    selected = Mock(wraps=core.selected_parts_for_config)
    monkeypatch.setattr(core, "selected_parts_for_config", selected)
    requested = ("road", "raised")
    expected = collect(reopen(), requested)
    assert len(expected) == 2 and selected.called
    selected.reset_mock()
    reused = collect(reopen(), requested)
    assert reused == expected
    reused[0]["parts"].append("modified")
    assert collect(reopen(), requested) == expected
    assert isinstance(reused[0]["key"][1], tuple)
    selected.assert_not_called()
    assert len(collect(reopen(), ("raised",))) == 1 and selected.called
    selected.reset_mock()
    assert collect(reopen(), tuple(reversed(requested))) == expected and selected.called
    selected.reset_mock()
    with ZipFile(archive, "a") as package:
        package.writestr("updated.txt", "changed package")
    assert collect(reopen(), requested) == expected and selected.called


def test_failed_cancelled_or_synthetic_fitments_never_publish_partial_trigger_inventories(tmp_path, monkeypatch):
    from beamxp.hand_drive_ui import recommendation_cache

    source_key = Mock(return_value="source")
    monkeypatch.setattr(recommendation_cache, "recommendation_source_key", source_key)
    context = scoped_context()
    context.project_dir = tmp_path
    collect = TriggersWorkflowMixin._collect_trigger_boxes
    real_select = core.selected_parts_for_config

    def select(ctx, name):
        if name == "raised":
            raise RuntimeError("unavailable")
        return real_select(ctx, name)

    monkeypatch.setattr(core, "selected_parts_for_config", select)
    assert len(collect(context, ("road", "raised"))) == 1
    monkeypatch.setattr(core, "selected_parts_for_config", real_select)
    context._recommendation_cancel_check = Mock(side_effect=[None, None, CancelledError()])
    with pytest.raises(CancelledError):
        collect(context, ("road", "raised"))
    del context._recommendation_cancel_check
    source_key.reset_mock()
    context._recommendation_fitment_source = True
    assert len(collect(context, ("road", "raised"))) == 2
    source_key.assert_not_called()
    assert not list(tmp_path.rglob("*.npz"))


def test_instance_view_reuse_tracks_variables_disable_and_inherited_options(monkeypatch):
    document = json.loads(source(baseTranslationGlobal={"x": 1, "y": 2, "z": 3}))
    document["triggers2"][1][0] = "$='switch_'..$seatID"
    document["triggers2"][1][-1]["disable"] = "$=$enabled ~= true"
    context, selected = context_for({"controls": document})
    context._source_analysis_inputs = SourceAnalysisInputs()
    instance = selected["part_instances"][0]
    reader = core.trigger_sections_as_instance
    counted = Mock(wraps=reader)
    monkeypatch.setattr(core, "trigger_sections_as_instance", counted)
    results = []
    for side, shift, enabled in (("left", 2, True), ("right", -2, True), ("right", -2, False)):
        variables = {"$seatID": side, "$enabled": enabled}
        options = (json.dumps({"nodeMove": {"x": shift}}),)
        instance["inherited_options"] = options
        selected["part_instance_variables"] = {instance["instance_id"]: variables}
        expected = reader(core.part_body_for_context(context, "controls")[0], variables, options)
        actual = core.trigger_part_views(context, selected)
        assert actual == [("controls", expected)]
        calls = counted.call_count
        assert core.trigger_part_views(context, selected) == actual
        assert counted.call_count == calls
        results.append(actual)
    assert results[0] != results[1] != results[2]
    assert counted.call_count == 3
