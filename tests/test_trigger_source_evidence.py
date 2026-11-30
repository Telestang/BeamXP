"""2026-11-11: Shared trigger evidence follows exact source rows and frames."""

import json
from unittest.mock import Mock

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
