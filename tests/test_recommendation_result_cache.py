from concurrent.futures import CancelledError
from zipfile import ZipFile

import pytest

from beamxp.core.models import VariantInfo
from beamxp.hand_drive_ui import recommendation_optional as optional
from beamxp.hand_drive_ui.recommendation_archives import report_shape_failures
from beamxp.hand_drive_ui.recommendation_engine import build_mode_recommendations
from tests.cabin_fixtures import mesh_context


def source_context(tmp_path):
    archive = tmp_path / "source.zip"
    if not archive.exists():
        with ZipFile(archive, "w") as source:
            source.writestr("shape.dae", "first")
    context = mesh_context({"wheel": (.33, 0, 0)})
    context.source_zip = archive
    context.project_dir = tmp_path / "project"
    context.variants = {"trim": VariantInfo("trim", "trim.pc", None, "Trim")}
    return context


def test_reopened_project_reuses_only_matching_complete_source_answers(tmp_path, monkeypatch):
    calls = []

    def analyze(core, context, ids, configs, boxes, recommend):
        calls.append(configs)
        context._recommendation_optional_summary = {"unresolved": {"screen": "no mount"}}
        return [{"object_id": ids[0], "trigger_key": ("door", (1, 2, 3))}]

    monkeypatch.setattr(optional, "include_optional_recommendations", analyze)
    boxes = [{"at": (1, 2, 3), "centre": (0, 0, 0)}]
    context = source_context(tmp_path)
    first = build_mode_recommendations(context, ["wheel"], ("trim",), boxes)
    first[0]["object_id"] = "edited"
    context._recommendation_optional_summary["unresolved"].clear()
    for hit in (context, source_context(tmp_path)):
        assert build_mode_recommendations(hit, ["wheel"], ("trim",), boxes) == [
            {"object_id": "wheel", "trigger_key": ("door", (1, 2, 3))}]
        assert hit._recommendation_optional_summary["unresolved"] == {"screen": "no mount"}
    assert len(calls) == 1

    build_mode_recommendations(context, ["wheel"], (), boxes)
    build_mode_recommendations(context, ["other"], ("trim",), boxes)
    build_mode_recommendations(context, ["wheel"], ("trim",), [dict(boxes[0], centre=(2, 2, 2))])
    with ZipFile(context.source_zip, "a") as source:
        source.writestr("new.dae", "second")
    build_mode_recommendations(source_context(tmp_path), ["wheel"], ("trim",), boxes)
    assert len(calls) == 5


def test_interrupted_or_temporarily_unreadable_recommendations_are_retried(tmp_path, monkeypatch):
    context = source_context(tmp_path)
    outcomes = iter(("cancel", "unavailable", "complete"))

    def analyze(*args):
        state = next(outcomes)
        if state == "cancel":
            raise CancelledError()
        if state == "unavailable":
            report_shape_failures({("source.zip", "mesh")})
        return [{"object_id": state}]

    monkeypatch.setattr(optional, "include_optional_recommendations", analyze)
    with pytest.raises(CancelledError):
        build_mode_recommendations(context, ["wheel"])
    assert build_mode_recommendations(context, ["wheel"])[0]["object_id"] == "unavailable"
    assert build_mode_recommendations(context, ["wheel"])[0]["object_id"] == "complete"
    assert build_mode_recommendations(context, ["wheel"])[0]["object_id"] == "complete"
