"""2026-11-05: Passive geometry evidence cannot override functional controls."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.recommendation_assemblies import (
    AssemblyEvidence,
    ControlPanel,
)
from beamxp.hand_drive_ui.recommendation_evidence import VehicleEvidence
from beamxp.hand_drive_ui.recommendation_passive import refine_passive_cabin
from beamxp.hand_drive_ui.recommendation_triggers import TriggerSource


def fixture(triangles=None):
    if triangles is None:
        triangles = [[[-.2, -.2, 0], [.2, -.2, 0], [0, .2, 0]]]
    triangles = np.asarray(triangles, dtype=float)
    points = triangles.reshape((-1, 3))
    ctx = SimpleNamespace(preview_by_id={"panel": {"bounds": [points.min(axis=0), points.max(axis=0)], "materials": ["cloth"]}},
                          variant_dependent_meshes=set())
    row = {"kind": "single", "object_id": "panel", "mode": core.MODE_MIRROR, "cabin_candidate": True}
    return ctx, row, {"panel": {"triangles": triangles}}


def run(ctx, row, geometry, evidence=None, assemblies=None, boxes=(), sources=None):
    with patch("beamxp.hand_drive_ui.recommendation_passive.geometry_for_ids", return_value=geometry), \
            patch("beamxp.hand_drive_ui.recommendation_passive._source_index", return_value=sources or {}):
        refine_passive_cabin(ctx, ["panel"], (), [row], evidence or VehicleEvidence(), assemblies or AssemblyEvidence(), trigger_boxes=boxes)


def test_passive_fitting_does_not_need_mirrored_upholstery_mapping():
    ctx, row, geometry = fixture()
    row["strict_shape"] = True
    run(ctx, row, geometry)
    assert row["mode"] == core.MODE_SKIP
    assert row["passive_cabin"]


def test_small_asymmetric_mount_cannot_hide_in_a_percentile():
    triangles = [[[-.2, -.2, 0], [.2, -.2, 0], [0, .2, 0]],
                 [[.1, 0, 0], [.101, 0, .004], [.102, .001, 0]]]
    ctx, row, geometry = fixture(triangles)
    run(ctx, row, geometry)
    assert row["mode"] == core.MODE_MIRROR


@pytest.mark.parametrize("protection", ["functional", "glow", "mirror", "marked", "retained", "dedicated_panel", "strong_seed"])
def test_stronger_functional_or_authored_role_is_preserved(protection):
    ctx, row, geometry = fixture()
    row["strict_shape"] = True
    evidence = VehicleEvidence()
    assemblies = AssemblyEvidence()
    if protection == "functional":
        evidence = VehicleEvidence(prop_funcs={"panel": frozenset({"brake"})})
    elif protection == "glow":
        evidence = VehicleEvidence(material_funcs={"cloth": frozenset({"signal_L"})})
    elif protection == "mirror":
        evidence = VehicleEvidence(mirror_meshes=frozenset({"panel"}))
    elif protection == "marked":
        row["marks"] = "driver symbols"
    elif protection == "retained":
        row["keep_reflection"] = True
    elif protection == "dedicated_panel":
        assemblies.control_panels = (ControlPanel("controls", frozenset({"panel"}), (), frozenset({"common:horn"}), frozenset()),)
    elif protection == "strong_seed":
        row.pop("cabin_candidate")
    run(ctx, row, geometry, evidence, assemblies)
    assert row["mode"] == core.MODE_MIRROR


def test_embedded_driver_trigger_protects_fascia_even_without_highlight():
    ctx, row, geometry = fixture()
    box = {"trigger": "control", "at": (0, 0, .01), "centre": (0, 0, .01)}
    sources = {("control", (0, 0, .01)): {TriggerSource("controls", frozenset(), frozenset({"panel"}), frozenset(), frozenset({"toggle_headlights"}), True)}}
    run(ctx, row, geometry, boxes=[box], sources=sources)
    assert row["mode"] == core.MODE_MIRROR


def test_averaged_or_variant_dependent_instances_are_not_claimed_symmetric():
    ctx, row, geometry = fixture()
    ctx.preview_by_id["panel"]["bounds"] = [[-1, -1, 0], [1, 1, 0]]
    run(ctx, row, geometry)
    assert row["mode"] == core.MODE_MIRROR


@pytest.mark.parametrize("mode", [core.MODE_TRANSLATE, core.MODE_SKIP, core.MODE_MIRROR])
def test_no_eligible_target_mirror_avoids_source_trigger_scan(mode):
    ctx, active, _geometry = fixture()
    target = {"kind": "single", "object_id": "control", "mode": mode, "cabin_candidate": True}
    evidence = VehicleEvidence(prop_funcs={"control": frozenset({"steering"})})
    boxes = [{"trigger": "control", "at": (0, 0, .01)}]
    with patch("beamxp.hand_drive_ui.recommendation_passive._source_index") as source_index, \
            patch("beamxp.hand_drive_ui.recommendation_passive.geometry_for_ids") as geometry:
        refine_passive_cabin(ctx, {"panel", "control"}, (), [active, target], evidence, AssemblyEvidence(),
                             trigger_boxes=boxes, target_ids={"control"})
    source_index.assert_not_called()
    geometry.assert_not_called()
    assert active["mode"] == core.MODE_MIRROR
    assert target["mode"] == mode
