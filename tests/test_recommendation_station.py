"""2026-11-05: Source relationships and geometry constrain housing-name fallback."""

from unittest.mock import patch

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.recommendation_assemblies import assembly_evidence
from beamxp.hand_drive_ui.recommendation_station import refine_station_housings
from tests.cabin_fixtures import mesh_context
from tests.test_recommendation_assemblies import body, recommendation, selected


def station_context(housing="veh_pedalmount", *, related=True, distant=False):
    frame = ("d0", "d1", "d2")
    parts = {"dashboard": body(nodes=(("d0", "dash"), ("d1", "dash"), ("d2", "column"),
                                       ("w0", "column"), ("w1", "column"), ("w2", "column")),
                               props=(("brake", "brake", frame), ("throttle", "throttle", frame))),
             "wheel": body(props=(("steering", "wheel", ("w0", "w1", "w2")),)),
             "housing": body(((housing, "dash" if related else "unrelated"),))}
    if not related:
        parts["unrelated"] = body(nodes=(("u0", "unrelated"), ("u1", "unrelated"), ("u2", "unrelated")))
    at = (.4, -.15, .4) if "pedal" in housing else (.4, -.15, .8)
    if distant:
        at = (.4, -2, .4)
    return mesh_context({"wheel": (.4, 0, 1), "brake": (.4, -.2, .4),
                         "throttle": (.3, -.2, .4), housing: at}, parts=parts)


def test_pedal_mount_requires_source_relationship_and_keeps_bank_coherent():
    ctx = station_context()
    rows = [recommendation("veh_pedalmount"), recommendation("brake", "translate", .6),
            recommendation("throttle", "translate", .6)]
    refine_station_housings(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", .8)
    assert all(row["mode"] == core.MODE_TRANSLATE and row["offset"] == .8 for row in rows)


def test_nearby_housing_without_source_relationship_stays_independent():
    ctx = station_context(related=False)
    rows = [recommendation("veh_pedalmount")]
    refine_station_housings(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", .8)
    assert rows[0]["mode"] == core.MODE_MIRROR


def test_source_related_housing_far_from_controls_stays_independent():
    ctx = station_context(distant=True)
    rows = [recommendation("veh_pedalmount")]
    refine_station_housings(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", .8)
    assert rows[0]["mode"] == core.MODE_MIRROR


def test_anonymous_broad_bound_panel_does_not_inherit_driver_move():
    ctx = station_context("panel")
    rows = [recommendation("panel")]
    refine_station_housings(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", .8)
    assert rows[0]["mode"] == core.MODE_MIRROR


def test_steering_housing_can_follow_wheel_anchors_owned_by_its_part():
    ctx = station_context("veh_steercolumn")
    ctx.part_body_index["housing"] = (body((("veh_steercolumn", "dash"),),
                                           nodes=(("w0", "column"), ("w1", "column"), ("w2", "column"))), "fixture.jbeam")
    rows = [recommendation("veh_steercolumn")]
    refine_station_housings(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", .8)
    assert rows[0]["mode"] == core.MODE_TRANSLATE


def test_source_identified_mechanical_column_is_not_claimed_as_cabin_housing():
    ctx = station_context("veh_steercolumn")
    evidence = assembly_evidence(ctx)
    evidence.mechanical_steering_meshes = frozenset({"veh_steercolumn"})
    rows = [recommendation("veh_steercolumn")]
    refine_station_housings(ctx, ctx.objects, rows, evidence, "wheel", .8)
    assert rows[0]["mode"] == core.MODE_MIRROR


def test_incomplete_housing_scope_cannot_move_controls_in_any_trim():
    ctx = station_context()
    ctx.part_body_index["other_housing"] = (body((("veh_pedalmount", "other"),),
                                                nodes=(("o0", "other"), ("o1", "other"), ("o2", "other"))), "fixture.jbeam")
    scopes = {"one": selected("dashboard", "wheel", "housing"),
              "two": selected("dashboard", "wheel", "other_housing")}
    with patch.object(core, "selected_parts_for_config", side_effect=lambda _ctx, cfg: scopes[cfg]):
        evidence = assembly_evidence(ctx, tuple(scopes))
    rows = [recommendation("veh_pedalmount"), recommendation("brake", "translate", .6)]
    refine_station_housings(ctx, ctx.objects, rows, evidence, "wheel", .8)
    assert rows[0]["mode"] == core.MODE_MIRROR
    assert rows[1]["offset"] == .6


def test_symmetric_skip_does_not_get_replaced_by_housing_name_fallback():
    ctx = station_context()
    rows = [recommendation("veh_pedalmount", "skip")]
    refine_station_housings(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", .8)
    assert rows[0]["mode"] == core.MODE_SKIP
