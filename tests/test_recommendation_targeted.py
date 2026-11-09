"""2026-11-05: Optional inference retains accepted poses and full source competition."""

from copy import deepcopy

import pytest

from beamxp.hand_drive_ui import recommendation_engine as engine
from beamxp.hand_drive_ui import recommendation_placement as placement
from beamxp.hand_drive_ui import recommendation_triggers as triggers
from tests.cabin_fixtures import cabin_parts, mesh_context, part_body
from tests.test_recommendation_placement import (
    declaration,
    evidence,
    mock_geometry,
    modes,
    rectangle,
    shapes_context,
    single,
)
from tests.test_recommendations import named_cabin


def fixture():
    centers = named_cabin()
    centers.update({"option_knob": (.12, -.2, .6), "option_switch": (.35, -.45, .9)})
    parts = cabin_parts()
    parts["selector"] = part_body("veh_shifter", props=(("gearModeIndex", "option_knob"),))
    parts["button"] = part_body("veh_dash", props=(("throttle", "option_switch"),))
    return mesh_context(centers, parts=parts)


def mesh_rows(rows, targets):
    return [row for row in rows if row.get("object_id") in targets
            or row.get("kind") in {"pair", "equivalent"} and row.get("source_id") in targets]


def test_all_targets_without_seeds_is_identical_to_full_inference():
    context = fixture()
    full = engine._build_fitted_recommendations(context, list(context.objects))
    targeted = engine._build_fitted_recommendations(context, list(context.objects), target_ids=set(context.objects))
    assert targeted == full


def test_source_driver_controls_match_full_result_with_coexisting_active_seeds():
    context = fixture()
    targets = {"option_knob", "option_switch"}
    active = engine._build_fitted_recommendations(context, sorted(context.objects.keys() - targets))
    before = deepcopy(active)
    full = engine._build_fitted_recommendations(context, list(context.objects))
    targeted = engine._build_fitted_recommendations(context, list(context.objects), target_ids=targets, seed_rows=active)
    assert mesh_rows(targeted, targets) == mesh_rows(full, targets)
    assert active == before


def test_seed_poses_are_fixed_and_only_new_candidates_receive_shape_checks(monkeypatch):
    context = fixture()
    active = [single("veh_dash", "translate", offset=.123, offsetY=-.02, offsetZ=.03),
              single("veh_steer", "translate", offset=.9)]
    before = deepcopy(active)
    checked = []
    original = engine.refine_shapes

    def refine(ctx, rows, *args):
        checked.extend(row["object_id"] for row in rows)
        return original(ctx, rows, *args)

    monkeypatch.setattr(engine, "refine_shapes", refine)
    rows = engine._build_fitted_recommendations(context, list(context.objects),
                                                target_ids={"option_switch"}, seed_rows=active)
    assert checked == ["option_switch"]
    by_mesh = {row["object_id"]: row for row in rows if row["kind"] == "single"}
    assert by_mesh["veh_dash"] == active[0]
    assert by_mesh["veh_steer"] == active[1]
    assert active == before


def test_missing_seed_pair_half_and_old_reference_are_not_reused():
    context = fixture()
    seeds = [{"kind": "pair", "object_id": "veh_mirror_L", "source_id": "absent_mirror", "mode": "mirrorStructural"},
             {"kind": "steering", "object_id": "old_wheel"}, single("missing", "mirror")]
    rows = engine._build_fitted_recommendations(context, list(context.objects),
                                                target_ids={"option_switch"}, seed_rows=seeds)
    assert not any(row.get("object_id") in {"veh_mirror_L", "missing", "old_wheel"} for row in rows)
    assert [row["object_id"] for row in rows if row["kind"] == "steering"] == ["veh_steer"]


def test_all_boxes_remain_passive_evidence_but_only_requested_trigger_is_attributed(monkeypatch):
    from beamxp.hand_drive_ui import recommendation_passive as passive

    context = fixture()
    boxes = [{"key": (name, (0., 0., 0.)), "trigger": name, "at": (0., 0., 0.)}
             for name in ("active", "optional")]
    passive_boxes, attributed = [], []
    original = passive.refine_passive_cabin

    def refine(ctx, available, configs, rows, ev, assemblies, center, supplied, **kwargs):
        passive_boxes.extend(supplied)
        return original(ctx, available, configs, rows, ev, assemblies, center, supplied, **kwargs)

    def attribute(ctx, available, configs, rows, supplied, volume, wheel_y):
        attributed.extend(supplied)

    monkeypatch.setattr(passive, "refine_passive_cabin", refine)
    monkeypatch.setattr(triggers, "add_trigger_recommendations", attribute)
    engine._build_fitted_recommendations(context, list(context.objects), trigger_boxes=boxes,
                                         target_ids={"option_switch"}, trigger_keys={boxes[1]["key"]})
    assert passive_boxes == boxes
    assert attributed == boxes[1:]


@pytest.mark.parametrize("accepted", [False, True])
def test_new_trigger_resolves_explicit_coenabled_host_without_overriding_accepted_pose(monkeypatch, accepted):
    context = fixture()
    box = {"trigger": "new_control", "at": (.35, -.45, .9)}
    key = triggers._position_key(box)
    box["key"] = key
    source = triggers.TriggerSource("controls", frozenset({"option_switch"}), frozenset({"option_switch"}),
                                    frozenset(), frozenset(), True, frozenset(context.objects))
    monkeypatch.setattr(triggers, "_source_index", lambda *args: {key: (source,)})
    seeds = [single("option_switch", "skip")] if accepted else []
    rows = engine._build_fitted_recommendations(context, list(context.objects), trigger_boxes=[box],
                                                target_ids={"option_knob"}, seed_rows=seeds, trigger_keys={key})
    trigger = next(row for row in rows if row["kind"] == "trigger")
    assert trigger["host_id"] == "option_switch"
    assert trigger["mode"] == ("skip" if accepted else "translate")
    host = next(row for row in rows if row["kind"] == "single" and row["object_id"] == "option_switch")
    assert host["mode"] == trigger["mode"]
    if accepted:
        assert host == seeds[0]


@pytest.mark.parametrize("stationary_competitor", [False, True])
def test_target_attachment_retains_unchanged_competing_surfaces(monkeypatch, stationary_competitor):
    shapes = {"moving": rectangle(0, 1, 0, 1), "child": rectangle(.3, .7, .3, .4, .001),
              "irrelevant_child": rectangle(.1, .2, .7, .8, .001)}
    if stationary_competitor:
        shapes["stationary"] = rectangle(0, 1, 0, 1, .002)
    mock_geometry(monkeypatch, shapes)
    assembly = evidence(*(declaration(mesh, owned=mesh in {"moving", "stationary"}) for mesh in shapes))
    rows = [single("moving", "mirror", offsetY=.02)]
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows, assembly, target_ids={"child"})
    assert ("child" in modes(rows)) is not stationary_competitor
    assert "irrelevant_child" not in modes(rows)
    assert rows[0] == single("moving", "mirror", offsetY=.02)


def test_target_nested_attachment_uses_accepted_root_without_reclassifying_active_trim(monkeypatch):
    shapes = {"fascia": rectangle(0, 2, 0, 2), "trim": rectangle(.3, 1.3, .3, 1.3, .001),
              "inlay": rectangle(.4, .6, .4, .5, .0015)}
    mock_geometry(monkeypatch, shapes)
    assembly = evidence(*(declaration(mesh, owned=mesh == "fascia") for mesh in shapes))
    rows = [single("fascia", "mirror", offsetZ=.03),
            single("trim", "mirror", seed_id="fascia", offsetZ=.03)]
    seeds = deepcopy(rows)
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows, assembly, target_ids={"inlay"})
    assert rows[:2] == seeds
    assert modes(rows)["inlay"]["seed_id"] == "fascia"
    assert modes(rows)["inlay"]["offsetZ"] == .03
