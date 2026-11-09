"""2026-11-05: Source-pose, attachment and closed-volume recommendation constraints."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from beamxp.hand_drive_ui import recommendation_engine as engine
from beamxp.hand_drive_ui import recommendation_placement as placement
from beamxp.hand_drive_ui.recommendation_assemblies import (
    AssemblyDeclaration,
    AssemblyEvidence,
)
from beamxp.hand_drive_ui.recommendation_evidence import VehicleEvidence
from beamxp.hand_drive_ui.recommendation_geometry import surface_distance


def rectangle(x0, x1, y0, y1, z=0.0):
    points = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])
    return points[[[0, 1, 2], [0, 2, 3]]]


def box(low, high):
    low, high = np.asarray(low), np.asarray(high)
    points = np.array([
        [low[0], low[1], low[2]], [high[0], low[1], low[2]],
        [high[0], high[1], low[2]], [low[0], high[1], low[2]],
        [low[0], low[1], high[2]], [high[0], low[1], high[2]],
        [high[0], high[1], high[2]], [low[0], high[1], high[2]],
    ])
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
             [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
             [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    return points[faces]


def shapes_context(shapes, materials=None):
    previews = {}
    for mesh, triangles in shapes.items():
        points = np.asarray(triangles).reshape((-1, 3))
        low, high = points.min(0), points.max(0)
        previews[mesh] = {"bounds": [low.tolist(), high.tolist()], "center": ((low + high) / 2).tolist(),
                          "materials": (materials or {}).get(mesh, ("material",))}
    return SimpleNamespace(
        preview_by_id=previews,
        objects={m: SimpleNamespace(name=m, materials=(materials or {}).get(m, ("material",))) for m in shapes},
        variant_dependent_meshes=set(),
        part_body_index={},
    )


def mock_geometry(monkeypatch, shapes):
    geometries = {mesh: {"triangles": np.asarray(triangles), "points": np.asarray(triangles).reshape((-1, 3))}
                  for mesh, triangles in shapes.items()}
    monkeypatch.setattr(placement, "geometry_for_ids", lambda _context, ids: {m: geometries[m] for m in ids if m in geometries})
    return geometries


def declaration(mesh, *, group="support", owned=False, section="flexbodies", func="", configs=("trim",), frame=()):
    return AssemblyDeclaration(
        mesh=mesh, part="owner_" + mesh, section=section, row_index=1,
        groups=(group,) if group else (), nodes=frozenset({"a", "b", "c"}),
        owned_nodes=frozenset({"a", "b", "c"}) if owned else frozenset(),
        frame=frame, func=func, configs=frozenset(configs),
    )


def evidence(*declarations):
    return AssemblyEvidence(declarations_by_mesh={d.mesh: (d,) for d in declarations})


def single(mesh, mode, **extras):
    return {"kind": "single", "object_id": mesh, "source_id": "", "mode": mode, "reason": "initial", **extras}


def modes(rows):
    return {row["object_id"]: row for row in rows}


def wiper_case(monkeypatch, shapes, slots=None):
    context = shapes_context(shapes)
    context.vehicle_id = "example"
    evidence = VehicleEvidence(
        slot_types={mesh: frozenset({(slots or {}).get(mesh, "example_windshield")}) for mesh in shapes},
        part_ids={mesh: frozenset({"screen_owner"}) for mesh in shapes},
    )
    geometry = {mesh: {"triangles": triangles} for mesh, triangles in shapes.items()}
    monkeypatch.setattr(engine, "geometry_for_ids", lambda _context, ids: {m: geometry[m] for m in ids if m in geometry})
    return context, evidence, geometry


def test_asymmetric_parked_front_wipers_include_both_sides(monkeypatch):
    shapes = {"wiper_L": rectangle(.2, .8, 0, .04), "wiper_R": rectangle(-1., -.4, 0, .04)}
    context, ev, _ = wiper_case(monkeypatch, shapes)
    assert engine._front_wipers(context, ev, list(shapes), 0) == {"wiper_L", "wiper_R"}


@pytest.mark.parametrize("combined", [False, True])
def test_symmetric_front_wiper_assembly_needs_no_reflection(monkeypatch, combined):
    shapes = {"wiper_L": rectangle(.2, .8, 0, .04), "wiper_R": rectangle(-.8, -.2, 0, .04)}
    if combined:
        shapes = {"wiper_pair": np.concatenate(list(shapes.values()))}
    context, ev, _ = wiper_case(monkeypatch, shapes)
    assert engine._front_wipers(context, ev, list(shapes), 0) == set()


def test_missing_front_wiper_geometry_prevents_a_partial_assembly_decision(monkeypatch):
    shapes = {"wiper_L": rectangle(.2, .8, 0, .04), "wiper_R": rectangle(-1., -.4, 0, .04)}
    context, ev, geometry = wiper_case(monkeypatch, shapes)
    del geometry["wiper_R"]
    assert engine._front_wipers(context, ev, list(shapes), 0) == set()


def test_rear_wiper_and_unrelated_front_screen_part_are_excluded(monkeypatch):
    shapes = {"wiper_rear": rectangle(.2, .8, 0, .04), "screen_trim": rectangle(-1., -.4, 0, .04)}
    context, ev, _ = wiper_case(monkeypatch, shapes, {"wiper_rear": "example_tailgate"})
    assert engine._front_wipers(context, ev, list(shapes), 0) == set()


@pytest.mark.parametrize("scale", [.001, 1, 1000])
def test_surface_query_matches_exhaustive_distances_for_distinct_points(scale):
    rng = np.random.default_rng(731)
    triangles = rng.normal(size=(100, 3, 3)) * scale + [9, -7, 4]
    points = rng.normal(size=(35, 3)) * scale * 3 + [9, -7, 4]
    query = placement._SurfaceQuery(triangles)
    expected = np.array([surface_distance(point, triangles) for point in points])
    actual = np.array([query.distance(point) for point in points])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(query.distances(points), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(placement.distance_profile(points, triangles, query),
                               [np.median(expected), np.quantile(expected, .9)], rtol=1e-12, atol=1e-12)


def test_surface_query_cannot_discard_a_large_triangle_with_a_distant_centre():
    triangles = np.array([[[0, 0, 0], [1000, 0, 0], [0, 1000, 0]],
                          [[0, 0, 1], [.1, 0, 1], [0, .1, 1]]])
    point = np.array([.01, .01, .2])
    query = placement._SurfaceQuery(triangles)
    assert np.argmin(np.linalg.norm(triangles.mean(1) - point, axis=1)) == 1
    assert query.distance(point) == pytest.approx(.2)


def test_surface_query_keeps_degenerate_edges_and_points():
    triangles = np.array([[[-2, 0, 0], [0, 0, 0], [2, 0, 0]], [[8, 8, 8]] * 3])
    points = np.array([[0, 2, 0], [8, 8, 7], [-3, 0, 0], [0, 0, 0]])
    query = placement._SurfaceQuery(triangles)
    np.testing.assert_allclose([query.distance(point) for point in points], [2, 1, 1, 0])


def test_surface_query_and_profile_handle_empty_surfaces_and_samples():
    triangles = np.empty((0, 3, 3))
    query = placement._SurfaceQuery(triangles)
    assert query.distance(np.array([0, 0, 0])) == float("inf")
    assert query.distances(np.empty((0, 3))).shape == (0,)
    assert placement.distance_profile(np.empty((0, 3)), triangles, query) == (float("inf"), float("inf"))


def test_surface_query_preserves_minima_across_large_candidate_chunks():
    face = np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]])
    triangles = np.repeat(face[None], 65540, axis=0)
    triangles[-1, :, 2] = .01
    points = np.array([[0., 0., .5], [.1, -.2, .8]])
    query = placement._SurfaceQuery(triangles)
    np.testing.assert_allclose(query.distances(points), [surface_distance(p, triangles) for p in points])


def test_source_context_without_repair_preserves_original_identity(monkeypatch):
    context = SimpleNamespace()
    monkeypatch.setattr(placement.prop_origin_repair, "automatic_repairs", lambda _core, _context: {})
    assert placement.source_context(context) is context


def test_source_origin_normalization_is_private_cached_and_shift_sensitive(monkeypatch):
    context = shapes_context({"switch": rectangle(8, 10, 7, 9, 6), "other": rectangle(-1, 1, 0, 1)})
    context.preview_by_id["switch"]["sample_points"] = [[8, 7, 6], [10, 9, 6]]
    before = deepcopy(context.preview_by_id)
    old_geometry = {"switch": "cloud aligned to the original bounds"}
    context._recommendation_geometry = old_geometry
    shifts = {"switch": (-4.0, -5.0, -6.0)}
    monkeypatch.setattr(placement.prop_origin_repair, "automatic_repairs", lambda _core, _context: {"switch": "recognized"})
    monkeypatch.setattr(placement.prop_origin_repair, "preview_shifts", lambda _core, _context, _repairs: dict(shifts))

    placed = placement.source_context(context)
    assert placed is not context
    assert context.preview_by_id == before
    assert context._recommendation_geometry is old_geometry
    assert not hasattr(placed, "_recommendation_geometry")
    assert placed.preview_by_id["switch"] is not context.preview_by_id["switch"]
    np.testing.assert_allclose(placed.preview_by_id["switch"]["center"], [5, 3, 0])
    np.testing.assert_allclose(placed.preview_by_id["switch"]["bounds"], [[4, 2, 0], [6, 4, 0]])
    np.testing.assert_allclose(placed.preview_by_id["switch"]["sample_points"], [[4, 2, 0], [6, 4, 0]])
    assert placement.source_context(context) is placed

    shifts["switch"] = (-3.0, -5.0, -6.0)
    changed = placement.source_context(context)
    assert changed is not placed
    np.testing.assert_allclose(changed.preview_by_id["switch"]["center"], [6, 3, 0])
    assert context.preview_by_id == before


def paired_surfaces():
    shapes = {
        "host_a": rectangle(.5, 1.5, 0, 1),
        "host_b": rectangle(-1.5, -.5, 0, 1),
        "strip_a": rectangle(.7, 1.2, .3, .34, .001),
        "strip_b": rectangle(-1.2, -.7, .3, .34, .0025),
        "body": rectangle(3, 4, 0, 1, .001),
        "glass": rectangle(3.1, 3.9, .1, .9, .001),
    }
    declarations = [declaration(mesh, group="right" if mesh in {"host_b", "strip_b"} else "left",
                                owned=mesh in {"host_a", "host_b", "body"}) for mesh in shapes]
    rows = [{"kind": "pair", "object_id": "host_a", "source_id": "host_b", "mode": "mirrorStructural"}]
    return shapes, evidence(*declarations), rows


def test_passive_pair_follows_local_opposite_hosts_without_body_or_glass(monkeypatch):
    shapes, assembly, rows = paired_surfaces()
    mock_geometry(monkeypatch, shapes)
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows, assembly)
    added = [r for r in rows if r["object_id"] not in {"host_a", "host_b"}]
    assert len(added) == 1
    assert added[0]["kind"] == "pair"
    assert added[0]["mode"] == "mirrorStructural"
    assert {added[0]["object_id"], added[0]["source_id"]} == {"strip_a", "strip_b"}


def test_counterparts_with_different_materials_do_not_form_a_swap(monkeypatch):
    shapes, assembly, rows = paired_surfaces()
    mock_geometry(monkeypatch, shapes)
    context = shapes_context(shapes, {"strip_a": ("a",), "strip_b": ("b",)})
    placement.refine_attachments(context, list(shapes), rows, assembly)
    assert len(rows) == 1


def test_identical_reflected_attachments_do_not_need_a_swap(monkeypatch):
    shapes, assembly, rows = paired_surfaces()
    shapes["strip_b"] = rectangle(-1.2, -.7, .3, .34, .001)
    mock_geometry(monkeypatch, shapes)
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows, assembly)
    assert len(rows) == 1


def test_equally_close_hosts_do_not_choose_an_arbitrary_transform(monkeypatch):
    shapes = {"first": rectangle(0, 1, 0, 1), "second": rectangle(0, 1, 0, 1, .002),
              "child": rectangle(.3, .7, .3, .4, .001)}
    mock_geometry(monkeypatch, shapes)
    assembly = evidence(*(declaration(m, owned=m != "child") for m in shapes))
    rows = [single("first", "mirror"), single("second", "translate", offset=.8)]
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows, assembly)
    assert "child" not in modes(rows)


def test_an_untransformed_competing_support_prevents_arbitrary_attachment(monkeypatch):
    shapes = {"moving": rectangle(0, 1, 0, 1), "stationary": rectangle(0, 1, 0, 1, .002),
              "child": rectangle(.3, .7, .3, .4, .001)}
    mock_geometry(monkeypatch, shapes)
    assembly = evidence(*(declaration(m, owned=m != "child") for m in shapes))
    rows = [single("moving", "mirror")]
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows, assembly)
    assert "child" not in modes(rows)


def test_an_inset_attaches_at_its_perimeter_not_its_filled_centre(monkeypatch):
    frame = np.concatenate([rectangle(0, 2, 0, .5), rectangle(0, 2, 1.5, 2),
                            rectangle(0, .5, .5, 1.5), rectangle(1.5, 2, .5, 1.5)])
    shapes = {"frame": frame, "insert": rectangle(.5, 1.5, .5, 1.5)}
    geometries = mock_geometry(monkeypatch, shapes)
    samples, boundary, _ = placement.surface_samples(geometries["insert"])
    assert placement.distance_profile(samples, frame)[0] > .1
    assert placement.distance_profile(boundary, frame)[1] < 1e-8
    rows = [single("frame", "mirror"), single("insert", "translate", offset=.4)]
    assembly = evidence(declaration("frame", owned=True), declaration("insert"))
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows, assembly)
    assert modes(rows)["insert"]["mode"] == "mirror"
    assert modes(rows)["insert"]["reason"] == "inset perimeter follows its host opening"


def test_recessed_inset_uses_its_front_mounting_loop_not_its_deep_back_rim(monkeypatch):
    frame = np.concatenate([rectangle(0, 2, 0, .5), rectangle(0, 2, 1.5, 2),
                            rectangle(0, .5, .5, 1.5), rectangle(1.5, 2, .5, 1.5)])
    shapes = {"fascia": np.concatenate([frame, frame + [0, 0, -.2]]),
              "recess": box([.5, .5, -.1], [1.5, 1.5, 0])[4:]}
    geometries = mock_geometry(monkeypatch, shapes)
    _, all_boundary, _ = placement.surface_samples(geometries["recess"])
    assert placement.distance_profile(all_boundary, shapes["fascia"])[1] > .05
    loops = placement._mounting_loops(geometries["recess"])
    assert len(loops) == 2
    assert min(placement.distance_profile(loop, shapes["fascia"])[1] for loop in loops) < 1e-8
    rows = [single("fascia", "mirror")]
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows,
                                 evidence(declaration("fascia", owned=True), declaration("recess")))
    assert modes(rows)["recess"]["mode"] == "mirror"


def test_nested_attachments_with_one_independent_root_follow_one_pose(monkeypatch):
    shapes = {"fascia": rectangle(0, 2, 0, 2), "trim": rectangle(.3, 1.3, .3, 1.3, .001),
              "inlay": rectangle(.4, .6, .4, .5, .0015)}
    mock_geometry(monkeypatch, shapes)
    rows = [single("fascia", "mirror"), single("trim", "translate", offset=.4)]
    assembly = evidence(*(declaration(mesh, owned=mesh == "fascia") for mesh in shapes))
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows, assembly)
    for mesh in ["trim", "inlay"]:
        assert modes(rows)[mesh]["mode"] == "mirror"
        assert modes(rows)[mesh]["seed_id"] == "fascia"
        assert "offset" not in modes(rows)[mesh]


def test_nested_attachments_with_conflicting_roots_remain_undecided(monkeypatch):
    shapes = {"first": rectangle(0, 2, 0, 2), "second": rectangle(0, 2, 0, 2, .002),
              "trim": rectangle(.3, 1.3, .3, 1.3, .001), "inlay": rectangle(.4, .6, .4, .5, .0015)}
    mock_geometry(monkeypatch, shapes)
    rows = [single("first", "mirror"), single("second", "translate", offset=.8),
            single("trim", "translate", offset=.4)]
    assembly = evidence(*(declaration(mesh, owned=mesh in {"first", "second"}) for mesh in shapes))
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows, assembly)
    assert "inlay" not in modes(rows)
    assert modes(rows)["trim"]["mode"] == "translate"
    assert modes(rows)["trim"]["offset"] == .4


def test_reflecting_a_host_with_an_unchanged_local_mount_does_not_move_its_child(monkeypatch):
    shapes = {"host": np.concatenate([rectangle(-1, 1, 0, 1), rectangle(1, 1.5, 0, .3)]),
              "light": rectangle(.3, .6, .4, .5, .001)}
    mock_geometry(monkeypatch, shapes)
    rows = [single("host", "mirror")]
    assembly = evidence(declaration("host", owned=True), declaration("light"))
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows, assembly)
    assert "light" not in modes(rows)


@pytest.mark.parametrize("func", ["brake", "wheelspeed"])
def test_functional_pedals_and_gauges_do_not_inherit_a_shared_fascia_frame(monkeypatch, func):
    shapes = {"fascia": rectangle(0, 1, 0, 1), "control": rectangle(.4, .6, .4, .6, .001)}
    mock_geometry(monkeypatch, shapes)
    assembly = evidence(declaration("fascia", owned=True),
                        declaration("control", section="props", group="", frame=("a", "b", "c"), func=func))
    rows = [single("fascia", "mirror"), single("control", "translate", offset=.79)]
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows, assembly)
    assert modes(rows)["control"]["mode"] == "translate"
    assert modes(rows)["control"]["offset"] == .79


def test_attachment_must_have_host_in_every_child_configuration(monkeypatch):
    shapes = {"host": rectangle(0, 1, 0, 1), "child": rectangle(.4, .6, .4, .6, .001)}
    mock_geometry(monkeypatch, shapes)
    assembly = evidence(declaration("host", owned=True, configs=("first",)),
                        declaration("child", configs=("first", "second")))
    rows = [single("host", "mirror")]
    placement.refine_attachments(shapes_context(shapes), list(shapes), rows, assembly)
    assert "child" not in modes(rows)


def test_closed_volume_containment_is_winding_and_translation_independent():
    triangles = box([-1, -1, -1], [1, 1, 1])
    points = np.array([[0, 0, 0], [.7, -.3, .6], [2, 0, 0]])
    assert placement._inside_fraction(points, triangles) == pytest.approx(2 / 3)
    shift = np.array([4, -6, 3])
    assert placement._inside_fraction(points + shift, triangles[:, ::-1] + shift) == pytest.approx(2 / 3)
    assert placement._inside_fraction(np.empty((0, 3)), triangles) == 0


def test_open_sleeve_does_not_claim_a_closed_penetrating_volume():
    sleeve = box([-1, -1, -1], [1, 1, 1])[4:]
    assert placement._inside_fraction(np.array([[0, 0, 0], [.2, .3, .4]]), sleeve) == 0


def test_closed_components_survive_unrelated_open_details():
    closed = box([-1, -1, -1], [1, 1, 1])
    open_detail = box([2, -1, -1], [4, 1, 1])[4:]
    assert placement._inside_fraction(np.array([[0, 0, 0], [3, 0, 0]]),
                                      np.concatenate([closed, open_detail])) == .5


def test_nested_closed_components_are_combined_as_volumes_not_cancelled():
    outer = box([-1, -1, -1], [1, 1, 1])
    inner = box([-.5, -.5, -.5], [.5, .5, .5])
    assert placement._inside_fraction(np.array([[0, 0, 0]]), np.concatenate([outer, inner])) == 1


def test_nonmanifold_components_cannot_prove_penetration():
    closed = box([-1, -1, -1], [1, 1, 1])
    assert placement._inside_fraction(np.array([[0, 0, 0]]), np.concatenate([closed, closed[:1]])) == 0


def pedal_scenario(*, open_support=False, brake_x=-.4):
    support = box([-.1, -.1, -.1], [.1, .1, .1])
    if open_support:
        support = support[4:]
    pedal = rectangle(-.04, .04, -.04, .04)
    pedal = pedal[:, :, [2, 0, 1]]
    shapes = {"column": support}
    for mesh, x in [("brake", brake_x), ("clutch", -.5), ("throttle", -.3),
                    ("mount", -.4), ("alternate", -.4), ("different_offset", -.4), ("remote", -.4)]:
        shapes[mesh] = pedal + np.array([x, 1.0 if mesh == "remote" else 0, 0])
    rows = [single("column", "translate", offset=.8), single("wheel", "translate", offset=.8)]
    rows += [single(mesh, "translate", offset=.35 if mesh == "different_offset" else .4) for mesh in shapes if mesh != "column"]
    evidence = VehicleEvidence(
        prop_funcs={"wheel": frozenset({"steering"}), "brake": frozenset({"brake"}),
                    "clutch": frozenset({"clutch"}), "throttle": frozenset({"throttle"})},
        part_ids={"column": frozenset({"steering_part"}), "wheel": frozenset({"steering_part"})},
        prop_frames={"wheel": frozenset({("a", "b", "c")})},
    )
    configs = {mesh: {"other"} if mesh == "alternate" else {"trim"} for mesh in shapes | {"wheel": None}}
    return shapes, rows, evidence, configs


def test_pedal_collision_changes_the_coexisting_bank_and_mount_together(monkeypatch):
    shapes, rows, ev, configs = pedal_scenario()
    mock_geometry(monkeypatch, shapes)
    placement.preserve_pedal_clearance(shapes_context(shapes), rows, ev, .8, 1, configs)
    answer = modes(rows)
    for mesh in ["brake", "clutch", "throttle", "mount"]:
        assert answer[mesh]["offset"] == .8
    assert answer["alternate"]["offset"] == .4
    assert answer["remote"]["offset"] == .4
    assert answer["different_offset"]["offset"] == .35


def test_unrelated_open_panel_cannot_force_a_pedal_bank_offset(monkeypatch):
    shapes, rows, ev, configs = pedal_scenario(open_support=True)
    ev.part_ids["column"] = frozenset({"unrelated_owner"})
    mock_geometry(monkeypatch, shapes)
    placement.preserve_pedal_clearance(shapes_context(shapes), rows, ev, .8, 1, configs)
    for mesh in ["brake", "clutch", "throttle", "mount"]:
        assert modes(rows)[mesh]["offset"] == .4


def test_support_in_a_different_configuration_does_not_block_the_pedals(monkeypatch):
    shapes, rows, ev, configs = pedal_scenario()
    configs["column"] = {"other"}
    mock_geometry(monkeypatch, shapes)
    placement.preserve_pedal_clearance(shapes_context(shapes), rows, ev, .8, 1, configs)
    for mesh in ["brake", "clutch", "throttle", "mount"]:
        assert modes(rows)[mesh]["offset"] == .4


def test_clearance_preserves_a_safe_existing_pedal_candidate(monkeypatch):
    shapes, rows, ev, configs = pedal_scenario(brake_x=-.8)
    rows = [r for r in rows if r["object_id"] in {"brake", "column", "wheel"}]
    mock_geometry(monkeypatch, shapes)
    placement.preserve_pedal_clearance(shapes_context(shapes), rows, ev, .8, 1, configs)
    assert modes(rows)["brake"]["offset"] == .4
