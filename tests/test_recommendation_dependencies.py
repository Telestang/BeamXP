"""2026-11-06: Mechanical recommendations require a complete fitted dependency."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
from weakref import WeakValueDictionary

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui import recommendation_dependencies as dependencies
from beamxp.hand_drive_ui.recommendation_assemblies import (
    AssemblyDeclaration,
    AssemblyEvidence,
)
from beamxp.jbeam_structure_counterparts import StationaryCounterparts
from beamxp.jbeam_structures import StructureNode, StructureRow
from tests.cabin_fixtures import mesh_context
from tests.test_recommendation_cabin import box


def action(mesh, mode=core.MODE_MIRROR, **extra):
    return {"kind": "single", "object_id": mesh, "source_id": "", "mode": mode,
            "reason": "existing recommendation", **extra}


def fixture(*, asymmetric=True, configs=("trim",), blockers=()):
    shapes = {"root": box((-.5, -.1, .2), (.5, .1, .3)),
              "carrier": box((-.6, -.2, .1), (.6, .2, .4)),
              "shaft": box((-.05, -.05, .2), (.05, .05, .5)),
              "wheel": box((.3, -.1, 1.1), (.5, .1, 1.3)),
              "pedal": box((.3, -.1, .6), (.5, .1, .7))}
    if asymmetric:
        shapes["carrier"] = np.concatenate([shapes["carrier"], box((.3, -.3, .1), (.6, -.2, .3))])
    ctx = mesh_context({mesh: tuple(points.reshape(-1, 3).mean(axis=0)) for mesh, points in shapes.items()})
    geometry = {}
    for mesh, triangles in shapes.items():
        points = triangles.reshape(-1, 3)
        ctx.preview_by_id[mesh].update(bounds=(points.min(axis=0), points.max(axis=0)),
                                       center=(points.min(axis=0) + points.max(axis=0)) * .5)
        geometry[mesh] = {"triangles": triangles, "points": points}
    ctx._recommendation_geometry_provider = lambda ids, **_kwargs: {m: geometry[m] for m in ids if m in geometry}
    owners = {"root": "actuator", "carrier": "support", "shaft": "shaft", "wheel": "wheel", "pedal": "pedal"}
    assembly = AssemblyEvidence(
        declarations_by_mesh={mesh: (AssemblyDeclaration(
            mesh, owners[mesh], "props" if mesh in {"wheel", "pedal", "shaft"} else "flexbodies", 1,
            func={"pedal": "brake", "wheel": "steering", "shaft": "shaft_rotation"}.get(mesh, ""),
            configs=frozenset(configs)),) for mesh in shapes},
        part_configs={owner: frozenset(configs) for owner in owners.values()},
        mechanical_steering_meshes=frozenset({"root"}),
        mechanical_steering_sources={"root": frozenset({"actuator"})},
    )
    components = tuple(dependencies.DependencyComponent(
        config=config, root_part="actuator", roots=frozenset({"root"}),
        carriers=frozenset({"carrier"}), dependents=frozenset({"shaft"}),
        groups=("support",), nodes=frozenset({"handed_mount"}), blockers=blockers,
    ) for config in configs)
    return ctx, assembly, components, geometry


def refine(ctx, assembly, components, initial=(), **kwargs):
    rows = deepcopy(list(initial))
    with patch.object(dependencies, "_source_components", return_value=components):
        dependencies.refine_mechanical_dependencies(
            ctx, set(ctx.objects), rows, assembly, "wheel", 0., **kwargs)
    return {row["object_id"]: row for row in rows}


def test_symmetric_links_follow_source_connected_asymmetric_carrier():
    ctx, assembly, components, _ = fixture()
    rows = refine(ctx, assembly, components)
    assert set(rows) == {"root", "carrier", "shaft"}
    assert all(row["mode"] == core.MODE_MIRROR for row in rows.values())
    for mesh, row in rows.items():
        assert set(row["evidence"]["seeds"]) - {mesh} == {"root", "carrier", "shaft"} - {mesh}


def test_symmetry_of_complete_supported_assembly_still_suppresses_reflection():
    ctx, assembly, components, _ = fixture(asymmetric=False)
    assert not refine(ctx, assembly, components)


@pytest.mark.parametrize("mode", [core.MODE_SKIP, core.MODE_TRANSLATE, core.MODE_MIRROR_STRUCTURAL])
@pytest.mark.parametrize("mesh", ["root", "carrier", "shaft"])
def test_existing_conflicting_decision_blocks_atomic_dependency(mesh, mode):
    ctx, assembly, components, _ = fixture()
    original = action(mesh, mode, offset=.4 if mode == core.MODE_TRANSLATE else None)
    assert refine(ctx, assembly, components, [original]) == {mesh: original}


@pytest.mark.parametrize("axis", ["offset", "offsetY", "offsetZ"])
def test_existing_shifted_mirror_does_not_prove_centreline_mount_mapping(axis):
    ctx, assembly, components, _ = fixture()
    original = action("root", **{axis: .03})
    assert refine(ctx, assembly, components, [original]) == {"root": original}


def test_pair_partner_conventions_block_component_adoption():
    ctx, assembly, components, _ = fixture()
    original = action("outside", core.MODE_MIRROR_STRUCTURAL, kind="pair", source_id="root")
    assert refine(ctx, assembly, components, [original]) == {"outside": original}


def test_shared_mesh_needs_dependency_in_every_fitted_configuration():
    ctx, assembly, components, _ = fixture(configs=("one", "two"))
    assert not refine(ctx, assembly, components[:1])


def test_complete_configuration_consensus_offers_one_global_action():
    ctx, assembly, components, _ = fixture(configs=("one", "two"))
    assert set(refine(ctx, assembly, components)) == {"root", "carrier", "shaft"}


def test_unresolved_source_boundary_prevents_partial_adoption():
    ctx, assembly, components, _ = fixture(blockers=("unresolved attachment",))
    assert not refine(ctx, assembly, components)


def test_missing_surface_evidence_cannot_seed_carrier():
    ctx, assembly, components, geometry = fixture()
    del geometry["carrier"]
    assert not refine(ctx, assembly, components)


def test_targeted_optional_pass_keeps_seed_dependencies_and_active_rows():
    ctx, assembly, components, _ = fixture()
    initial = [action("root"), action("carrier")]
    rows = refine(ctx, assembly, components, initial, target_ids={"shaft"})
    assert set(rows) == {"root", "carrier", "shaft"}
    assert rows["root"] == initial[0] and rows["carrier"] == initial[1]
    assert set(rows["shaft"]["evidence"]["seeds"]) - {"shaft"} == {"root", "carrier"}


def test_unrelated_optional_target_does_not_run_source_graph():
    ctx, assembly, _components, _ = fixture()
    with patch.object(dependencies, "_source_components", side_effect=AssertionError("unrelated graph")):
        rows = []
        dependencies.refine_mechanical_dependencies(ctx, ctx.objects, rows, assembly, "wheel", 0.,
                                                    target_ids={"unknown"})
    assert not rows


def node(part, position, groups):
    return StructureNode(part, 1, position, tuple(groups), {}, {}, (), {}, True)


def row(part, section, refs=(), **effective):
    index = effective.pop("name", 1) if section in {"rails", "rails2"} else 1
    return StructureRow(part, section, index, [], [], effective, tuple(refs))


def graph():
    nodes = {"r0": node("actuator", (.4, 0, .3), ("steering",)),
             "r1": node("actuator", (.4, .3, .3), ("steering",)),
             "mount": node("support", (.2, 1, .3), ("carrier",)),
             "centre": node("support", (0, 1.2, .3), ("carrier",))}
    rows = [row("actuator", "beams", ("r0", "r1")),
            row("actuator", "beams", ("r0", "mount")),
            row("support", "beams", ("mount", "centre")),
            row("support", "flexbodies", mesh="carrier_mesh", **{"[group]:": ["carrier"]})]
    return nodes, rows


def nominate(nodes, rows):
    meshes = {r.effective["mesh"] for r in rows if r.section == "flexbodies"}
    return dependencies._nominate_groups(nodes, rows, "actuator", StationaryCounterparts(nodes, rows), meshes)


def test_unmatched_physical_mount_nominates_its_actual_bound_carrier():
    nodes, rows = graph()
    result = nominate(nodes, rows)
    assert not result.blockers
    assert {c.group for c in result.carriers} == {"carrier"}
    assert result.moving == {"r0", "r1", "mount"}
    assert result.carriers[0].meshes == {"carrier_mesh"}


def test_exact_stationary_counterpart_stops_dependency_traversal():
    nodes, rows = graph()
    nodes["opposite"] = node("support", (-.2, 1, .3), ("carrier",))
    result = nominate(nodes, rows)
    assert not result.carriers and not result.blockers
    assert result.moving == {"r0", "r1"}


def test_destination_already_moving_with_actuator_is_not_a_stationary_mount():
    nodes = {"r0": node("actuator", (.4, 0, .3), ("steering",)),
             "r1": node("actuator", (.4, 1, .3), ("steering",)),
             "o0": node("opposite", (-.4, 0, .3), ("carrier",)),
             "o1": node("opposite", (-.4, 1, .3), ("carrier",))}
    rows = [row("actuator", "beams", ("r0", "r1")),
            row("opposite", "beams", ("o0", "o1")),
            row("actuator", "beams", ("r0", "o0")),
            row("opposite", "flexbodies", mesh="carrier_mesh", **{"[group]:": ["carrier"]})]
    assert StationaryCounterparts(nodes, rows).opposite("o0") == "r0"
    assert nominate(nodes, rows).blockers


def test_smallest_unique_support_group_wins_over_broad_shared_binding():
    nodes, rows = graph()
    nodes["mount"].groups += ("large",)
    nodes["centre"].groups += ("large",)
    for i in range(20):
        nodes[f"extra{i}"] = node("support", (.6, 2 + i, .3), ("large",))
    rows.append(row("support", "flexbodies", mesh="large_mesh", **{"[group]:": ["large"]}))
    result = nominate(nodes, rows)
    assert {c.group for c in result.carriers} == {"carrier"}
    assert not result.blockers


def test_equal_unrelated_carriers_are_not_resolved_by_a_name_choice():
    nodes, rows = graph()
    nodes["mount"].groups += ("other",)
    nodes["other"] = node("other_support", (.3, 1, .3), ("other",))
    rows.append(row("other_support", "flexbodies", mesh="other_mesh", **{"[group]:": ["other"]}))
    assert nominate(nodes, rows).blockers


def test_broad_carrier_with_only_two_handed_nodes_uses_stationary_support_proofs():
    nodes, rows = graph()
    del nodes["centre"]
    rows = [r for r in rows if "centre" not in r.refs]
    nodes["mount2"] = node("support", (-.21, 1.01, .3), ("carrier",))
    for i in range(51):
        for side in (-1, 1):
            nodes[f"stable_{i}_{side}"] = node("support", (side * .4, 2 + i, .3), ("carrier",))
    result = nominate(nodes, rows)
    assert not result.blockers
    assert len(result.carriers[0].nodes) == 104
    assert result.carriers[0].moving == {"mount", "mount2"}


def test_large_asymmetric_group_does_not_flood_whole_chassis():
    nodes, rows = graph()
    for i in range(40):
        nodes[f"extra{i}"] = node("support", (.6, 2 + i, .3), ("carrier",))
    result = nominate(nodes, rows)
    assert not result.carriers and result.blockers


def test_complete_named_rail_includes_hidden_slider_before_mount_search():
    nodes, rows = graph()
    nodes["slider"] = node("actuator", (.4, .1, .3), ())
    rows.extend([row("actuator", "rails", ("r0", "r1"), name="rack", **{"links:": ["r0", "r1"]}),
                 row("actuator", "slidenodes", ("slider",), railName="rack", **{"id:": "slider"})])
    result = nominate(nodes, rows)
    assert "rack" in result.rails
    assert "slider" in result.moving


def test_unresolved_rail_references_prevent_partial_mechanism():
    nodes, rows = graph()
    rows.append(row("actuator", "rails", ("r0", "missing"), name="rack", **{"links:": ["r0", "missing"]}))
    assert nominate(nodes, rows).blockers


def shaft_graph():
    nodes, rows = graph()
    rows[1].effective["name"] = "shaft_break"
    rows.extend([
        row("shaft_part", "powertrain", type="shaft", name="device"),
        row("shaft_part", "props", ("r0", "mount", "centre"), mesh="shaft_mesh", func="rotation",
            **{"idRef:": "r0", "idX:": "mount", "idY:": "centre"}),
        row("shaft_part", "props", ("r0", "mount", "centre"), mesh="range_selector", func="gearModeIndex",
            **{"idRef:": "r0", "idX:": "mount", "idY:": "centre"}),
    ])
    documents = {"shaft_part": {"device": {"electricsName": "rotation", "breakTriggerBeam": "shaft_break"}}}
    return nodes, rows, documents


def shafts(nodes, rows, documents, moving=("r0", "mount")):
    return dependencies._shaft_consumers(rows, documents, set(moving), set(nodes), nodes,
                                         StationaryCounterparts(nodes, rows))


def test_shaft_channel_and_physical_break_beam_select_only_bound_rotating_visual():
    nodes, rows, documents = shaft_graph()
    assert shafts(nodes, rows, documents) == {"shaft_mesh"}


@pytest.mark.parametrize("defect", ["channel", "beam", "frame", "unresolved", "duplicate_channel"])
def test_unsupported_shaft_binding_does_not_infer_pose_from_owner_name(defect):
    nodes, rows, documents = shaft_graph()
    if defect == "channel":
        documents["shaft_part"]["device"]["electricsName"] = "different"
    elif defect == "beam":
        documents["shaft_part"]["device"]["breakTriggerBeam"] = "missing"
    elif defect == "frame":
        next(r for r in rows if r.effective.get("mesh") == "shaft_mesh").effective["idY:"] = "unknown"
    elif defect == "unresolved":
        documents["shaft_part"]["device"]["electricsName"] = "$unknown"
    else:
        rows.append(row("other", "powertrain", type="shaft", name="other_device",
                        electricsName="rotation", breakTriggerBeam="shaft_break"))
    assert not shafts(nodes, rows, documents)


def test_stationary_shaft_beam_does_not_pull_in_other_powertrain_branches():
    nodes, rows, documents = shaft_graph()
    assert not shafts(nodes, rows, documents, moving=("r1",))


def support_fixture():
    nodes = {"handed": node("frame", (.4, 0, 0), ("frame",)),
             "fixed_l": node("frame", (-1, 3, 0), ("frame",)),
             "fixed_r": node("frame", (1, 3, 0), ("frame",)),
             "net_mount": node("net", (1, 2.9, 0), ("net",))}
    rows = [row("frame", "flexbodies", mesh="frame_mesh", **{"[group]:": ["frame"]}),
            row("cargo", "flexbodies", mesh="cargo_mesh", **{"[group]:": ["frame"]}),
            row("net", "flexbodies", mesh="net_mesh", **{"[group]:": ["frame", "net"]})]
    triangles = {mesh: np.asarray([[np.asarray(at) + delta for delta in ((0., 0., .01), (.01, 0., 0.), (0., .01, 0.))]])
                 for mesh, at in {"frame_mesh": (.4, 0., 0.), "cargo_mesh": (1., 3., 0.),
                                  "net_mesh": (1., 2.9, 0.)}.items()}
    carriers = (dependencies.CarrierNomination("frame", frozenset(triangles),
                 frozenset({"handed", "fixed_l", "fixed_r"}), frozenset({"handed"})),)
    return SimpleNamespace(objects=dict.fromkeys(triangles)), nodes, rows, triangles, carriers


def filter_support(ctx, nodes, rows, triangles, carriers, **kwargs):
    with patch.object(core, "flexbody_row_source_matrix", return_value=np.eye(4)), \
            patch.object(core, "surface_triangles_for_resolved_placement",
                         side_effect=lambda _ctx, mesh, _placement: triangles[mesh]):
        return dependencies._filter_carrier_consumers(ctx, nodes, rows, carriers, **kwargs)


def test_shared_frame_group_does_not_drag_stationary_cargo_or_opposite_side_hardware():
    fixture_values = support_fixture()
    accepted, blockers = filter_support(*fixture_values)
    assert not blockers
    assert set().union(*(item.meshes for item in accepted)) == {"frame_mesh"}


def test_global_mirror_conflicting_with_a_separate_side_binding_is_rejected():
    fixture_values = support_fixture()
    _accepted, blockers = filter_support(*fixture_values, required_meshes={"net_mesh"})
    assert blockers


def test_missing_shared_consumer_geometry_does_not_count_as_unchanged_support():
    ctx, nodes, rows, triangles, carriers = support_fixture()
    del triangles["cargo_mesh"]
    _accepted, blockers = filter_support(ctx, nodes, rows, triangles, carriers)
    assert blockers


def test_overlapping_node_in_another_group_is_not_a_carrier_consumer():
    ctx, nodes, rows, triangles, carriers = support_fixture()
    nodes["handed"].groups += ("other_support",)
    nodes["other_fixed"] = node("other", (.4, 2, 0), ("other_support",))
    ctx.objects["other_mesh"] = None
    rows.append(row("other", "flexbodies", mesh="other_mesh", **{"[group]:": ["other_support"]}))
    triangles["other_mesh"] = np.concatenate([triangles["frame_mesh"], box((.39, 1.99, -.01), (.41, 2.01, .01))])
    accepted, blockers = filter_support(ctx, nodes, rows, triangles, carriers)
    assert not blockers
    assert set().union(*(item.meshes for item in accepted)) == {"frame_mesh"}


def test_shared_carrier_does_not_seed_every_other_flexbody_binding_group():
    nodes, rows = graph()
    rows.append(row("actuator", "hydros", ("r0", "r1"), inputSource="steering"))
    nodes["engine_node"] = node("engine", (.8, 4, .3), ("engine",))
    next(r for r in rows if r.section == "flexbodies").effective["[group]:"].append("engine")
    rows.append(row("engine", "flexbodies", mesh="engine_mesh", **{"[group]:": ["engine"]}))
    ctx = SimpleNamespace(part_body_index={}, preview_by_id={}, objects={"carrier_mesh": None, "engine_mesh": None})
    assembly = AssemblyEvidence(
        declarations_by_mesh={mesh: (AssemblyDeclaration(mesh, part, "flexbodies", 1, configs=frozenset({"trim"})),)
                              for mesh, part in (("root", "actuator"), ("carrier_mesh", "support"), ("engine_mesh", "engine"))},
        mechanical_steering_meshes=frozenset({"root"}),
        mechanical_steering_sources={"root": frozenset({"actuator"})},
    )
    triangles = {"carrier_mesh": box((.19, .99, .29), (.21, 1.01, .31)),
                 "engine_mesh": box((.79, 3.99, .29), (.81, 4.01, .31))}
    with patch.object(core, "selected_parts_for_config", return_value={"parts": {"actuator", "support", "engine"}}), \
            patch.object(core, "selected_node_positions_for_config", return_value={n: v.position for n, v in nodes.items()}), \
            patch.object(dependencies, "_read_graph", return_value=(nodes, rows, {}, Counter(actuator=1, support=1, engine=1), [])), \
            patch.object(core, "flexbody_row_source_matrix", return_value=np.eye(4)), \
            patch.object(core, "surface_triangles_for_resolved_placement", side_effect=lambda _ctx, mesh, _placement: triangles[mesh]):
        components = dependencies._source_components(ctx, assembly, ("trim",), 0.)
    assert components
    assert not any(component.blockers for component in components)
    assert set().union(*(component.carriers for component in components)) == {"carrier_mesh"}
    assert all("engine" not in component.groups for component in components)


def test_dependency_search_releases_completed_trim_graphs():
    configs = tuple(f"trim-{i}" for i in range(20))
    ctx, assembly, _, _ = fixture(configs=configs)
    live = WeakValueDictionary()
    reads = []

    def read_graph(_core, _ctx, config, _positions):
        point = node("actuator", (.4, 0, .3), ())
        live[config] = point
        reads.append(config)
        assert len(live) <= 6
        return {"a": point}, [row("actuator", "hydros", ("a",))], {}, Counter(actuator=1), []

    with patch.object(core, "selected_parts_for_config", side_effect=lambda _ctx, config: config), \
            patch.object(core, "selected_node_positions_for_config", return_value={}), \
            patch.object(dependencies, "_read_graph", side_effect=read_graph):
        result = dependencies._source_components(ctx, assembly, configs, 0.)
    assert reads == sorted(configs) == [component.config for component in result]
