"""2026-11-05: Production assembly closure must remain bounded and scoped."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.recommendation_assemblies import (
    AssemblyDeclaration,
    AssemblyEvidence,
    _assembly_edges,
    assembly_evidence,
    dedicated_control_groups,
    preserve_supported_pedal_placement,
    refine_assembly_recommendations,
    refine_mechanical_steering,
)
from tests.cabin_fixtures import mesh_context


def body(meshes=(), props=(), nodes=(), **sections):
    data = {"slotType": "fixture"}
    if nodes:
        data["nodes"] = [["id", "posX", "posY", "posZ", "group"],
                         *[[node, 0, 0, 0, group] for node, group in nodes]]
    if meshes:
        data["flexbodies"] = [["mesh", "[group]:"], *[[mesh, [group]] for mesh, group in meshes]]
    if props:
        data["props"] = [["func", "mesh", "idRef:", "idX:", "idY:"],
                         *[[func, mesh, *frame] for func, mesh, frame in props]]
    data.update(sections)
    return json.dumps(data)


def context(parts, meshes):
    return mesh_context({mesh: (.4, 0, .6) for mesh in meshes}, parts=parts)


def recommendation(mesh, mode="mirror", offset=None):
    row = {"kind": "single", "object_id": mesh, "source_id": "", "mode": mode,
           "reason": "initial semantic seed", "confidence": "med"}
    if offset is not None:
        row["offset"] = offset
    return row


def refined(ctx, initial, configs=()):
    rows = [dict(row) for row in initial]
    refine_assembly_recommendations(ctx, ctx.objects, configs, rows)
    return {row["object_id"]: row for row in rows}


def selected(*parts, parents=None):
    return {"parts": set(parts), "part_instances": [
        {"instance_id": str(index), "part_id": part,
         "parent_instance_id": (parents or {}).get(index), "inherited_options": ()}
        for index, part in enumerate(parts)
    ]}


def nodes(group="mount", count=4):
    return tuple((f"n{i}", group) for i in range(count))


def test_complete_owned_support_adopts_passive_companion_with_full_vector():
    ctx = context({"part": body((('reflector', 'mount'), ('shell', 'mount')), nodes=nodes())},
                  ("reflector", "shell"))
    seed = recommendation("reflector")
    seed.update(offset=.02, offsetY=-.12, offsetZ=.03)
    result = refined(ctx, [seed])
    assert result["shell"]["mode"] == core.MODE_MIRROR
    assert (result["shell"]["offset"], result["shell"]["offsetY"], result["shell"]["offsetZ"]) == (.02, -.12, .03)
    assert result["shell"]["evidence"]["seeds"] == ["reflector"]


def test_broad_support_does_not_adopt_whole_body():
    ctx = context({"part": body((('control', 'body'), ('shell', 'body')), nodes=nodes('body', 40))},
                  ("control", "shell"))
    assert set(refined(ctx, [recommendation("control")])) == {"control"}


def test_support_owned_by_parent_is_not_an_assembly():
    ctx = context({"parent": body(nodes=nodes()),
                   "panel": body((('control', 'mount'), ('lining', 'mount')))}, ("control", "lining"))
    assert set(refined(ctx, [recommendation("control")])) == {"control"}


def test_shared_prop_frame_does_not_copy_pedal_offset_to_instrument():
    frame = ("n0", "n1", "n2")
    ctx = context({"part": body(props=(("brake", "pedal", frame), ("wheelspeed", "needle", frame)),
                                 nodes=nodes("body", 20))}, ("pedal", "needle"))
    result = refined(ctx, [recommendation("pedal", "translate", .9)])
    assert set(result) == {"pedal"}
    assert not dedicated_control_groups(assembly_evidence(ctx), ctx.objects)


def test_combined_conflicting_seeds_do_not_assign_passive_part():
    ctx = context({"part": body(tuple((mesh, "mount") for mesh in ("a", "b", "passive")), nodes=nodes())},
                  ("a", "b", "passive"))
    for conflict in (recommendation("b", "translate", .8), recommendation("b", "skip")):
        result = refined(ctx, [recommendation("a"), conflict])
        assert set(result) == {"a", "b"}


def test_conflicting_move_offsets_do_not_assign_passive_part():
    ctx = context({"part": body(tuple((mesh, "mount") for mesh in ("a", "b", "passive")), nodes=nodes())},
                  ("a", "b", "passive"))
    assert set(refined(ctx, [recommendation("a", "translate", .6), recommendation("b", "translate", .7)])) == {"a", "b"}


def test_competing_roles_do_not_flow_between_driver_and_console_controls():
    frame = ("n0", "n1", "n2")
    ctx = context({"part": body((('housing', 'mount'),),
                                 props=(("steering", "wheel", frame), ("parkingbrake", "lever", frame)),
                                 nodes=nodes())}, ("housing", "wheel", "lever"))
    # 2026-11-05: A passive support does not erase incompatible semantic seeds
    # in a component; both seed poses must be considered together.
    result = refined(ctx, [recommendation("wheel", "translate", .8), recommendation("lever")])
    assert "housing" not in result


def test_repeated_owner_is_not_treated_as_one_rigid_instance():
    ctx = context({"part": body((('a', 'mount'), ('b', 'mount')), nodes=nodes())}, ("a", "b"))
    with patch.object(core, "selected_parts_for_config", return_value=selected("part", "part")):
        result = refined(ctx, [recommendation("a")], ("trim",))
    assert set(result) == {"a"}
    assert all(d.repeated_owner for d in assembly_evidence(ctx, ("trim",)).declarations_by_mesh["b"])


def test_every_configuration_needs_support_before_global_adoption():
    ctx = context({"complete": body((('a', 'mount'), ('b', 'mount')), nodes=nodes()),
                   "independent": body((('b', 'other'),), nodes=nodes("other"))}, ("a", "b"))
    scopes = {"one": selected("complete"), "two": selected("independent")}
    with patch.object(core, "selected_parts_for_config", side_effect=lambda _ctx, cfg: scopes[cfg]):
        result = refined(ctx, [recommendation("a")], tuple(scopes))
    assert set(result) == {"a"}


def test_final_node_declaration_owns_support_after_child_override():
    ctx = context({"parent": body((('a', 'mount'), ('b', 'mount')), nodes=nodes()),
                   "child": body(nodes=nodes())}, ("a", "b"))
    with patch.object(core, "selected_parts_for_config", return_value=selected("parent", "child", parents={1: "0"})):
        evidence = assembly_evidence(ctx, ("trim",))
        result = refined(ctx, [recommendation("a")], ("trim",))
    assert not evidence.declarations_by_mesh["a"][0].owned_nodes
    assert evidence.parents_by_config[("trim", "child")] == frozenset({"parent"})
    assert set(result) == {"a"}


def test_stationary_parent_plus_complete_owned_support_can_adopt():
    ctx = context({"parent": body(nodes=(("p0", "combined"),)),
                   "child": body((('box', 'combined'), ('button', 'combined')), nodes=nodes("combined"))},
                  ("box", "button"))
    result = refined(ctx, [recommendation("box")])
    assert result["button"]["mode"] == core.MODE_MIRROR


def test_moving_parent_prevents_mixed_support_adoption():
    ctx = context({"parent": body((('parent_mesh', 'combined'),), nodes=(("p0", "combined"),)),
                   "child": body((('box', 'combined'), ('button', 'combined')), nodes=nodes("combined"))},
                  ("parent_mesh", "box", "button"))
    result = refined(ctx, [recommendation("box"), recommendation("parent_mesh", "translate", .8)])
    assert "button" not in result


def test_fitted_support_groups_keep_trim_specific_parent_motion_extra_rows_and_invalid_mounts():
    configs = frozenset(("road", "road_copy", "sport", "moving", "invalid"))
    owned = frozenset(("a", "b", "c"))
    inherited = frozenset(("parent_node",))

    def declaration(mesh, scope, *, part="controls", unresolved=False):
        nodes = owned | inherited if part == "controls" else inherited
        return (AssemblyDeclaration(mesh, part, "flexbodies", 0, nodes=nodes,
                                    owned_nodes=owned if part == "controls" else inherited,
                                    configs=frozenset(scope), unresolved=unresolved),)

    facts = {"housing": declaration("housing", configs), "knob": declaration("knob", configs),
             "switch": declaration("switch", ("sport",)), "unresolved": declaration("unresolved", ("invalid",), unresolved=True),
             "parent": declaration("parent", ("moving",), part="bracket")}
    evidence = AssemblyEvidence(declarations_by_mesh=facts)
    key = ("owned_support_with_stationary_parent", "controls")
    assert _assembly_edges(evidence, facts, {"parent": recommendation("parent")}) == {
        ("housing", "knob", *key): {"road", "road_copy", "sport"},
        ("housing", "switch", *key): {"sport"}, ("knob", "switch", *key): {"sport"},
    }


def test_dedicated_steering_mount_overrides_heuristic_reflection():
    frame = ("n0", "n1", "n2")
    ctx = context({"dashboard": body((('lock', 'column'),), nodes=nodes('column', 3),
                                      props=(("custom_retarder", "retarder", frame),)),
                   "wheel_part": body(props=(("steering", "wheel", frame),))},
                  ("lock", "retarder", "wheel"))
    result = refined(ctx, [recommendation("wheel", "translate"), recommendation("lock", "mirror", .1)])
    assert result["lock"]["mode"] == core.MODE_TRANSLATE
    assert result["retarder"]["mode"] == core.MODE_TRANSLATE
    assert "offset" not in result["lock"]


def test_symmetric_skip_is_preserved_on_a_dedicated_mount():
    frame = ("n0", "n1", "n2")
    ctx = context({"part": body((('support', 'column'),), nodes=nodes('column', 3),
                                 props=(("steering", "wheel", frame),))}, ("support", "wheel"))
    result = refined(ctx, [recommendation("wheel", "translate"), recommendation("support", "skip")])
    assert result["support"]["mode"] == core.MODE_SKIP


def test_dedicated_pedalbox_includes_passive_children_but_not_unrelated_frame_user():
    frame = ("n0", "n1", "n2")
    ctx = context({"base": body((('base_mesh', 'mount'),), nodes=nodes(),
                                 props=(("brake", "brake", frame), ("throttle", "throttle", frame))),
                   "pad": body(props=(("dummy", "pad_mesh", frame),)),
                   "unrelated": body(props=(("dummy", "remote", frame),))},
                  ("base_mesh", "brake", "throttle", "pad_mesh", "remote"))
    with patch.object(core, "selected_parts_for_config", return_value=selected("base", "pad", "unrelated", parents={1: "0"})):
        result = refined(ctx, [recommendation("brake", "translate", .65), recommendation("throttle", "translate", .65)], ("trim",))
    assert result["base_mesh"]["offset"] == .65
    assert result["pad_mesh"]["offset"] == .65
    assert "remote" not in result


def test_remote_axle_controller_suppresses_driver_slot_false_positive():
    ctx = context({"remote": body((('actuator', 'mount'),), nodes=nodes(),
                                   controller=[["fileName"], ["steering/rearWheelSteering", {"rearSteeringOutputElectricsName": "auxSteer"}]]),
                   "driver": body(props=(("steering", "wheel", ("n0", "n1", "n2")),))},
                  ("actuator", "wheel"))
    result = refined(ctx, [recommendation("actuator", "translate"), recommendation("wheel", "translate")])
    assert "actuator" not in result
    assert "wheel" in result


def test_source_driver_actions_identify_passive_panel_but_not_whole_dashboard():
    triggers = [["id"], ["start"]]
    links = [["triggerId:triggers2", "inputAction"], ["start", "common:activateStarterMotor"]]
    ctx = context({"dashboard": body((('dash', 'mount'),), nodes=nodes(), triggers2=triggers, triggerEventLinks2=links),
                   "panel": body((('switches', 'mount'), ('bezel', 'mount')), triggers2=triggers, triggerEventLinks2=links)},
                  ("dash", "switches", "bezel"))
    evidence = assembly_evidence(ctx)
    assert len(evidence.control_panels) == 1
    assert evidence.control_panels[0].meshes == frozenset({"switches", "bezel"})
    assert evidence.control_panels[0].part == "panel"


def test_source_read_is_cached_and_empty_context_is_safe():
    ctx = context({"part": body((('a', 'mount'),), nodes=nodes())}, ("a",))
    evidence = assembly_evidence(ctx)
    with patch.object(core, "part_named_array_for_context", side_effect=AssertionError("read again")):
        assert assembly_evidence(ctx) is evidence
    assert not assembly_evidence(SimpleNamespace()).declarations_by_mesh


def test_identity_placement_is_safe_but_real_placement_is_recorded():
    data = {"slotType": "part", "nodes": [["id", "group"], ["a", "g"], ["b", "g"], ["c", "g"]],
            "flexbodies": [["mesh", "[group]:"],
                           ["identity", ["g"], {"pos": {"x": 0, "y": 0, "z": 0}, "scale": {"x": 1, "y": 1, "z": 1}}],
                           ["moved", ["g"], {"pos": {"x": .2}}]]}
    ctx = context({"part": json.dumps(data)}, ("identity", "moved"))
    evidence = assembly_evidence(ctx)
    assert not evidence.declarations_by_mesh["identity"][0].placed
    assert evidence.declarations_by_mesh["moved"][0].placed


def test_dedicated_column_does_not_override_a_conflicting_control_role():
    frame = ("n0", "n1", "n2")
    ctx = context({"part": body((('housing', 'mount'),), nodes=nodes(count=3),
                                 props=(("steering", "wheel", frame), ("parkingbrake", "lever", frame)))},
                  ("housing", "wheel", "lever"))
    result = refined(ctx, [recommendation("wheel", "translate")])
    assert "lever" not in result


def test_structural_variable_cache_preserves_configuration_specific_groups():
    ctx = context({"part": body((('mesh', '$mount'),), nodes=(("a", "one"), ("b", "two")))}, ("mesh",))
    scopes = {}
    for name in ("one", "two"):
        scopes[name] = {**selected("part"), "part_variables": {"part": {"$mount": name}}}
    with patch.object(core, "selected_parts_for_config", side_effect=lambda _ctx, cfg: scopes[cfg]):
        evidence = assembly_evidence(ctx, tuple(scopes))
    declarations = evidence.declarations_by_mesh["mesh"]
    assert {(d.groups, d.nodes, d.configs) for d in declarations} == {
        (("one",), frozenset({"a"}), frozenset({"one"})),
        (("two",), frozenset({"b"}), frozenset({"two"})),
    }


def test_hydraulic_steering_role_reaches_bounded_group_consumer_only():
    hydraulic = [["id1:", "id2:", "inputSource"], ["n0", "n1", "steering_input"]]
    ctx = context({"main": body((('box', 'mount'),), nodes=nodes(), hydros=hydraulic),
                   "linked": body((('pickup', 'mount'), ('link', 'linked')),
                                  nodes=(("l0", "linked"), ("l1", "linked"), ("l2", "linked"))),
                   "body": body((('body_shell', 'mount'),), nodes=tuple((f"b{i}", "body") for i in range(65))),
                   "unrelated": body((('other', 'independent'),), nodes=(("u", "independent"),))},
                  ("box", "pickup", "link", "body_shell", "other"))
    evidence = assembly_evidence(ctx)
    assert evidence.mechanical_steering_meshes == frozenset({"box", "pickup", "link"})
    assert evidence.mechanical_steering_sources["link"] == frozenset({"main"})


def test_nonsteering_hydraulics_do_not_seed_mechanical_handedness():
    hydraulic = [["id1:", "id2:", "inputSource"], ["n0", "n1", "tilt_control"]]
    ctx = context({"part": body((('tilt', 'mount'),), nodes=nodes(), hydros=hydraulic)}, ("tilt",))
    assert not assembly_evidence(ctx).mechanical_steering_meshes


def test_default_hydro_input_is_steering_and_missing_references_are_rejected():
    for endpoint, expected in (("n1", {"rack"}), ("missing", set())):
        ctx = context({"part": body((('rack', 'mount'),), nodes=nodes(),
                                     hydros=[["id1:", "id2:"], ["n0", endpoint]])}, ("rack",))
        assert assembly_evidence(ctx).mechanical_steering_meshes == expected


def test_torsion_hydro_uses_game_steering_default_but_respects_explicit_channel():
    for options, endpoint, expected in (({}, "n3", {"rack"}), ({}, "missing", set()),
                                         ({"inputSource": "cabin_tilt"}, "n3", set())):
        ctx = context({"part": body((('rack', 'mount'),), nodes=nodes(),
                                     torsionHydros=[["id1:", "id2:", "id3:", "id4:"],
                                                    ["n0", "n1", "n2", endpoint, options]])}, ("rack",))
        assert assembly_evidence(ctx).mechanical_steering_meshes == expected


def test_mechanical_role_requires_all_configurations_of_a_shared_mesh():
    ctx = context({"mechanism": body((('part_mesh', 'mount'),), nodes=nodes(),
                                      hydros=[["id1:", "id2:"], ["n0", "n1"]]),
                   "ordinary": body((('part_mesh', 'mount'),), nodes=nodes())}, ("part_mesh",))
    scopes = {"one": selected("mechanism"), "two": selected("ordinary")}
    with patch.object(core, "selected_parts_for_config", side_effect=lambda _ctx, cfg: scopes[cfg]):
        evidence = assembly_evidence(ctx, tuple(scopes))
    assert not evidence.mechanical_steering_meshes


def test_mesh_used_by_two_different_owners_cannot_inherit_one_instances_pose():
    ctx = context({"assembly": body((('host', 'mount'), ('shared', 'mount')), nodes=nodes()),
                   "second": body((('shared', 'elsewhere'),), nodes=(("other", "elsewhere"),))},
                  ("host", "shared"))
    assert set(refined(ctx, [recommendation("host")])) == {"host"}


def test_shared_prop_art_does_not_move_with_one_dedicated_mount():
    frame = ("n0", "n1", "n2")
    ctx = context({"column": body((('housing', 'mount'),), nodes=nodes(count=3),
                                   props=(("steering", "wheel", frame), ("dummy", "shared", frame))),
                   "body": body(nodes=(("a", "body"), ("b", "body"), ("c", "body")),
                                 props=(("dummy", "shared", ("a", "b", "c")),))},
                  ("housing", "wheel", "shared"))
    result = refined(ctx, [recommendation("wheel", "translate")])
    assert result["housing"]["mode"] == core.MODE_TRANSLATE
    assert "shared" not in result


def test_dotted_component_variables_do_not_share_disabled_row_cache_between_trims():
    ctx = context({"part": body(nodes=nodes(), flexbodies=[
        ["mesh", "[group]:"],
        ["manual", ["mount"], {"disable": '$=$components.shifterType ~= "manual"'}],
        ["automatic", ["mount"], {"disable": '$=$components.shifterType ~= "automatic"'}],
    ])}, ("manual", "automatic"))
    scopes = {name: {**selected("part"), "part_variables": {"part": {"$components.shifterType": name}}}
              for name in ("manual", "automatic")}
    with patch.object(core, "selected_parts_for_config", side_effect=lambda _ctx, cfg: scopes[cfg]):
        evidence = assembly_evidence(ctx, tuple(scopes))
    assert evidence.configs("manual") == frozenset({"manual"})
    assert evidence.configs("automatic") == frozenset({"automatic"})


def mechanical_context(centers):
    centers = {**centers, "wheel": (.4, 0, 1.2), "brake": (.4, -.2, .7), "throttle": (.3, -.2, .7)}
    parts = {"actuator": body(tuple((mesh, "mount") for mesh in centers if mesh not in {"wheel", "brake", "throttle"}),
                              nodes=nodes(), hydros=[["id1:", "id2:"], ["n0", "n1"]]),
             "cabin": body(nodes=(("a", "body"), ("b", "body"), ("c", "body")),
                           props=(("steering", "wheel", ("a", "b", "c")),
                                  ("brake", "brake", ("a", "b", "c")),
                                  ("throttle", "throttle", ("a", "b", "c"))))}
    ctx = mesh_context(centers, parts=parts)
    faces = np.asarray([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
                        (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
                        (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    ctx._recommendation_geometry = {}
    for mesh in centers:
        points = np.asarray(ctx.preview_by_id[mesh]["sample_points"])
        ctx._recommendation_geometry[mesh] = {"points": points, "triangles": points[faces]}
    return ctx


def test_source_actuator_below_pedals_reflects_without_moving_upper_column():
    ctx = mechanical_context({"lower": (.3, -.9, .3), "upper": (.4, -.1, .9)})
    rows = [recommendation("lower", "translate", .8), recommendation("upper", "translate", .8)]
    refine_mechanical_steering(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", 0)
    result = {row["object_id"]: row for row in rows}
    assert result["lower"]["mode"] == core.MODE_MIRROR
    assert "offset" not in result["lower"]
    assert result["upper"]["mode"] == core.MODE_TRANSLATE


def test_bilateral_complete_mechanism_is_symmetric_even_with_separate_meshes():
    ctx = mechanical_context({"left": (.4, -.9, .3), "right": (-.4, -.9, .3)})
    rows = []
    refine_mechanical_steering(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", 0)
    assert rows == []


def test_mechanical_refinement_preserves_both_halves_of_existing_pair():
    ctx = mechanical_context({"left": (.3, -.9, .3), "right": (-.5, -.9, .3)})
    for kind in ("pair", "equivalent"):
        paired = {"kind": kind, "object_id": "left", "source_id": "right", "mode": core.MODE_MIRROR_STRUCTURAL}
        rows = [dict(paired)]
        refine_mechanical_steering(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", 0)
        assert rows == [paired]


def test_complete_symmetric_rack_does_not_keep_an_incorrect_move():
    ctx = mechanical_context({"rack": (0, -.9, .3)})
    rows = [recommendation("rack", "translate", .8)]
    refine_mechanical_steering(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", 0)
    assert rows[0]["mode"] == core.MODE_SKIP


def test_dedicated_pedalbox_preserves_station_position_without_changing_free_pedals():
    frame = ("n0", "n1", "n2")
    ctx = context({"pedalbox": body((('base', 'mount'),), nodes=nodes(),
                                     props=(("brake", "brake", frame), ("throttle", "throttle", frame))),
                   "body": body(nodes=tuple((f"b{i}", "body") for i in range(20)),
                                 props=(("brake", "free_brake", ("b0", "b1", "b2")),
                                        ("throttle", "free_throttle", ("b0", "b1", "b2"))))},
                  ("base", "brake", "throttle", "free_brake", "free_throttle"))
    rows = [recommendation(mesh, "translate", .6) for mesh in ctx.objects]
    preserve_supported_pedal_placement(rows, assembly_evidence(ctx), ctx.objects, .8)
    offsets = {row["object_id"]: row["offset"] for row in rows}
    assert offsets == {"base": .8, "brake": .8, "throttle": .8, "free_brake": .6, "free_throttle": .6}


def attachment_context(connected=4, mirrored=False, support_count=6):
    ctx = mechanical_context({"lower": (.3, -.9, .3), "knuckle_L": (.4, -.9, .3),
                              "knuckle_R": (-.4 if mirrored else -.48, -.9, .3)})
    ctx.part_body_index["actuator"] = (body((("lower", "mount"),), nodes=nodes(),
                                            hydros=[["id1:", "id2:"], ["n0", "n1"]],
                                            beams=[["id1:", "id2:"], *[["n0", f"l{i}"] for i in range(connected)]]), "fixture.jbeam")
    ctx.part_body_index["axle"] = (body((("knuckle_L", "left"), ("knuckle_R", "right")),
                                        nodes=tuple((f"{side}{i}", group) for side, group in (("l", "left"), ("r", "right"))
                                                    for i in range(support_count))), "fixture.jbeam")
    return ctx


def test_majority_node_steering_attachment_pairs_asymmetric_opposite_supports():
    ctx = attachment_context()
    rows = []
    refine_mechanical_steering(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", 0)
    pair = next(row for row in rows if row.get("kind") == "pair")
    assert {pair["object_id"], pair["source_id"]} == {"knuckle_L", "knuckle_R"}
    assert pair["mode"] == core.MODE_MIRROR_STRUCTURAL
    assert pair["equivalent"] is False


def test_one_steering_mount_anchor_does_not_acquire_an_adjacent_assembly():
    ctx = attachment_context(connected=1)
    rows = []
    refine_mechanical_steering(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", 0)
    assert not any(row.get("kind") == "pair" for row in rows)


def test_symmetric_opposite_supports_do_not_need_a_mesh_swap():
    ctx = attachment_context(mirrored=True)
    rows = []
    refine_mechanical_steering(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", 0)
    assert not any(row.get("kind") == "pair" for row in rows)


def test_broad_connected_suspension_is_not_treated_as_compact_steering_support():
    ctx = attachment_context(connected=20, support_count=20)
    rows = []
    refine_mechanical_steering(ctx, ctx.objects, rows, assembly_evidence(ctx), "wheel", 0)
    assert not any(row.get("kind") == "pair" for row in rows)
