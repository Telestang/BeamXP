from __future__ import annotations

import json
from types import SimpleNamespace

from beamxp import hand_drive_core as core
from beamxp.component_meshes import component_mesh_index, rewrite_component_meshes
from beamxp.core import sjson


def fixture():
    documents = {
        "cab": {"slotType": "cab", "components": {"cab": {"suspension": {"frameMesh": "frame_s"}}, "unrelated": "frame_s"}},
        "cab_large": {"slotType": "cab", "components": {"cab": {"suspension": {"frameMesh": "frame_l"}}}},
        "suspension": {"slotType": "suspension", "flexbodies": [
            ["mesh", "[group]:"], ["$=$components.cab.suspension.frameMesh", ["frame"]]]},
    }
    bodies = {part: json.dumps({part: body})[1:-1] for part, body in documents.items()}
    context = SimpleNamespace(part_mesh_names_cache={}, jbeam_texts={},
                              part_body_index={part: (body, part+".jbeam") for part, body in bodies.items()})
    return context, bodies


def test_mesh_roles_follow_component_definitions_across_parts():
    context, _ = fixture()
    assert "frame_s" in core.part_mesh_names_for_context(context, "cab")
    assert "frame_l" in core.part_mesh_names_for_context(context, "cab_large")
    assert {"frame_s", "frame_l"} <= core.part_mesh_names_for_context(context, "suspension")


def test_definition_is_renamed_without_baking_or_changing_other_component_values(tmp_path):
    context, bodies = fixture()
    transformed = {}
    for part, body in bodies.items():
        transformed[part] = rewrite_component_meshes(context, part, body, {"frame_s": "frame_s_xp_rhd"})
    cab = sjson.decode("{"+transformed["cab"]+"}")["cab"]
    assert cab["components"]["cab"]["suspension"]["frameMesh"] == "frame_s_xp_rhd"
    assert cab["components"]["unrelated"] == "frame_s"
    assert transformed["cab_large"] == bodies["cab_large"]
    assert transformed["suspension"] == bodies["suspension"]
    # 2026-10-25: The expression remains live when the player changes cabs;
    # DAE filtering must retain a mesh named only in another part's component.
    for part, body in transformed.items():
        (tmp_path/(part+".jbeam")).write_text("{"+body+"}", encoding="utf-8")
    wanted = core.generate_daes.__globals__["meshes_the_generated_jbeam_asks_for"](tmp_path)
    assert "frame_s_xp_rhd" in wanted
    expression = "$=$components.cab.suspension.frameMesh"
    assert core.evaluate_jbeam_expression(expression, {"$components.cab.suspension.frameMesh": "frame_s_xp_rhd"}) == "frame_s_xp_rhd"
    assert core.evaluate_jbeam_expression(expression, {"$components.cab.suspension.frameMesh": "frame_l"}) == "frame_l"


def test_arbitrary_component_strings_are_not_classified_as_meshes():
    names, owners = component_mesh_index({"part": '"part":{"components":{"label":"mesh_looking_name"}}'})
    assert names == {"part": set()}
    assert not owners["part"]


def test_missing_or_dynamic_component_definition_is_not_guessed():
    context, bodies = fixture()
    bodies["cab"] = bodies["cab"].replace('"frame_s"', '"$dynamic"')
    names, _ = component_mesh_index(bodies)
    assert "$dynamic" not in names["suspension"]
    assert names["cab"] == set()


def test_source_copy_is_verified_before_reusing_component_index():
    context, bodies = fixture()
    assert "frame_s" in core.part_mesh_names_for_context(context, "suspension")
    changed = bodies["cab"].replace('"frame_s"', '"new_frame"')
    private = SimpleNamespace(part_mesh_names_cache={}, jbeam_texts={}, _component_mesh_source=context,
                              part_body_index={**context.part_body_index, "cab": (changed, "cab.jbeam")})
    assert "new_frame" in core.part_mesh_names_for_context(private, "suspension")
    assert "frame_s" not in core.part_mesh_names_for_context(private, "suspension")
    assert "new_frame" not in core.part_mesh_names_for_context(context, "suspension")
