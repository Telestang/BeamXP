"""2026-12-01: Reuse source mesh and slot data when preparing a conversion."""

from unittest.mock import Mock

from beamxp import hand_drive_core as core


def test_node_map_shared_by_planning_and_relocation_tracks_order_and_coordinates(monkeypatch):
    from test_jbeam_structures import context_for

    from beamxp.build_preparation import prepared_node_mirror_map

    context, _ = context_for({})
    context.node_positions = {"a": (1, 0, 0), "b": (-1, 0, 0), "c": (-1, 0, 0)}
    compute = Mock(wraps=core.build_node_mirror_map)
    monkeypatch.setattr(core, "build_node_mirror_map", compute)
    first = prepared_node_mirror_map(core, context)
    first.clear()
    expected = {"a": "b", "b": "a", "c": "a"}
    assert prepared_node_mirror_map(core, context) == expected
    rewrite = core.write_generated_jbeam_and_configs.__globals__["_relocation_rewrite_context"]
    assert rewrite(context)["node_mirror_map"] == expected
    assert compute.call_count == 1
    context.node_positions = dict(reversed(list(context.node_positions.items())))
    assert prepared_node_mirror_map(core, context)["a"] == "c"
    context.node_positions["a"] = (2, 0, 0)
    assert "a" not in prepared_node_mirror_map(core, context)
    assert compute.call_count == 3


def test_trim_selection_reuses_slot_types_and_observes_replaced_part_bodies(monkeypatch):
    import json
    from types import SimpleNamespace

    from test_jbeam_structures import context_for

    ctx, _ = context_for({})
    prefix = "vehicles/synthetic/"
    ctx.part_body_index = {
        name: (json.dumps({name: data}), prefix + name + ".jbeam") for name, data in {
            "root": {"slotType": "main", "slots": [["type", "default", "description"], ["mount", "plain", ""]]},
            "plain": {"slotType": "mount"},
            "option": {"slotType": ["alternate", "mount"]},
        }.items()}
    pc = {"parts": {"mount": "option"}}
    ctx.variants = {name: SimpleNamespace(pc_path=name) for name in ("first", "second", "modified")}
    ctx.pc_cache = dict.fromkeys(ctx.variants, pc)
    expected = core.resolve_selected_parts(pc, {}, vehicle_id="synthetic", part_body_index=ctx.part_body_index)
    extract = Mock(wraps=core.transform_helpers.extract_part_slot_types)
    monkeypatch.setattr(core.transform_helpers, "extract_part_slot_types", extract)
    assert core.selected_parts_for_config(ctx, "first") == expected
    extract.reset_mock()
    assert core.selected_parts_for_config(ctx, "second") == expected
    extract.assert_not_called()
    ctx.part_body_index["option"] = '{"option":{"slotType":"unsupported"}}', prefix + "option.jbeam"
    assert core.selected_parts_for_config(ctx, "modified")["parts"] == {"root", "plain"}
    extract.assert_called_once()
