"""2026-11-08: Trigger ownership keys follow the exact source reader's scope."""

import json
from pathlib import Path

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui.trigger_dependencies import owner_mesh_dependencies


def dependency_context():
    parts = {
        "road": {"slotType": "main", "slots": [["type", "default", "description"],
                                                      ["cab", "standard", "Cab"]]},
        "race": {"slotType": "main", "slots": [["type", "default", "description"],
                                                      ["cab", "sport", "Cab"]]},
        "standard": {
            "slotType": "cab",
            "nodes": [["id", "posX", "posY", "posZ"],
                      ["ref", .4, 0, 0, {"group": "cab_nodes"}],
                      ["nx", 1.4, 0, 0], ["ny", .4, 1, 0]],
            "flexbodies": [["mesh", "[group]:", "nonFlexMaterials"],
                           ["dash", ["cab_nodes"], []],
                           ["optional_panel", ["cab_nodes"], [], {"disableMeshBreaking": True, "disable": True}]],
            "props": [["func", "mesh", "idRef:", "idX:", "idY:"],
                      ["signal", "switch", "ref", "nx", "ny"],
                      ["signal", "optional_switch", "ref", "nx", "ny", {"disable": True}]],
        },
        "sport": {"slotType": "cab", "flexbodies": [["mesh", "[group]:"], ["race_dash", ["race_nodes"]]]},
        "unused": {"slotType": "unused", "flexbodies": [["mesh", "[group]:"], ["unreachable", ["cab_nodes"]]]},
    }
    texts = {"vehicles/test/source.jbeam": json.dumps(parts)}
    context = core.VehicleContext(
        source_zip=Path("unused.zip"), vehicle_id="test", vehicle_path="vehicles/test/",
        dae_paths=[], objects={}, preview_by_id={}, jbeam_texts=texts, node_positions={},
        project_dir=Path("."), part_body_index=core.build_part_body_index(texts),
        variants={name: core.VariantInfo(name, name + ".pc", None, name) for name in ("road", "race")},
    )
    for name in context.variants:
        context.pc_cache[name + ".pc"] = {"mainPartName": name, "parts": {}}
    return context


def test_dependencies_include_skipped_and_disabled_source_rows_not_other_parts():
    context = dependency_context()
    selected = core.selected_parts_for_config(context, "road")
    dependencies = owner_mesh_dependencies(context, selected)
    assert dependencies == frozenset({"dash", "optional_panel", "switch", "optional_switch"})
    assert isinstance(dependencies, frozenset)
    modes = {"dash": core.MODE_MIRROR, "optional_panel": core.MODE_SKIP, "unreachable": core.MODE_TRANSLATE}
    before = frozenset((mesh, mode) for mesh, mode in modes.items() if mesh in dependencies)
    modes["optional_panel"] = core.MODE_TRANSLATE
    after = frozenset((mesh, mode) for mesh, mode in modes.items() if mesh in dependencies)
    assert before != after
    positions = core.selected_node_positions_for_config(context, "road")
    expected = core.trigger_owners_for_config(context, selected, modes, {}, core.HAND_RHD, positions)
    actual = core.trigger_owners_for_config(context, selected,
                                           {mesh: mode for mesh, mode in modes.items() if mesh in dependencies},
                                           {}, core.HAND_RHD, positions)
    assert actual == expected


def test_dependencies_follow_the_selected_source_config():
    context = dependency_context()
    road = owner_mesh_dependencies(context, core.selected_parts_for_config(context, "road"))
    race = owner_mesh_dependencies(context, core.selected_parts_for_config(context, "race"))
    assert "dash" in road and "race_dash" not in road
    assert race == frozenset({"race_dash"})


def test_dependencies_use_same_positional_readers_as_owner_computation(monkeypatch):
    body = json.dumps({"props": [["mesh", "func"], ["header_mesh", "owner_prop"]],
                       "flexbodies": [["name", "mesh"], ["owner_flex", "header_flex"]]})
    monkeypatch.setattr(core, "part_body_for_context", lambda *_args: (body, "source.jbeam"))
    # 2026-11-08: Keep the cache key faithful to the existing owner readers,
    # including reordered headers; changing their interpretation is separate.
    assert owner_mesh_dependencies(object(), {"parts": ["part"]}) == frozenset(
        {"func", "name", "owner_prop", "owner_flex"})


def test_missing_parts_are_ignored_but_reader_failures_reach_the_safe_fallback(monkeypatch):
    monkeypatch.setattr(core, "part_body_for_context", lambda *_args: None)
    assert owner_mesh_dependencies(object(), {"parts": ["missing"]}) == frozenset()

    def fail(*_args):
        raise ValueError("invalid source table")

    monkeypatch.setattr(core, "part_body_for_context", fail)
    with pytest.raises(ValueError, match="invalid source table"):
        owner_mesh_dependencies(object(), {"parts": ["broken"]})
