"""2026-11-05: Reused source rows preserve fitted ownership and variable scope."""
import copy
from unittest.mock import patch

from beamxp.hand_drive_ui import recommendation_assemblies as assembly
from tests.test_recommendation_assemblies import body, context, nodes, selected


def test_shared_source_cache_matches_uncached_fitted_evidence_without_reparsing():
    parts = {"owner": body((("panel", "mount"),), nodes=nodes())}
    first = context(parts, ("panel",))
    second = context(parts, ("panel",))
    uncached = context(parts, ("panel",))
    first._recommendation_assembly_inputs = {}
    second._recommendation_assembly_inputs = first._recommendation_assembly_inputs
    source = selected("owner")
    with patch.object(assembly.core, "selected_parts_for_config", return_value=source):
        expected = assembly.assembly_evidence(uncached, ("base",))
        initial = assembly.assembly_evidence(first, ("base",))
        with patch.object(assembly, "_part_tables", side_effect=AssertionError("source tables reparsed")), \
             patch.object(assembly, "_instance_tables", side_effect=AssertionError("scoped rows re-resolved")):
            reused = assembly.assembly_evidence(second, ("base",))
    assert expected == initial == reused


def test_shared_cache_does_not_reuse_another_component_value_or_parent():
    parts = {"owner": body((("panel", "mount"),), nodes=nodes()), "parent": body(nodes=(("extra", "frame"),))}
    parts["owner"] = parts["owner"].replace('["panel", ["mount"]]', '["panel", ["mount"], {"disable": "$=$components.enabled ~= true"}]')
    old = context(parts, ("panel",))
    current = context(parts, ("panel",))
    clean = context(parts, ("panel",))
    old._recommendation_assembly_inputs = {}
    current._recommendation_assembly_inputs = old._recommendation_assembly_inputs
    initial = selected("owner")
    initial["part_instance_variables"] = {"0": {"$components.enabled": False}}
    changed = selected("parent", "owner", parents={1: "0"})
    changed["part_instance_variables"] = {"1": {"$components.enabled": True}}
    original = copy.deepcopy(changed)
    with patch.object(assembly.core, "selected_parts_for_config", return_value=initial):
        first = assembly.assembly_evidence(old, ("base",))
    with patch.object(assembly.core, "selected_parts_for_config", return_value=changed):
        reused = assembly.assembly_evidence(current, ("base",))
        expected = assembly.assembly_evidence(clean, ("base",))
    assert "panel" not in first.declarations_by_mesh
    assert "panel" in reused.declarations_by_mesh
    assert reused == expected
    assert reused.parents_by_config[("base", "owner")] == {"parent"}
    assert changed == original
