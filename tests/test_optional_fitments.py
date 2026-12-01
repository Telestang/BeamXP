"""2026-11-05: Optional geometry needs compatible, actually enabled source parts."""
import copy
import json
from concurrent.futures import CancelledError

import pytest

from beamxp import hand_drive_core as core
from beamxp.optional_fitments import (
    _can_enable,
    _FitmentTables,
    _intern_selection,
    normalize_source_pc,
    optional_fitments,
)
from tests.cabin_fixtures import mesh_context


def test_shared_installation_tables_keep_effective_node_fields_and_row_order(monkeypatch):
    from unittest.mock import Mock

    text = json.dumps([["id", "group", "nodeWeight"], ["a", "$group", "$weight"], ["b", "$group", 3]])
    tables = _FitmentTables(core)
    reader = Mock(wraps=core.resolve_jbeam_row_strings)
    monkeypatch.setattr(core, "resolve_jbeam_row_strings", reader)
    variables = {"$group": "mount", "$weight": 2}
    source = tables.resolve(core, text, variables)
    assert tables.resolve(core, text, {**variables, "$unused": True}) is source
    assert reader.call_count == 1
    by_group = frozenset({"mount"}), frozenset()
    original = tables.matching_nodes(source, *by_group)
    assert original and original == tables.matching_nodes(source, frozenset(), frozenset({"a", "b"}))
    assert original != tables.matching_nodes(tables.resolve(core, text, {**variables, "$weight": 4}), *by_group)
    assert tables.matching_nodes(tables.resolve(core, text, {**variables, "$group": "other"}), *by_group) is None
    header, first, second = json.loads(source)
    assert original != tables.matching_nodes(json.dumps([header, second, first]), *by_group)


def test_component_scope_interning_preserves_values_types_and_isolation_between_selections():
    table = {"nested": {"offset": 1.5}, "empty": {}}
    scope = {"$components": table, "$components.nested": table["nested"]}
    selected = {"part_variables": {"a": dict(scope), "b": dict(scope)},
                "part_instance_variables": {"c": copy.deepcopy(scope)}}
    original = copy.deepcopy(selected)
    pool = {}
    _intern_selection(selected, pool, {})
    assert selected == original
    assert selected["part_variables"]["a"] is selected["part_variables"]["b"]
    assert selected["part_variables"]["a"] is selected["part_instance_variables"]["c"]
    changed = copy.deepcopy(original)
    changed["part_variables"]["a"]["$components"]["nested"]["offset"] = 2.5
    _intern_selection(changed, pool, {})
    assert changed["part_variables"]["a"]["$components"]["nested"]["offset"] == 2.5
    assert selected == original


def test_provider_rows_reuse_consumed_scope_but_observe_gate_changes(monkeypatch):
    from unittest.mock import Mock

    body = mount("main", "panel")
    body["flexbodies"][1].append({"disable": "$=$components.enabled ~= true"})
    ctx = fixture({"main": body}, ["panel"])
    selected = core.selected_parts_for_config(ctx, "base")
    reader = Mock(wraps=core.iter_resolved_rows)
    monkeypatch.setattr(core, "iter_resolved_rows", reader)
    args = core, ctx, selected, "main", {"panel"}
    assert _can_enable(*args, {"$components.enabled": True}, {})
    calls = reader.call_count
    assert _can_enable(*args, {"$components.enabled": True, "$unused": 99}, {})
    assert reader.call_count == calls
    assert not _can_enable(*args, {"$components.enabled": False}, {})
    assert reader.call_count > calls
    assert _can_enable(*args, {"$components.enabled": True}, {})


def fixture(parts, meshes, pc=None):
    ctx = mesh_context({mesh: (0, 0, 0) for mesh in meshes},
                       parts={name: '"' + name + '":' + json.dumps(body) for name, body in parts.items()})
    ctx.variants = {"base": core.VariantInfo("base", "base.pc", None, "Base")}
    ctx.pc_cache["base.pc"] = pc or {"mainPartName": "main", "parts": {}}
    return ctx


def mount(slot_type="accessory", mesh="optional", **extra):
    return {"slotType": slot_type,
            "nodes": [["id", "posX", "posY", "posZ", "group"], ["a", 1, 0, 0, "mount"],
                      ["b", 1, 1, 0, "mount"], ["c", 1, 0, 1, "mount"]],
            "flexbodies": [["mesh", "[group]:"], [mesh, ["mount"]]], **extra}


def test_empty_optional_slot_gets_real_source_instance_without_mutating_pc():
    ctx = fixture({"main": {"slotType": "main", "slots": [["type", "default", "description"],
                   ["accessory", "", "Accessory", {"nodeOffset": {"x": 2, "y": 3, "z": 4}}]]},
                   "part": mount()}, ["optional"], {"mainPartName": "main", "parts": {"accessory": ""}})
    original = copy.deepcopy(ctx.pc_cache)
    result = optional_fitments(core, ctx, {"optional"})
    assert len(result.witnesses) == 1
    witness = result.witnesses[0]
    assert witness.targets == frozenset({"optional"})
    assert witness.pc["parts"] == {"/accessory/": "part"}
    assert core.selected_node_positions_for_parts(witness.selected, ctx.jbeam_texts, ctx.part_body_index)["a"] == (3, 3, 4)
    assert not result.unresolved
    assert ctx.pc_cache == original
    assert core.selected_parts_for_config(ctx, "base")["parts"] == {"main"}


def test_component_gate_needs_fitted_provider_not_invented_variable():
    panel = mount("main", "panel", slots=[["type", "default", "description"], ["pump", "", "Pump"]])
    panel["flexbodies"][1].append({"disable": "$=$components.enabled ~= true"})
    ctx = fixture({"main": panel, "pump": {"slotType": "pump", "components": {"enabled": True}}}, ["panel"])
    result = optional_fitments(core, ctx, {"panel"})
    assert result.witnesses
    for witness in result.witnesses:
        assert "pump" in witness.selected["parts"]
        assert witness.pc.get("vars", {}) == {}
        assert witness.selected["part_variables"]["main"]["$components.enabled"] is True


def test_multiple_component_providers_must_coexist_in_compatible_slots():
    panel = mount("main", "panel", slots=[["type", "default", "description"], ["pump", "", ""], ["bed", "", ""]])
    panel["flexbodies"][1].append({"disable": "$=$components.pump ~= true or $components.bed ~= true"})
    ctx = fixture({"main": panel, "pump": {"slotType": "pump", "components": {"pump": True}},
                   "bed": {"slotType": "bed", "components": {"bed": True}}}, ["panel"])
    result = optional_fitments(core, ctx, {"panel"})
    assert result.witnesses and not result.unresolved
    assert all({"pump", "bed"} <= witness.selected["parts"] for witness in result.witnesses)


def test_incompatible_component_providers_cannot_fake_a_fitment():
    panel = mount("main", "panel", slots=[["type", "default", "description"], ["provider", "", ""]])
    panel["flexbodies"][1].append({"disable": "$=$components.pump ~= true or $components.bed ~= true"})
    ctx = fixture({"main": panel, "pump": {"slotType": "provider", "components": {"pump": True}},
                   "bed": {"slotType": "provider", "components": {"bed": True}}}, ["panel"])
    result = optional_fitments(core, ctx, {"panel"})
    assert not result.witnesses
    assert "panel" in result.unresolved


def test_slot_allow_and_deny_types_exclude_invalid_source_alternatives():
    root = {"slotType": "main", "slots2": [["name", "allowTypes", "denyTypes", "default", "description"],
                                             ["accessory", ["accessory"], ["forbidden"], "", ""]]}
    ctx = fixture({"main": root, "good": mount(mesh="good"),
                   "bad": mount(["accessory", "forbidden"], "bad")}, ["good", "bad"])
    result = optional_fitments(core, ctx, {"good", "bad"})
    assert set.union(*(set(w.targets) for w in result.witnesses)) == {"good"}
    assert "bad" in result.unresolved


def test_hierarchical_source_choices_are_preserved_privately():
    pc = {"mainPartName": "main", "partsTree": {"children": {"body": {"chosenPartName": "body_b", "children": {
        "accessory": {"chosenPartName": "none"}}}}}}
    ctx = fixture({"main": {"slotType": "main", "slots": [["type", "default", "description"], ["body", "body_a", ""]]},
                   "body_a": {"slotType": "body"},
                   "body_b": {"slotType": "body", "slots": [["type", "default", "description"], ["accessory", "", ""]]},
                   "part": mount()}, ["optional"], pc)
    result = optional_fitments(core, ctx, {"optional"})
    assert result.witnesses
    assert all("body_b" in w.selected["parts"] for w in result.witnesses)
    assert ctx.pc_cache["base.pc"] == pc
    assert normalize_source_pc(pc)["parts"]["/body/accessory/"] == "none"


def test_distinct_valid_slot_locations_require_review_without_a_guessed_representative():
    root = {"slotType": "main", "slots2": [["name", "allowTypes", "denyTypes", "default", "description"],
        ["left", ["accessory"], [], "", "", {"nodeOffset": {"x": 2}}],
        ["right", ["accessory"], [], "", "", {"nodeOffset": {"x": -2}}]]}
    ctx = fixture({"main": root, "part": mount()}, ["optional"])
    result = optional_fitments(core, ctx, {"optional"})
    assert not result.witnesses
    assert "Multiple source installation" in result.unresolved["optional"]


def test_representative_fitment_accepts_one_real_path_without_weakening_recommendation():
    root = {"slotType": "main", "slots2": [["name", "allowTypes", "denyTypes", "default", "description"],
        ["left", ["accessory"], [], "", "", {"nodeOffset": {"x": 2}}],
        ["right", ["accessory"], [], "", "", {"nodeOffset": {"x": -2}}]]}
    ctx = fixture({"main": root, "part": mount(), "other": mount()}, ["optional"])
    strict = optional_fitments(core, ctx, {"optional"})
    assert not strict.witnesses and 'optional' in strict.unresolved
    shown = optional_fitments(core, ctx, {"optional"}, representative=True)
    assert len(shown.witnesses) == 1 and not shown.unresolved
    witness = shown.witnesses[0]
    assert witness.pc['parts']['/left/'] in {'part', 'other'}
    assert witness.pc['parts']['/right/'] == ''
    assert core.selected_node_positions_for_parts(witness.selected, ctx.jbeam_texts, ctx.part_body_index)['a'] == (3, 0, 0)
    assert optional_fitments(core, ctx, {"optional"}) is strict
    assert optional_fitments(core, ctx, {"optional"}, representative=True) is shown


def test_representative_cancel_does_not_publish_incomplete_inventory():
    ctx = fixture({'main': mount('main')}, ['optional'])
    def cancelled():
        raise CancelledError()
    with pytest.raises(CancelledError):
        optional_fitments(core, ctx, {'optional'}, representative=True, cancel_check=cancelled)
    assert not hasattr(ctx, '_inactive_fitment_inventory')


def test_representative_starts_at_equipped_parent_before_unrelated_route_combinations():
    bodies = {name: {'slotType': 'body', 'slots': [['type','default','description'], ['accessory','','']]}
              for name in ('a_body', 'b_body', 'z_body')}
    ctx = fixture({'main': {'slotType': 'main', 'slots': [['type','default','description'], ['body','z_body','']]},
                   **bodies, 'part': mount()}, ['optional'])
    result = optional_fitments(core, ctx, {'optional'}, representative=True, max_routes=1)
    assert len(result.witnesses) == 1 and not result.unresolved
    witness = result.witnesses[0]
    assert witness.selected['selected_by_path']['/body/'] == 'z_body'
    assert witness.overrides == {'/body/accessory/': 'part'}


def test_representative_does_not_treat_unresolved_translation_as_zero():
    body = mount('main')
    body['flexbodies'][1].append({'pos': {'x': '$unknownPosition', 'y': 0, 'z': 0}})
    ctx = fixture({'main': body}, ['optional'])
    result = optional_fitments(core, ctx, {'optional'}, representative=True)
    assert not result.witnesses and 'optional' in result.unresolved


def test_representative_fits_a_provider_for_a_component_table_existence_gate():
    body = mount('main', slots=[['type','default','description'], ['option','','']])
    body['flexbodies'][1].append({'disable': '$=$components.accessory == nil'})
    ctx = fixture({'main': body, 'provider': {'slotType':'option','components':{'accessory':{}}}}, ['optional'])
    result = optional_fitments(core, ctx, {'optional'}, representative=True)
    assert result.witnesses and not result.unresolved
    assert 'provider' in result.witnesses[0].selected['parts']


def test_representative_places_neutral_hardware_instead_of_excluding_its_role():
    ctx = wheel_fixture()
    strict = optional_fitments(core, ctx, {'optional'})
    assert 'optional' in strict.excluded_roles
    result = optional_fitments(core, ctx, {'optional'}, representative=True)
    assert result.witnesses and not result.excluded_roles


def test_attempt_limit_reports_incomplete_coverage_even_with_a_witness():
    root = {"slotType": "main", "slots": [["type", "default", "description"], ["accessory", "", ""]]}
    ctx = fixture({"main": root, "first": mount(mesh="first"), "second": mount(mesh="second")}, ["first", "second"])
    result = optional_fitments(core, ctx, {"first", "second"}, max_attempts=1)
    assert result.witnesses
    assert "incomplete" in result.unresolved["second"]


def test_unknown_disable_variable_is_not_proof_of_an_enabled_part():
    part = mount("main")
    part["flexbodies"][1].append({"disable": "$=$unknownTune > 0"})
    ctx = fixture({"main": part}, ["optional"])
    result = optional_fitments(core, ctx, {"optional"})
    assert not result.witnesses
    assert "optional" in result.unresolved


def test_component_mesh_name_must_be_supplied_by_a_fitted_provider():
    part = mount("main", "$=$components.accessoryMesh", slots=[
        ["type", "default", "description"], ["accessory", "", ""]])
    ctx = fixture({"main": part, "supplier": {"slotType": "accessory", "components": {"accessoryMesh": "optional"}}}, ["optional"])
    result = optional_fitments(core, ctx, {"optional"})
    assert result.witnesses and not result.unresolved
    assert all("supplier" in witness.selected["parts"] for witness in result.witnesses)


def wheel_fixture(extra_binding=None, props=None):
    root = mount("main", "body", slots=[["type", "default", "description"], ["accessory", "", ""]],
                 pressureWheels=[["name", "node1:", "node2:", "group", "hubGroup", "hubcapGroup"],
                                 ["front", "a", "b", "tyre", "rim", "cap"]])
    wheel = {"slotType": "accessory", "pressureWheels": [["name"], {"hubRadius": .2}],
             "flexbodies": [["mesh", "[group]:"], ["optional", ["rim", *(extra_binding or [])]] ]}
    if props:
        wheel["props"] = [["func", "mesh", "idRef:", "idX:", "idY:"], props]
    return fixture({"main": root, "part": wheel}, ["optional"])


def test_proven_wheel_only_binding_uses_role_evidence_without_virtual_builds():
    result = optional_fitments(core, wheel_fixture(), {"optional"})
    assert not result.witnesses and not result.unresolved
    assert result.attempts == 0
    assert result.excluded_roles["optional"]["role"] == "wheel_hardware"
    assert result.excluded_roles["optional"]["wheelRows"][0]["wheel"] == "front"


def test_optional_mesh_without_wheel_modifier_does_not_scan_axles(monkeypatch):
    from beamxp import optional_fitments as fitments

    ctx = fixture({"part": mount()}, ["optional"])
    monkeypatch.setattr(fitments, "_source_selection", lambda *_: pytest.fail("unneeded fitted wheel scan"))
    assert fitments._wheel_role_proofs(core, ctx, {"owners": {"optional": {"part"}}}, {"optional"},
                                       ("base",), _FitmentTables(core), lambda: None) == {}


def test_wheel_modifier_does_not_exempt_mesh_with_nonwheel_binding():
    result = optional_fitments(core, wheel_fixture(extra_binding=["cab_structure"]), {"optional"})
    assert not result.excluded_roles


def test_control_bearing_part_cannot_be_classified_as_wheel_only_hardware():
    result = optional_fitments(core, wheel_fixture(props=["steering", "optional", "a", "b", "c"]), {"optional"})
    assert not result.excluded_roles


def test_wheel_defining_mechanical_owner_is_not_a_passive_wheel_modifier():
    ctx = wheel_fixture()
    body, path = ctx.part_body_index["part"]
    ctx.part_body_index["part"] = (body.replace('[["name"], {"hubRadius": 0.2}]',
        '[["name", "node1:", "node2:", "group"], ["extra", "a", "b", "rim"]]'), path)
    result = optional_fitments(core, ctx, {"optional"})
    assert not result.excluded_roles


def test_steering_actuator_cannot_be_discarded_as_wheel_only_hardware():
    ctx = wheel_fixture()
    body, path = ctx.part_body_index["part"]
    ctx.part_body_index["part"] = (body[:-1] + ',"hydros":[["id1:","id2:"],["a","b"]]}', path)
    result = optional_fitments(core, ctx, {"optional"})
    assert not result.excluded_roles


def test_new_parent_keeps_compatible_explicit_descendant_choices():
    ctx = fixture({"main": {"slotType": "main", "slots": [["type", "default", "description"], ["body", "old", ""]]},
                   "old": {"slotType": "body", "slots": [["type", "default", "description"], ["gearbox", "valid", ""]]},
                   "new": mount("body", slots=[["type", "default", "description"], ["gearbox", "missing_default", ""]]),
                   "valid": {"slotType": "gearbox"}}, ["optional"],
                  {"mainPartName": "main", "parts": {"body": "old", "gearbox": "valid"}})
    result = optional_fitments(core, ctx, {"optional"})
    assert result.witnesses and not result.unresolved
    assert all("valid" in witness.selected["parts"] for witness in result.witnesses)


@pytest.mark.parametrize('group', ['mount', 'absent_group'])
def test_representative_fitment_leaves_missing_child_default_empty_and_revalidates_binding(group):
    accessory = mount(slots=[["type", "default", "description"], ["child", "absent", ""]])
    accessory["flexbodies"][1][1] = [group]
    ctx = fixture({"main": {"slotType": "main", "slots": [["type", "default", "description"], ["accessory", "", ""]]},
                   "part": accessory}, ["optional"])
    original = copy.deepcopy(ctx.pc_cache)
    result = optional_fitments(core, ctx, {"optional"}, representative=True)
    assert ctx.pc_cache == original
    assert not optional_fitments(core, ctx, {"optional"}).witnesses
    if group == 'absent_group':
        assert not result.witnesses and group in result.unresolved["optional"]
        return
    witness, = result.witnesses
    assert witness.pc["parts"] == witness.overrides == {"/accessory/": "part", "/accessory/child/": ""}
    assert witness.selected["parts"] == {"main", "part"} and not witness.selected["missing_parts"]


def add_config(ctx, name, pc):
    ctx.variants[name] = core.VariantInfo(name, name + ".pc", None, name)
    ctx.pc_cache[name + ".pc"] = pc


def test_identical_source_installations_share_one_witness_across_cosmetic_configs():
    ctx = fixture({"main": {"slotType": "main", "slots": [["type", "default", "description"], ["accessory", "", ""]]},
                   "part": mount()}, ["optional"])
    add_config(ctx, "other", {"mainPartName": "main", "parts": {}, "licenseName": "Cosmetic metadata"})
    result = optional_fitments(core, ctx, {"optional"})
    assert result.attempts == 1
    assert len(result.witnesses) == 1
    assert not result.unresolved


def test_new_owner_component_placement_changes_prevent_source_context_dedup():
    root = {"slotType": "main", "slots": [["type", "default", "description"],
            ["accessory", "", ""], ["provider", "first", ""]]}
    part = mount()
    part["nodes"][1][1] = "$=$components.shift"
    ctx = fixture({"main": root, "part": part,
                   "first": {"slotType": "provider", "components": {"shift": 1}},
                   "second": {"slotType": "provider", "components": {"shift": 2}}}, ["optional"])
    add_config(ctx, "other", {"mainPartName": "main", "parts": {"provider": "second"}})
    result = optional_fitments(core, ctx, {"optional"})
    positions = {core.selected_node_positions_for_parts(w.selected, ctx.jbeam_texts, ctx.part_body_index)["a"][0]
                 for w in result.witnesses}
    assert positions == {1, 2}


def test_recursive_coexisting_trim_controls_prevent_source_context_dedup():
    root = {"slotType": "main", "slots": [["type", "default", "description"],
            ["accessory", "", ""], ["trim", "trim_a", ""]]}
    ctx = fixture({"main": root, "part": mount(),
                   "trim_a": {"slotType": "trim", "slots": [["type", "default", "description"], ["switch", "switch_a", ""]]},
                   "trim_b": {"slotType": "trim", "slots": [["type", "default", "description"], ["switch", "switch_b", ""]]},
                   "switch_a": {"slotType": "switch"}, "switch_b": {"slotType": "switch"}}, ["optional"])
    add_config(ctx, "other", {"mainPartName": "main", "parts": {"trim": "trim_b"}})
    result = optional_fitments(core, ctx, {"optional"})
    assert len(result.witnesses) == 2
    assert {tuple(sorted(w.selected["parts"] & {"switch_a", "switch_b"})) for w in result.witnesses} == {("switch_a",), ("switch_b",)}


def test_unrelated_dynamic_mesh_does_not_expand_optional_provider_search():
    root = mount("main", "optional", slots=[["type", "default", "description"], ["pump", "", ""], ["retarder", "", ""]])
    root["flexbodies"][1].append({"disable": "$=$components.pump ~= true"})
    root["flexbodies"].append(["$=$components.retarder and 'other' or ''", ["mount"]])
    ctx = fixture({"main": root, "pump": {"slotType": "pump", "components": {"pump": True}},
                   "retarder": {"slotType": "retarder", "components": {"retarder": True}}}, ["optional", "other"])
    result = optional_fitments(core, ctx, {"optional"})
    assert len(result.witnesses) == 1
    assert all("retarder" not in witness.selected["parts"] for witness in result.witnesses)


def test_existing_compatible_mount_does_not_rebuild_unrelated_ancestors():
    ctx = fixture({"main": {"slotType": "main", "slots": [["type", "default", "description"], ["body", "body_a", ""]]},
                   "body_a": {"slotType": "body", "slots": [["type", "default", "description"], ["accessory", "", ""]]},
                   "body_b": {"slotType": "body", "slots": [["type", "default", "description"], ["carrier", "carrier", ""]]},
                   "carrier": {"slotType": "carrier", "slots": [["type", "default", "description"], ["accessory", "", ""]]},
                   "part": mount()}, ["optional"])
    result = optional_fitments(core, ctx, {"optional"})
    assert len(result.witnesses) == 1 and not result.unresolved
    assert result.witnesses[0].selected["parts"] == {"main", "body_a", "part"}


def test_equivalent_nonvisual_component_providers_use_one_real_selection():
    root = mount("main", "optional", slots=[["type", "default", "description"], ["pump", "", ""]])
    root["flexbodies"][1].append({"disable": "$=$components.pump ~= true"})
    ctx = fixture({"main": root,
                   "small": {"slotType": "pump", "components": {"pump": True}, "powertrain": [["type"], ["pump"]]},
                   "large": {"slotType": "pump", "components": {"pump": True}, "powertrain": [["type"], ["largePump"]]}}, ["optional"])
    result = optional_fitments(core, ctx, {"optional"})
    assert len(result.witnesses) == 1 and result.attempts == 1
    assert len(result.witnesses[0].selected["parts"] & {"small", "large"}) == 1


def test_independent_optional_gates_do_not_multiply_provider_combinations():
    root = mount("main", "first", slots=[["type", "default", "description"], ["a", "", ""], ["b", "", ""]])
    root["flexbodies"][1].append({"disable": "$=$components.first ~= true"})
    root["flexbodies"].append(["second", ["mount"], {"disable": "$=$components.second ~= true"}])
    ctx = fixture({"main": root, "a": {"slotType": "a", "components": {"first": True}},
                   "b": {"slotType": "b", "components": {"second": True}}}, ["first", "second"])
    result = optional_fitments(core, ctx, {"first", "second"})
    assert result.attempts == 2 and len(result.witnesses) == 2
    assert {w.targets for w in result.witnesses} == {frozenset({"first"}), frozenset({"second"})}


def test_selection_scope_interning_keeps_lua_boolean_and_number_types_distinct():
    selected = {"part_variables": {"true": {"$value": True}, "one": {"$value": 1}, "another": {"$value": True}},
                "part_instance_variables": {"instance": {"$value": True}}}
    _intern_selection(selected, {}, {})
    scopes = selected["part_variables"]
    assert scopes["true"] is scopes["another"]
    assert scopes["true"] is selected["part_instance_variables"]["instance"]
    assert scopes["true"] is not scopes["one"]
    assert type(scopes["one"]["$value"]) is int
