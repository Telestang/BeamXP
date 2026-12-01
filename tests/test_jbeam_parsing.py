from __future__ import annotations

import unittest
from unittest.mock import patch

from beamxp import hand_drive_core as core
from beamxp import transform_helpers as th
from beamxp.core import sjson


class SectionCacheTests(unittest.TestCase):
    def setUp(self):
        th._cached_named_array.cache_clear()
        th._cached_part_mesh_names.cache_clear()

    def test_repeated_section_reads_reuse_scan_and_edits_get_new_results(self):
        text = '{/* "nodes": [bad] */ "nodes":, [["id"], ["a", "\\\" ] //"]]}'
        expected = '[["id"], ["a", "\\\" ] //"]]'
        with patch.object(th, "find_matching", wraps=th.find_matching) as scan:
            self.assertEqual(th.extract_named_array(text, "nodes"), expected)
            self.assertEqual(th.extract_named_array(text, "nodes"), expected)
            self.assertEqual(scan.call_count, 1)
            self.assertEqual(th.extract_named_array(text.replace('"a"', '"b"'), "nodes"),
                             expected.replace('"a"', '"b"'))
            self.assertEqual(scan.call_count, 2)
        th._cached_named_array.cache_clear()
        self.assertEqual(th.extract_named_array(text, "nodes"), expected)

    def test_mesh_results_are_reused_without_sharing_mutable_sets(self):
        text = '{"flexbodies": [["mesh", "[group]:"], ["body", ["group"]]], "props": [["func", "mesh"], ["rpm", "needle"]]}'
        with patch.object(th.sjson, "decode", wraps=th.sjson.decode) as decode:
            first = th.extract_part_mesh_names(text)
            first.add("not_in_source")
            self.assertEqual(th.extract_part_mesh_names(text), {"body", "needle"})
            self.assertEqual(decode.call_count, 2)
        self.assertEqual(th.extract_part_mesh_names(text.replace('"body"', '"edited"')), {"edited", "needle"})

    def test_missing_and_malformed_arrays_retain_their_behavior(self):
        self.assertIsNone(th.extract_named_array('{"nodes": []}', "beams"))
        self.assertEqual(th._cached_named_array.cache_info().currsize, 0)
        for _ in range(2):
            self.assertIsNone(th.extract_named_array('// "nodes": []', "nodes"))
            with self.assertRaises(ValueError):
                th.extract_named_array('{"nodes": [', "nodes")

# Stock content ships part keys with a stray comma between the colon and the
# brace ("bluebuck_bumper_F":, {...}); the game's lenient parser accepts it.
STRAY_COMMA_PART = """
{
"acme_bumper_F":, {
    "information":{
        "authors":"BeamNG",
        "name":"Front Bumper",
    },
    "slotType" : "acme_bumper_F",
    "slots": [
        ["type", "default", "description"],
        ["acme_bumperguards_F","", "Front Bumper Guards"],
    ],
    "flexbodies": [
         ["mesh", "[group]:"],
         ["acme_bumper_F", ["acme_bumper_F"]],
    ],
},
}
"""

# pickup_bumper_F_prefacelift.jbeam ships a commented-out slots2 row with an
# unbalanced quote; the whole vehicle used to fail with "Unclosed [] block".
MALFORMED_COMMENTED_ROW_ARRAY = """[
    ["name", "allowTypes", "denyTypes", "default", "description"],
    ["acme_lip_F", ["acme_lip_F"], [], "", "Front Lip"],
    //["acme_guards_F"","","Front Bumper Guards"]
]"""


class StrayCommaPartKeyTests(unittest.TestCase):
    def test_part_body_index_tolerates_stray_comma(self) -> None:
        index = core.build_part_body_index({"vehicles/acme/a.jbeam": STRAY_COMMA_PART})
        self.assertIn("acme_bumper_F", index)
        body, filename = index["acme_bumper_F"]
        self.assertEqual(filename, "vehicles/acme/a.jbeam")
        self.assertIn('"slotType"', body)

    def test_extract_keyed_object_tolerates_stray_comma(self) -> None:
        body = th.extract_keyed_object(STRAY_COMMA_PART, "acme_bumper_F")
        self.assertIsNotNone(body)
        self.assertIn('"slotType"', body)

    def test_named_array_tolerates_stray_comma(self) -> None:
        text = '{"nodes":, [\n["id", "posX", "posY", "posZ"],\n["n1", 0.1, 0.2, 0.3],\n]}'
        array = th.extract_named_array(text, "nodes")
        self.assertIsNotNone(array)
        self.assertEqual(
            core.extract_node_positions_from_array(array),
            {"n1": (0.1, 0.2, 0.3)},
        )

    def test_node_position_index_tolerates_stray_comma(self) -> None:
        text = '{"part": {"nodes":,[\n["id", "posX", "posY", "posZ"],\n["n1", 1.0, 2.0, 3.0],\n]}}'
        nodes = core.build_node_position_index({"vehicles/acme/a.jbeam": text})
        self.assertEqual(nodes, {"n1": (1.0, 2.0, 3.0)})


class StrayCommaBeforeColonTests(unittest.TestCase):
    # Stock etk800 844_police_A.pc ships a key with a comma between the key and
    # its colon ("lightbar_sign",:""); the game's lenient parser accepts it.
    def test_config_with_comma_before_colon_parses(self) -> None:
        text = (
            '{\n"format":2,\n"parts":{\n'
            '    "lightbar_floodlights":"",\n'
            '    "lightbar_sign",:"",\n'
            '    "lightbar_antenna":""\n'
            "}\n}\n"
        )
        parsed = core.parse_beamng_json(text, label="acme.pc")
        self.assertEqual(
            parsed["parts"],
            {"lightbar_floodlights": "", "lightbar_sign": "", "lightbar_antenna": ""},
        )

    def test_commas_inside_strings_are_preserved(self) -> None:
        text = '{"a": "x,: y", "b",: 1}'
        self.assertEqual(
            core.parse_beamng_json(text, label="acme.pc"),
            {"a": "x,: y", "b": 1},
        )


class MalformedRowTests(unittest.TestCase):
    def test_iter_top_level_rows_skips_unbalanced_commented_row(self) -> None:
        rows = core.iter_top_level_rows(MALFORMED_COMMENTED_ROW_ARRAY)
        self.assertEqual(len(rows), 2)
        self.assertIn('"acme_lip_F"', rows[1])

    def test_iter_active_top_level_rows_skips_unbalanced_commented_row(self) -> None:
        rows = core.iter_active_top_level_rows(MALFORMED_COMMENTED_ROW_ARRAY)
        self.assertEqual(len(rows), 2)
        self.assertIn('"acme_lip_F"', rows[1])

    def test_slot_demand_types_survives_malformed_slots2_row(self) -> None:
        body = f'"acme_part": {{\n"slotType": "main",\n"slots2": {MALFORMED_COMMENTED_ROW_ARRAY},\n}}'
        self.assertEqual(core.slot_demand_types(body), {"acme_lip_F"})

    def test_well_formed_commented_rows_are_still_returned(self) -> None:
        # The build path deliberately keeps commented-out rows verbatim.
        array = '[\n["a", 1],\n//["b", 2]\n]'
        rows = core.iter_top_level_rows(array)
        self.assertEqual(rows, ['["a", 1]', '["b", 2]'])

    def test_slot_defs_ignore_commented_out_rows(self) -> None:
        # bluebuck ships //["bluebuck_","bluebuck_", ""] slot rows; the game
        # does not load them, so they must not select phantom parts.
        body = (
            '"acme_bumperguards_F": {\n'
            '"slotType": "acme_bumperguards_F",\n'
            '"slots": [\n'
            '    ["type", "default", "description"],\n'
            '    //["acme_","acme_", ""],\n'
            '    ["acme_trim_F", "acme_trim_F_chrome", "Trim"],\n'
            "],\n"
            "}"
        )
        defs = core.extract_slot_defs(body)
        self.assertEqual(
            [(d.slot_type, d.default_part) for d in defs],
            [("acme_trim_F", "acme_trim_F_chrome")],
        )
        self.assertEqual(core.slot_demand_types(body), {"acme_trim_F"})


class PartMeshNameTests(unittest.TestCase):
    def test_only_mesh_cells_are_mesh_names(self) -> None:
        body = '''"base": {
            "flexbodies": [
                ["mesh", "[group]:", "nonFlexMaterials"],
                ["racingseat_base", ["seat_FR", "floor"], ["seat_material", "other_material"],
                    {"extra": ["nested_option", "other_option"]}],
                ["cushion" ["cushion_group", "floor"]],
            ],
            "props": [
                ["func", "mesh", "idRef:", "idX:", "idY:"],
                ["rpm", "needle", "ref", "x", "y", {"extra": ["fake_func", "fake_mesh", "ref"]}],
            ],
        }'''
        self.assertEqual(th.extract_part_mesh_names(body), {"racingseat_base", "cushion", "needle"})

    def test_commented_meshes_and_option_arrays_are_ignored(self) -> None:
        body = '''"part": {
            "flexbodies": [
                ["mesh", "[group]:"],
                //["disabled", ["group", "floor"]],
                /* ["also_disabled", ["group", "floor"]], */
                {"options": ["option_name", "option_value"]},
                ["active", ["group", "floor"]],
            ],
            "props": [
                ["func", "mesh", "idRef:"],
                // ["rpm", "disabled_prop", "ref"],
                /* ["rpm", "also_disabled_prop", "ref"], */
                ["rpm", "active_prop", "ref"],
            ],
        }'''
        self.assertEqual(th.extract_part_mesh_names(body), {"active", "active_prop"})


class MainPartResolutionTests(unittest.TestCase):
    # A mod whose root part is NOT named after the vehicle id, and whose .pc
    # omits mainPartName -- BeamNG finds the root by slotType "main", so we must
    # too rather than assuming a part literally named "acme" exists.
    ROOT = (
        '"acme_body": {\n'
        '"slotType": "main",\n'
        '"slots": [\n'
        '    ["type", "default", "description"],\n'
        '    ["acme_engine", "acme_engine_v8", "Engine"],\n'
        "],\n"
        "}"
    )
    ENGINE = '"acme_engine_v8": {\n"slotType": "acme_engine",\n}'

    def _index(self) -> dict[str, tuple[str, str]]:
        return core.build_part_body_index(
            {
                "vehicles/acme/body.jbeam": f"{{{self.ROOT},\n{self.ENGINE}}}",
            }
        )

    def test_main_part_found_by_slot_type(self) -> None:
        index = self._index()
        self.assertEqual(core.vehicle_namespace_main_part("acme", index), "acme_body")

    def test_common_part_is_never_the_root(self) -> None:
        # A common part with slotType main must not be picked as the vehicle root.
        index = core.build_part_body_index(
            {"vehicles/common/x.jbeam": '"shared": {"slotType": "main"}'}
        )
        self.assertIsNone(core.vehicle_namespace_main_part("acme", index))

    def test_resolve_uses_slot_type_main_when_pc_omits_it(self) -> None:
        selected = core.resolve_selected_parts(
            {"parts": {}},  # no mainPartName
            {},
            vehicle_id="acme",
            part_body_index=self._index(),
        )
        self.assertEqual(selected["main_part"], "acme_body")
        self.assertIn("acme_engine_v8", selected["parts"])  # default child resolved

    def test_pc_main_part_name_still_wins(self) -> None:
        selected = core.resolve_selected_parts(
            {"mainPartName": "acme_body", "parts": {}},
            {},
            vehicle_id="acme",
            part_body_index=self._index(),
        )
        self.assertEqual(selected["main_part"], "acme_body")


class SlotFitmentAndNoneTests(unittest.TestCase):
    ROOT = (
        '"acme": {\n'
        '"slotType": "main",\n'
        '"slots": [\n'
        '    ["type", "default", "description"],\n'
        '    ["acme_mirror_R", "acme_mirror_R_std", "Right Mirror"],\n'
        '    ["acme_engine", "acme_engine_i4", "Engine"],\n'
        "],\n"
        "}"
    )
    MIRROR = '"acme_mirror_R_std": {\n"slotType": "acme_mirror_R",\n}'
    I4 = '"acme_engine_i4": {\n"slotType": "acme_engine",\n}'
    V8 = '"acme_engine_v8": {\n"slotType": "acme_engine",\n}'
    # a part whose slotType does NOT match the engine slot
    WHEEL = '"acme_wheel": {\n"slotType": "acme_wheel",\n}'

    def _index(self):
        parts = (self.ROOT, self.MIRROR, self.I4, self.V8, self.WHEEL)
        body = "{" + ",".join(parts) + "}"
        return core.build_part_body_index({"vehicles/acme/a.jbeam": body})

    def _resolve(self, parts):
        return core.resolve_selected_parts(
            {"parts": parts}, {}, vehicle_id="acme", part_body_index=self._index()
        )

    def test_none_empties_slot_without_phantom_part(self) -> None:
        sel = self._resolve({"acme_mirror_R": "none"})
        self.assertNotIn("none", sel["parts"])
        self.assertNotIn("none", sel["missing_parts"])
        self.assertNotIn("acme_mirror_R_std", sel["parts"])  # default not used
        self.assertIn("acme_engine_i4", sel["parts"])  # other slot still defaults

    def test_user_choice_overrides_default(self) -> None:
        sel = self._resolve({"acme_engine": "acme_engine_v8"})
        self.assertIn("acme_engine_v8", sel["parts"])
        self.assertNotIn("acme_engine_i4", sel["parts"])

    def test_misfitting_choice_resets_to_default(self) -> None:
        # acme_wheel does not fit the acme_engine slot -> engine falls back.
        sel = self._resolve({"acme_engine": "acme_wheel"})
        self.assertIn("acme_engine_i4", sel["parts"])
        self.assertEqual(sel["selected_by_slot"]["acme_engine"], "acme_engine_i4")

    def test_unavailable_default_leaves_the_slot_empty_unless_a_valid_override_is_fitted(self):
        index = self._index()
        del index["acme_engine_i4"]
        for choice in ("acme_engine_i4", "unknown", "acme_wheel", "acme_engine_v8"):
            with self.subTest(choice=choice):
                sel = core.resolve_selected_parts({"parts": {"acme_engine": choice}}, {}, vehicle_id="acme",
                                                  part_body_index=index)
                self.assertIn("acme_mirror_R_std", sel["parts"])
                if choice == "acme_engine_v8":
                    self.assertFalse(sel["missing_parts"])
                    self.assertEqual(sel["selected_by_path"]["/acme_engine/"], choice)
                else:
                    self.assertEqual(sel["missing_by_path"], {"/acme_engine/": "acme_engine_i4"})
                    self.assertNotIn("acme_engine", sel["selected_by_slot"])
                    self.assertNotIn("acme_engine_i4", sel["parts_order"])
                    self.assertNotIn("acme_engine_i4", sel["part_slot_options"])

    def test_slots2_allow_deny_parsing(self) -> None:
        body = (
            '"p": {\n"slotType": "main",\n"slots2": [\n'
            '    ["name", "allowTypes", "denyTypes", "default", "description"],\n'
            '    ["eng", ["acme_engine", "acme_engine_alt"], ["banned"], "d", "Engine"],\n'
            "]\n}"
        )
        (slot,) = core.extract_slot_defs(body)
        self.assertEqual(slot.slot_type, "eng")
        self.assertEqual(slot.allow_types, ("acme_engine", "acme_engine_alt"))
        self.assertEqual(slot.deny_types, ("banned",))
        self.assertTrue(core.part_fits_slot(["acme_engine_alt"], slot))
        self.assertFalse(core.part_fits_slot(["banned"], slot))
        self.assertFalse(core.part_fits_slot(["unrelated"], slot))


class SlotPathKeyTests(unittest.TestCase):
    # The same slot id (plate) appears under two different parents; a .pc keys
    # its pick by full path so the two are distinguishable (miramar's ute plate).
    PARTS = (
        (
            '"veh": {\n"slotType": "main",\n"slots": [\n'
            '    ["type", "default", "description"],\n'
            '    ["body", "body", "Body"],\n'
            "]\n}"
        ),
        (
            '"body": {\n"slotType": "body",\n"slots": [\n'
            '    ["type", "default", "description"],\n'
            '    ["plate", "", "Body Plate"],\n'
            '    ["tailgate", "tailgate", "Tailgate"],\n'
            "]\n}"
        ),
        (
            '"tailgate": {\n"slotType": "tailgate",\n"slots": [\n'
            '    ["type", "default", "description"],\n'
            '    ["plate", "", "Tailgate Plate"],\n'
            "]\n}"
        ),
        '"plate": {\n"slotType": "plate",\n}',
    )

    def _index(self):
        return core.build_part_body_index(
            {"vehicles/veh/veh.jbeam": "{" + ",\n".join(self.PARTS) + "}"}
        )

    def test_path_key_targets_the_right_slot_instance(self) -> None:
        # Plate on the tailgate path only; the body plate path stays empty.
        sel = core.resolve_selected_parts(
            {
                "parts": {
                    "/body/plate/": "",
                    "/body/tailgate/plate/": "plate",
                }
            },
            {},
            vehicle_id="veh",
            part_body_index=self._index(),
        )
        self.assertIn("plate", sel["parts"])
        # The raw path strings must not leak into selected_by_slot as slot types.
        self.assertNotIn("/body/plate/", sel["selected_by_slot"])

    def test_bare_id_pick_still_resolves(self) -> None:
        sel = core.resolve_selected_parts(
            {"parts": {"plate": "plate"}},
            {},
            vehicle_id="veh",
            part_body_index=self._index(),
        )
        self.assertIn("plate", sel["parts"])


class SlotOptionMergeTests(unittest.TestCase):
    # jbeam slotSystem merges slot options down the tree (tableMerge): a child
    # slot's nodeOffset overrides only the components it names and keeps the
    # parent's other components, rather than replacing the whole vector.
    def test_parent_and_child_offsets_merge_componentwise(self) -> None:
        parent = '{"nodeOffset":{"y":2.0}}'
        row = '["n1", 1.0, 0.0, 0.0, {"nodeOffset":{"x":5.0}}]'
        pos = core.pos_after_node_transforms(row, (1.0, 0.0, 0.0), (parent,))
        # x from the child (with +x sign), y retained from the parent.
        self.assertEqual(pos, (6.0, 2.0, 0.0))

    def test_child_component_overrides_parent_same_component(self) -> None:
        parent = '{"nodeOffset":{"x":1.0, "z":9.0}}'
        row = '["n1", 1.0, 0.0, 0.0, {"nodeOffset":{"x":5.0}}]'
        pos = core.pos_after_node_transforms(row, (1.0, 0.0, 0.0), (parent,))
        # x overridden to 5, z retained from parent.
        self.assertEqual(pos, (6.0, 0.0, 9.0))

    def test_empty_child_offset_resets(self) -> None:
        # An empty nodeOffset object clears the inherited one (jbeam reset row).
        parent = '{"nodeOffset":{"x":5.0}}'
        row = '["n1", 1.0, 0.0, 0.0, {"nodeOffset":{}}]'
        pos = core.pos_after_node_transforms(row, (1.0, 0.0, 0.0), (parent,))
        self.assertEqual(pos, (1.0, 0.0, 0.0))


class VariableTableTests(unittest.TestCase):
    def test_expression_evaluation(self) -> None:
        v = {"$a": 2.0, "$b": 10.0}
        self.assertEqual(core.evaluate_jbeam_expression("$=$a+0.5", v), 2.5)
        self.assertEqual(core.evaluate_jbeam_expression("$b", v), 10.0)
        self.assertEqual(core.evaluate_jbeam_expression("$=$a*3", v), 6.0)
        # Lua nil-guard idiom translates to Python truthiness
        self.assertEqual(core.evaluate_jbeam_expression("$= $c==nil and 1 or $c", {}), 1.0)
        # unknown variable in arithmetic -> unevaluable -> None (caller falls back)
        self.assertIsNone(core.evaluate_jbeam_expression("$=$missing*2", {}))

    def test_expression_number_falls_back_to_constant_sum(self) -> None:
        # No table: behaves like the old approximation.
        self.assertEqual(core.expression_number("$=$trackoffset+0.155"), 0.155)
        # With a table giving the variable a value: exact.
        self.assertAlmostEqual(
            core.expression_number("$=$trackoffset+0.155", {"$trackoffset": 0.05}), 0.205
        )

    def test_variable_defaults_and_pc_override(self) -> None:
        part = (
            '"veh": {\n"slotType": "main",\n"variables": [\n'
            '    ["name", "type", "unit", "category", "default", "min", "max"],\n'
            '    ["$trackoffset_R", "range", "+m", "Wheels", 0.0, -0.02, 0.05],\n'
            "]\n}"
        )
        index = core.build_part_body_index({"vehicles/veh/veh.jbeam": part})
        # default config: trackoffset defaults to 0
        sel = core.resolve_selected_parts({"parts": {}}, {}, vehicle_id="veh", part_body_index=index)
        self.assertEqual(core.part_variable_scope(sel, "veh")["$trackoffset_R"], 0.0)
        # .pc vars override, clamped to range (0.09 -> max 0.05)
        sel2 = core.resolve_selected_parts(
            {"parts": {}, "vars": {"$trackoffset_R": 0.09}},
            {},
            vehicle_id="veh",
            part_body_index=index,
        )
        self.assertEqual(core.part_variable_scope(sel2, "veh")["$trackoffset_R"], 0.05)

    def test_nodeoffset_uses_variable_value(self) -> None:
        # A wheel-mount nodeOffset expression resolves against the scope.
        offset_opt = '{"nodeOffset":{"x":"$=$trackoffset_R+0.5"}}'
        pos = core.pos_after_node_transforms(
            '["rw1l", 0.0, 0.0, 0.0]', (0.5, 0.0, 0.0), (offset_opt,), {"$trackoffset_R": 0.05}
        )
        self.assertAlmostEqual(pos[0], 0.5 + 0.55)  # +x side: base 0.5 + (0.05+0.5)


class MirrorPositionTransformTests(unittest.TestCase):
    def test_prop_conversion_keeps_one_options_column(self):
        header = ["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation",
                  "rotation", "translation", "min", "max", "offset", "multiplier"]
        nodes = {"ref": (0, 0, 0), "axisX": (1, 0, 0), "axisY": (0, 1, 0)}
        for options in ({"baseRotationGlobal": {"x": 66.9, "y": 0, "z": 10}},
                        {"deformGroup": "dash", "tagList": ["needle", "unchanged"]}, {}, None):
            for action in ("translate", "mirrorPosition", "mirror", "global"):
                with self.subTest(options=options, action=action):
                    row = ["wheelspeed", "needle", "ref", "axisX", "axisY",
                           {"x": 0, "y": 0, "z": 0}, {"x": 0, "y": 0, "z": -7.4},
                           {"x": 0, "y": 0, "z": 0}, 0, 36.1, -18.05, 1]
                    if options is not None:
                        row.append(options)
                    props = sjson.encode_beamng_json([header, row], indent=2)
                    rewritten = core.rewrite_prop_meshes_with_globals(
                        props, {"needle": "needle_rhd"}, {"needle": (-.961, 1, 2)},
                        {} if action == "global" else {"needle": (action, -1.361)},
                        nodes, mesh_pivots={"needle": (.4, 1, 2)},
                    )
                    output = sjson.decode(rewritten)[1]
                    # 2026-10-22: tableSchema.lua/processJbeamTableRow rejects
                    # rows longer than the header plus ONE options column.
                    self.assertEqual(len(output), len(header) + 1)
                    self.assertEqual(output[2:len(header)], row[2:len(header)])
                    self.assertEqual(output[1], "needle_rhd")
                    expected_x = -1.761 if action in ("mirror", "mirrorPosition") else -.961
                    self.assertEqual(output[-1]["baseTranslationGlobal"], {"x": expected_x, "y": 1, "z": 2})
                    for key, value in (options or {}).items():
                        if key != "baseRotationGlobal" or action != "mirror":
                            self.assertEqual(output[-1][key], value)

    def test_multiline_prop_conversion_preserves_modifiers_comments_and_following_row(self):
        props = '''[
            ["func", "mesh", "idRef:", "idX:", "idY:", "baseRotation", "rotation", "translation"],
            // ["speed", "needle", "ref"] remains a comment.
            {"deformGroup":"dash", "tagList":["needle","unchanged"]},
            ["speed", "needle", "ref", "axisX", "axisY",
                {"x":0,"y":0,"z":0},
                {"x":0,"y":1,"z":0}, {"x":0,"y":0,"z":0},
                {"baseTranslationGlobal":{"x":0.4,"y":1,"z":2}}
            ],
            ["rpm", "other", "ref", "axisX", "axisY", {"x":0,"y":0,"z":0}]
        ]'''
        rewritten = core.rewrite_prop_meshes_with_globals(
            props, {"needle": "needle_rhd"}, {},
            {"needle": ("mirrorPosition", 0.0)}, {},
        )
        parsed = sjson.decode(rewritten)
        self.assertEqual(parsed[2][1], "needle_rhd")
        self.assertEqual(parsed[2][-1]["baseTranslationGlobal"], {"x": -.4, "y": 1, "z": 2})
        self.assertEqual(parsed[1], {"deformGroup": "dash", "tagList": ["needle", "unchanged"]})
        self.assertIn('// ["speed", "needle", "ref"] remains a comment.', rewritten)
        self.assertEqual(parsed[3], sjson.decode(props)[3])

    def test_implicit_prop_pivot_ignores_slot_offset_but_export_compensates_it(self):
        pivot = (.675879, -3.937014, 1.945457)
        options = ('{"nodeOffset":{"x":0,"y":0,"z":-0.30}}',)
        row = ('["steering", "wheel", "ref", "x", "y", '
               '{"x":290,"y":180,"z":0}, {"x":0,"y":1,"z":0}, '
               '{"x":0,"y":0,"z":0}, -1000,1000,0,1]')
        self.assertEqual(core.prop_row_pivot_position(row, {}, pivot, options), pivot)
        rewritten = core.rewrite_prop_meshes_with_globals(
            '[\n' + row + '\n]', {"wheel": "wheel_rhd"}, {},
            {"wheel": ("translate", -2 * pivot[0])}, {}, options,
            mesh_pivots={"wheel": pivot},
        )
        generated = core.iter_top_level_rows(rewritten)[0]
        authored = core.vector_from_row(generated, "baseTranslationGlobal")
        self.assertAlmostEqual(authored[2], pivot[2] + .30)
        resolved = core.prop_row_pivot_position(generated, {}, pivot, options)
        for actual, expected in zip(resolved, (-pivot[0], *pivot[1:])):
            self.assertAlmostEqual(actual, expected)

    def test_explicit_prop_translations_keep_their_placement_rules(self):
        options = ('{"nodeOffset":{"z":-0.30}}',)
        row = '["steering","wheel","ref","x","y",%s]'
        global_row = row % '{"baseTranslationGlobal":{"x":.6,"y":-4,"z":2}}'
        self.assertEqual(core.prop_row_pivot_position(global_row, {}, (0, 0, 0), options), (.6, -4., 1.7))
        local_row = row % '{"baseTranslation":{"x":0,"y":0,"z":0}}'
        nodes = {"ref": (.6, -4., 1.7), "x": (1.6, -4., 1.7), "y": (.6, -5., 1.7)}
        self.assertEqual(core.prop_row_pivot_position(local_row, nodes, (0, 0, 0), options), nodes["ref"])

    def test_prop_local_anchor_preserves_skew_reference_axes(self):
        nodes = {"ref": (2, .5, 3), "x": (4, .5, 3), "y": (5, 4.5, 3)}
        row = ('["nop", "glass", "ref", "x", "y", {}, {}, {}, 0, 1, 0, 1, '
               '{"baseTranslation":{"x":0.25,"y":0.5,"z":0.625}}]')
        pivot = (8, -4, 2)
        options = ('{"nodeMove":{"x":0,"y":5,"z":0}}',)
        expected = (2.55, .9, 2.375)
        self.assertEqual(core.prop_row_pivot_position(row, nodes, pivot, options), expected)
        self.assertEqual(core.prop_row_position(row, nodes, options), expected)
        source = core.prop_row_source_matrix(row, nodes, options)
        self.assertEqual(tuple(axis[3] for axis in source[:3]), expected)
        world = core.prop_row_world_matrix(row, nodes, pivot, options)
        for actual, target in zip(th.transform_point(world, pivot), expected):
            self.assertAlmostEqual(actual, target)

        rewritten = core.rewrite_prop_meshes_with_globals(
            '[' + row + ']', {"glass": "mirrored_glass"}, {}, {"glass": ("mirrorPosition", 0.)},
            nodes, options, mesh_pivots={"glass": pivot},
        )
        converted = core.iter_top_level_rows(rewritten)[0]
        for actual, target in zip(core.prop_row_pivot_position(converted, nodes, pivot, options), (-2.55, .9, 2.375)):
            self.assertAlmostEqual(actual, target)

        for mesh, anchor in (("glass", expected), ("SPOTLIGHT", (4., 2.5, 2.375)), ("POINTLIGHT", (4., 2.5, 2.375))):
            for meters in ("", '"translationUseMeters":false,', '"translationUseMeters":true,'):
                with self.subTest(mesh=mesh, meters=meters):
                    unit_row = row.replace('"glass"', f'"{mesh}"').replace('"baseTranslation"', meters + '"baseTranslation"')
                    self.assertEqual(core.prop_row_pivot_position(unit_row, nodes, None), anchor)

    def test_flexbody_mirror_position_preserves_rotation(self) -> None:
        row = (
            '["gearlever", ["grp"], '
            '{"pos":{"x":0.42,"y":1.1,"z":0.3}, '
            '"rot":{"x":10,"y":20,"z":30}}]'
        )
        rewritten = core.transform_flexbody_row(row, "mirrorPosition")
        self.assertEqual(core.vector_from_row(rewritten, "pos"), (-0.42, 1.1, 0.3))
        self.assertEqual(core.vector_from_row(rewritten, "rot"), (10.0, 20.0, 30.0))

    def test_prop_mirror_position_preserves_rotation(self) -> None:
        props = (
            "[\n"
            '  ["func", "mesh", "idRef:"],\n'
            '  ["gear", "gearlever", "n1", '
            '{"baseTranslationGlobal":{"x":0.42,"y":1.1,"z":0.3}, '
            '"baseRotationGlobal":{"x":10,"y":20,"z":30}}]\n'
            "]"
        )
        rewritten = core.rewrite_prop_meshes_with_globals(
            props,
            {"gearlever": "gearlever_xp_rhd"},
            {},
            {"gearlever": ("mirrorPosition", 0.0)},
            {},
        )
        row = next(row for row in core.iter_top_level_rows(rewritten) if "gearlever_xp_rhd" in row)
        self.assertEqual(core.vector_from_row(row, "baseTranslationGlobal"), (-0.42, 1.1, 0.3))
        self.assertEqual(core.vector_from_row(row, "baseRotationGlobal"), (10.0, 20.0, 30.0))


class ReflectingNudgeTests(unittest.TestCase):
    """Move X on a reflecting mode is a correction, not the transform.

    The reflection still decides where the mesh lands; the column slides it
    from there, which is what a mod whose centreline is not x=0 needs. With
    nothing typed the nudge is zero and every one of these paths produces the
    geometry it produced before the column existed -- that is the property
    each of these tests is really pinning down.
    """

    FLEX = (
        '["gearlever", ["grp"], '
        '{"pos":{"x":0.42,"y":1.1,"z":0.3}, "rot":{"x":10,"y":20,"z":30}}]'
    )

    def test_a_blank_column_leaves_a_flexbody_reflection_exact(self) -> None:
        for action in ("mirror", "mirrorPosition"):
            rewritten = core.transform_flexbody_row(self.FLEX, action, 0.0)
            self.assertEqual(core.vector_from_row(rewritten, "pos"), (-0.42, 1.1, 0.3), action)

    def test_a_nudge_slides_a_flexbody_reflection_along_x(self) -> None:
        for action in ("mirror", "mirrorPosition"):
            rewritten = core.transform_flexbody_row(self.FLEX, action, -0.05)
            pos = core.vector_from_row(rewritten, "pos")
            self.assertAlmostEqual(pos[0], -0.42 - 0.05, places=9, msg=action)
            self.assertEqual(pos[1:], (1.1, 0.3), action)

    def test_a_rot_only_row_bakes_rather_than_dropping_the_nudge(self) -> None:
        # There is no pos to add the offset to, so the row cannot carry it and
        # the DAE copy has to. Without the delta it is still row-carryable.
        rot_only = '["gearlever", ["grp"], {"rot":{"x":10,"y":20,"z":30}}]'
        self.assertTrue(core.flexbody_row_can_carry_transform(rot_only, "mirror", 0.0))
        self.assertFalse(core.flexbody_row_can_carry_transform(rot_only, "mirror", -0.05))

    def test_a_nudge_slides_a_mirrored_prop_anchor(self) -> None:
        props = (
            "[\n"
            '  ["func", "mesh", "idRef:"],\n'
            '  ["gear", "gearlever", "n1", '
            '{"baseTranslationGlobal":{"x":0.42,"y":1.1,"z":0.3}}]\n'
            "]"
        )
        rewritten = core.rewrite_prop_meshes_with_globals(
            props,
            {"gearlever": "gearlever_xp_rhd"},
            {},
            {"gearlever": ("mirror", -0.05)},
            {},
        )
        row = next(row for row in core.iter_top_level_rows(rewritten) if "gearlever_xp_rhd" in row)
        position = core.vector_from_row(row, "baseTranslationGlobal")
        self.assertAlmostEqual(position[0], -0.42 - 0.05, places=9)
        self.assertEqual(position[1:], (1.1, 0.3))

    def test_a_trigger_following_a_nudged_mirror_goes_with_it(self) -> None:
        from beamxp.hand_drive_parts.rewriting import _owner_transform_point

        point = (0.7, -0.5, 0.9)
        self.assertEqual(_owner_transform_point(point, "mirror", 0.0), (-0.7, -0.5, 0.9))
        nudged = _owner_transform_point(point, "mirror", -0.05)
        self.assertAlmostEqual(nudged[0], -0.75, places=9)

    def test_an_unset_column_falls_back_per_mode(self) -> None:
        # A Move inherits the shared delta; a reflection inherits nothing,
        # because there is no shared distance behind a reflection.
        conversion = {"parts": {"dash": {}}, "delta": {"manual": True, "magnitude": 0.7}}
        self.assertAlmostEqual(
            core.part_translate_magnitude(None, conversion, "dash", core.MODE_TRANSLATE), 0.7
        )
        for mode in core.NUDGE_MODES:
            self.assertEqual(
                core.part_translate_magnitude(None, conversion, "dash", mode), 0.0, mode
            )

    def test_swap_mesh_and_replace_source_take_no_nudge(self) -> None:
        # They adopt another mesh whole, pivot included, so they stay out of
        # the map entirely and their consumers keep reading 0.0.
        conversion = {
            "parts": {mesh: {"mode": mode, "translateOffset": 0.4} for mesh, mode in (
                ("swapped", core.MODE_MIRROR_STRUCTURAL),
                ("replaced", core.MODE_REPLACE_SOURCE),
                ("mirrored", core.MODE_MIRROR),
            )},
            "delta": {"manual": True, "magnitude": 0.7},
        }
        modes = {mesh: settings["mode"] for mesh, settings in conversion["parts"].items()}
        magnitudes = core.part_translate_magnitudes(None, conversion, modes)
        self.assertEqual(sorted(magnitudes), ["mirrored"])

    def test_a_mode_with_no_move_x_never_falls_back_to_the_shared_delta(self) -> None:
        """Swap Mesh shares the mirror path, so a non-zero answer here slid it.

        Asking per mode is what made this reachable: the moment the callers
        stopped asking only about Move, a Swap Mesh answering with the global
        delta started sliding the swapped flexbody a whole conversion across
        the car in the preview. A stale offset from a spell on Move must not
        leak in either, so both are pinned here.
        """
        conversion = {
            "parts": {"stale": {"translateOffset": 0.4}, "clean": {}},
            "delta": {"manual": True, "magnitude": 0.7},
        }
        for mode in (core.MODE_MIRROR_STRUCTURAL, core.MODE_REPLACE_SOURCE, core.MODE_SKIP):
            for mesh in ("stale", "clean"):
                self.assertEqual(
                    core.part_translate_magnitude(None, conversion, mesh, mode),
                    0.0,
                    f"{mode} / {mesh}",
                )


class NodeMergeOrderTests(unittest.TestCase):
    def test_iter_node_rows_skips_commented_and_is_last_wins_ready(self) -> None:
        arr = (
            "[\n"
            '  ["id", "posX", "posY", "posZ"],\n'
            '  //["c3", 0.0, -1.60, 0.42],\n'
            '  ["c3", 0.0, -1.59, 0.43],\n'
            "]"
        )
        rows = list(core.iter_node_rows(arr))
        # only the active c3 row is yielded (commented one skipped)
        self.assertEqual([(nid, pos) for nid, pos, _ in rows], [("c3", (0.0, -1.59, 0.43))])

    def test_in_part_redefinition_is_last_wins(self) -> None:
        # Same node redefined lower in the same array -> the later one wins.
        part = (
            '"veh": {\n"slotType": "main",\n"nodes": [\n'
            '  ["id", "posX", "posY", "posZ"],\n'
            '  ["n1", 0.0, 0.0, 0.0],\n'
            '  ["n1", 1.0, 2.0, 3.0],\n'
            "]\n}"
        )
        index = core.build_part_body_index({"vehicles/veh/veh.jbeam": part})
        sel = core.resolve_selected_parts({"parts": {}}, {}, vehicle_id="veh", part_body_index=index)
        nodes = core.selected_node_positions_for_parts(sel, {}, index)
        self.assertEqual(nodes["n1"], (1.0, 2.0, 3.0))

    def test_child_part_overrides_parent_node(self) -> None:
        # Tree order: the child (deeper) part's node definition wins.
        parent = (
            '"veh": {\n"slotType": "main",\n"slots": [\n'
            '  ["type", "default", "description"],\n'
            '  ["addon", "addon", "Addon"],\n'
            "],\n"
            '"nodes": [\n'
            '  ["id", "posX", "posY", "posZ"],\n'
            '  ["shared", 0.0, 0.0, 0.0],\n'
            "]\n}"
        )
        child = (
            '"addon": {\n"slotType": "addon",\n"nodes": [\n'
            '  ["id", "posX", "posY", "posZ"],\n'
            '  ["shared", 9.0, 9.0, 9.0],\n'
            "]\n}"
        )
        index = core.build_part_body_index(
            {"vehicles/veh/veh.jbeam": "{" + parent + ",\n" + child + "}"}
        )
        sel = core.resolve_selected_parts({"parts": {}}, {}, vehicle_id="veh", part_body_index=index)
        nodes = core.selected_node_positions_for_parts(sel, {}, index)
        self.assertEqual(nodes["shared"], (9.0, 9.0, 9.0))
        # parent appears before child in merge order
        order = core.selected_parts_in_merge_order(sel)
        self.assertLess(order.index("veh"), order.index("addon"))


if __name__ == "__main__":
    unittest.main()
