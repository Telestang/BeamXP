"""BeamNG 0.40 random mesh choices: shown all at once, kept random when built.

2026-10-19. The engine's jbeam expression context copies Lua's math table
(lua/common/jbeam/expressionParser.lua getContext), so random is math.random:
random() a float in [0, 1), random(m) an integer 1..m, random(m, n) m..n.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.hand_drive_core import (
    evaluate_jbeam_expression,
    expression_alternatives,
    resolve_jbeam_row_alternatives,
    rewrite_random_mesh_expressions,
)

PERCHERON = "$=round(random()) == 0 and 'percheron_pto_panel_fill' or 'percheron_dash_storage'"


class RandomOutcomesTest(unittest.TestCase):
    def test_every_outcome_of_each_stock_form(self):
        self.assertEqual(expression_alternatives(PERCHERON), ["percheron_pto_panel_fill", "percheron_dash_storage"])
        self.assertEqual(
            expression_alternatives("$='haybale_square_haybits'..(round(random(4)))"),
            [f"haybale_square_haybits{n}" for n in range(1, 5)],
        )
        self.assertEqual(
            expression_alternatives("$= 'limo_tv_movie_' .. random(1,9)"),
            [f"limo_tv_movie_{n}" for n in range(1, 10)],
        )

    def test_random_has_no_single_value_outside_an_enumeration(self):
        self.assertIsNone(evaluate_jbeam_expression(PERCHERON, {}))
        self.assertEqual(expression_alternatives("$= 1 + 2"), [3])


class RowAlternativesTest(unittest.TestCase):
    def test_a_random_mesh_name_splits_the_row(self):
        row = f'["{PERCHERON}", ["percheron_cab"], []]'
        meshes = [sjson.decode(r)[0] for r in resolve_jbeam_row_alternatives(row)]
        self.assertEqual(meshes, ["percheron_pto_panel_fill", "percheron_dash_storage"])

    def test_random_options_and_numbers_take_their_first_outcome(self):
        limo = """["limo_tv", ["g"], [], {"tv_movie":"$= 'limo_tv_movie_' .. random(1,9)"}]"""
        self.assertEqual(len(resolve_jbeam_row_alternatives(limo)), 1)
        block = """["block_a", ["g"], [], {"rot":{"x":"$= round(random())*180", "y":0, "z":0}}]"""
        rows = resolve_jbeam_row_alternatives(block)
        self.assertEqual(len(rows), 1)
        self.assertEqual(sjson.decode(rows[0])[3]["rot"]["x"], 0)

    def test_a_row_without_random_is_unchanged(self):
        row = '["percheron_dashboard", ["percheron_dashboard"]]'
        self.assertEqual(resolve_jbeam_row_alternatives(row), [row])


CONVERTED = {"percheron_pto_panel_fill": "percheron_pto_panel_fill_xp_rhd",
             "percheron_dash_storage": "percheron_dash_storage_xp_rhd"}


class ConvertedRandomChoiceTest(unittest.TestCase):
    SECTION = f'[["mesh", "[group]:"], ["{PERCHERON}", ["percheron_cab"], []]]'
    BOTH = CONVERTED

    def test_the_clone_still_chooses_among_converted_meshes(self):
        row = sjson.decode(rewrite_random_mesh_expressions(self.SECTION, self.BOTH))[1]
        self.assertEqual(expression_alternatives(row[0]),
                         ["percheron_pto_panel_fill_xp_rhd", "percheron_dash_storage_xp_rhd"])

    def test_a_partly_converted_choice_is_left_as_authored(self):
        partial = {"percheron_pto_panel_fill": "percheron_pto_panel_fill_xp_rhd"}
        self.assertEqual(rewrite_random_mesh_expressions(self.SECTION, partial), self.SECTION)

    def test_export_discovers_and_retains_both_mesh_assets(self):
        # 2026-10-23: Exercise the ownership -> clone -> DAE-filter path;
        # testing the expression rewriter alone missed both export omissions.
        body = '"dashboard": {"slotType":"dashboard", "flexbodies":' + self.SECTION + '}'
        context = SimpleNamespace(part_mesh_names_cache={}, part_body_index={
            "dashboard": (body, "dashboard.jbeam")}, jbeam_texts={})
        names = core.part_mesh_names_for_context(context, "dashboard")
        self.assertTrue(set(CONVERTED) <= names)
        cloned = core.clone_part_for_target(
            body, "dashboard", core.HAND_RHD, None,
            {mesh: target for mesh, target in CONVERTED.items() if mesh in names},
            {}, {}, {}, {}, {},
        )
        row = sjson.decode('{' + cloned + '}')["dashboard_xp_rhd"]["flexbodies"][1]
        self.assertEqual(expression_alternatives(row[0]), list(CONVERTED.values()))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dashboard.jbeam").write_text('{' + cloned + '}', encoding="utf-8")
            wanted = core.generate_daes.__globals__["meshes_the_generated_jbeam_asks_for"](root)
            self.assertTrue(set(CONVERTED.values()) <= wanted)


if __name__ == "__main__":
    unittest.main()
