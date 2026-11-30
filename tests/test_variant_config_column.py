"""Check trim labels and selection in the variants table and Config dropdown."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from beamxp import hand_drive_core as core
from beamxp.core.models import VariantInfo
from beamxp.hand_drive_ui import layout, variant_workflow
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin
from beamxp.hand_drive_ui.variant_workflow import VariantWorkflowMixin

TRIMS = {
    "326power": "326Power (A)",
    "facelift": "LC500 Facelift (A)",
    "rowen": "Rowen (A)",
}


class FakeContext:
    def __init__(self, variants: dict[str, str]) -> None:
        self.variants = {
            name: VariantInfo(
                name=name,
                pc_path=f"vehicles/lc500/{name}.pc",
                info_path=None,
                display_name=display,
            )
            for name, display in variants.items()
        }


class FakeTree:
    """Records what was inserted, in place of a Treeview."""

    def __init__(self) -> None:
        self.rows: dict[str, tuple] = {}
        self.metadata = {}
        self.selected = ()
        self.writes = []

    def selection(self) -> tuple:
        return self.selected

    def get_children(self, _parent: str = "") -> list[str]:
        return list(self.rows)

    def delete(self, iid: str) -> None:
        self.writes.append(("delete", iid))
        self.rows.pop(iid, None)

    def insert(self, _parent, _index, *, iid, values, **_options) -> None:
        self.writes.append(("insert", iid))
        self.rows[iid] = tuple(values)
        self.metadata[iid] = dict(_options, values=tuple(values))

    def item(self, iid, **options):
        if options:
            self.writes.append(("update", iid))
            self.metadata[iid].update(options)
            self.rows[iid] = self.metadata[iid]["values"]
        return self.metadata[iid]

    def exists(self, iid: str) -> bool:
        return iid in self.rows


class Harness(VariantWorkflowMixin):
    def __init__(self, variants: dict[str, str], build: str = core.BUILD_CONVERTED) -> None:
        self.context = FakeContext(variants)
        self.conversion = {
            "variants": {
                name: {"build": build, "sourceHandOverride": core.HAND_AUTO} for name in variants
            }
        }
        self.variant_tree = FakeTree()
        self.callbacks = {}
        self.sequence = 0

    def after(self, _delay, callback):
        self.sequence += 1
        self.callbacks[self.sequence] = callback
        return self.sequence

    def after_cancel(self, ident):
        self.callbacks.pop(ident, None)

    def flush(self):
        while self.callbacks:
            ident = next(iter(self.callbacks))
            self.callbacks.pop(ident)()

    # Cells whose content this test is not about.
    def _close_tree_combo_editor(self) -> None: ...
    def _restore_tree_order(self, _tree, _order) -> None: ...
    def _refresh_plate_summary(self) -> None: ...
    def _refresh_preview_outputs(self) -> None: ...
    def _row_tags(self, _index: int) -> tuple: return ()
    def _detected_hand_for_ui(self, _config_name: str) -> str: return core.HAND_LHD
    def _variant_stock_hand_label(self, *_args) -> str: return "LHD"
    def _variant_plate_label(self, *_args) -> str: return "Off (vehicle)"
    def _plate_part_label_for_ui(self, *_args) -> str: return "EU Flat"


def refresh(app: Harness) -> dict[str, tuple]:
    with patch.object(variant_workflow.plate_generator, "plate_part_label_for_config", return_value="EU Flat"):
        app._refresh_variants()
        app.flush()
    return app.variant_tree.rows


class VariantTableColumnTests(unittest.TestCase):
    def test_metadata_refresh_retains_unchanged_rows_order_and_selection(self):
        app = Harness(TRIMS)
        refresh(app)
        tree = app.variant_tree
        tree.selected = ("facelift",)
        tree.rows = dict(reversed(list(tree.rows.items())))
        order = list(tree.rows)
        tree.writes.clear()
        refresh(app)
        self.assertEqual(list(tree.rows), order)
        self.assertEqual(tree.selection(), ("facelift",))
        self.assertEqual(tree.writes, [])

    def test_newer_build_choice_wins_before_pending_table_paints(self):
        app = Harness(TRIMS)
        app._refresh_variants()
        self.assertFalse(app.variant_tree.rows)
        core.set_variant_build_mode(app.conversion["variants"]["facelift"], core.BUILD_OFF)
        app._refresh_variants()
        app.flush()
        self.assertEqual(app.variant_tree.rows["facelift"][0], "N")

    def test_build_cell_migrates_conversion_modes_without_losing_plate_settings(self) -> None:
        for mode in (core.BUILD_OFF, core.BUILD_CONVERTED, core.BUILD_ORIGINAL, core.BUILD_BOTH):
            with self.subTest(mode=mode):
                app = Harness({'trim': 'Trim'}, build=mode)
                settings = app.conversion['variants']['trim']
                settings.update(registration='KEEP 123', plate={'mode': 'set', 'setId': 'uk'})
                rows = refresh(app)
                enabled = mode in {core.BUILD_CONVERTED, core.BUILD_BOTH}
                self.assertEqual(rows['trim'][0], 'Y' if enabled else 'N')
                self.assertEqual(settings['build'], core.BUILD_CONVERTED if enabled else core.BUILD_OFF)
                self.assertEqual(settings['selected'], enabled)
                self.assertEqual(settings['registration'], 'KEEP 123')
                self.assertEqual(settings['plate'], {'mode': 'set', 'setId': 'uk'})
                _, outputs = app._output_config_sources_for_ui()
                self.assertEqual(list(outputs.values()), ['trim_rhd'] if enabled else [])

    def test_build_click_toggles_directly_without_opening_editor(self) -> None:
        toggled = []
        app = SimpleNamespace(
            context=object(),
            variant_tree=SimpleNamespace(identify_row=lambda y: 'trim', identify_column=lambda x: '#1'),
            _close_tree_combo_editor=lambda: None,
            _tree_body_click=lambda tree, event: True,
            _tree_column_name=lambda tree, column: 'build',
            _toggle_variant_selected=toggled.append,
        )
        self.assertEqual(PartsWorkflowMixin._variant_click(app, SimpleNamespace(x=1, y=1)), 'break')
        self.assertEqual(toggled, ['trim'])

    def test_the_config_cell_holds_the_display_name(self) -> None:
        rows = refresh(Harness(TRIMS))
        # Keyed by config name still: the row's identity is unchanged, only
        # what it shows.
        self.assertEqual(rows["facelift"][1], "LC500 Facelift (A)")
        self.assertEqual(rows["326power"][1], "326Power (A)")

    def test_the_raw_config_name_is_no_longer_a_cell(self) -> None:
        rows = refresh(Harness(TRIMS))
        self.assertNotIn("facelift", rows["facelift"])

    def test_a_trim_with_no_display_name_falls_back_to_its_config(self) -> None:
        rows = refresh(Harness({"oddball": ""}))
        self.assertEqual(rows["oddball"][1], "oddball")

    def test_every_row_fills_exactly_the_columns_the_table_has(self) -> None:
        # The values tuple is positional, so a column added or dropped on one
        # side only would silently shift every cell after it.
        columns = self._variant_columns()
        self.assertEqual(columns[1], "config")
        for values in refresh(Harness(TRIMS)).values():
            self.assertEqual(len(values), len(columns))

    @staticmethod
    def _variant_columns() -> tuple[str, ...]:
        import inspect
        import re

        source = inspect.getsource(layout.LayoutMixin._build_variant_panel)
        match = re.search(r"columns = \(([^)]*)\)", source)
        assert match is not None
        return tuple(part.strip().strip('"') for part in match.group(1).split(",") if part.strip())


class ConfigDropdownLabelTests(unittest.TestCase):
    def test_the_dropdown_labels_a_config_by_its_trim_name(self) -> None:
        app = Harness(TRIMS)
        choices, outputs = app._output_config_sources_for_ui()
        self.assertEqual(sorted(choices), ["326Power (A)", "LC500 Facelift (A)", "Rowen (A)"])
        # The label still resolves to the config it was built from.
        self.assertEqual(choices["LC500 Facelift (A)"], "facelift")
        self.assertEqual(outputs["LC500 Facelift (A)"], "facelift_rhd")

    def test_the_dropdown_agrees_with_the_table(self) -> None:
        app = Harness(TRIMS)
        table = {values[1] for values in refresh(app).values()}
        choices, _outputs = app._output_config_sources_for_ui()
        self.assertEqual(set(choices), table)

    def test_a_config_off_the_build_list_is_not_offered(self) -> None:
        app = Harness(TRIMS, build=core.BUILD_OFF)
        choices, _outputs = app._output_config_sources_for_ui()
        self.assertEqual(choices, {})

    def test_a_trim_with_no_display_name_keeps_the_old_label(self) -> None:
        # Falls back to the config name with the hand suffix trimmed, which is
        # what the label always was before display names were available.
        app = Harness({"sport_lhd": ""})
        self.assertEqual(app._output_config_sources_for_ui()[0], {"sport": "sport_lhd"})

    def test_a_real_trim_name_ending_in_a_hand_is_left_alone(self) -> None:
        # The suffix trim applies to config names only; "Sport LHD" is a name
        # the game shows and must survive intact.
        app = Harness({"sport": "Sport LHD"})
        self.assertEqual(app._output_config_sources_for_ui()[0], {"Sport LHD": "sport"})

    def test_all_namesakes_show_their_ids_even_when_only_one_is_enabled(self) -> None:
        names = ("2400ix_M", "2400ix_M_alt", "etki_career")
        app = Harness(dict.fromkeys(names, "2400ix (M)"))
        labels = {f"2400ix (M) [{name}]": name for name in names}
        self.assertEqual({row[1]: name for name, row in refresh(app).items()}, labels)
        choices, outputs = app._output_config_sources_for_ui()
        self.assertEqual(choices, labels)
        self.assertEqual(outputs, {label: name + "_rhd" for label, name in labels.items()})
        for name in names[:2]:
            core.set_variant_build_mode(app.conversion["variants"][name], core.BUILD_OFF)
        self.assertEqual(app._output_config_sources_for_ui()[0], {"2400ix (M) [etki_career]": "etki_career"})
        self.assertEqual({row[1]: name for name, row in refresh(app).items()}, labels)

    def test_authored_label_matching_a_qualified_label_stays_selectable(self) -> None:
        app = Harness({"early": "GT", "late": "GT", "custom": "GT [early]"})
        choices, _ = app._output_config_sources_for_ui()
        self.assertEqual(choices, {row[1]: name for name, row in refresh(app).items()})
        self.assertEqual(set(choices.values()), {"early", "late", "custom"})


if __name__ == "__main__":
    unittest.main()
