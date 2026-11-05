"""2026-11-04: Internal placement corrections preserve settings and safe edits."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_preview_payload import context

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui import part_editing
from beamxp.hand_drive_ui.part_editing import PartEditingMixin
from beamxp.hand_drive_ui.recommendations_ui import RecommendationsUIMixin


class Harness(PartEditingMixin):
    def __init__(self, parts):
        self.conversion = {"parts": deepcopy(parts)}
        self.context = SimpleNamespace(objects={mesh: object() for mesh in parts})
        self.messages = []
        self.status_var = SimpleNamespace(set=self.messages.append)
        self.refreshes = []

    def _part_row_mesh_id(self, row):
        return str(row).split("@@", 1)[0]

    def _refresh_parts(self):
        self.refreshes.append("parts")

    def _update_detail(self):
        self.refreshes.append("detail")


@pytest.fixture
def prop_pivots(monkeypatch):
    pivots = {"switch": (.3, -2.4, 2.1), "second": (.2, -2.4, 2.1)}
    monkeypatch.setattr(part_editing.prop_origin_repair, "automatic_repairs", lambda *_: {})
    return pivots


@pytest.mark.parametrize("mode", [core.MODE_MIRROR_STRUCTURAL, core.MODE_REPLACE_SOURCE, core.MODE_MIRROR_POSITION])
def test_unsupported_edits_preserve_saved_placement_correction(prop_pivots, mode):
    app = Harness({"switch": {"mode": core.MODE_TRANSLATE, "propOriginRepair": True}})
    before = deepcopy(app.conversion)
    app._set_part_mode("switch", mode)
    assert app.conversion == before
    assert "unavailable for this mesh" in app.messages[-1]


@pytest.mark.parametrize("setter", ["_set_structural_pair", "_set_replace_source"])
def test_pair_source_with_repair_is_also_refused(prop_pivots, setter):
    app = Harness({
        "switch": {"mode": core.MODE_SKIP},
        "second": {"mode": core.MODE_TRANSLATE, "propOriginRepair": True},
    })
    before = deepcopy(app.conversion)
    getattr(app, setter)("switch", "second")
    assert app.conversion == before
    assert not app.refreshes
    assert "unavailable for this mesh" in app.messages[-1]


@pytest.mark.parametrize("mode", [core.MODE_MIRROR_STRUCTURAL, core.MODE_REPLACE_SOURCE, core.MODE_MIRROR_POSITION])
def test_automatic_placement_rejects_unsupported_edits_without_setting_a_flag(prop_pivots, monkeypatch, mode):
    monkeypatch.setattr(part_editing.prop_origin_repair, "automatic_repairs", lambda *_: prop_pivots)
    app = Harness({"switch": {"mode": core.MODE_MIRROR}})
    before = deepcopy(app.conversion)
    app._set_part_mode("switch", mode)
    assert app.conversion == before
    assert "unavailable for this mesh" in app.messages[-1]


@pytest.mark.parametrize("mode", [core.MODE_MIRROR_STRUCTURAL, core.MODE_REPLACE_SOURCE, core.MODE_MIRROR_POSITION])
def test_recommendations_preserve_repair_and_report_refused_pairing(prop_pivots, mode):
    class App(RecommendationsUIMixin, Harness):
        pass

    app = App({
        "switch": {"mode": core.MODE_TRANSLATE, "propOriginRepair": True},
        "second": {"mode": core.MODE_SKIP},
        "body": {"mode": core.MODE_SKIP},
    })
    summary = app._apply_recommendations([
        {"kind": "pair", "object_id": "second", "source_id": "switch", "mode": mode,
         "equivalent": True},
        {"kind": "single", "object_id": "body", "mode": core.MODE_MIRROR},
    ])
    assert app.conversion["parts"]["switch"] == {"mode": core.MODE_TRANSLATE, "propOriginRepair": True}
    assert app.conversion["parts"]["second"] == {"mode": core.MODE_SKIP}
    assert app.conversion["parts"]["body"]["mode"] == core.MODE_MIRROR
    assert not app.conversion.get("sidePairs")
    assert "Applied 1 recommendation(s)" in summary
    assert "skipped 1 recommendation(s)" in summary
    app._apply_structural_pair("second", "switch")
    assert app.conversion["parts"]["second"] == {"mode": core.MODE_SKIP}


def test_origin_repair_survives_save_load_and_import_without_changing_transform(tmp_path):
    ctx = context(tmp_path)
    conversion = core.base_conversion_config(ctx)
    assert conversion["parts"]["mesh_L"]["propOriginRepair"] is False
    conversion["parts"]["mesh_L"]["propOriginRepair"] = True
    saved = json.loads(core.save_conversion(ctx, conversion).read_text(encoding="utf-8"))
    assert saved["parts"]["mesh_L"]["propOriginRepair"] is True
    assert "propOriginRepair" not in saved["parts"].get("mesh_R", {})
    loaded = core.merge_with_current_inventory(ctx, saved)
    assert loaded["parts"]["mesh_L"]["propOriginRepair"] is True
    assert loaded["parts"]["mesh_L"]["mode"] == core.MODE_SKIP
    imported, counts = core.import_matching_conversion(ctx, core.base_conversion_config(ctx), saved)
    assert imported["parts"]["mesh_L"]["propOriginRepair"] is True
    assert counts["partImported"] >= 1
