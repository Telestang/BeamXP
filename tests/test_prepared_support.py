"""2026-11-09: Export adopts complete seat/exhaust work with exact source inputs."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_jbeam_structures import context_for
from test_seat_swaps import seats

from beamxp import hand_drive_core as core
from beamxp import jbeam_structures, seat_swaps
from beamxp.exhaust import service
from beamxp.prepared_support import prepare_support
from beamxp.source_structure_cache import source_graph_for_config


def example(tmp_path):
    documents = seats()
    context, selected = context_for(documents)
    context.project_dir = tmp_path
    selected["parts"] = list(documents)
    sources = {"alpha": "beta", "beta": "alpha", "alphabase": "betabase", "betabase": "alphabase"}
    inputs = SimpleNamespace(object_modes=dict.fromkeys(sources, core.MODE_MIRROR_STRUCTURAL),
                             structural_sources=sources, variant_targets={"config": core.HAND_RHD},
                             authored_groups={}, slot_pair_plans={})
    return context, inputs


def test_seats_share_source_graph_and_fresh_export_adopts_plans_and_graph(tmp_path, monkeypatch):
    context, inputs = example(tmp_path)
    expected_graph = source_graph_for_config(core, context, "config")[1]
    reader = Mock(side_effect=AssertionError("reparsed source graph"))
    monkeypatch.setattr(jbeam_structures, "_read_graph", reader)
    first = prepare_support(core, context, {}, "config", inputs=inputs)
    assert set(first[2]) == {"alpha", "beta"}
    fresh, fresh_inputs = example(tmp_path)
    monkeypatch.setattr(seat_swaps, "plan", Mock(side_effect=AssertionError("replanned seats")))
    monkeypatch.setattr(service, "prepare", Mock(side_effect=AssertionError("replanned exhaust")))
    restored = prepare_support(core, fresh, {}, "config", inputs=fresh_inputs)
    assert restored == first
    assert source_graph_for_config(core, fresh, "config")[1] == expected_graph
    restored[2].clear()
    assert prepare_support(core, fresh, {}, "config", inputs=fresh_inputs) == first


@pytest.mark.parametrize("change", ["mode", "source", "hand", "missing", "corrupt"])
def test_support_cache_recomputes_changed_or_missing_inputs(tmp_path, monkeypatch, change):
    context, inputs = example(tmp_path)
    prepare_support(core, context, {}, "config", inputs=inputs)
    context, inputs = example(tmp_path)
    if change == "mode":
        inputs.object_modes = dict.fromkeys(inputs.object_modes, core.MODE_SKIP)
    elif change == "source":
        text, path = context.part_body_index["alpha"]
        data = json.loads(text)
        data["alpha"]["information"]["name"] = "updated seat"
        context.part_body_index["alpha"] = json.dumps(data), path
    elif change == "hand":
        inputs.variant_targets["config"] = core.HAND_LHD
    else:
        artifact = next((tmp_path / "prepared" / "support").glob("*.pickle"))
        if change == "missing":
            artifact.unlink()
        else:
            artifact.write_bytes(b"partial")
    compute = Mock(wraps=seat_swaps.plan)
    monkeypatch.setattr(seat_swaps, "plan", compute)
    prepare_support(core, context, {}, "config", inputs=inputs)
    assert compute.call_count == 1
