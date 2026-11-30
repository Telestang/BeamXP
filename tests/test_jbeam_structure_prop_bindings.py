"""2026-11-10: Geometric rebinding must retain a panel's authored prop frames."""

import pytest
from test_jbeam_structures import GAUGE_ART, context_for, rider_net

from beamxp import hand_drive_core as core
from beamxp.jbeam_structure_bindings import vertex_support_bindings
from beamxp.jbeam_structures import _read_graph


def support_with_prop(*, refs=("z", "n2", "n3"), suffix=":", owner="gauges", disabled=False, tolerance=.05):
    documents = rider_net()
    documents[owner]["props"] = [
        ["func", "mesh", "idRef" + suffix, "idX" + suffix, "idY" + suffix,
         "baseRotation", "rotation", "translation", "min", "max", "offset", "multiplier"],
        ["rpm", "needle", *refs, {}, {"z": -1}, {}, 0, 3000, -1500, 1,
         {"baseTranslationGlobal": {"x": 1, "y": .2, "z": .2}, "disable": disabled}],
    ]
    context, selected = context_for(documents)
    positions = core.selected_node_positions_for_config(context, "config")
    nodes, rows, *_ = _read_graph(core, context, selected, positions)
    after = {name: (-point[0], point[1], point[2]) if name.startswith("n") else point
             for name, point in positions.items()}
    edits, decisions = vertex_support_bindings(
        core, nodes, rows, after, lambda mesh: (1, -2), {"gauge_mesh"}, {"gauge_mesh"},
        set(), lambda row: GAUGE_ART, tolerance=tolerance,
    )
    return edits, decisions


@pytest.mark.parametrize("suffix", [":", ":nodes"])
def test_better_geometric_support_cannot_detach_panel_from_its_prop_frame(suffix):
    edits, decisions = support_with_prop(suffix=suffix)
    assert ("gauges", "flexbodies", 1) not in edits
    [decision] = decisions
    assert decision["status"] == "existing"
    assert decision["targetGroups"] == ["wide"]
    assert decision["supportChange"] > 0


def test_rebinding_can_keep_the_complete_prop_frame_in_a_smaller_group():
    edits, decisions = support_with_prop(refs=("n1", "n2", "n3"))
    assert edits[("gauges", "flexbodies", 1)] == {1: ["net"]}
    assert decisions[0]["status"] == "rebound"


def test_unsupported_original_binding_does_not_justify_splitting_the_prop_frame():
    # 2026-11-10: Keep the physical-support warning when no coherent group
    # meets the tolerance, rather than hiding it with an unrelated attachment.
    edits, decisions = support_with_prop(tolerance=0)
    assert not edits
    assert not decisions


@pytest.mark.parametrize("options", [{"owner": "frame"}, {"disabled": True}, {"refs": ("a", "b", "c")}])
def test_unrelated_or_disabled_prop_frames_do_not_block_existing_rebinding(options):
    edits, decisions = support_with_prop(**options)
    assert edits[("gauges", "flexbodies", 1)] == {1: ["net"]}
    assert decisions[0]["status"] == "rebound"
