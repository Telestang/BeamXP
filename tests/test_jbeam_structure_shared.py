from __future__ import annotations

import numpy as np
import pytest
from test_jbeam_structures import (
    BEAM_HEADER,
    NODE_HEADER,
    mock_surface_cloud,
    planned,
    rewritten,
    window_net,
)

from beamxp import hand_drive_core as core


def shared_mechanism():
    documents = window_net()
    documents["net"] = {
        "slotType": "net",
        "nodes": [NODE_HEADER, {"nodeWeight": 0.1, "group": ["mechanism", "broad"]},
                  ["n1", .7, .1, .1], ["n2", -.6, .3, .3], ["pin", 1, 1, 1],
                  {"group": "broad"}, ["pin_target", -1, 1, 1], ["p2", 1, 2, 1], ["p3", -1, 2, 1]],
        "flexbodies": [["mesh", "[group]:"], ["net_mesh", ["mechanism"]], ["cover", ["broad"]]],
        "beams": [BEAM_HEADER, {"beamSpring": 1200, "beamDamp": 15},
                  ["n1", "n2"], ["n1", "a"], ["n1", "b"], ["n2", "c"]],
    }
    return documents


def clouds(monkeypatch, cover=None):
    data = {
        "frame_mesh": np.array([[1, 0, 0], [-1, 0, 0], [1, .5, 0], [-1, .5, 0]]),
        "net_mesh": np.array([[.7, .1, .1], [-.6, .3, .3], [1, 1, 1]]),
        "cover": np.array([[1, 1, 1], [-1, 1, 1], [1, 2, 1], [-1, 2, 1]]) if cover is None else cover,
    }
    def read_cloud(_context, mesh, _placement, max_points=350):
        cloud = data.get(mesh)
        return None if cloud is None else cloud[:max_points]

    mock_surface_cloud(monkeypatch, read_cloud)
    return data


def test_shared_assembly_moves_only_asymmetric_nodes_and_rebinds_fixed_support(monkeypatch):
    documents = shared_mechanism()
    clouds(monkeypatch)
    plan, context = planned(documents)
    assert plan.positions == {"n1": (-.7, .1, .1), "n2": (.6, .3, .3)}
    output = rewritten(plan, context)
    binding = output["flexbodies"][1][1][0]
    assert binding.startswith("beamxp_binding_")
    assert output["flexbodies"][2] == documents["net"]["flexbodies"][2]
    assert output["nodes"][4] == documents["net"]["nodes"][4]  # Fixed source pin.
    assert binding in output["nodes"][6][-1]["group"]
    assert output["beams"][3:6] == [["n1", "a_target"], ["n1", "b_target"], ["n2", "c_target"]]
    decision = next(d for d in plan.decisions if d["status"] == "fixed")
    evidence = decision["attachments"]["sharedBinding"]
    assert evidence["fixedSupports"] == {"pin": "pin_target"}
    assert evidence["protectedMeshes"] == [{"part": "net", "mesh": "cover", "vertices": 4, "supportChange": 0.0}]


@pytest.mark.parametrize("problem", ["same_group", "nearby_cover", "unknown_cloud", "ambiguous_pin", "different_pin_mass", "prop"])
def test_shared_binding_exception_keeps_ambiguous_or_affected_dependencies_blocked(monkeypatch, problem):
    documents = shared_mechanism()
    data = clouds(monkeypatch)
    if problem == "same_group":
        documents["net"]["flexbodies"][2][1] = ["mechanism"]
    elif problem == "nearby_cover":
        data["cover"] = np.array([[.7, .1, .1]])
    elif problem == "unknown_cloud":
        data.pop("cover")
    elif problem == "ambiguous_pin":
        documents["net"]["nodes"].append(["duplicate", -1, 1, 1])
    elif problem == "different_pin_mass":
        documents["net"]["nodes"][6].append({"nodeWeight": 20})
    else:
        documents["net"]["props"] = [["func", "mesh", "idRef:", "idX:", "idY:"],
                                     ["constant", "indicator", "n1", "pin", "pin_target"]]
    plan, _ = planned(documents, symmetry_tolerance=.05)
    assert not plan.positions
    assert not plan.edits


def test_shared_binding_guard_checks_every_vertex_and_not_the_wider_tolerance(monkeypatch):
    data = clouds(monkeypatch)
    data["cover"] = np.concatenate([np.tile(data["cover"], (2000, 1)), [[.7, .1, .1]]])
    plan, _ = planned(shared_mechanism(), symmetry_tolerance=2)
    assert not plan.positions


def test_missing_physical_mount_still_rejects_shared_candidate(monkeypatch):
    documents = shared_mechanism()
    clouds(monkeypatch)
    documents["frame"]["nodes"][3][1] -= .5
    plan, _ = planned(documents)
    assert not plan.positions


def test_local_recovery_protects_a_consumer_on_the_same_group(monkeypatch):
    documents = shared_mechanism()
    documents['net']['nodes'][6].append({'group': ['mechanism', 'broad']})
    for index in (7, 8):
        documents['net']['nodes'][index].append({'group': ['mechanism', 'broad']})
    documents['net']['flexbodies'][2][1] = ['mechanism']
    clouds(monkeypatch, cover=np.array([[1, 1, 1], [-1, 1, 1]]))
    plan, _ = planned(documents)
    assert plan.positions == {'n1': (-.7, .1, .1), 'n2': (.6, .3, .3)}
    decision = next(d for d in plan.decisions if d['status'] == 'fixed')
    assert decision['attachments']['sharedBinding']['kind'] == 'local-support'


def test_local_recovery_compensates_a_configured_prop_frame(monkeypatch):
    documents = shared_mechanism()
    documents['net']['nodes'][6].append({'group': ['mechanism', 'broad']})
    for index in (7, 8):
        documents['net']['nodes'][index].append({'group': ['mechanism', 'broad']})
    documents['net']['flexbodies'][2][1] = ['mechanism']
    documents['net']['props'] = [['func', 'mesh', 'idRef:', 'idX:', 'idY:'],
                                 ['steering', 'wheel', 'n1', 'pin', 'pin_target',
                                  {'rotation': {'x': 0, 'y': 0, 'z': 0},
                                   'translation': {'x': 0, 'y': 0, 'z': 0}}]]
    clouds(monkeypatch, cover=np.array([[1, 1, 1], [-1, 1, 1]]))
    plan, _ = planned(documents, modes={'net_mesh': core.MODE_MIRROR, 'wheel': core.MODE_TRANSLATE},
                      magnitudes={'wheel': 1.4})
    assert plan.positions['n1'] == (-.7, .1, .1)
    fixed = next(d for d in plan.decisions if d['status'] == 'fixed')
    assert any(p.get('frameCompensated') for p in fixed['attachments']['sharedBinding']['protectedMeshes'])


def test_unknown_replacement_placement_cannot_use_shared_binding_exception(monkeypatch):
    clouds(monkeypatch)
    plan, _ = planned(shared_mechanism(), modes={"net_mesh": core.MODE_MIRROR, "cover": core.MODE_REPLACE_SOURCE})
    assert not plan.positions


def test_combined_plans_recheck_support_when_another_node_moves(monkeypatch):
    from beamxp import jbeam_structures as structures
    from beamxp.jbeam_structure_shared import shared_binding_support

    documents = shared_mechanism()
    documents["net"]["nodes"][7] = ["p2", .7, .1, .1, {"nodeWeight": 10}]
    data = clouds(monkeypatch, cover=np.array([[.7, .1, .1]]))
    plan, context = planned(documents)
    decision = next(d for d in plan.decisions if d["status"] == "fixed")
    nodes, rows, _, _, _ = structures._read_graph(
        core, context, context.selected_parts_cache["config"], core.selected_node_positions_for_config(context, "config"),
    )
    candidate = {"nodes": set(plan.positions), "transform": (-1, 0), "evidence": decision["attachments"]["sharedBinding"]}
    checked = shared_binding_support(
        core, nodes, rows, candidate, lambda mesh: (-1, 0) if mesh == "net_mesh" else None, set(),
        lambda row: data[row.effective["mesh"]], {"p2": (10, 10, 10)},
    )
    assert checked is None
