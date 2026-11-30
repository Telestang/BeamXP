"""2026-11-03: Whole-seat suspension transfer with side-stable occupants."""

import copy

import pytest
from test_jbeam_structures import context_for

from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.seat_swaps import ATTACHMENTS, _table_rows, occupant, plan, suspension_pair


def seats():
    documents = {"cab": {"slotType": "main", "nodes": [
        ["id", "posX", "posY", "posZ"], {"group": "floor"},
        ["mount_a", 1, 0, 0], ["mount_b", -1, 0, 0]]}}
    for part, side, x in (("alpha", "FL", 1), ("beta", "FR", -1)):
        points = [(x+.2, 0, 1), (x-.2, 0, 1), (x+.2, .5, 1), (x-.2, .5, 1),
                  (x+.2, .5, 2), (x-.2, .5, 2), (x, 1, 1.5)]
        variables = {"$seatID": side, "$TriggerHighlightMesh": part}
        variables.update({"$occupant_attachnode"+key: part+key for key in ATTACHMENTS})
        variables.update({"$occupant_camNode"+key: part+key for key in ("Ref", "Left", "Back")})
        nodes = [["id", "posX", "posY", "posZ"], {"nodeWeight": 5, "group": part},
                 *[[part+key, *point] for key, point in zip(ATTACHMENTS, points)],
                 {"nodeWeight": .3, "group": ""}, [part+"Ref", x, 0, .5],
                 [part+"Left", x+.3, 0, .5], [part+"Back", x, .3, .5]]
        mount = "mount_a" if x > 0 else "mount_b"
        documents[part] = {
            "slotType": part, "information": {"name": part},
            "slots2": [["name", "allowTypes", "denyTypes", "default", "description"],
                       ["occupant_"+side, ["seat_occupant"], [], "person", side, {"variables": variables}]],
            "nodes": nodes,
            "flexbodies": [["mesh", "[group]:"], [part, [part]], [part+"base", [part, "floor"]]],
            "beams": [["id1:", "id2:"], {"beamSpring": 500, "beamDamp": 100},
                      [part+"FL", mount], [part+"Ref", mount],
                      [part+"Ref", part+"Left"], [part+"Ref", part+"Back"]],
            "triangles": [["id1:", "id2:", "id3:"], [part+"FL", part+"FR", part+"RL"]],
        }
    documents["alpha"]["nodes"].extend([{"nodeWeight": 2, "group": "floor"}, ["slider", 1, 0, .7]])
    documents["alpha"]["beams"].extend([
        ["alphaFL", "slider", {"beamType": "|BOUNDED", "beamDamp": 450}],
        ["alphaFL", "slider", {"beamType": "|PRESSURED", "pressurePSI": 14, "beamDamp": 0}]])
    documents["alpha"]["rails"] = {"travel": {"links:": ["mount_a", "alphaFL"], "capped": True}}
    documents["alpha"]["slidenodes"] = [["id:", "railName"], ["slider", "travel", {"spring": 8100100}]]
    documents["alpha"]["torsionbars"] = [["id1:", "id2:", "id3:", "id4:"],
                                           ["alphaFL", "alphaFR", "mount_a", "slider", {"spring": 2500}]]
    documents["beta"]["beams"].append(["alphaFL", "betaFR", {"optional": True, "beamType": "|SUPPORT"}])
    return documents


def run(documents=None, *, modes=None, sources=None):
    documents = documents or seats()
    context, selected = context_for(documents)
    selected["parts"] = list(documents)
    sources = sources or {"alpha": "beta", "beta": "alpha", "alphabase": "betabase", "betabase": "alphabase"}
    modes = modes if modes is not None else dict.fromkeys(sources, core.MODE_MIRROR_STRUCTURAL)
    bodies = plan(core, context, "config", selected, modes, sources, "RHD")
    return {part: sjson.decode(body)[part] for part, body in bodies.items()}


def records(document, section):
    return [row for _, _, _, row in _table_rows(document.get(section))]


def test_suspension_moves_as_a_complete_mechanism_with_force_laws():
    output = run()
    assert "rails" not in output["alpha"]
    right = output["beta"]
    assert right["rails"]["travel"]["links:"] == ["mount_b", "betaFR"]
    sliders = records(right, "slidenodes")
    assert len(sliders) == 1 and sliders[0]["railName"] == "travel"
    nodes = {row["id"]: row for row in records(right, "nodes")}
    assert nodes[sliders[0]["id:"]]["posX"] == -1
    springs = [row for row in records(right, "beams") if row.get("beamType") == "|PRESSURED"]
    assert len(springs) == 1 and springs[0]["pressurePSI"] == 14 and springs[0]["beamDamp"] == 0
    assert records(right, "torsionbars")[0]["spring"] == 2500
    assert any(row.get("beamType") == "|BOUNDED" and row["beamDamp"] == 450 for row in records(right, "beams"))


def test_occupant_ids_attachments_and_camera_frame_keep_destination_conventions():
    original = seats()
    output = run(original)
    for part in ("alpha", "beta"):
        assert output[part]["slotType"] == original[part]["slotType"]
        before = copy.deepcopy(occupant(original[part]))
        before["variables"]["$TriggerHighlightMesh"] += "_xp_rhd"
        assert occupant(output[part]) == before
        old_camera = [r for r in records(original[part], "nodes") if r["id"].endswith(("Ref", "Left", "Back"))]
        new_camera = [r for r in records(output[part], "nodes") if r["id"].endswith(("Ref", "Left", "Back"))]
        assert new_camera == old_camera
    assert output["beta"]["information"]["name"] == "alpha"


def test_cross_seat_constraints_and_triangle_winding_follow_the_source():
    output = run()
    cross = [r for r in records(output["alpha"], "beams") if r.get("optional")]
    assert [(r["id1:"], r["id2:"]) for r in cross] == [("betaFR", "alphaFL")]
    triangle = records(output["beta"], "triangles")[0]
    assert [triangle[k] for k in ("id1:", "id2:", "id3:")] == ["betaFR", "betaRR", "betaFL"]
    bindings = records(output["beta"], "flexbodies")
    assert bindings[0]["mesh"] == "beta"
    group = bindings[0]["[group]:"][0]
    assert group.startswith("beamxp_seat_group_")
    assert group == next(r["group"] for r in records(output["beta"], "nodes") if r["id"] == "betaFR")


def test_published_tree_retains_driver_and_passenger_names_from_swapped_assemblies():
    from beamxp.conversion_family import publish

    documents = seats()
    documents['alpha']['information']['name'] = 'Driver Seat'
    documents['beta']['information']['name'] = 'Passenger Seat'
    documents['cab']['slots2'] = [['name', 'allowTypes', 'denyTypes', 'default', 'description'],
        ['alpha', ['alpha'], [], 'alpha', 'Front Left Seat'],
        ['beta', ['beta'], [], 'beta', 'Front Right Seat']]
    swapped = run(documents)
    documents['person'] = {'slotType': 'seat_occupant', 'information': {'name': 'Occupant'}}
    context, _selected = context_for(documents)
    context.part_body_index = core.build_part_body_index({'seats.jbeam': sjson.encode_beamng_json(documents)})
    identities = {core.generated_part_name(part, 'RHD'): (part, 'RHD') for part in swapped}
    bodies = [core.clone_part_for_target(sjson.encode_beamng_json({part: document})[1:-1],
        part, 'RHD', core.generated_part_name(part, 'RHD'), {}, {}, {}, {}, {}, {})
        for part, document in swapped.items()]
    before = sjson.decode('{' + ','.join(bodies) + '}')
    bodies, _configs, _manifest = publish(core, context, bodies, identities,
        [('config', 'RHD', {'mainPartName': 'cab', 'parts': {}})])
    output = sjson.decode('{' + ','.join(bodies) + '}')
    assert output['alpha_xp_rhd']['information']['name'] == 'Passenger Seat'
    assert output['beta_xp_rhd']['information']['name'] == 'Driver Seat'
    for part in identities:
        assert output[part]['nodes'] == before[part]['nodes']
        assert output[part].get('rails') == before[part].get('rails')
    assert documents['alpha']['information']['name'] == 'Driver Seat'
    assert documents['beta']['information']['name'] == 'Passenger Seat'


def test_partial_swap_is_rejected_and_skip_keeps_seats_unchanged():
    assert run(modes={}) == {}
    with pytest.raises(ValueError, match="every mesh"):
        run(modes={"alpha": core.MODE_MIRROR_STRUCTURAL})
    with pytest.raises(ValueError, match="reciprocal"):
        run(modes={"alpha": core.MODE_MIRROR_STRUCTURAL, "alphabase": core.MODE_MIRROR_STRUCTURAL})


def test_asymmetric_mount_or_camera_attached_to_seat_is_rejected():
    docs = seats()
    docs["cab"]["nodes"][-1][2] = .1
    with pytest.raises(ValueError, match="stationary mount"):
        run(docs)
    docs = seats()
    docs["alpha"]["beams"].append(["alphaRef", "alphaFL"])
    with pytest.raises(ValueError, match="camera frame is connected"):
        run(docs)


def test_external_node_consumers_and_unsupported_sections_are_rejected():
    docs = seats()
    docs["cab"]["beams"] = [["id1:", "id2:"], ["slider", "mount_a"]]
    with pytest.raises(ValueError, match="also consumes"):
        run(docs)
    docs = seats()
    docs["alpha"]["controller"] = [["fileName"], ["actuator"]]
    with pytest.raises(ValueError, match="unsupported sections"):
        run(docs)
    docs = seats()
    docs["cab"]["slidenodes"] = [["id:", "railName"], ["mount_a", "travel"]]
    with pytest.raises(ValueError, match="also consumes a rail"):
        run(docs)
    docs = seats()
    docs["alpha"]["slots2"].append(["addon", ["addon"], [], "addon", "Addon"])
    with pytest.raises(ValueError, match="additional child slots"):
        run(docs)


def test_suspension_recommendation_uses_the_occupant_and_rail_contract():
    docs = seats()
    assert suspension_pair(docs, "alpha", "beta")
    assert suspension_pair(docs, "alphabase", "betabase")
    docs["alpha"].pop("rails")
    assert not suspension_pair(docs, "alpha", "beta")


def test_validated_swap_is_the_only_exception_to_seat_clone_exclusion():
    from beamxp.hand_drive_parts.generation import _generated_clone_plan

    docs = {"seat_fixture": {"slotType": "seat_fixture", "flexbodies": [["mesh", "[group]:"], ["shell", ["seat"]]]}}
    context, selected = context_for(docs)
    selected["parts"] = list(docs)
    args = (context, selected, "RHD", "config", {"shell": core.MODE_MIRROR_STRUCTURAL}, {}, set())
    assert _generated_clone_plan(*args, required_structure_parts=set(docs)) == {}
    assert set(_generated_clone_plan(*args, required_structure_parts=set(docs), swapped_seat_parts=docs)) == set(docs)
