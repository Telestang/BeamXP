from __future__ import annotations

import copy
import math

import pytest

from beamxp.jbeam_structure_motion import motion_option_updates, option_replacements


def engine_actuator(section, authored, input_value):
    """2026-10-21: Independent transcription of stage2/nodeBeam + hydros.init/GFX."""
    row = copy.deepcopy(authored)
    angular = section == "torsionHydros"
    row.setdefault("inLimit", -1 if angular else 0)
    row.setdefault("outLimit", 1 if angular else 2)
    # 2026-10-21: Tests use a 1 m linear reference length; angular extents
    # already use the coordinate fed to obj.setTorsionbarAngle.
    row["inLimit"] = row.get("inExtent", row["inLimit"])
    row["outLimit"] = row.get("outExtent", row["outLimit"])
    row.setdefault("inputFactor", 1)
    if "extentFactor" in row:
        row["factor"] = row["extentFactor"]
    if "factor" in row:
        row["inLimit"] = (0 if angular else 1) - abs(row["factor"])
        row["outLimit"] = (0 if angular else 1) + abs(row["factor"])
        row["inputFactor"] = 1 if row["factor"] >= 0 else -1
    factor = row["inputFactor"]
    center_input = row.get("inputCenter", 0) * factor
    low_input = row.get("inputInLimit", -1) * factor
    high_input = row.get("inputOutLimit", 1) * factor
    if factor < 0:
        low_input, high_input = high_input, low_input
    middle = (low_input + high_input) / 2
    center = 0 if angular else 1
    if center_input >= middle:
        center += (row["outLimit"] - 1) * (center_input - middle) / (high_input - middle)
    else:
        center -= (1 - row["inLimit"]) * (middle - center_input) / (middle - low_input)
    upper_slope = (row["outLimit"] - center) / (high_input - center_input)
    lower_slope = (center - row["inLimit"]) / (center_input - low_input)
    command = min(max(input_value, low_input), high_input) * factor
    if command >= center_input:
        command = center - center_input * upper_slope + command * upper_slope
    else:
        command = center - center_input * lower_slope + command * lower_slope
    return command


def transformed(section, options, reflected=True):
    updates, reason = motion_option_updates(section, options, reflected)
    assert updates is not None, reason
    return {**options, **updates}


def advance(state, command, options, dt):
    # 2026-10-21: hydros.lua update uses inRate for decreasing physical state,
    # and outRate for increasing state, independently of electrical input sign.
    in_rate = options.get("inRate", 2)
    out_rate = options.get("outRate", in_rate)
    return max(state - in_rate * dt, command) if command < state else min(state + out_rate * dt, command)


@pytest.mark.parametrize("section", ["hydros", "torsionbars", "torsionHydros"])
def test_translation_preserves_even_expression_parameters(section):
    options = {"factor": "$travel", "inputSource": "$channel", "precompressionAngle": "$preload", "custom": {"x": 3}}
    original = copy.deepcopy(options)
    assert motion_option_updates(section, options, False)[0] == {}
    assert options == original


def test_passive_torsion_reflection_preserves_signed_force_law():
    options = {"spring": 1500, "spring2": 4500, "damp": 2, "damp2": 7,
               "precompressionAngle": 0.15, "precompressionTime": 2,
               "strength": 999999, "deform": 12345, "breakGroup": "hinge"}
    result = transformed("torsionbars", options)
    assert result["precompressionAngle"] == -0.15
    assert result["precompressionTime"] == options["precompressionTime"]
    assert result["strength"] == options["strength"]
    assert result["deform"] == options["deform"]
    assert result["breakGroup"] == "hinge"
    for strain in (-0.3, 0.2):
        for speed in (-0.1, 0.15):
            old_k = options["spring"] if strain > 0 else options["spring2"]
            new_k = result["spring"] if -strain > 0 else result["spring2"]
            old_c = options["damp"] if speed > 0 else options["damp2"]
            new_c = result["damp"] if -speed > 0 else result["damp2"]
            assert new_k * -strain + new_c * -speed == -(old_k * strain + old_c * speed)


def test_signed_torsion_geometry_is_odd_under_vehicle_reflection():
    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    def difference(a, b):
        return tuple(x - y for x, y in zip(a, b))

    def angle(points):
        one, two, three, four = points
        axis = difference(three, two)
        axis = tuple(value / math.sqrt(dot(axis, axis)) for value in axis)
        a, b = difference(one, two), difference(four, three)
        a = tuple(value - dot(a, axis) * axis[i] for i, value in enumerate(a))
        b = tuple(value - dot(b, axis) * axis[i] for i, value in enumerate(b))
        return math.atan2(dot(axis, cross(a, b)), dot(a, b))

    for theta in (-2.2, -0.5, 0.3, 1.9):
        points = [(0, 1, 0), (0, 0, 0), (1, 0, 0), (1, math.cos(theta), math.sin(theta))]
        reflected = [(-x, y, z) for x, y, z in points]
        assert angle(reflected) == pytest.approx(-angle(points))


@pytest.mark.parametrize("source", ["steering", "steering_input"])
def test_symmetric_steering_torsion_keeps_control_sign(source):
    # 2026-10-21: These numeric actuator settings occur in the selected
    # Percheron steering assembly; ownership is deliberately absent here.
    original = {"factor": -0.78, "inRate": 5, "outRate": 5, "spring": 1500000,
                "damp": 2, "strength": 1500000, "steeringWheelLock": 900, "inputSource": source}
    result = transformed("torsionHydros", original)
    assert result == original
    for u in (-1.5, -1, -0.3, 0, 0.25, 1, 1.5):
        assert engine_actuator("torsionHydros", result, u) == pytest.approx(-engine_actuator("torsionHydros", original, -u))


@pytest.mark.parametrize("source", ["steering_input", "cabTilt"])
@pytest.mark.parametrize("factor", [-0.8, 0.8])
def test_reflected_torsion_motion_preserves_direction_and_rates(source, factor):
    original = {"inputSource": source, "factor": factor, "inRate": 0.7, "outRate": 2.1}
    result = transformed("torsionHydros", original)
    old_state = new_state = 0
    for u in [0, 1, 1, 1, -1, -1, -1, 0, 0]:
        old_input = -u if source == "steering_input" else u
        old_command = engine_actuator("torsionHydros", original, old_input)
        new_command = engine_actuator("torsionHydros", result, u)
        assert new_command == pytest.approx(-old_command)
        old_state = advance(old_state, old_command, original, 0.1)
        new_state = advance(new_state, new_command, result, 0.1)
        assert new_state == pytest.approx(-old_state)


@pytest.mark.parametrize("source", ["steering_input", "doorPosition"])
@pytest.mark.parametrize("extents", [False, True])
def test_asymmetric_torsion_limits_are_negated_and_exchanged(source, extents):
    low_key, high_key = ("inExtent", "outExtent") if extents else ("inLimit", "outLimit")
    original = {"inputSource": source, low_key: -0.25, high_key: 0.9, "inputFactor": -1}
    result = transformed("torsionHydros", original)
    assert result[low_key] == -0.9
    assert result[high_key] == 0.25
    for u in (-2, -0.75, -0.1, 0, 0.1, 0.5, 2):
        old_input = -u if source == "steering_input" else u
        assert engine_actuator("torsionHydros", result, u) == pytest.approx(-engine_actuator("torsionHydros", original, old_input))


@pytest.mark.parametrize("section", ["hydros", "torsionHydros"])
def test_extent_factor_precedence_is_preserved(section):
    original = {"inputSource": "steering_input" if section == "hydros" else "doorPosition",
                "extentFactor": 0.6, "factor": -0.2, "inputFactor": 5}
    result = transformed(section, original)
    assert result["extentFactor"] == -0.6
    assert result["factor"] == -0.2
    assert result["inputFactor"] == 5
    for u in (-1, -0.2, 0, 0.2, 1):
        expected = engine_actuator(section, original, -u) if section == "hydros" else -engine_actuator(section, original, u)
        assert engine_actuator(section, result, u) == pytest.approx(expected)


@pytest.mark.parametrize("source", ["steering", "steering_input", "doorPosition"])
@pytest.mark.parametrize("parameters", [{"factor": 0.3}, {"inputFactor": -1, "inLimit": 0.7, "outLimit": 1.2}])
def test_linear_hydros_preserve_unsigned_length_response(source, parameters):
    original = {"inputSource": source, "inRate": 0.5, "outRate": 0.75, **parameters}
    result = transformed("hydros", original)
    assert result["inRate"] == original["inRate"]
    assert result["outRate"] == original["outRate"]
    old_state = new_state = 1
    for u in (-1, 0.5, 1, -0.75, 0):
        old_input = -u if source in {"steering", "steering_input"} else u
        old_command = engine_actuator("hydros", original, old_input)
        new_command = engine_actuator("hydros", result, u)
        assert new_command == pytest.approx(old_command)
        old_state = advance(old_state, old_command, original, 0.1)
        new_state = advance(new_state, new_command, result, 0.1)
        assert new_state == pytest.approx(old_state)


@pytest.mark.parametrize("option", [
    {"inputCenter": 0.2}, {"inputInLimit": 0}, {"inputFactor": 0},
    {"factor": "$unresolved"}, {"factor": float("nan")},
    {"inputSource": "$channel"}, {"inRate": -1}, {"forceLimit": 500},
])
def test_unproven_reflected_torsion_response_is_rejected(option):
    updates, reason = motion_option_updates("torsionHydros", option)
    assert updates is None
    assert reason


def test_option_writer_obeys_header_precedence_and_keeps_payload():
    header = ["id1:", "id2:", "factor"]
    row = ["a", "b", 0.3, {"factor": 99, "breakGroup": "steering", "custom": {"nested": 3}}]
    original = copy.deepcopy(row)
    edits = option_replacements(header, row, {"factor": -0.3, "inRate": 2})
    assert edits[2] == -0.3
    assert edits[3] == {"factor": 99, "breakGroup": "steering", "custom": {"nested": 3}, "inRate": 2}
    edits[3]["custom"]["nested"] = 4
    assert row == original


def test_option_writer_appends_after_complete_header():
    assert option_replacements(["id1:", "id2:"], ["a", "b"], {"inputFactor": -1}) == {2: {"inputFactor": -1}}
    with pytest.raises(ValueError, match="incomplete"):
        option_replacements(["id1:", "id2:"], ["a"], {"inputFactor": -1})
