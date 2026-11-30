"""2026-10-21: Actuator option changes for rigidly relocated JBeam assemblies."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence

MOTION_SECTIONS = frozenset({"hydros", "torsionbars", "torsionHydros"})
STEERING_INPUTS = frozenset({"steering", "steering_input"})


def _number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Unresolved or non-finite actuator option: {name}.")
    return float(value)


def _number_option(options: Mapping, name: str, default: float) -> float:
    return _number(options.get(name, default), name)


def _signed_torsion_options(options: Mapping) -> dict:
    updates = {}
    # 2026-10-21: stage2.lua processTorsionbars sends the signed preload and
    # both directional spring/damper coefficients to setTorsionbar. An
    # orientation-reversing isometry negates angular strain and its rate.
    preload = options.get("precompressionAngle", 0)
    if preload == "":
        preload = 0  # 2026-10-21: stage2's checkNum treats an empty reset as 0.
    preload = _number(preload, "precompressionAngle")
    if preload:
        updates["precompressionAngle"] = -preload
    for first, second, default in (("spring", "spring2", None), ("damp", "damp2", 0)):
        if second not in options:
            continue
        a = _number(options.get(first, default), first)
        b = _number(options[second], second)
        if a != b:
            updates[first], updates[second] = b, a
    return updates


def _centered_input(options: Mapping) -> None:
    center = _number_option(options, "inputCenter", 0)
    low = _number_option(options, "inputInLimit", -1)
    high = _number_option(options, "inputOutLimit", 1)
    if center != 0 or high <= 0 or not math.isclose(low, -high, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError("Reflected actuator requires a centered, symmetric input range.")


def _factor_key(options: Mapping) -> str | None:
    # 2026-10-21: nodeBeam.processHydros and stage2.processTorsionhydros give
    # extentFactor precedence over factor, and both override inputFactor.
    for key in ("extentFactor", "factor"):
        if key in options:
            _number(options[key], key)
            return key
    return None


def _angular_limits(options: Mapping) -> tuple[float, float, str, str]:
    low_key = "inExtent" if "inExtent" in options else "inLimit"
    high_key = "outExtent" if "outExtent" in options else "outLimit"
    low = _number_option(options, low_key, -1)
    high = _number_option(options, high_key, 1)
    if not low < 0 < high:
        raise ValueError("Reflected torsion actuator requires angular limits straddling zero.")
    return low, high, low_key, high_key


def motion_option_updates(
    section: str,
    effective: Mapping[str, object],
    reflected: bool = True,
    *, preserve_input_direction: bool = False,
) -> tuple[dict[str, object] | None, str]:
    """Return row-local updates, or None when the response cannot be proven.

    The caller verifies all node mappings, attachment motion, and constraint
    geometry. Header node references retain their order, including torsion axes.
    """
    if section not in MOTION_SECTIONS:
        return None, f"Unsupported motion section: {section}."
    if not reflected:
        return {}, "Translation preserves actuator coordinates and all control parameters."
    try:
        updates = _signed_torsion_options(effective) if section != "hydros" else {}
        if section == "torsionbars":
            return updates, "Signed angular preload and directional stiffness/damping follow reflection."

        source = effective.get("inputSource", "steering")
        if not isinstance(source, str) or not source or "$" in source:
            raise ValueError("Actuator input channel is unresolved.")
        steering = source in STEERING_INPUTS
        preserve_direction = steering or preserve_input_direction

        # 2026-10-21: hydros.lua init aliases steering to steering_input.
        # Driver steering must retain its vehicle-space turn direction, so
        # reflected steering follows S*q(-u). Other channels follow S*q(u).
        # Length is reflection-even; signed torsion displacement is odd.
        # 2026-11-22: Registered H-pattern X channels also follow S*q(-u)
        # so gear columns keep their original left/right order. Y stays S*q(u).
        if section == "hydros" and not preserve_direction:
            return {}, "Linear actuator length is unchanged by reflection for the same input."
        _centered_input(effective)
        factor_key = _factor_key(effective)
        if factor_key:
            factor = _number(effective[factor_key], factor_key)
        else:
            factor = _number_option(effective, "inputFactor", 1)
        if factor == 0:
            raise ValueError("Actuator factor is zero; its input response is degenerate.")

        if section == "hydros":
            updates[factor_key or "inputFactor"] = -factor
            return updates, ("Linear steering reverses its input response to preserve vehicle turn direction."
                             if steering else "Linear H-pattern response preserves the manual gate order.")

        # 2026-10-21: hydros.lua init/updateGFX use signed angular limits and
        # update decreases state at inRate and increases it at outRate.
        # For arbitrary channels a'(u)=-a(u); for steering a'(u)=-a(-u).
        # The second input sign cancels the angular sign on a symmetric curve.
        if "forceLimit" in effective:
            raise ValueError("Torsion forceLimit uses beam-stress feedback; its angular counterpart is unverified.")
        if not preserve_direction:
            updates[factor_key or "inputFactor"] = -factor
        if not factor_key:
            low, high, low_key, high_key = _angular_limits(effective)
            if low != -high:
                updates[low_key], updates[high_key] = -high, -low
        in_rate = _number_option(effective, "inRate", 2)
        out_rate = _number_option(effective, "outRate", in_rate)
        if in_rate < 0 or out_rate < 0:
            raise ValueError("Actuator rates must be non-negative.")
        if in_rate != out_rate:
            updates["inRate"], updates["outRate"] = out_rate, in_rate
        return updates, (
            "Signed angular response preserves steering direction."
            if steering else "Signed angular response preserves the manual H-pattern gate order."
            if preserve_input_direction else "Signed angular response follows the reflected actuator motion."
        )
    except ValueError as error:
        return None, str(error)


def option_replacements(
    header: Sequence[str],
    values: Sequence[object],
    updates: Mapping[str, object],
) -> dict[int, object]:
    """Return index edits; an index equal to len(values) appends an options cell."""
    if not updates:
        return {}
    if len(values) < len(header):
        raise ValueError("Cannot update an incomplete constraint row.")
    replacements = {}
    options = {}
    for key, value in updates.items():
        # 2026-10-21: tableSchema.lua processJbeamTableRow applies header
        # columns after inline options, so an inline override alone loses.
        if key in header:
            replacements[header.index(key)] = copy.deepcopy(value)
        else:
            options[key] = copy.deepcopy(value)
    if options:
        indexes = [index for index in range(len(header), len(values)) if isinstance(values[index], dict)]
        index = indexes[-1] if indexes else len(values)
        merged = copy.deepcopy(values[index]) if indexes else {}
        merged.update(options)
        replacements[index] = merged
    return replacements
