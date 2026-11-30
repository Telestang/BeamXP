"""Translate an independently driven slider along its existing straight rail."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from beamxp.jbeam_structures import StructureRow


@dataclass
class SliderTravel:
    rail: StructureRow
    slider: StructureRow
    hydro: StructureRow
    prop: StructureRow
    anchors: set[str]
    before: float
    after: float
    stroke: float
    updates: dict[str, float]


def _controller_drives_lever(rows, documents, prop, hydro):
    # 2026-11-29: dualAxisLever.lua::init takes both electrics names from
    # the fitted controller. The lateral hydro and fore/aft prop must match.
    controllers = [r.effective for r in rows if r.section == "controller" and r.part == prop.part
                   and r.effective.get("fileName") == "propAnimation/dualAxisLever"]
    if len(controllers) != 1:
        return False
    controller = controllers[0]
    section = controller.get("name") or controller["fileName"]
    configs = [d[section] for d in documents.values() if section in d]
    if len(configs) != 1 or not isinstance(configs[0], dict):
        return False
    config = {**controller, **configs[0]}
    across = hydro.effective.get("inputSource")
    along = prop.effective.get("func")
    return (across == config.get("electricsNameXAxis", "dualAxisX")
            and along == config.get("electricsNameYAxis", "dualAxisY") and across != along)


def translated_slider(nodes, rows, documents, touched, names, transform, excluded, repeated):
    if transform[0] != 1 or len(names) != 1:
        return None
    sliders = [r for r in touched if r.section == "slidenodes"]
    if len(sliders) != 1:
        return None
    slider = sliders[0]
    node = next(iter(names))
    rail_name = slider.effective.get("railName")
    from beamxp.jbeam_structures import PHYSICAL_SECTIONS, _rail_mechanisms
    physical = [r for r in touched if r.section in PHYSICAL_SECTIONS]
    if len(physical) != 1 or physical[0].section != "hydros":
        return None
    hydro = physical[0]
    rails = next((r for name, r, s in _rail_mechanisms(rows) if name == rail_name and len(s) == 1), [])
    if len(rails) != 1 or nodes[node].groups or nodes[node].part != slider.part:
        return None
    rail = rails[0]
    ends = rail.effective.get("links:")
    if (not isinstance(ends, list) or len(ends) != 2 or any(not isinstance(n, str) or n not in nodes for n in ends)
            or rail.effective.get("broken:") or rail.effective.get("looped") or rail.effective.get("capped") not in (1, True)
            or rail.part != slider.part or hydro.part != slider.part or len(hydro.refs) != 2
            or slider.effective.get("attached", True) in (0, False)
            or slider.effective.get("fixToRail", True) in (0, False)
            or slider.effective.get("tolerance", 0) != 0):
        return None
    anchors = set(ends)
    driving = anchors.intersection(hydro.refs)
    if len(anchors) != 2 or node in anchors or len(driving) != 1 or node not in hydro.refs:
        return None
    anchor = driving.pop()
    other = next(n for n in ends if n != anchor)
    start, fixed, end = (nodes[n].position for n in (node, anchor, other))
    if any(math.dist(point[1:], fixed[1:]) > 1e-8 for point in (start, end)):
        return None
    # 2026-11-29: Only the dedicated slider moves. Reserve all stationary
    # prop frame nodes as well as the rail so competing plans cannot move them.
    frames = [r for r in touched if r.section == "props"]
    if len(frames) != 1:
        return None
    prop = frames[0]
    if (prop.part != slider.part or len(prop.refs) != 3 or len(set(prop.refs)) != 3
            or [key.split(":")[0] for key in prop.header[:5]] != ["func", "mesh", "idRef", "idX", "idY"]
            or {"baseTranslation", "baseTranslationGlobal", "baseTranslationGlobalRigid",
                "baseTranslationGlobalElastic", "translationOffset", "translationGlobal"}.intersection(prop.effective)
            or prop.effective.get("translationUseMeters")
            or not isinstance(prop.effective.get("translation"), dict)
            or prop.effective["translation"].get("x", 0) != 0):
        return None
    ref, x, y = (prop.effective.get(key) for key in prop.header[2:5])
    if ref != anchor or x != node or not isinstance(y, str) or y not in nodes or abs(nodes[y].position[0] - fixed[0]) > 1e-8:
        return None
    anchors.add(y)
    if any(not nodes[n].editable or nodes[n].part in excluded or repeated[nodes[n].part] != 1 for n in anchors):
        return None
    if not _controller_drives_lever(rows, documents, prop, hydro):
        return None
    # 2026-11-29: nodeBeam.lua/processHydros turns factor into a fraction of
    # the fitted length, or extentFactor into an absolute throw. hydros.lua
    # update/updateGFX advance the commanded length ratio per second.
    opts = hydro.effective
    key = "extentFactor" if "extentFactor" in opts else "factor"
    factor = opts.get(key)
    in_rate = opts.get("inRate", 2)
    rates = {"inRate": in_rate, "outRate": opts.get("outRate", in_rate),
             "autoCenterRate": opts.get("autoCenterRate", in_rate)}
    if (any(type(v) not in (int, float) or not math.isfinite(v) for v in [factor, *rates.values()])
            or min(rates.values()) <= 0 or factor == 0 or opts.get("beamPrecompression", 1) != 1
            or any(k in opts for k in ("forceLimit", "precompressionRange", "beamPrecompressionTime"))
            or opts.get("inputSource", "steering") in ("steering", "steering_input")
            or any(opts.get(k, v) != v for k, v in (("inputCenter", 0), ("inputInLimit", -1), ("inputOutLimit", 1)))
            or any("$" in str(hydro.raw.get(k, "")) for k in (key, *rates, "beamPrecompression",
                                                               "inputInLimit", "inputOutLimit", "inputCenter"))):
        return None
    direction = 1 if end[0] > fixed[0] else -1
    length = abs(end[0] - fixed[0])
    before = (start[0] - fixed[0]) * direction
    after = before + transform[1] * direction
    stroke = abs(factor) * (before if key == "factor" else 1)
    if min(before, after, length - before, length - after) <= stroke + 1e-8:
        return None
    ratio = before / after
    updates = {k: v * ratio for k, v in rates.items()}
    if key == "factor":
        updates[key] = factor * ratio
    return SliderTravel(rail, slider, hydro, prop, anchors, before, after, stroke, updates)
