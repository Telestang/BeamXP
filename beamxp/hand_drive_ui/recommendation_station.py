"""2026-11-05: Conservative station-housing fallback for broad JBeam bindings."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from .recommendation_common import mesh_center
from .shared import core

_COLUMN = re.compile(r"(?:^|_)(?:steer(?:ing)?_?column|column_?(?:cover|housing))(?:_|$)")
_PEDAL_MOUNT = re.compile(r"(?:^|_)pedal_?(?:mount|support|bracket|box|base)(?:_|$)")
_PEDALS = frozenset({"brake", "throttle", "clutch"})


def _related(assembly, housing, control, config):
    if housing.part == control.part:
        return True
    if len(housing.nodes & control.nodes) >= 2:
        return True
    owners = assembly.nodes_by_config.get(config, {})
    return bool(control.nodes) and all(owners.get(node, (None,))[0] == housing.part for node in control.nodes)


def _near(first, second, limit):
    return all(abs(float(left) - float(right)) <= maximum for left, right, maximum in zip(first, second, limit))


def refine_station_housings(context, available, recommendations, assembly, reference, delta, *, target_ids=None):
    """Keep nearby, source-related wheel/pedal housings with their controls."""
    wheel = mesh_center(context, reference) if reference else None
    if wheel is None or delta <= 0:
        return recommendations
    available = set(available)
    rows = {str(row["object_id"]): row for row in recommendations if row.get("kind") == "single"}
    protected = {str(row[key]) for row in recommendations if row.get("kind") in {"pair", "equivalent"}
                 for key in ("object_id", "source_id") if row.get(key)}
    controls = defaultdict(list)
    for mesh in available:
        at = mesh_center(context, mesh)
        if at is None:
            continue
        for declaration in assembly.declarations_by_mesh.get(mesh, ()):
            if declaration.repeated_owner or declaration.unresolved:
                continue
            if declaration.func in _PEDALS or mesh == reference and declaration.func == "steering":
                for config in declaration.configs:
                    controls[config].append((declaration, at))
    housing_scopes, control_scopes = defaultdict(set), defaultdict(set)
    housing_roles = {}
    for mesh in sorted(available - protected - assembly.mechanical_steering_meshes):
        if _COLUMN.search(mesh.lower()):
            role, channels, tolerance = "steering column", {"steering"}, (.3, .5, .6)
        elif _PEDAL_MOUNT.search(mesh.lower()):
            role, channels, tolerance = "pedal mounting", _PEDALS, (.45, .35, .35)
        else:
            continue
        old = rows.get(mesh)
        if old is not None and old.get("mode") == core.MODE_SKIP:
            continue
        center = mesh_center(context, mesh)
        bounds = context.preview_by_id.get(mesh, {}).get("bounds")
        if center is None or bounds is None:
            continue
        extent = np.asarray(bounds[1]) - np.asarray(bounds[0])
        if not np.isfinite(extent).all() or max(extent) > .9:
            continue
        facts = assembly.declarations_by_mesh.get(mesh, ())
        occurrences = defaultdict(int)
        for fact in facts:
            for config in fact.configs:
                occurrences[config] += 1
        if any(count != 1 for count in occurrences.values()):
            continue
        for fact in facts:
            if fact.repeated_owner or fact.unresolved or fact.section != "flexbodies":
                continue
            for config in fact.configs:
                anchors = [(control, at) for control, at in controls[config]
                           if control.func in channels and _related(assembly, fact, control, config)
                           and _near(center, at, tolerance)]
                if not anchors:
                    continue
                housing_scopes[mesh].add(config)
                housing_roles[mesh] = role
                if role == "pedal mounting":
                    # 2026-11-05: A shared mount establishes the pedalbank's
                    # installation. Carry coexisting adjacent pedals together;
                    # a needle on the same broad frame is not a pedal.
                    for control, at in controls[config]:
                        if control.func in _PEDALS and _related(assembly, fact, control, config) and _near(center, at, tolerance):
                            control_scopes[control.mesh].add((mesh, config))
    changed = {}
    accepted = {mesh for mesh, scope in housing_scopes.items() if frozenset(scope) == assembly.configs(mesh)}
    for mesh, scope in housing_scopes.items():
        if target_ids is not None and mesh not in target_ids:
            continue
        if frozenset(scope) != assembly.configs(mesh):
            continue
        prior = rows.get(mesh, {})
        if prior.get("mode") == core.MODE_TRANSLATE and prior.get("offset", delta) == delta:
            continue
        changed[mesh] = {
            **prior, "kind": "single", "object_id": mesh, "source_id": "", "mode": core.MODE_TRANSLATE,
            "offset": delta, "equivalent": False, "pair_kind": "", "confidence": "med",
            "reason": f"{housing_roles[mesh]} shares source supports and remains next to its driver controls",
            "evidence": {"kind": "source_station_housing", "configs": sorted(scope)},
        }
    for mesh, offers in control_scopes.items():
        if target_ids is not None and mesh not in target_ids:
            continue
        scope = {config for housing, config in offers if housing in accepted}
        prior = rows.get(mesh)
        if (prior is None or prior.get("mode") != core.MODE_TRANSLATE
                or frozenset(scope) != assembly.configs(mesh) or prior.get("offset", delta) == delta):
            continue
        changed[mesh] = {**prior, "offset": delta,
                         "reason": "pedalbank preserves source spacing to its moving mounting",
                         "evidence": {"kind": "source_pedal_mount", "configs": sorted(scope)}}
    recommendations[:] = [changed.pop(str(row.get("object_id")), row) if row.get("kind") == "single" else row
                           for row in recommendations]
    recommendations.extend(changed[mesh] for mesh in sorted(changed))
    return recommendations
