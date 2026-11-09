"""2026-11-06: Carry compact mounted assemblies with asymmetric cabin panels."""
from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np

from beamxp.core import sjson
from beamxp.jbeam_structures import _node_links, _table_rows

from .recommendation_assemblies import _contains_expression
from .recommendation_geometry import geometry_for_ids
from .recommendation_placement import _mesh_rows, _SurfaceQuery, surface_samples
from .shared import core


def _link_value(value, variables):
    if not value.startswith("$="):
        if value.startswith("$.") or re.fullmatch(r"\$[A-Za-z0-9_]\w*(?:\.\w+)*", value):
            return core.resolve_jbeam_value(value, variables)
        return value
    expression = value[2:].strip()
    try:
        return core._evaluate_lua_expression(expression, variables)
    except (ValueError, TypeError, SyntaxError, KeyError):
        # 2026-11-06: Lua short-circuits a variable's fallback, including a
        # parenthesized concatenation used by occupant camera node references.
        # Keep this narrow; unsupported expressions remain unresolved.
        fallback = re.fullmatch(r"(\$[A-Za-z0-9_]\w*(?:\.\w+)*)\s+or\s+\((.+)\)", expression)
        if fallback:
            result = variables.get(fallback[1])
            if result is not None and result is not False:
                return result
            return core._evaluate_lua_expression(fallback[2], variables)
        raise


def _shell_asymmetry(context, mesh, center_x):
    """Locate substantial changed surface, independent of tessellation and UVs."""
    item = geometry_for_ids(context, [mesh]).get(mesh)
    if item is None:
        return np.empty((0, 3))
    cache = item.setdefault("cabin_asymmetry", {})
    if center_x not in cache:
        points, _boundary, area = surface_samples(item, 1024)
        reflected = points.copy()
        reflected[:, 0] = 2 * center_x - reflected[:, 0]
        distances = _SurfaceQuery(item["triangles"]).distances(reflected)
        changed = distances > .01
        fraction = float(np.mean(changed)) if len(changed) else 0.
        # 2026-11-06: Require physical displacement over 1 cm across at least
        # 1% of the panel and 25 cm². Surface distance tolerates unequal mesh
        # tessellation; texture asymmetry alone cannot move a mounted assembly.
        cache[center_x] = points[changed] if fraction >= .01 and area * fraction >= .0025 else np.empty((0, 3))
    return cache[center_x]


def _source_tables(context, part):
    cache = getattr(context, "_recommendation_cabin_source_tables", None)
    if cache is None:
        cache = context._recommendation_cabin_source_tables = {}
    if part in cache:
        return cache[part]
    found = core.part_body_for_context(context, part)
    try:
        document = sjson.decode(found[0]) if found else {}
        body = document.get(part, document)
    except (ValueError, TypeError):
        cache[part] = None
        return None
    if not isinstance(body, dict):
        cache[part] = None
        return None
    rows = []

    def collect(section, value):
        if isinstance(value, list) and value and isinstance(value[0], list):
            for _index, _header, _values, effective in _table_rows(value):
                links = _node_links(effective)
                if links:
                    rows.append((section, {**{key: effective[key] for key in links},
                                           **{key: effective[key] for key in ("disable", "variables") if key in effective}}))
        elif isinstance(value, dict):
            links = _node_links(value)
            if links:
                rows.append((section, {**{key: value[key] for key in links},
                                       **{key: value[key] for key in ("disable", "variables") if key in value}}))
            for key, nested in value.items():
                if key not in links:
                    collect(section, nested)

    # 2026-11-06: links.lua/prepareLinksDestructive accepts node links in any
    # section, including nested rails. Inspect all incident references, even
    # those authored by another selected part; only ordinary beams can prove
    # this bounded attachment. meshs.lua/processFlexbodies consumes the bound
    # node groups separately, checked by the caller.
    for section, value in body.items():
        collect(section, value)
    forbidden = any(body.get(section) for section in (
        "props", "hydros", "torsionHydros", "rails", "rails2", "slidenodes", "controller", "occupantSlots",
    )) or "seat_occupant" in json.dumps(body.get("slots2", body.get("slots", ())))
    forbidden |= any(row.get("couplerTag") not in (None, "", False)
                     for _i, _h, _v, row in _table_rows(body.get("nodes", ())))
    cache[part] = rows, forbidden
    return cache[part]


def _mount_boundary(context, config, part, own_nodes, nodes):
    """A connected private support whose only external links are cabin beams."""
    selected = core.selected_parts_for_config(context, config) if config else {"parts": set(context.part_body_index)}
    source = _source_tables(context, part)
    if source is None or source[1]:
        return None
    cache = getattr(context, "_recommendation_cabin_resolved_links", None)
    if cache is None:
        cache = context._recommendation_cabin_resolved_links = {}
    graph, boundary = defaultdict(set), set()
    for instance in core.selected_part_instances(selected):
        owner = str(instance.get("part_id") or "")
        source = _source_tables(context, owner)
        if source is None:
            return None
        options = core.part_instance_options(instance)
        variables = core.part_instance_variable_scope(selected, instance)
        key = owner, options, json.dumps(variables, sort_keys=True, default=str)
        if key not in cache:
            inherited = {}
            for option in options:
                try:
                    inherited.update(sjson.decode(option))
                except (ValueError, TypeError):
                    continue
            resolved = []
            for section, row in source[0]:
                effective = {**inherited, **row}
                if _contains_expression(effective):
                    try:
                        effective = sjson.decode(core.resolve_jbeam_row_strings(json.dumps(effective), variables))
                    except (ValueError, TypeError):
                        pass
                # 2026-11-06: variables.lua/resolveJbeamVarString yields nil
                # for a missing variable. The general text rewriter retains
                # that token for export; this reference audit needs its actual
                # value so an unrelated invalid source link is not uncertainty.
                # Unsupported expressions still remain unknown and fail closed.
                for field, values in _node_links(effective).items():
                    result = []
                    for value in values:
                        if value.startswith("$"):
                            try:
                                value = _link_value(value, variables)
                            except (ValueError, TypeError, SyntaxError, KeyError):
                                pass
                        result.append(value)
                    effective[field] = result
                if effective.get("disable") is True or isinstance(effective.get("variables"), dict) and effective["variables"].get("disable") is True:
                    continue
                links = _node_links(effective)
                refs = frozenset(node for values in links.values() for node in values if node)
                resolved.append((section, refs, _contains_expression(links)))
            cache[key] = tuple(resolved)
        for section, refs, unknown in cache[key]:
            if unknown:
                return None
            if not refs & own_nodes:
                continue
            if section != "beams" or len(refs) != 2 or not refs <= nodes.keys():
                return None
            left, right = sorted(refs)
            if left in own_nodes and right in own_nodes:
                graph[left].add(right)
                graph[right].add(left)
            else:
                boundary.update(refs - own_nodes)
    if len(boundary) < 3:
        return None
    reached, pending = set(), [min(own_nodes)]
    while pending:
        node = pending.pop()
        if node not in reached:
            reached.add(node)
            pending.extend(graph[node] - reached)
    return frozenset(boundary) if reached == own_nodes else None


def _vector(row):
    return tuple(float(row.get(key) or 0.) for key in ("offset", "offsetY", "offsetZ"))


def refine_cabin_attachments(context, available, recommendations, assembly, evidence, center_x=0., *, target_ids=None):
    """Extend accepted cabin reflections through a compact physical mount."""
    rows = _mesh_rows(recommendations)
    declarations = assembly.declarations_by_mesh
    hosts = {mesh: row for mesh, row in rows.items()
             if row.get("kind", "single") == "single" and row.get("mode") == core.MODE_MIRROR
             and row.get("cabin_candidate") and not row.get("source_id")
             and mesh not in context.variant_dependent_meshes
             and declarations.get(mesh) and all(d.section == "flexbodies" and len(d.nodes) >= 24
                 and not (d.repeated_owner or d.unresolved or d.placed) for d in declarations[mesh])}
    if not hosts:
        return
    available = frozenset(available)
    per_part = defaultdict(list)
    for facts in declarations.values():
        for fact in facts:
            per_part[fact.part].append(fact)
    proposals = defaultdict(list)
    for part, facts in sorted(per_part.items()):
        meshes = frozenset(d.mesh for d in facts)
        if (not 1 <= len(meshes) <= 8 or not meshes <= available
                or meshes & context.variant_dependent_meshes
                or target_ids is not None and not meshes & target_ids
                or any(d.section != "flexbodies" or d.repeated_owner or d.unresolved or d.placed for d in facts)
                or any(evidence.funcs(mesh) or mesh in evidence.mirror_meshes for mesh in meshes)
                or any(rows[m].get("kind", "single") != "single" or rows[m].get("mode") != core.MODE_MIRROR
                       for m in meshes if m in rows)):
            continue
        bounds = [context.preview_by_id.get(mesh, {}).get("bounds") for mesh in sorted(meshes)]
        if any(value is None for value in bounds):
            continue
        bounds = np.asarray(bounds, dtype=float)
        low, high = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
        if not np.isfinite(bounds).all() or np.any(high - low > .8):
            continue
        configs = frozenset(config for d in facts for config in d.configs) or frozenset({""})
        accepted = []
        for config in sorted(configs):
            nodes = assembly.nodes_by_config.get(config, {})
            own = frozenset(node for node, (owner, _groups) in nodes.items() if owner == part)
            scoped = [d for d in facts if config in d.configs or not d.configs]
            if (not 1 <= len(own) <= 16 or not own <= set().union(*(d.nodes for d in scoped))
                    or any(d.part != part and d.nodes & own and (config in d.configs or not d.configs)
                           for group in declarations.values() for d in group)):
                break
            candidates = []
            for host, row in hosts.items():
                if host in meshes:
                    continue
                support = [d for d in declarations[host] if config in d.configs or not d.configs]
                if not support:
                    continue
                host_nodes = frozenset().union(*(d.nodes for d in support))
                if (own & host_nodes or not all(d.nodes - own and d.nodes - own <= host_nodes for d in scoped)
                        or not any(d.nodes & own for d in scoped)):
                    continue
                host_bounds = context.preview_by_id.get(host, {}).get("bounds")
                if host_bounds is None:
                    continue
                hb = np.asarray(host_bounds, dtype=float)
                if not (np.all(low >= hb[0] - .02) and np.all(high <= hb[1] + .02)):
                    continue
                changed = _shell_asymmetry(context, host, center_x)
                if not len(changed) or not np.any(np.linalg.norm(np.maximum(np.maximum(low - changed, changed - high), 0), axis=1) <= .05):
                    continue
                boundary = _mount_boundary(context, config, part, own, nodes)
                if boundary is not None and boundary <= host_nodes:
                    candidates.append((host, row))
            if not candidates or len({_vector(row) for _host, row in candidates}) != 1:
                break
            accepted.append(candidates)
        if len(accepted) != len(configs):
            continue
        candidates = [candidate for choices in accepted for candidate in choices]
        if len({_vector(row) for _host, row in candidates}) != 1:
            continue
        host, seed = min(candidates, key=lambda value: value[0])
        if any(_vector(rows[mesh]) != _vector(seed) for mesh in meshes if mesh in rows):
            continue
        for mesh in sorted(meshes):
            if mesh in rows or target_ids is not None and mesh not in target_ids:
                continue
            proposals[mesh].extend(candidates)
    for mesh, choices in sorted(proposals.items()):
        if len({_vector(row) for _host, row in choices}) != 1:
            continue
        host, seed = min(choices, key=lambda value: value[0])
        recommendations.append({"kind": "single", "object_id": mesh, "source_id": "",
            "mode": core.MODE_MIRROR, "confidence": "high", "equivalent": False, "pair_kind": "",
            "reason": f"mounted assembly follows asymmetric cabin panel {host}",
            "seed_id": host, "evidence": {"kind": "cabin mounting beams", "seeds": sorted({name for name, _row in choices})},
            **{key: seed[key] for key in ("offset", "offsetY", "offsetZ") if key in seed}})
