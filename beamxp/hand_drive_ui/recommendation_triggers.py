"""2026-11-05: Recommend interaction placement from resolved source ownership."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

import numpy as np

from beamxp import transform_helpers
from beamxp.recommendation_progress import cancel_check

from .recommendation_archives import mesh_archive_stamps, track_shape_reads
from .recommendation_common import (
    CABIN_REAR_REACH,
    recommendation_matches,
    recommendation_text,
)
from .recommendation_controls import trigger_hosts
from .recommendation_geometry import geometry_for_ids
from .shared import core

_FIXED = (
    r"^door", r"^sunroof|sunvisor|^visor",
    r"cellinglight|ceilinglight|int_lights|domelight|^table",
)
_BODY_PANEL = (r"^hood|^bonnet", r"^trunk|^tailgate|^boot", r"latch|catch|^chargingcap|^fuelcap|^gascap")
_DRIVER_ACTIONS = frozenset({
    "activatestartermotor", "setignitionlevel3momentary", "toggle_headlights",
    "toggle_foglights", "toggle_hazard_signal", "toggleescmode", "horn",
    "parkingbrake", "parkingbrake_toggle", "parkingbrake_temporary", "shiftup", "shiftdown",
})
_VARIABLE = re.compile(r"\$[A-Za-z0-9_][A-Za-z0-9_.]*")
_SOURCE_SECTIONS = ("triggers2", "triggers", "props", "flexbodies", "nodes", "triggerEventLinks2")


@dataclass(frozen=True)
class TriggerSource:
    part: str
    highlights: frozenset[str]
    meshes: frozenset[str]
    frame_meshes: frozenset[str]
    actions: frozenset[str]
    passive: bool
    fitted_meshes: frozenset[str] | None = None


def _rows(body, section):
    return core.iter_jbeam_table_rows(transform_helpers.extract_named_array(body, section) or "[]")


def _strings(value):
    if isinstance(value, str):
        return frozenset({value}) if value and not value.startswith("$") else frozenset()
    if isinstance(value, (list, tuple)):
        return frozenset(item for item in value if isinstance(item, str) and item and not item.startswith("$"))
    return frozenset()


def _position_key(box):
    at = box.get("at") or box.get("centre")
    try:
        if at is None or len(at) != 3 or not np.isfinite(np.asarray(at, dtype=float)).all():
            return None
        return core.trigger_position_key(str(box.get("trigger") or ""), at)
    except (TypeError, ValueError):
        return None


def _instance_views(context, selected, dependencies, resolved):
    """2026-11-05: Reuse identical instance views without dropping component paths."""
    instances = core.selected_part_instances(selected)
    if not instances:
        return core.trigger_part_views(context, selected)
    result, seen = [], set()
    for instance in instances:
        part = str(instance.get("part_id") or "")
        found = getattr(context, "part_body_index", {}).get(part)
        if found is None and part and hasattr(context, "jbeam_texts"):
            found = core.part_body_for_context(context, part)
        if found is None:
            continue
        body = found[0]
        if body not in dependencies:
            if not any(f'"{section}"' in body for section in _SOURCE_SECTIONS[:2]):
                dependencies[body] = None
                continue
            sections = [transform_helpers.extract_named_array(body, section) for section in _SOURCE_SECTIONS]
            text = " ".join(section for section in sections if section)
            dependencies[body] = (frozenset(_VARIABLE.findall(text)), "$." in text) if any(sections[:2]) else None
        if dependencies[body] is None:
            continue
        names, dynamic = dependencies[body]
        options = core.part_instance_options(instance)
        option_text = " ".join(options)
        variables = core.part_instance_variable_scope(selected, instance)
        relevant = names | frozenset(_VARIABLE.findall(option_text))
        if dynamic or "$." in option_text:
            needed = variables.keys()
        else:
            needed = relevant & variables.keys()
            # 2026-11-05: The expression evaluator consumes flattened dotted
            # component keys; caching just `$components` loses enable/disable
            # differences between trims. Preserve parent/child dependencies too.
            for dependency in relevant - variables.keys():
                needed.update(name for name in variables
                              if name.startswith(dependency + ".") or dependency.startswith(name + "."))
        scope_key = tuple(sorted((name, repr(variables[name])) for name in needed))
        key = (body, options, scope_key)
        if key not in resolved:
            view = core.trigger_sections_as_instance(body, variables, options)
            # 2026-11-05: trigger_sections_as_instance places only the trigger
            # sections. Semantic evidence must use this same instance's linked
            # actions, mesh names and node frames, including disabled rows.
            for section in _SOURCE_SECTIONS[2:]:
                array = transform_helpers.extract_named_array(view, section)
                if not array or ('"$' not in array and '"disable"' not in array):
                    continue
                array = core.drop_disabled_rows(array, variables)
                if '"$' in array:
                    array = core.resolve_jbeam_row_strings(array, variables)
                view = transform_helpers.replace_array_region(view, section, lambda _text, value=array: value)
            resolved[key] = view
        view = resolved[key]
        if (part, view) not in seen:
            seen.add((part, view))
            result.append((part, view))
    return result


def _source_index(context, config_names, boxes):
    """Read each selected instance before joining on the table's position key."""
    index = getattr(context, "part_body_index", {})
    wanted = {_position_key(box) for box in boxes} - {None}
    cache_key = (id(index), len(index), tuple(config_names), frozenset(wanted))
    cached = getattr(context, "_recommendation_trigger_sources", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    result = {}
    views = []
    dependencies, resolved = {}, {}
    if config_names:
        # 2026-11-05: events.lua/processTriggers applies inherited node transforms
        # to global anchors. Joining raw part rows or a vehicle-wide node map
        # confuses identical ids mounted in different slots/configurations.
        check = cancel_check(context)
        for config in config_names:
            check()
            try:
                selected = core.selected_parts_for_config(context, config)
                positions = core.selected_node_positions_for_config(context, config)
                try:
                    fitted = frozenset(core.used_meshes_for_config(context, config))
                except (AttributeError, KeyError, TypeError, ValueError):
                    fitted = None
                views.extend((part, body, positions, fitted) for part, body in _instance_views(context, selected, dependencies, resolved))
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
    else:
        parts = {str(part) for box in boxes for part in box.get("parts", ())}
        views = [(part, index[part][0], getattr(context, "node_positions", {}), None) for part in sorted(parts) if part in index]
    from .trigger_source_evidence import trigger_source_evidence

    parsed = {}
    for part, body, positions, fitted in views:
        source_key = (part, body)
        if source_key not in parsed:
            props = list(_rows(body, "props"))
            meshes = frozenset(row["mesh"] for section in ("props", "flexbodies") for row in _rows(body, section)
                               if isinstance(row.get("mesh"), str) and not row["mesh"].startswith("$"))
            actions = {}
            # 2026-11-05: events.lua/processTriggerEventLinks consumes inputAction,
            # with an optional namespace. These are control roles, not mesh names.
            for row in _rows(body, "triggerEventLinks2"):
                trigger = row.get("triggerId:triggers2", row.get("triggerId"))
                action = row.get("inputAction")
                if isinstance(trigger, str) and isinstance(action, str):
                    actions.setdefault(trigger, set()).add(action.rsplit(":", 1)[-1].lower())
            passive = not any(row.get("id") for row in _rows(body, "nodes"))
            records = {}
            for section in ("triggers2", "triggers"):
                for row in _rows(body, section):
                    trigger = row.get("id")
                    if not isinstance(trigger, str):
                        continue
                    frame = tuple(row.get(key) for key in ("idRef:", "idX:", "idY:"))
                    frame_meshes = frozenset(prop["mesh"] for prop in props if isinstance(prop.get("mesh"), str)
                                            and all(frame) and frame == tuple(prop.get(key) for key in ("idRef:", "idX:", "idY:")))
                    # 2026-11-05: events.lua/processTriggers passes `mesh` directly
                    # to setHighlightMeshes. It identifies the actual clickable
                    # control even when its small surface lies inside a fascia.
                    records[trigger] = TriggerSource(part, _strings(row.get("mesh")), meshes,
                                                     frame_meshes, frozenset(actions.get(trigger, ())), passive)
            parsed[source_key] = records
        records = parsed[source_key]
        # 2026-11-05: Only a trigger's referenced node positions affect its
        # resolved frame. Reuse placement across trims with the same view and
        # anchors; unrelated suspension/wheel node differences are immaterial.
        _twinned, _refs, placements = trigger_source_evidence(body, positions)
        for trigger, (anchor, _centre) in placements:
            key = core.trigger_position_key(trigger, anchor)
            if key in wanted and trigger in records:
                result.setdefault(key, set()).add(replace(records[trigger], fitted_meshes=fitted))
        if not config_names:
            # 2026-11-05: Synthetic/import callers may supply boxes but no node
            # table. Owner + id is usable only without a resolved trim selection.
            for box in boxes:
                trigger = str(box.get("trigger") or "")
                key = _position_key(box)
                if not placements and part in box.get("parts", ()) and key is not None and trigger in records:
                    result.setdefault(key, set()).add(records[trigger])
    if hasattr(context, "__dict__"):
        context._recommendation_trigger_sources = (cache_key, result)
    return result


def _mesh_rows(recommendations):
    rows, swapped = {}, set()
    for row in recommendations:
        ids = [str(row[key]) for key in ("object_id", "source_id") if row.get(key)]
        if row.get("kind") == "equivalent":
            swapped.update(ids)
        elif row.get("kind") in {"single", "pair"}:
            rows.update(dict.fromkeys(ids, row))
    return rows, swapped


def _pose(mesh, rows, swapped):
    row = rows.get(mesh, {})
    fallback = core.MODE_MIRROR if mesh in swapped else core.MODE_SKIP
    mode = str(row.get("trigger_mode", row.get("mode", fallback)))
    if mode in {core.MODE_MIRROR_STRUCTURAL, core.MODE_MIRROR_POSITION}:
        mode = core.MODE_MIRROR
    if mode == core.MODE_REPLACE_SOURCE:
        mode = core.MODE_SKIP
    offsets = tuple(row.get(key) for key in ("offset", "offsetY", "offsetZ"))
    if mode == core.MODE_TRANSLATE and offsets[0] == 0 and not any(offsets[1:]):
        mode = core.MODE_SKIP
    if mode == core.MODE_SKIP:
        offsets = (None, None, None)
    return mode, offsets


def _consensus(meshes, rows, swapped):
    poses = {_pose(mesh, rows, swapped) for mesh in meshes}
    return next(iter(poses)) if len(poses) == 1 else None


def _surface_hosts(context, requests):
    """2026-12-01: Group the actual host candidates by shape before decoding any triangles."""
    from .recommendation_placement import _SurfaceQuery

    if not requests:
        return {}
    check = cancel_check(context)
    preview = getattr(context, "preview_by_id", {})
    variants = getattr(context, "variant_dependent_meshes", set())
    token = id(preview), frozenset(variants), mesh_archive_stamps(context)
    saved = getattr(context, "_recommendation_trigger_surfaces", None)
    if saved is None or saved[0] != token:
        saved = token, {}, {}
        context._recommendation_trigger_surfaces = saved
    answers, queries = saved[1:]
    keys = {index: (frozenset(meshes), tuple(point)) for index, (meshes, point) in requests.items()}
    pending, scopes = {}, {}
    for key in set(keys.values()) - answers.keys():
        check()
        meshes, point = key
        if meshes not in scopes:
            names = [mesh for mesh in meshes if mesh not in variants and preview.get(mesh, {}).get("bounds") is not None]
            bounds = np.asarray([preview[mesh]["bounds"] for mesh in names], dtype=float).reshape(-1, 2, 3)
            scopes[meshes] = names, bounds, np.linalg.norm(bounds[:, 1] - bounds[:, 0], axis=1)
        names, bounds, extents = scopes[meshes]
        gap = np.maximum(np.maximum(bounds[:, 0] - point, point - bounds[:, 1]), 0)
        pending[key] = [(names[i], extents[i]) for i in np.flatnonzero(np.linalg.norm(gap, axis=1) <= .04)]
    needed = {mesh for near in pending.values() for mesh, _extent in near}
    with track_shape_reads() as failures:
        surfaces = geometry_for_ids(context, needed) if needed else {}
    resolved = {}
    for key, near in pending.items():
        check()
        ranked = []
        for mesh, extent in near:
            surface = surfaces.get(mesh, {}).get("triangles")
            if surface is None or not len(surface):
                continue
            query_key = mesh, id(surface)
            if query_key not in queries:
                points = np.asarray(surface).reshape(-1, 3)
                # 2026-11-05: Reject the average of several fitted placements.
                matches = np.allclose([points.min(axis=0), points.max(axis=0)], preview[mesh]["bounds"], atol=.001, rtol=0)
                queries[query_key] = _SurfaceQuery(surface) if matches else None
            query = queries[query_key]
            if query is not None:
                distance = query.distance(key[1])
                if distance <= .04:
                    ranked.append((distance, extent, mesh))
        if ranked:
            closest = min(distance for distance, _extent, _mesh in ranked)
            resolved[key] = min((extent, distance, mesh) for distance, extent, mesh in ranked if distance <= closest + .006)[2]
        else:
            resolved[key] = None
    results = {index: answers[key] if key in answers else resolved[key] for index, key in keys.items()}
    if not failures:
        answers.update(resolved)
    return results


def _near_assembly(context, meshes, point):
    bounds = [getattr(context, "preview_by_id", {}).get(mesh, {}).get("bounds") for mesh in meshes]
    bounds = [np.asarray(bound, dtype=float) for bound in bounds if bound is not None]
    if not bounds:
        return False
    low = np.min([bound[0] for bound in bounds], axis=0)
    high = np.max([bound[1] for bound in bounds], axis=0)
    return np.linalg.norm(np.maximum(np.maximum(low - point, point - high), 0)) <= .12


def add_trigger_recommendations(context, available, config_names, recommendations, trigger_boxes, volume, wheel_y):
    """Append trigger rows after all mesh recommendations have reached their final pose."""
    available = frozenset(available)
    rows, swapped = _mesh_rows(recommendations)
    sources = _source_index(context, tuple(config_names), trigger_boxes) if context is not None else {}
    has_preview = context is not None and hasattr(context, "preview_by_id") and hasattr(context, "variant_dependent_meshes")
    fitted_scopes = [source.fitted_meshes for records in sources.values() for source in records if source.fitted_meshes is not None]
    fallback_available = available & frozenset().union(*fitted_scopes) if fitted_scopes else available
    boxes = []
    first_queries, fitted_queries = {}, {}
    for index, box in enumerate(trigger_boxes):
        key = _position_key(box)
        if key is None:
            continue
        name = str(box.get("trigger") or "").lower()
        protected = bool(box.get('twinned') or recommendation_matches(name, _FIXED))
        at = box.get("centre") or box.get("at")
        point = np.asarray(at, dtype=float)
        inside = volume is None or wheel_y is None or volume[0] <= point[1] <= wheel_y + CABIN_REAR_REACH
        if recommendation_matches(name, _BODY_PANEL) and not inside:
            protected = True
        records = sources.get(key, ())
        # 2026-11-05: A preview inventory includes unselected alternatives and
        # common cargo. Only meshes fitted by a trim producing this exact box
        # can host it; spatially overlapping optional art is not evidence.
        scopes = [record.fitted_meshes for record in records if record.fitted_meshes is not None]
        eligible = available & frozenset().union(*scopes) if scopes else available
        actions = frozenset(action for record in records for action in record.actions)
        highlights = frozenset(mesh for record in records for mesh in record.highlights) & eligible
        # 2026-11-18: An authoritative attachment can follow even on a paired
        # or normally stationary trigger. Unattached protected boxes stay put.
        if protected and not highlights:
            continue
        owner_meshes = frozenset(mesh for record in records for mesh in record.meshes) & eligible
        frame_meshes = frozenset(mesh for record in records for mesh in record.frame_meshes) & eligible
        boxes.append((index, box, key, point, inside, eligible, actions, records, highlights, owner_meshes))
        if has_preview:
            if highlights:
                if len(highlights) > 1 and _consensus(highlights, rows, swapped) is not None:
                    first_queries[index] = highlights, point
            else:
                if frame_meshes:
                    first_queries[index] = frame_meshes, point
                fitted_queries[index] = eligible if scopes else owner_meshes, point

    surface_hosts = _surface_hosts(context, first_queries)
    # 2026-12-01: A child may own the visible surface when the frame misses.
    # Resolve broader fitments only for those remaining boxes, together.
    surface_hosts.update(_surface_hosts(context, {index: query for index, query in fitted_queries.items()
                                                 if not surface_hosts.get(index)}))
    decisions = []
    for index, box, key, point, inside, eligible, actions, records, highlights, owner_meshes in boxes:
        host, pose, reason, confidence, review = None, None, "", "med", False
        if highlights:
            pose = _consensus(highlights, rows, swapped)
            if pose is None:
                reason, review = "highlighted controls have different transforms; choose this box's host", True
            else:
                host = next(iter(highlights)) if len(highlights) == 1 else surface_hosts.get(index)
                if host:
                    reason, confidence = f"JBeam highlights {host}; follows its final transform", "high"
                else:
                    pose, review = None, True
                    reason = "multiple highlighted controls; attachment is ambiguous"
        if pose is None and not review and has_preview:
            host = surface_hosts.get(index)
            if host:
                pose = _pose(host, rows, swapped)
                relation = "JBeam owner" if host in owner_meshes else "fitted configuration"
                reason, confidence = f"surface of {host}, confirmed by its {relation}", "high"
        # 2026-11-05: A passive, dedicated control panel may place its interaction
        # volume ahead of the surface. Ownership + inputAction + local bounds and
        # unanimous final transforms can establish its pose without a 4 cm hit.
        # A dashboard owning physical nodes or mixed consumers cannot do this.
        if (pose is None and not review and records and actions & _DRIVER_ACTIONS and owner_meshes
                and all(record.passive for record in records) and _near_assembly(context, owner_meshes, point)):
            pose = _consensus(owner_meshes, rows, swapped)
            if pose is not None:
                host = min(owner_meshes)
                reason = f"driver-control inputAction and dedicated owner follow {host}"
        decisions.append((index, box, key, eligible, actions, inside, host, pose, reason, confidence, review))
    unresolved = [item for item in decisions if item[7] is None and not item[10]]
    # 2026-11-05: Explicit highlights and scoped surfaces already resolve most
    # boxes. The broad fallback must not repeat filled-face searches for them.
    hosts = trigger_hosts(context, fallback_available, [item[1] for item in unresolved]) if has_preview and unresolved else {}
    hosts = {item[0]: hosts.get(ordinal) for ordinal, item in enumerate(unresolved)}
    for index, box, key, eligible, actions, inside, host, pose, reason, confidence, review in decisions:
        if pose is None and not review:
            host = hosts.get(index)
            if host in eligible:
                pose = _pose(host, rows, swapped)
                reason = f"follows the surface of {host}"
        host_text = recommendation_text(context, host) if host and hasattr(context, "objects") else str(host or "").lower()
        hood_release = inside and ("hoodrelease" in actions or bool(host and recommendation_matches(name, (r"^hood|^bonnet",))
                                  and recommendation_matches(host_text, (r"interior|dashboard|(?:^|_)dash(?:_|$)",))))
        if hood_release:
            pose, reason, confidence = (core.MODE_MIRROR, (None, None, None)), "interior hood release; crosses sides independently", "high"
            review = False
        # 2026-11-18: Retain the attachment, including later panel corrections
        # and manual mesh offsets, instead of freezing its current Move/Mirror.
        if host and pose is not None and not review:
            pose = core.MODE_FOLLOW, (None, None, None)
            reason = f"Follow {host}: {reason}"
        if pose is None:
            mode = core.MODE_SKIP if review or not inside else core.MODE_MIRROR
            pose = mode, (None, None, None)
            if not reason:
                reason = "driver inputAction in cabin; follows the fascia" if actions & _DRIVER_ACTIONS and inside else (
                    "cabin control; no unambiguous surface host" if inside else "outside the driver compartment; keeps its existing location")
            confidence = "low" if inside or review else "med"
        mode, offsets = pose
        recommendations.append({
            "kind": "trigger", "object_id": str(box.get("label") or box.get("trigger") or ""),
            "source_id": "", "mode": mode, "reason": reason, "confidence": confidence,
            "equivalent": False, "pair_kind": "", "trigger_key": box.get("key") or key,
            "host_id": host, "offset": offsets[0], "offsetY": offsets[1], "offsetZ": offsets[2],
            "review": review, "input_actions": sorted(actions),
        })
