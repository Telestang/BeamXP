"""2026-11-05: Optional settings require agreement between real fitted poses."""
from __future__ import annotations

import copy
from collections import defaultdict

from beamxp import inactive_parts
from beamxp.optional_fitments import optional_fitments
from beamxp.recommendation_progress import cancel_check, report

from .recommendation_archives import (
    mesh_archive_stamps,
    report_shape_failures,
    track_shape_reads,
)
from .recommendation_fitment_context import fitment_context


def _mesh_rows(rows):
    result = {}
    for row in rows:
        if row.get("kind", "single") not in {"single", "pair", "equivalent"}:
            continue
        for field in ("object_id", "source_id"):
            if row.get(field):
                result[str(row[field])] = row
    return result


def _signature(row, mesh):
    if row is None:
        return "skip", "", False, (0.0, 0.0, 0.0)
    mode = str(row.get("mode", "skip"))
    source = str(row.get("source_id") or "")
    if source and source == mesh:
        source = str(row["object_id"])
    # 2026-11-05: This tolerance only removes floating-point evaluation noise;
    # different fitment offsets must never be averaged into a global setting.
    vector = tuple(round(float(row.get(field) or 0), 6) for field in ("offset", "offsetY", "offsetZ"))
    if mode not in {"translate", "mirror"}:
        vector = (0.0, 0.0, 0.0)
    return mode, source, bool(row.get("equivalent")), vector


def _explicit_offsets(core, context, rows, meshes):
    from .recommendation_engine import _delta_for_reference
    refs = {str(row["object_id"]) for row in rows if row.get("kind") == "steering"}
    if not refs:
        return rows
    center = core.estimated_vehicle_center_x(context, set(meshes), refs)
    delta = _delta_for_reference(context, min(refs), center)
    result = copy.deepcopy(rows)
    for row in result:
        if row.get("mode") == core.MODE_TRANSLATE and row.get("offset") is None:
            row["offset"] = delta
    return result


def _merge_votes(active_rows, targets, votes, textures, blocked):
    """Retain only one consistent pose and reciprocal source assignment."""
    active = _mesh_rows(active_rows)
    agreed, conflicts = {}, {}
    for mesh in sorted(targets - blocked):
        samples = votes.get(mesh, ())
        if not samples:
            continue
        if any(row is not None and row.get("mode") == "translate" and row.get("offset") is None
               for _witness, row in samples):
            conflicts[mesh] = "No equipped steering reference establishes its translation."
            continue
        choices = {_signature(row, mesh) for _witness, row in samples}
        if len(choices) != 1:
            conflicts[mesh] = "Equipped configurations require different transforms."
            continue
        rows = [row for _witness, row in samples if row is not None]
        if rows:
            # 2026-11-05: Consensus cannot make a weak source inference stronger.
            agreed[mesh] = copy.deepcopy(min(rows, key=lambda row: {"low": 0, "med": 1, "high": 2}.get(row.get("confidence"), 0)))
    emitted, result = set(), []
    for mesh, row in sorted(agreed.items()):
        if mesh in emitted:
            continue
        ids = {str(row[field]) for field in ("object_id", "source_id") if row.get(field)}
        incompatible = []
        for other in ids - {mesh}:
            expected = _signature(row, other)
            if other in targets:
                if other not in agreed or _signature(agreed[other], other) != expected:
                    incompatible.append(other)
            elif other not in active or _signature(active[other], other) != expected:
                incompatible.append(other)
        if incompatible:
            for member in ids & targets:
                conflicts[member] = "Its swap partner has no compatible global source assignment."
            continue
        result.append(row)
        emitted.update(ids)
        for member in sorted(ids & targets):
            source_textures = textures.get(member, ())
            samples = votes[member]
            if len(source_textures) == len(samples) and source_textures:
                result.append(copy.deepcopy(source_textures[0]))
    return result, conflicts


def _trigger_key(row):
    value = row.get("trigger_key") or row.get("key")
    return (str(value[0]), tuple(value[1])) if value else None


def _accepted_dependencies(active_rows, additions, requirements, conflicts):
    # 2026-11-05: A private fitment may change a host's own recommendation.
    # Following that pose is valid only if it also survives the global merge.
    while True:
        accepted = _mesh_rows([*active_rows, *additions])
        bad = {mesh for mesh, hosts in requirements.items() if mesh in accepted
               and any({_signature(accepted.get(host), host)} != signatures for host, signatures in hosts.items())}
        if not bad:
            return additions
        rejected = {member for row in additions if row.get("kind") != "texture"
                    and {row.get("object_id"), row.get("source_id")} & bad
                    for member in (row.get("object_id"), row.get("source_id")) if member}
        for mesh in rejected:
            conflicts[mesh] = "Its fitted host requires a different global transform."
        additions = [row for row in additions if not {row.get("object_id"), row.get("source_id")} & rejected]


def evaluate_fitment(core, context, witness, optional, blocked, active_rows, active_keys, recommend):
    """2026-11-11: Independent evidence; only the parent merges global votes."""
    targets = witness.targets & optional
    fitment = {"id": witness.id, "base_config": witness.base_config,
               "targets": sorted(targets), "positioned": [], "overrides": witness.overrides}
    if targets <= blocked:
        return {}, fitment, frozenset(), [], ()
    with track_shape_reads() as failures:
        resolved = fitment_context(core, context, witness)
    if failures:
        fitment["_unreadable_shapes"] = sorted(failures)
    unresolved = {mesh: reason for mesh, reason in resolved.unresolved.items() if mesh in targets}
    usable = (targets & resolved.meshes) - blocked
    fitment["positioned"] = sorted(usable)
    if not usable:
        return unresolved, fitment, usable, [], ()
    new_trigger_keys = {_trigger_key(box) for box in resolved.boxes if _trigger_key(box) not in active_keys}
    rows = recommend(resolved.context, sorted(resolved.meshes), (resolved.config_name,), list(resolved.boxes),
                     target_ids=usable, seed_rows=active_rows, trigger_keys=new_trigger_keys)
    rows = _explicit_offsets(core, resolved.context, rows, resolved.meshes)
    return unresolved, fitment, usable, rows, resolved.boxes


def include_optional_recommendations(core, context, object_ids, config_names, boxes, recommend):
    if not context.variants or getattr(context, "_recommendation_fitment_source", False):
        return recommend(context, object_ids, config_names, boxes)
    check = cancel_check(context)
    report("Finding fitted and optional meshes…")
    source_inventory = inactive_parts.inventory(core, context, check)
    optional = frozenset(source_inventory["meshes"])
    active_ids = sorted(set(object_ids) - optional - set(source_inventory.get("unavailable", ())))
    from .recommendation_workers import fitment_discovery

    with fitment_discovery(core, context, optional, config_names, recommend, optional_fitments) as discovered:
        active_rows = recommend(context, active_ids, config_names, boxes)
        from beamxp.single_seats import recommendation_rows
        active_rows = active_rows + recommendation_rows(core, context, config_names, active_rows)
        # 2026-11-12: Active rows are final here; optional consensus only adds
        # rows. Publish once so the loading UI can show earned transforms while
        # the private fitment workers finish. Never publish individual votes.
        if ready := getattr(context, "_recommendation_active_ready", None):
            ready(active_rows)
        if not optional:
            context._recommendation_optional_summary = {"requested": 0, "positioned": {}, "unresolved": {}, "conflicts": {}}
            return active_rows
        check()
        report("Checking optional parts in compatible configurations…")
        key = (id(context.objects), id(context.part_body_index), mesh_archive_stamps(context),
               tuple(config_names), tuple(active_ids), tuple(sorted(optional)),
               repr(active_rows), tuple(sorted(_trigger_key(box) for box in boxes or () if _trigger_key(box))))
        cached = getattr(context, "_recommendation_optional_result", None)
        if cached is not None and cached[0] == key:
            context._recommendation_optional_summary = copy.deepcopy(cached[2])
            return active_rows + copy.deepcopy(cached[1])
        inventory = discovered()
    active_explicit = active_rows
    if any(row.get("kind") == "steering" for row in active_rows):
        from .recommendation_placement import source_context
        active_explicit = _explicit_offsets(core, source_context(context), active_rows, active_ids)
    unresolved = dict(inventory.unresolved)
    votes, textures, trigger_votes = defaultdict(list), defaultdict(list), defaultdict(list)
    requirements = defaultdict(lambda: defaultdict(set))
    positioned, fitments = defaultdict(list), []
    failed_reads = set()
    active_keys = {_trigger_key(box) for box in boxes or ()}
    active_keys.update(_trigger_key(row) for row in active_rows if row.get("kind") == "trigger")
    from .recommendation_workers import fitted_results
    blocked = frozenset(inventory.unresolved)
    live = optional - blocked
    eligible = [witness for witness in inventory.witnesses if not witness.targets.isdisjoint(live)]
    results = iter(fitted_results(core, context, eligible, optional, blocked, active_explicit, active_keys, recommend))
    for witness in inventory.witnesses:
        check()
        if witness.targets.isdisjoint(live):
            # 2026-12-01: Discovery already excluded every target in this
            # fitment. Keep its audit entry without sending the vehicle to a worker.
            outcome = evaluate_fitment(core, context, witness, optional, blocked, active_explicit, active_keys, recommend)
        else:
            outcome = next(results)
        missing, fitment, usable, rows, fitted_boxes = outcome
        failed_reads.update(fitment.pop("_unreadable_shapes", ()))
        unresolved.update(missing)
        fitments.append(fitment)
        if not usable:
            continue
        by_mesh = _mesh_rows(rows)
        for mesh in sorted(usable):
            positioned[mesh].append(witness.id)
            row = by_mesh.get(mesh)
            votes[mesh].append((witness.id, row))
            if row is not None:
                seeds = {row["seed_id"]} if row.get("seed_id") else set()
                evidence = row.get("evidence")
                if isinstance(evidence, dict):
                    seeds.update(evidence.get("seeds", ()))
                for host in seeds - {mesh}:
                    requirements[mesh][host].add(_signature(by_mesh.get(host), host))
        for row in rows:
            if row.get("kind") == "texture" and row["object_id"] in usable:
                textures[row["object_id"]].append(row)
        triggers = {_trigger_key(row): row for row in rows if row.get("kind") == "trigger"}
        for box in fitted_boxes:
            trigger_key = _trigger_key(box)
            if trigger_key is not None and trigger_key not in active_keys:
                row = triggers.get(trigger_key)
                host = row.get("host_id") if row else None
                trigger_votes[trigger_key].append((witness.id, row, _signature(by_mesh.get(host), host)))
    additions, conflicts = _merge_votes(active_rows, optional, votes, textures, set(unresolved))
    additions = _accepted_dependencies(active_explicit, additions, requirements, conflicts)
    accepted = _mesh_rows([*active_explicit, *additions])
    rejected = set(unresolved) | set(conflicts)
    trigger_conflicts = []
    for trigger_key, samples in sorted(trigger_votes.items()):
        if (len({_signature(row, str(trigger_key)) for _witness, row, _host in samples}) != 1
                or any(row is not None and (row.get("mode") == "translate" and row.get("offset") is None
                       or row.get("host_id") and (row["host_id"] in rejected
                           or _signature(accepted.get(row["host_id"]), row["host_id"]) != host_pose))
                       for _witness, row, host_pose in samples)):
            trigger_conflicts.append(trigger_key)
            continue
        row = samples[0][1]
        if row is not None and row.get("host_id") not in rejected:
            additions.append(row)
    summary = {"requested": len(optional), "positioned": dict(positioned),
               "neutral": getattr(inventory, "neutral", {}), "unresolved": unresolved, "conflicts": conflicts,
               "fitments": fitments, "attempts": inventory.attempts, "trigger_conflicts": trigger_conflicts,
               "source_trigger_keys": sorted(trigger_votes)}
    context._recommendation_optional_summary = summary
    if failed_reads:
        report_shape_failures(failed_reads)
    else:
        context._recommendation_optional_result = key, copy.deepcopy(additions), copy.deepcopy(summary)
    return active_rows + additions
