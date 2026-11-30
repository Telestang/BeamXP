"""2026-11-07: Reuse source structure parsing across preview transform edits."""

import pickle


def source_graph_for_config(core, context, config):
    selected = core.selected_parts_for_config(context, config)
    positions = core.selected_node_positions_for_config(context, config)
    return positions, source_graph_for_selection(core, context, selected, positions)


def source_visual_rows_for_config(core, context, config):
    selected = core.selected_parts_for_config(context, config)
    positions = core.selected_node_positions_for_config(context, config)
    return positions, source_visual_rows_for_selection(core, context, selected, positions)


def source_visual_rows_for_selection(core, context, selected, positions):
    # 2026-11-08: Steering references and artifact keys read only visual rows.
    # Decoding the complete node/beam/document graph for them caused avoidable
    # allocations and GIL pauses on every transform, even with a warm cache.
    return pickle.loads(_source_graph_record(core, context, selected, positions)[2])


def source_graph_key(core, context, selected, positions):
    # 2026-11-09: The parser's source inputs also validate persisted support
    # plans. Transform choices are applied after this immutable source graph.
    parts = {str(instance.get("part_id") or "") for instance in core.selected_part_instances(selected)}
    bodies = tuple((part, core.part_body_for_context(context, part)) for part in sorted(parts))
    # 2026-11-29: Retain unresolved node declarations for graph error reports.
    return 6, bodies, pickle.dumps((selected, positions), protocol=5)


def remember_source_graph(context, record):
    records = getattr(context, "_source_structure_graphs", {})
    records.pop(record[0], None)
    records[record[0]] = record
    while len(records) > 1 and (len(records) > 4 or sum(len(r[1]) + len(r[2]) for r in records.values()) > 64 * 1024**2):
        records.pop(next(iter(records)))
    context._source_structure_graphs = records
    context._source_structure_graph = record


def _graph_artifact(context, key):
    from beamxp.prepared_build import identity

    digest = identity((key[0], key[1], pickle.loads(key[2])))
    return digest, context.project_dir / "prepared" / "source_graphs" / f"{digest}.pickle"


def publish_source_graph(context, record):
    from beamxp.jbeam_preparation import _atomic_write
    from beamxp.prepared_build import prune_records

    digest, path = _graph_artifact(context, record[0])
    if not path.is_file():
        _atomic_write(path, pickle.dumps((digest, record[1], record[2]), protocol=5))
        prune_records(path.parent, digest, 64)


def _source_graph_record(core, context, selected, positions):
    from beamxp.jbeam_structures import _read_graph

    key = source_graph_key(core, context, selected, positions)
    cached = getattr(context, "_source_structure_graph", None)
    if cached is None or cached[0] != key:
        cached = getattr(context, "_source_structure_graphs", {}).get(key)
    shared = getattr(context, "_share_source_graphs", False)
    if cached is None and shared:
        digest, path = _graph_artifact(context, key)
        try:
            saved, full, visual = pickle.loads(path.read_bytes())
            if saved == digest:
                cached = key, full, visual
        except (OSError, ValueError, TypeError, EOFError, pickle.UnpicklingError):
            pass
    if cached is None:
        inactive = []
        resolved = _read_graph(core, context, selected, positions, inactive_source_rows=inactive)
        visual = ([row for row in resolved[1] if row.section in {"props", "flexbodies"}], resolved[4])
        cached = key, pickle.dumps((resolved, inactive), protocol=5), pickle.dumps(visual, protocol=5)
        if shared:
            # 2026-11-09: Build stages and worker processes consume the same
            # source graph. Only exact source inputs identify this disk record.
            from beamxp.jbeam_preparation import _atomic_write
            from beamxp.prepared_build import prune_records

            digest, path = _graph_artifact(context, key)
            _atomic_write(path, pickle.dumps((digest, cached[1], cached[2]), protocol=5))
            prune_records(path.parent, digest, 64)
    remember_source_graph(context, cached)
    return cached


def source_graph_for_selection(core, context, selected, positions, *, inactive_source_rows=None):
    resolved, inactive = pickle.loads(_source_graph_record(core, context, selected, positions)[1])
    if inactive_source_rows is not None:
        inactive_source_rows.extend(inactive)
    return resolved
