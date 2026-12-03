"""2026-11-07: Reuse source structure parsing across preview transform edits."""

import pickle


def source_graph_for_config(core, context, config):
    selected = core.selected_parts_for_config(context, config)
    positions = core.selected_node_positions_for_config(context, config)
    return positions, source_graph_for_selection(core, context, selected, positions)


def source_visual_rows_for_config(core, context, config):
    from beamxp.source_analysis_inputs import source_analysis_inputs

    inputs = source_analysis_inputs(context)
    selected = core.selected_parts_for_config(context, config)
    positions = core.selected_node_positions_for_config(context, config)
    rows, errors = [], []
    for instance in core.selected_part_instances(selected):
        part = str(instance.get("part_id") or "")
        found = core.part_body_for_context(context, part)
        if not found:
            errors.append(part)
            continue
        inherited = core.part_instance_options(instance)
        flexbody_options = instance.get("flexbody_options", "")
        variables = core.part_instance_variable_scope(selected, instance)
        visuals, nodes, unreadable = inputs.get(
            core, ("visual_rows", part), (found[0], *inherited, flexbody_options), variables,
            lambda part=part, source=found[0], inherited=inherited, variables=variables, pose=flexbody_options:
                _visual_part(core, part, source, inherited, variables, pose))
        rows.extend(visuals)
        errors.extend([part] * (unreadable + sum(name not in positions for name in nodes)))
    return positions, (rows, errors)


def _visual_part(core, part, source, inherited, variables, flexbody_options):
    from beamxp.jbeam_structures import _read_part_rows

    _, rows, errors = _read_part_rows(core, part, source, inherited, variables, visual_only=True,
                                      flexbody_options=flexbody_options)
    return ([row for row in rows if row.section != "nodes"],
            tuple(row.effective.get("id") for row in rows if row.section == "nodes"), errors)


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
    # 2026-12-03: Visual rows now carry pose defaults from earlier fitted parts.
    return 7, bodies, pickle.dumps((selected, positions), protocol=5)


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
