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


def _source_graph_record(core, context, selected, positions):
    from beamxp.jbeam_structures import _read_graph

    # 2026-11-07: These are the reader's actual inputs, including inherited
    # options/variables and source text. Transform choices are applied later.
    # Keep one graph per context; callers receive independent mutable copies.
    parts = {str(instance.get("part_id") or "") for instance in core.selected_part_instances(selected)}
    bodies = tuple((part, core.part_body_for_context(context, part)) for part in sorted(parts))
    key = 3, bodies, pickle.dumps((selected, positions), protocol=5)
    cached = getattr(context, "_source_structure_graph", None)
    if cached is None or cached[0] != key:
        inactive = []
        resolved = _read_graph(core, context, selected, positions, inactive_source_rows=inactive)
        visual = ([row for row in resolved[1] if row.section in {"props", "flexbodies"}], resolved[4])
        cached = key, pickle.dumps((resolved, inactive), protocol=5), pickle.dumps(visual, protocol=5)
        context._source_structure_graph = cached
    return cached


def source_graph_for_selection(core, context, selected, positions, *, inactive_source_rows=None):
    resolved, inactive = pickle.loads(_source_graph_record(core, context, selected, positions)[1])
    if inactive_source_rows is not None:
        inactive_source_rows.extend(inactive)
    return resolved
