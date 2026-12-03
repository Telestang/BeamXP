"""2026-11-09: Reuse completed seat/exhaust plans and their source graph."""

import os
import pickle

from beamxp.conversion_preparation import snapshot_key
from beamxp.prepared_build import identity, prune_records
from beamxp.source_structure_cache import (
    publish_source_graph,
    remember_source_graph,
    source_graph_key,
)

# 2026-11-09: Bump when seat/exhaust planning changes independently of its inputs.
# 2026-11-09: Exhaust plans must reference the corrected material/effect DAE.
# 2026-11-15: Pipe support includes the light/latch dependency checks.
# 2026-11-15: Pipe support includes reference-corner role preservation.
VERSION = 12  # 2026-12-03: Pipe artifacts now use the fitted source and generated row poses.


def prepare_support(core, context, conversion, config, *, inputs, selected=None, check=lambda: None):
    from beamxp.exhaust.service import prepare as prepare_exhaust
    from beamxp.exhaust.settings import entries, normalized
    from beamxp.jbeam_preparation import VERSION as structure_version
    from beamxp.jbeam_preparation import _atomic_write, _stamp
    from beamxp.seat_swaps import plan as plan_seats

    check()
    context._share_source_graphs = True
    selected = selected if selected is not None else core.selected_parts_for_config(context, config)
    positions = core.selected_node_positions_for_config(context, config)
    graph_key = source_graph_key(core, context, selected, positions)
    authored = core.authored_group_source_parts(inputs.slot_pair_plans.get(config))
    setting = normalized(conversion.get("exhaustReroute"))
    objects = [context.objects.get(item['mesh']) for item in entries(setting)]
    archives = {context.source_zip}
    if 'pipes' in setting:
        archives.update(obj.dae_source_zip or context.source_zip for obj in context.objects.values())
    for obj in objects:
        if obj is not None:
            archives.add(obj.dae_source_zip or context.source_zip)
    # 2026-12-02: A multi-pipe result can contain a complete physical plan.
    # Seat and standalone exhaust records do not depend on the structure planner.
    version = (VERSION, structure_version) if setting['enabled'] and setting.get('pipes') else VERSION
    key = identity((version, context.project_dir, context.vehicle_id, config, selected, positions, graph_key[:2],
                    [(part, core.part_body_for_context(context, part)) for part in sorted(selected.get("parts", ()))],
                    inputs.object_modes, inputs.structural_sources, inputs.variant_targets[config], authored,
                    setting, objects, getattr(inputs, 'translate_magnitudes', {}), conversion.get('structureSymmetryTolerancePercent'),
                    conversion.get('fixJbeamStructures'), snapshot_key(context, conversion)[1] if 'pipes' in setting else None,
                    [_stamp(path) for path in sorted(archives, key=str)]))
    directory = context.project_dir / "prepared" / "support"
    path = directory / f"{key}.pickle"
    memory = getattr(context, "_prepared_support", {})
    data = memory.get(key)
    if data is None:
        try:
            data = path.read_bytes()
        except OSError:
            pass
    if data is not None:
        try:
            saved_key, exhaust, seats, graph = pickle.loads(data)
            from beamxp.exhaust.pipes import plans, publish
            available = all((plan.directory / name).is_file() for plan in plans(exhaust)
                            for name in ("splice.dae", "mapping.npz", "report.json"))
            if saved_key == key and available:
                check()
                if graph is not None:
                    # 2026-11-09: Pickled set order can differ across processes.
                    # The stable support identity already verified these inputs;
                    # bind the graph to this process's exact local cache key.
                    restored = graph_key, graph[1], graph[2]
                    remember_source_graph(context, restored)
                    publish_source_graph(context, restored)
                if not path.is_file():
                    _atomic_write(path, data)
                os.utime(path, None)
                if getattr(exhaust, 'prepared_structure', None) is not None:
                    publish(exhaust.prepared_structure)
                return authored, exhaust, seats
        except (OSError, ValueError, TypeError, AttributeError, EOFError, pickle.UnpicklingError):
            pass
    kwargs = {'inputs': inputs, 'authored': authored} if 'pipes' in setting else {}
    exhaust = prepare_exhaust(core, context, conversion, config, strict=True, check=check, **kwargs)
    exhaust_parts = exhaust.structure.required_parts if exhaust else set()
    if exhaust_parts & authored:
        raise ValueError("Exhaust rerouting overlaps a part handled by Equivalent Parts")
    seats = (exhaust.seat_bodies if hasattr(exhaust, 'seat_bodies') else
             plan_seats(core, context, config, selected, inputs.object_modes, inputs.structural_sources,
                        inputs.variant_targets[config], authored | exhaust_parts))
    check()
    graph = getattr(context, "_source_structure_graph", None)
    if graph is not None and graph[0] != graph_key:
        graph = None
    if graph is not None:
        publish_source_graph(context, graph)
    data = pickle.dumps((key, exhaust, seats, graph), protocol=5)
    _atomic_write(path, data)
    memory[key] = data
    while len(memory) > 8:
        memory.pop(next(iter(memory)))
    context._prepared_support = memory
    prune_records(directory, key, 256)
    return authored, exhaust, seats
