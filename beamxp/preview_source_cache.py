"""2026-11-08: Reuse exact preview slot/node assembly across transform edits."""

import pickle
from collections import OrderedDict

from beamxp.optional_preview_cache import FITMENT_VERSION, INVENTORY_VERSION


def capture_placements(context):
    """2026-11-19: Carry bounded source-only results between preview passes."""
    return {
        'source': getattr(context, '_preparation_source_key', None),
        'assemblies': getattr(context, '_preview_source_assemblies', None),
        'inventory': getattr(context, '_inactive_mesh_inventory', None),
        'fitments': getattr(context, '_inactive_fitment_inventory', None),
    }


def adopt_placements(context, cached):
    # 2026-11-19: No correction decisions cross this boundary. Source bytes
    # must match exactly before rebasing caches keyed by interpreter-local IDs.
    source = getattr(context, '_preparation_source_key', None)
    if not cached or source is None or cached.get('source') != source:
        return
    for name, field, version in (('_inactive_mesh_inventory', 'inventory', INVENTORY_VERSION),
                                 ('_inactive_fitment_inventory', 'fitments', FITMENT_VERSION)):
        record = cached.get(field)
        if record is not None and record[0][0] == version:
            key, value = record
            key = (version, id(context.part_body_index), len(context.part_body_index), id(context.objects), *key[4:])
            setattr(context, name, (key, value))
    if (incoming := cached.get('assemblies')) is not None:
        current = getattr(context, '_preview_source_assemblies', None)
        records = OrderedDict(current[1]) if current is not None and current[0] == incoming[0] else OrderedDict()
        records.update(incoming[1])
        while len(records) > 16:
            records.popitem(last=False)
        context._preview_source_assemblies = incoming[0], records


class PreviewSourceAssembly:
    """A source snapshot and bounded, private results for its preview PCs."""

    def __init__(self, core, context, part_body_index):
        self.core = core
        self.vehicle_id = context.source_vehicle_id
        # 2026-11-08: Preserve lookup order and fallback source text as well as
        # indexed bodies. main-part discovery and find_part_body consume both;
        # identity-only checks would miss edited bodies or newly added parts.
        self.texts = dict(context.jbeam_texts)
        self.index = dict(part_body_index)
        identity = self.vehicle_id, tuple(self.texts.items()), tuple(self.index.items())
        cached = getattr(context, "_preview_source_assemblies", None)
        if cached is None or cached[0] != identity:
            cached = identity, OrderedDict()
            context._preview_source_assemblies = cached
        self.records = cached[1]

    def resolve(self, pc):
        # 2026-11-08: common/jbeam/slotSystem.lua fillSlots_rec consumes the PC
        # choices and inherited slot options; sections/nodeBeam.lua processNodes
        # applies resolved node transforms. Cache their existing BeamXP results
        # from full source/PC inputs, independently of later mesh transforms.
        key = pickle.dumps(pc, protocol=5)
        result = self.records.get(key)
        if result is None:
            selected = self.core.resolve_selected_parts(
                pickle.loads(key), self.texts, vehicle_id=self.vehicle_id,
                part_body_index=self.index,
            )
            nodes = self.core.selected_node_positions_for_parts(selected, self.texts, self.index)
            result = pickle.dumps((selected, nodes), protocol=5)
            self.records[key] = result
            while len(self.records) > 16:
                self.records.popitem(last=False)
        # 2026-11-08: Each view/caller owns mutable selection maps and nodes.
        # Keep only completed immutable bytes in the context cache.
        return pickle.loads(result)
