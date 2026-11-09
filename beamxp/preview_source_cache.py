"""2026-11-08: Reuse exact preview slot/node assembly across transform edits."""

import pickle
from collections import OrderedDict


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
