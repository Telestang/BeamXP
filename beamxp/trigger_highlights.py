"""Retarget a moving switch's hover highlight to the mesh its receiving row draws."""
from collections import defaultdict
from functools import partial

from beamxp.core import sjson
from beamxp.jbeam_structure_visuals import _set_field
from beamxp.jbeam_structures import _table_rows


def retarget_swapped_highlights(core, bodies, identities, selected_uses, baked_specs):
    pending = [i for i, body in enumerate(bodies) if '"swap_receiver"' in body and '"mesh"' in body]
    if not pending:
        return set()
    by_id = {core.generation.clone_body_part_id(body): body for body in bodies}
    clones = defaultdict(list)
    for name, identity in identities.items():
        if name in by_id:
            clones[identity].append(name)
    baked = defaultdict(set)
    for spec in baked_specs:
        baked[spec.configured_mesh, spec.target_hand].add(spec.output_mesh)
    drawings = {}
    linked_bakes = set()

    def mesh_names(mesh, hand):
        return {mesh, core.generated_mesh_name(mesh, hand)} | baked.get((mesh, hand), set())

    def receiving_mesh(clone, follow, hand):
        section = "props" if follow["kind"] == "prop" else "flexbodies"
        ordinal = follow.get("swap_receiver_index")
        if not isinstance(ordinal, int) or ordinal < 1:
            return None
        candidates = clones.get((follow.get("swap_receiver_part"), hand), ())
        if len(candidates) > 1:
            candidates = [name for name in candidates if selected_uses.get(clone, set()) & selected_uses.get(name, set())]
        emitted = set()
        for name in candidates:
            key = name, section
            if key not in drawings:
                array = core.transform_helpers.extract_named_array(by_id[name], section)
                reader = core.prop_row_mesh if section == "props" else core.flexbody_row_mesh
                # 2026-12-02: indexed_resolved_rows counts the header and skips
                # table modifiers. Clone rewrites retain the authored row order.
                drawings[key] = [reader(array[lo:hi]) for lo, hi in core._active_top_level_spans(array or "[]", modifiers=True)
                                 if array[lo] == "["]
            if ordinal < len(drawings[key]):
                emitted.add(drawings[key][ordinal])
        if len(emitted) == 1 and emitted <= mesh_names(follow["swap_receiver"], hand):
            return next(iter(emitted))
        return None

    def rewrite(array, clone, hand):
        if '"swap_receiver"' not in array:
            return array
        edits = []
        spans = core._active_top_level_spans(array, modifiers=True)
        for index, header, values, row in _table_rows(sjson.decode(array)):
            follow = row.get("beamxpFollow")
            if (not isinstance(follow, dict) or follow.get("mode") != core.MODE_MIRROR_STRUCTURAL
                    or not follow.get("swap_receiver")):
                continue
            highlight = row.get("mesh")
            names = [highlight] if isinstance(highlight, str) else highlight
            if not isinstance(names, list):
                continue
            source = mesh_names(follow["host"], hand)
            if follow.get("source_mesh"):
                source.add(follow["source_mesh"])
            if not any(isinstance(name, str) and name in source for name in names):
                continue
            target = receiving_mesh(clone, follow, hand)
            if target is None:
                continue
            if target in baked.get((follow["swap_receiver"], hand), ()):
                linked_bakes.add(target)
            replacements = []
            for name in names:
                if isinstance(name, str) and name in source:
                    if target not in replacements:
                        replacements.append(target)
                else:
                    replacements.append(name)
            # 2026-12-02: Only this row follows the outgoing artwork. Override an
            # inherited mesh option locally so a latch sharing it stays on its door.
            _set_field(values, header, "mesh", replacements[0] if isinstance(highlight, str) else replacements)
            edits.append((*spans[index], sjson.encode_beamng_json(values)))
        for start, end, text in reversed(edits):
            array = array[:start] + text + array[end:]
        return array

    for index in pending:
        body = bodies[index]
        clone = core.generation.clone_body_part_id(body)
        if clone in identities:
            hand = identities[clone][1]
            update = partial(rewrite, clone=clone, hand=hand)
            bodies[index] = core.transform_helpers.replace_array_regions(body, [
                (section, update) for section in core.TRIGGER_SECTIONS])
    return linked_bakes
