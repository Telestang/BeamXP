"""2026-10-23: Share equivalent generated parts after trim-specific rewriting."""
from __future__ import annotations

import json
import re
from dataclasses import asdict

from beamxp.core import sjson
from beamxp.transform_helpers import mask_comments_preserve_offsets


def replace_references(value, aliases):
    if isinstance(value, str):
        return aliases.get(value, value)
    if isinstance(value, list):
        return [replace_references(item, aliases) for item in value]
    if isinstance(value, dict):
        return {key: replace_references(item, aliases) for key, item in value.items()}
    return value


def _optional_flexbody_comparison(document, row_geometry):
    # 2026-12-10: Match each row-carried mesh by its emitted geometry and its
    # first drawing in this part. Two lamps using the same geometry can still
    # have separate trigger highlights. Keep those references tied to their row.
    aliases = {}
    rows = document.get("flexbodies")
    if not isinstance(rows, list):
        return document
    for index, row in enumerate(rows):
        if isinstance(row, list) and row and isinstance(row[0], str) and row[0] in row_geometry:
            mesh = row[0]
            aliases.setdefault(mesh, (row_geometry[mesh], index))
    return replace_references(document, aliases) if aliases else document


def share_equivalent_parts(bodies, identities, baked_specs, *, selected_ids=None, counterpart_names=None,
                           selected_uses=None, configuration_variables=None, linked_bakes=()):
    """Return shared counterparts and references without discarding active physics.

    2026-10-23: Compare complete decoded bodies within one source part/hand.
    Equivalent baked geometry may have different per-trim output names.
    With selected-use provenance, active copies supply one counterpart and all
    child references normalize together. 2026-10-24: Per-configuration provenance
    permits conditional table rows for incompatible active uses; without it,
    those differences are reported, never silently substituted. Without provenance,
    only fully equivalent copies share, from leaves to parents. Unchanged bodies
    retain their original formatting.
    """
    if selected_ids is None and len(set(identities.values())) == len(identities):
        return list(bodies), {}
    bake_names = {}
    bake_signatures = {}
    row_geometry = {}
    for spec in baked_specs:
        fields = asdict(spec)
        fields.pop("output_mesh")
        signature = json.dumps(fields, sort_keys=True)
        canonical = bake_signatures.setdefault(signature, spec.output_mesh)
        bake_names[spec.output_mesh] = canonical
        if (selected_ids is not None and canonical == spec.output_mesh and not spec.is_prop
                and not spec.bake_transform_into_dae and spec.flexbody_geometry_frame is None):
            # 2026-12-10: baked_dae_matrix does not consume the cab's placement
            # for these flexbodies. BeamNG applies it through the JBeam slot.
            fields.pop("placement_matrix")
            row_geometry[canonical] = json.dumps(fields, sort_keys=True)

    linked = {bake_names[name] for name in linked_bakes if name in bake_names}
    for mesh in linked:
        row_geometry.pop(mesh, None)

    documents = {}
    original_bodies = {}
    for body in bodies:
        repaired, _ = sjson.repair_invalid_numbers(body)
        document = sjson.decode("{" + repaired + "}")
        name, contents = next(iter(document.items()))
        documents[name] = replace_references(contents, bake_names)
        original_bodies[name] = body

    aliases = {}
    retained_names = set(documents)
    if selected_ids is not None:
        # 2026-10-23: slotSystem.lua/fillSlots_rec treats an explicit empty
        # selection as authoritative over the default. Percheron's XL config
        # leaves its CB radio empty, while its dashboard still defaults to the
        # same radio as the L cab. An unselected default's visual-only clone
        # must not compete with that part's actually selected physical clone.
        groups = {}
        for name, identity in identities.items():
            if name in documents:
                groups.setdefault(identity, []).append(name)
        representatives = {}
        for identity, names in groups.items():
            active = [name for name in names if name in selected_ids]
            candidates = active or names
            representative = candidates[0]
            representatives[identity] = candidates
            target = (counterpart_names or {}).get(identity, representative)
            aliases.update({name: target for name in names if name != target})
            retained_names.difference_update(names)
            retained_names.add(representative)

        # 2026-10-23: Normalize the complete child-reference graph before
        # comparing active uses. This also avoids multiplying parent parts
        # solely because their generated child defaults had per-trim IDs.
        for identity, candidates in representatives.items():
            actuals = {name: replace_references(documents[name], aliases) for name in candidates}
            expected = actuals[candidates[0]]
            differing = [doc for doc in actuals.values() if doc != expected]
            if not differing:
                continue
            if candidates[0] not in selected_ids and row_geometry:
                comparison = _optional_flexbody_comparison(expected, row_geometry)
                if all(_optional_flexbody_comparison(doc, row_geometry) == comparison for doc in differing):
                    continue
            if selected_uses is not None and configuration_variables is not None:
                from beamxp.generated_part_conditions import conditional_counterpart

                # 2026-10-24: Explicit per-config gates retain every validated
                # physical body under one part ID. Missing provenance and
                # non-table differences still fail instead of choosing a body.
                try:
                    merged, variables = conditional_counterpart(identity, actuals, selected_uses)
                except ValueError as error:
                    raise ValueError(f"Cannot export one {identity[1]} counterpart for {identity[0]}: {error}") from error
                original_bodies[candidates[0]] = json.dumps({candidates[0]: merged}, indent=2)[1:-1]
                for config, values in variables.items():
                    configuration_variables.setdefault(config, {}).update(values)
                continue
            actual = differing[0]
            sections = sorted(key for key in actual.keys() | expected.keys()
                              if actual.get(key) != expected.get(key))
            raise ValueError(
                f"Cannot export one {identity[1]} counterpart for {identity[0]}: "
                f"selected uses require different {', '.join(sections)}."
            )
    while selected_ids is None:
        signatures = {}
        additions = {}
        for name, document in documents.items():
            if name in aliases or name not in identities:
                continue
            signature = (identities[name], json.dumps(
                replace_references(document, aliases), sort_keys=True,
            ))
            canonical = signatures.setdefault(signature, name)
            if canonical != name:
                additions[name] = canonical
        if not additions:
            break
        aliases.update(additions)
        for name, target in aliases.items():
            while target in aliases:
                target = aliases[target]
            aliases[name] = target
        retained_names.difference_update(aliases)

    # 2026-12-02: A trigger can highlight a bake drawn by a different clone.
    # When equivalent receiver clones share, their highlights and rendered
    # rows must agree on the same emitted bake even across configurations.
    references = {name: canonical for name, canonical in bake_names.items() if canonical in linked and name != canonical}
    references.update(aliases)
    # 2026-10-23: Replace complete string tokens only; a part id can also be
    # a prefix of a mesh/node id and those references must remain untouched.
    def rewrite(body):
        matches = list(re.finditer(r'"(?:[^"\\]|\\.)*"', mask_comments_preserve_offsets(body)))
        for match in reversed(matches):
            try:
                name = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
            if name in references:
                body = body[:match.start()] + json.dumps(references[name]) + body[match.end():]
        return body

    retained = [rewrite(body) for name, body in original_bodies.items() if name in retained_names]
    return retained, aliases
