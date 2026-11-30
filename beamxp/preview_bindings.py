"""2026-10-27: Engine-authored material overrides for individual mesh rows."""

import json

from beamxp.core.sjson import decode


def resolved_material_rows(array_text, variables, *, indexed=False):
    from beamxp import hand_drive_core as core

    rows = list(core.indexed_resolved_rows(array_text, variables))
    def output(materials):
        return [(index, row, materials(row)) if indexed else (row, materials(row)) for index, row in rows]
    if "materialOverride" not in array_text:
        return output(lambda row: {})
    entries = decode(array_text)
    inherited, by_row = {}, {}
    header = None
    # 2026-10-27: tableSchema.lua/processJbeamTableRow merges section modifiers
    # and inline options. meshs.lua/processFlexbodies/processProps passes each ordered
    # materialOverride pair to setMaterialOverride on that mesh instance.
    for entry in entries:
        if isinstance(entry, dict):
            inherited.update(entry)
            continue
        if not isinstance(entry, list):
            continue
        if header is None:
            header = entry
            continue
        options = {**inherited, **dict(zip(header, entry[:len(header)]))}
        for item in entry[len(header):]:
            if isinstance(item, dict):
                options.update(item)
                break
        encoded = core.resolve_jbeam_row_strings(json.dumps(options.get("materialOverride", [])), variables)
        pairs = decode(encoded)
        overrides = {pair[0]: pair[1] for pair in pairs
                     if isinstance(pair, list) and len(pair) == 2 and all(isinstance(value, str) for value in pair)
                     and not any(value.startswith("$") for value in pair)} if isinstance(pairs, list) else {}
        # 2026-11-16: Match the same effective rows as placement, including
        # section node transforms that distinguish repeated mesh instances.
        for row in core.iter_resolved_rows(json.dumps([header, inherited, entry]), variables)[1:]:
            by_row[json.dumps(decode(row), sort_keys=True)] = overrides
    return output(lambda row: by_row.get(json.dumps(decode(row), sort_keys=True), {}))


def material_override_requests(payload):
    requests = set()
    for instance in payload.get("instances", ()):
        source = payload["dae_files"][instance["dae"]]
        for node in instance.get("node_names") or [instance.get("node")]:
            for original, target in instance.get("material_overrides", {}).items():
                requests.add((str(source.get("zip", "")), str(source.get("dae_path", "")), node, original, target))
    return tuple(sorted(requests))
