"""2026-10-27: Engine-authored material overrides for individual mesh rows."""

import json

from beamxp.core.sjson import decode


def resolved_material_rows(array_text, variables):
    from beamxp import hand_drive_core as core

    rows = core.iter_resolved_rows(array_text, variables)
    if "materialOverride" not in array_text:
        return [(row, {}) for row in rows]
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
        for row in core.resolve_jbeam_row_alternatives(json.dumps(entry), variables):
            by_row[json.dumps(decode(row), sort_keys=True)] = overrides
    return [(row, by_row.get(json.dumps(decode(row), sort_keys=True), {})) for row in rows]


def material_override_requests(payload):
    requests = set()
    for instance in payload.get("instances", ()):
        source = payload["dae_files"][instance["dae"]]
        for node in instance.get("node_names") or [instance.get("node")]:
            for original, target in instance.get("material_overrides", {}).items():
                requests.add((str(source.get("zip", "")), str(source.get("dae_path", "")), node, original, target))
    return tuple(sorted(requests))
