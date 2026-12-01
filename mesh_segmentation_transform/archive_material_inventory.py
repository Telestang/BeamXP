"""Material and glow-map definitions supplied by one BeamNG archive."""

import hashlib
import os
from collections import defaultdict
from dataclasses import dataclass

from beamxp.core.beam_json import parse_beamng_json
from beamxp.core.material_script import parse_material_script
from beamxp.core.work_cache import WorkCache

# 2026-12-01: Bump when archived material parsing or glow-map extraction changes.
INVENTORY_VERSION = 1


@dataclass
class MaterialInventory:
    records: tuple
    runtime_aliases: tuple
    states: dict
    triggers: dict
    errors: tuple


def _read_inventory(archive, name, members, check):
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

    errors = []
    cacheable = True
    documents = []
    # 2026-09-18: ge/main.lua/loadDirRec loads legacy scripts first; JSON
    # definitions in this archive replace same-named legacy materials.
    for member in sorted((m for m in members if m.lower().endswith((".materials.json", "materials.cs"))),
                         key=lambda m: not m.lower().endswith("materials.cs")):
        check()
        try:
            raw = archive.read(member).decode("utf-8-sig")
            if member.lower().endswith("materials.cs"):
                document = parse_material_script(raw)
            else:
                document = parse_beamng_json(raw, label=f"{name}:{member}")
        except Exception as exc:
            if not isinstance(exc, (ValueError, TypeError, RuntimeError)):
                cacheable = False
            errors.append(f"{name}:{member}: {type(exc).__name__}: {exc}")
            continue
        if isinstance(document, dict):
            documents.append((member, document))
    json_names = {str(key).lower() for member, document in documents
                  if member.lower().endswith(".materials.json") for key in document}
    records = []
    runtime_aliases = {}
    for member, document in documents:
        check()
        for key, value in document.items():
            if not isinstance(value, dict) or (member.lower().endswith("materials.cs") and str(key).lower() in json_names):
                continue
            key = str(key).strip()
            material_name = str(value.get("name") or "").strip()
            map_to = str(value.get("mapTo") or "").strip()
            runtime_refs = assets._runtime_texture_references(value)
            if runtime_refs:
                for candidate in (*runtime_refs, key, material_name, map_to):
                    if alias := assets._normalise_material_alias(candidate):
                        runtime_aliases[alias] = None
            base = assets._material_base_colour_reference(value)
            opacity = "" if base else assets._material_opacity_reference(value)
            records.append(assets.ArchiveMaterialRecord(
                key, material_name, map_to, member, base or opacity, assets._material_preview_layers(value),
                value, opacity_fallback=bool(opacity)))
    states, triggers = defaultdict(dict), defaultdict(dict)
    for member in members:
        if not member.lower().endswith(".jbeam"):
            continue
        check()
        try:
            raw = archive.read(member).decode("utf-8-sig", errors="replace")
        except Exception as exc:
            cacheable = False
            errors.append(f"{name}:{member}: {type(exc).__name__}: {exc}")
            continue
        for base, values in assets._jbeam_glowmap_switch_states(raw).items():
            if base_key := assets._normalise_material_alias(base):
                entries = states[base_key]
                for state in values:
                    if material := assets._normalise_material_alias(state.material):
                        entries[assets.ArchiveMaterialSwitchState(state.state, material)] = None
        for base, values in assets._jbeam_glowmap_switch_triggers(raw).items():
            if base_key := assets._normalise_material_alias(base):
                triggers[base_key].update(dict.fromkeys(t.strip() for t in values if t.strip()))
    inventory = MaterialInventory(tuple(records), tuple(runtime_aliases),
                                  {k: tuple(v) for k, v in states.items()},
                                  {k: tuple(v) for k, v in triggers.items()}, tuple(errors))
    return inventory, cacheable


def archive_material_inventory(archive, path, members, check):
    from beamxp.core.constants import USER_DATA_DIR
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

    # 2026-12-01: The mount order is applied by the consumer. File identity
    # catches replaced/damaged archives; central-directory CRCs also distinguish
    # new material or JBeam content when a mod preserves its timestamp and size.
    stat = os.fstat(archive.fp.fileno())
    digest = hashlib.sha256(repr((INVENTORY_VERSION, str(path.resolve()), stat.st_size, stat.st_mtime_ns,
                                  stat.st_ctime_ns, stat.st_ino)).encode())
    for info in archive.infolist():
        if info.filename.lower().endswith((".materials.json", "materials.cs", ".jbeam")):
            digest.update(info.filename.encode() + b'\0' + info.CRC.to_bytes(4, 'little')
                          + info.file_size.to_bytes(8, 'little'))
    store = WorkCache(USER_DATA_DIR / "cache" / "archive_materials", max_bytes=128 * 1024**2)
    key = digest.hexdigest()
    check()
    inventory = store.load(key, (MaterialInventory, assets.ArchiveMaterialRecord,
                                 assets.ArchiveMaterialPreviewLayer, assets.ArchiveMaterialSwitchState))
    if isinstance(inventory, MaterialInventory):
        return inventory
    inventory, cacheable = _read_inventory(archive, path.name, members, check)
    check()
    if cacheable:
        store.store(key, inventory)
    return inventory
