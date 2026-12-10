"""2026-10-30: Audited custom controller dependencies, verified against source."""
import hashlib
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# 2026-10-30: LC500's controller init reads moveSoundNode_nodes solely for
# updateGestureOut/updateGestureBack playSFXOnceCT calls. Gestures depend on
# electrics, not node positions. A modified/overridden implementation is opaque.
SOUND_ONLY_CONTROLLERS = {
    "propAnimation/monostableShifter": (
        "1ad5bceb8df61530b4034e559a864c72fbb7e9154738b3e74cb7cc48a60d1397",
        frozenset({"moveSoundNode:", "moveSoundNode:nodes"}),
    ),
}


# 2026-12-10: vehicle/controller/*/initSounds attaches these emitters to a live
# node ID. linearMovement/init reads motion separately from positionSensorBeamTag.
EMITTER_FIELDS = {
    "pneumatics/lowAirPressureWarning": ("lowAirWarningSoundNode",),
    "sound/linearMovement": ("movementSoundNode:", "movementSoundNode:nodes"),
    "pneumatics/actuators": (),
}


@dataclass
class ControllerDependencies:
    custom_fields: dict = field(default_factory=dict)
    emitter_rows: dict = field(default_factory=dict)
    emitter_sections: dict = field(default_factory=dict)
    pressure_emitters: list = field(default_factory=list)


def _stock_emitters(context, requested):
    if not requested:
        return set()
    try:
        path = Path(context.source_zip)
        stat = path.stat()
        key = path, stat.st_size, stat.st_mtime_ns
        cached = getattr(context, "_stock_emitter_controllers", None)
        if cached is None or cached[0] != key:
            with zipfile.ZipFile(path) as source:
                members = {"/" + name.replace("\\", "/").lower() for name in source.namelist()}
            stock = {name for name in EMITTER_FIELDS if not any(member.endswith((
                f"/lua/controller/{name.lower()}.lua", f"/lua/vehicle/controller/{name.lower()}.lua"))
                for member in members)}
            cached = context._stock_emitter_controllers = key, stock
        return requested & cached[1]
    except (OSError, ValueError, zipfile.BadZipFile):
        return set()


def controller_dependencies(context, rows, documents):
    from beamxp.jbeam_structures import _strings

    registrations = [r for r in rows if r.section == "controller"]
    result = ControllerDependencies(verified_sound_fields(context, registrations))
    filenames = {r.effective["fileName"] for r in registrations if isinstance(r.effective.get("fileName"), str)}
    stock = _stock_emitters(context, filenames & EMITTER_FIELDS.keys())
    if not stock:
        return result
    aliases = defaultdict(list)
    for row in registrations:
        name = row.effective.get("name", row.effective.get("fileName"))
        if isinstance(name, str):
            aliases[name].append(row)

    def other_values(data, fields):
        return frozenset(v for k, value in data.items() if k not in fields for v in _strings(value))

    def record(data, fields, index, key):
        permitted = set()
        for field_name in fields:
            value = data.get(field_name)
            if ":" in field_name:
                value = value[0] if isinstance(value, list) and len(value) == 1 else None
            if isinstance(value, str) and value:
                permitted.add(field_name)
        if permitted:
            index[key] = other_values(data, permitted)

    tables = defaultdict(set)
    other_uses = set()
    for name, owners in aliases.items():
        # 2026-12-10: controller.lua/init merges the registration with the
        # section keyed by its instance name before calling the implementation.
        definitions = [(part, doc[name]) for part, doc in documents.items() if name in doc]
        for row in owners:
            filename = row.effective.get("fileName")
            verified = (isinstance(filename, str) and filename in stock and len(owners) == 1
                        and (not definitions or len(definitions) == 1 and isinstance(definitions[0][1], dict)))
            allowed = {"groupSounds"} if verified and filename == "pneumatics/actuators" else set()
            other_uses.update(other_values(row.effective, allowed))
            for _, data in definitions:
                if isinstance(data, dict):
                    other_uses.update(other_values(data, allowed))
            if not verified:
                continue
            fields = EMITTER_FIELDS[filename]
            settings = row.effective
            record(settings, fields, result.emitter_rows, row.key)
            if definitions:
                part, config = definitions[0]
                record(config, fields, result.emitter_sections, (part, name))
                settings = {**settings, **config}
            section = settings.get("groupSounds")
            pressure = settings.get("pressuredBeams")
            if allowed and isinstance(section, str) and section and isinstance(pressure, str) and pressure:
                tables[section].add(pressure)
    sound_tables = {section: next(iter(targets)) for section, targets in tables.items()
                    if len(targets) == 1 and section not in other_uses}
    if sound_tables:
        # 2026-12-10: actuators.lua/initSounds gets the emitter from the
        # selected groupSounds table. init groups named beams from pressuredBeams.
        beam_rows = defaultdict(list)
        pressure_names = defaultdict(list)
        pressure_tables = set(sound_tables.values())
        for row in rows:
            if row.section == "beams" and isinstance(row.effective.get("name"), str):
                beam_rows[row.effective["name"]].append(row)
            if row.section in pressure_tables:
                group, beam = row.effective.get("groupName"), row.effective.get("beamName")
                if isinstance(group, str) and isinstance(beam, str):
                    pressure_names[row.section, group].append(beam)
        for row in rows:
            if row.section not in sound_tables or "groupName" not in row.header:
                continue
            node_fields = [k for k in ("node:", "node:nodes") if k in row.header]
            group = row.effective.get("groupName")
            if len(node_fields) != 1 or not isinstance(group, str):
                continue
            key = node_fields[0]
            if not isinstance(row.effective.get(key), str):
                continue
            result.emitter_rows[row.key] = other_values(row.effective, {key})
            names = pressure_names.get((sound_tables[row.section], group), ())
            if names and all(len(beam_rows[n]) == 1 for n in names):
                result.pressure_emitters.append((row, key, frozenset(beam_rows[n][0].key for n in names)))
    return result


def pressure_emitter_edits(dependencies, physical, mapping, excluded, repeated):
    # 2026-12-10: actuators.lua/init associates a complete set of named beams
    # with each sound group. Keep its emitter on the actual remounted frame.
    edits = {}
    if dependencies.pressure_emitters:
        changed = {row.key for row in physical}
        for row, key, beams in dependencies.pressure_emitters:
            source = row.effective[key]
            target = mapping.get(source, source)
            if source != target and beams & changed:
                if not beams <= changed:
                    return None
                column = row.header.index(key)
                if (row.part in excluded or repeated[row.part] != 1 or column >= len(row.values)
                        or row.values[column] != source):
                    return None
                edits[row.key] = {column: target}
    return edits


def verified_sound_fields(context, rows):
    names = {r.effective.get("fileName") for r in rows if r.section == "controller" and isinstance(r.effective.get("fileName"), str)} & SOUND_ONLY_CONTROLLERS.keys()
    if not names:
        return {}
    try:
        archive = Path(context.source_zip)
        stamp = archive.stat()
        key = str(archive), stamp.st_mtime_ns, stamp.st_size, tuple(sorted(names))
        cached = getattr(context, "_structure_controller_sources", None)
        if cached and cached[0] == key:
            return cached[1]
        result = {}
        with zipfile.ZipFile(archive) as source:
            for name in sorted(names):
                vehicle_path = str(context.vehicle_path).replace(chr(92), '/').rstrip('/')
                member = f"{vehicle_path}/lua/controller/{name}.lua"
                if sum(info.filename == member for info in source.infolist()) != 1:
                    continue
                text = source.read(member).decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
                digest, fields = SOUND_ONLY_CONTROLLERS[name]
                if hashlib.sha256(text.encode()).hexdigest() == digest:
                    result[name] = fields
        context._structure_controller_sources = key, result
        return result
    except (OSError, ValueError, UnicodeError, zipfile.BadZipFile):
        return {}
