"""2026-10-27: Config paint defaults and active JBeam skins for the viewer."""

import zipfile
from functools import lru_cache
from pathlib import Path

from beamxp.core.sjson import decode


def appearance_inputs(context, config_name, selected, source_selected, pc):
    from beamxp import hand_drive_core as core

    def info(path):
        try:
            return core.load_context_info(context, path) if path else {}
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            return {}

    def skins(selection):
        result = []
        for part_id in selection.get("parts_order", sorted(selection.get("parts", ()))):
            found = core.part_body_for_context(context, part_id)
            if not found:
                continue
            body = found[0]
            slots = core.transform_helpers.extract_part_slot_types(body)
            # 2026-10-27: licenseplatesSkins.lua/process uses slotType, not
            # the config's flat parts dictionary (which can contain inactive entries).
            if not any("skin_" in slot or slot == "paint_design" for slot in slots):
                continue
            parsed = decode(body)
            data = parsed.get(part_id, parsed)
            slot = data.get("skinType") or data.get("slotType")
            if not isinstance(slot, str) or slot == "paint_design":
                slot = ""
            result.append({"slot": slot, "name": data.get("skinName", data.get("globalSkin", "")),
                           "paints": [data.get(key) for key in ("default_color", "default_color_2", "default_color_3")]})
        return result

    model = info(context.vehicle_path.rstrip("/") + "/info.json")
    config = info(context.variants[config_name].info_path)
    return {"model": model, "config": config, "pc": {key: pc[key] for key in ("paints", "colors") if key in pc},
            "skins": skins(selected), "stock_skins": skins(source_selected)}


@lru_cache(maxsize=128)
def _library_file(path, member, crc, size):
    with zipfile.ZipFile(path) as archive:
        return decode(archive.read(member).decode("utf-8-sig"))


def resolve_appearance(inputs, archives, check=lambda: None):
    if not inputs:
        return {}
    paints, names, setups, collections = {}, {}, {}, {}
    seen = set()
    # 2026-10-27: vehicles.lua/computeFilesCaches discovers *.paintLibrary.json
    # under /vehicles; vehiclePaints.lua resolves IDs, then library names.
    for path in dict.fromkeys(str(Path(path).resolve()) for path in archives):
        check()
        with zipfile.ZipFile(path) as archive:
            for entry in archive.infolist():
                member = entry.filename
                if not member.lower().endswith(".paintlibrary.json") or member in seen:
                    continue
                seen.add(member)
                data = _library_file(path, member, entry.CRC, entry.file_size)
                for key, paint in data.get("paints", {}).items():
                    paints.setdefault(key, paint)
                    names.setdefault(paint.get("name", key), paint)
                for key, setup in data.get("multiPaintSetups", {}).items():
                    setups.setdefault(key, setup)
                    setups.setdefault(setup.get("name", key), setup)
                collections.update({key: value for key, value in data.get("paintCollections", {}).items() if key not in collections})
                collections.setdefault(Path(member).name.removesuffix(".paintLibrary.json"),
                                       {"paints": list(data.get("paints", {}))})
    model, config, pc = (inputs.get(key, {}) for key in ("model", "config", "pc"))
    local = {}
    for definition in (model, config):
        for key, paint in definition.get("colors", {}).items():
            local.setdefault(key, {"baseColor": paint})
        if isinstance(definition.get("paints"), dict):
            for key, paint in definition["paints"].items():
                local.setdefault(key, paint)
        references = list(definition.get("libraryPaints", ()))
        for key in definition.get("paintCollections", ()):
            references.extend(collections.get(key, {}).get("paints", ()))
        for reference in references:
            key = reference.get("id") if isinstance(reference, dict) else reference
            paint = paints.get(key)
            if paint:
                local.setdefault(paint.get("name", key), paint)
        values = definition.get("multiPaintSetups", ())
        for key, setup in (values.items() if isinstance(values, dict) else enumerate(values)):
            if isinstance(setup, dict):
                setups[setup.get("name", str(key))] = setup
                if setup.get("id"):
                    setups[setup["id"]] = setup

    def colour(value):
        if isinstance(value, str):
            found = local.get(value) or paints.get(value) or names.get(value)
            if found is not None:
                value = found
            else:
                value = value.replace(",", " ").split()
        if isinstance(value, dict):
            value = value.get("baseColor")
        if isinstance(value, (tuple, list)) and len(value) >= 3:
            try:
                return [float(v) for v in value[:3]] + [float(value[3]) if len(value) > 3 else 1.0]
            except (ValueError, TypeError):
                pass
        return None

    def defaults(definition, fallback):
        setup = definition.get("defaultMultiPaintSetup")
        if isinstance(setup, str):
            setup = setups.get(setup)
        elif isinstance(setup, dict) and setup.get("id"):
            setup = {**setups.get(setup["id"], {}), **setup}
        if isinstance(setup, dict):
            values = [colour(setup.get(f"paint{i}")) for i in (1, 2, 3)]
        else:
            values = [colour(definition.get(f"defaultPaintName{i}") or definition.get(key))
                      for i, key in enumerate(("default_color", "default_color_2", "default_color_3"), 1)]
        primary = values[0] or fallback
        return [primary, values[1] or primary, values[2] or primary]

    # 2026-10-27: vehiclePaints.lua/setupPaints falls back to primary for
    # missing secondary defaults. loader.loadBundle applies skin defaults,
    # then colors.lua/paints.lua applies explicit saved-PC paints last.
    defaults_rgb = defaults(config, defaults(model, [1., 1., 1., 1.])[0])

    def view(skins):
        colors = list(defaults_rgb)
        suffixes = {}
        for skin in skins:
            suffixes[skin["slot"] or "skin"] = skin["name"]
            if skin["paints"][0] is not None:
                for i, name in enumerate(skin["paints"]):
                    colors[i] = colour(name) or colors[i]
        explicit = pc.get("paints", pc.get("colors", config.get("paints", [])))
        if isinstance(explicit, list):
            for i, value in enumerate(explicit[:3]):
                colors[i] = colour(value) or colors[i]
        return {"paints": colors, "skins": [f".{slot}.{name}" for slot, name in suffixes.items() if name]}

    return {"converted": view(inputs.get("skins", ())), "stock": view(inputs.get("stock_skins", inputs.get("skins", ())))}
