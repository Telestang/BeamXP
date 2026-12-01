"""2026-10-27: Config paint defaults and active JBeam skins for the viewer."""

import zipfile
from functools import lru_cache
from pathlib import Path

from beamxp.core.sjson import decode


def fitted_skin_suffixes(skins):
    # 2026-12-01: licenseplatesSkins.lua/process calls setSkin in fitted part
    # order. The last assignment to a slot supplies its effective skin name.
    suffixes = {skin["slot"] or "skin": skin["name"] for skin in skins}
    return [f".{slot}.{name}" for slot, name in suffixes.items() if name]


def appearance_inputs(context, config_name, selected, source_selected, pc, conversion=None):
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
    result = {"model": model, "config": config, "pc": {key: pc[key] for key in ("paints", "colors") if key in pc},
              "skins": skins(selected), "stock_skins": skins(source_selected)}
    from beamxp.preview_displays import selected_displays
    from beamxp.preview_vehicle_state import selected_custom_values, selected_glow_maps
    result["displays"] = selected_displays(context, selected)
    result["stock_displays"] = (result["displays"] if selected == source_selected
                               else selected_displays(context, source_selected))
    if result["displays"] or result["stock_displays"]:
        from beamxp.core.constants import default_beamng_vehicles_dir
        from beamxp.preview_display_browser import DISPLAY_VERSION, browser_path

        game = default_beamng_vehicles_dir()
        files = [browser_path(), game.parents[1] / "Bin64" / "BeamNG.drive.x64.exe" if game else None]
        result["display_environment"] = [DISPLAY_VERSION, [(str(path), path.stat().st_mtime_ns)
                                         for path in files if path and path.is_file()]]
    result["glow_maps"] = selected_glow_maps(context, selected)
    result["stock_glow_maps"] = selected_glow_maps(context, source_selected)
    result["custom_electrics"] = selected_custom_values(context, selected)
    result["stock_custom_electrics"] = selected_custom_values(context, source_selected)
    if conversion is not None:
        from beamxp.preview_plates import plate_inputs
        result["plates"] = plate_inputs(context, conversion, config_name, source_selected, pc)
    return result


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
        properties = value if isinstance(value, dict) else {}
        if properties:
            value = properties.get("baseColor")
        if isinstance(value, (tuple, list)) and len(value) >= 3:
            try:
                # 2026-10-28: ge_utils.lua/createVehiclePaint supplies these
                # scalar defaults when a legacy colour has no paint properties.
                return {"color": [float(v) for v in value[:3]] + [float(value[3]) if len(value) > 3 else 1.0],
                        "surface": [float(properties.get(key, default)) for key, default in
                                    (("roughness", .5), ("metallic", .2), ("clearcoat", .8), ("clearcoatRoughness", 0))]}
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
    defaults_rgb = defaults(config, defaults(model, colour([1., 1., 1., 1.]))[0])

    def view(skins, glow_maps, custom_values, displays):
        colors = list(defaults_rgb)
        for skin in skins:
            if skin["paints"][0] is not None:
                for i, name in enumerate(skin["paints"]):
                    colors[i] = colour(name) or colors[i]
        explicit = pc.get("paints", pc.get("colors", config.get("paints", [])))
        if isinstance(explicit, list):
            for i, value in enumerate(explicit[:3]):
                colors[i] = colour(value) or colors[i]
        result = {"paints": [p["color"] for p in colors], "paint_surface": [p["surface"] for p in colors],
                  "skins": fitted_skin_suffixes(skins)}
        if glow_maps is not None:
            result["glow_maps"] = glow_maps
            from beamxp.preview_vehicle_state import (
                RENDER_STATES,
                resolved_state_values,
            )
            result["state_values"] = {state: resolved_state_values(state, custom_values) for state in RENDER_STATES[1:]}
        if "plates" in inputs:
            result["plates"] = inputs["plates"]
        if displays:
            result["displays"] = displays
            result["display_environment"] = inputs.get("display_environment")
        return result

    return {"converted": view(inputs.get("skins", ()), inputs.get("glow_maps"), inputs.get("custom_electrics", []),
                              inputs.get("displays")),
            "stock": view(inputs.get("stock_skins", inputs.get("skins", ())), inputs.get("stock_glow_maps", inputs.get("glow_maps")),
                          inputs.get("stock_custom_electrics", inputs.get("custom_electrics", [])),
                          inputs.get("stock_displays", inputs.get("displays")))}
