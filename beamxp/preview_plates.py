"""2026-10-28: Dynamic plate material tags for the in-app preview."""

import json
import pickle
import random
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np

from beamxp.core.sjson import decode
from beamxp.plates import generator

_IMAGES = OrderedDict()


def part_data(part_id, body):
    # 2026-11-07: Paint/electrics queries repeatedly parse the same source part
    # during a mesh edit. Deserialize an isolated copy of the exact text result.
    return pickle.loads(_part_data_bytes(part_id, body))


@lru_cache(maxsize=512)
def _part_data_bytes(part_id, body):
    text = body.strip()
    parsed = decode(text if text.startswith("{") else "{" + text + "}")
    return pickle.dumps(parsed.get(part_id, parsed), protocol=5)


def plate_side(part_id, body):
    """2026-10-28: Use the same side decision as the export's rear clone."""
    from beamxp import hand_drive_core as core

    slots = core.transform_helpers.extract_part_slot_types(body)
    if '"licenseplateFormat"' not in body and not any("_licenseplate" in slot for slot in slots):
        return ""
    if any("licenseplate_design" in slot for slot in slots):
        return ""
    return "rear" if generator._looks_rear(" ".join(slots), part_id, body) else "front"


def plate_inputs(context, conversion, config_name, selected, pc):
    from beamxp import hand_drive_core as core

    cfg, _set_id = generator.effective_plate_selection(conversion, config_name)
    binding = generator.effective_plate_binding(conversion, config_name)
    registration = generator.registration_override(conversion, config_name)
    seed = f"{context.vehicle_id}:{config_name}"
    if not registration:
        registration = (generator.generate_registration(generator.active_pattern(cfg), random.Random(seed))
                        if cfg is not None else str(pc.get("licenseName") or ""))
    design, source = "", ""
    index = getattr(context, "_beamxp_plate_design_parts", context.part_body_index)
    parts = ([binding.get("partId")] if binding["mode"] == generator.PLATE_MODE_NATIVE
             else selected.get("parts_order", sorted(selected.get("parts", ()))))
    for part_id in parts:
        found = index.get(part_id) or core.part_body_for_context(context, part_id)
        if not found:
            continue
        body = found[0]
        slots = core.transform_helpers.extract_part_slot_types(body)
        # 2026-10-28: licenseplatesSkins.lua/process reads the active design
        # slot's licenseplate_path, not every leftover part in the saved PC.
        if any("licenseplate_design" in slot for slot in slots):
            design = part_data(part_id, body).get("licenseplate_path") or design
            source = getattr(context, "_beamxp_plate_design_sources", {}).get(part_id, "")
    return {"config": cfg, "registration": registration, "design": design, "seed": seed, "archive": source,
            "assets": generator._plate_config_asset_fingerprints(cfg) if cfg is not None else []}


def plate_archives(definition):
    path = definition.get("archive")
    return [Path(path)] if path and Path(path).is_file() else []


def plate_pixels(reference, side, definition, archive, cache, check):
    """2026-10-28: Cache rendered pixels by design, text, side and asset content."""
    if not str(reference).startswith("@licenseplate-"):
        return None
    from beamxp.native_plate_preview import (
        MissingPlateFormat,
        UnsupportedPlateLogic,
        native_plate_image,
    )
    from beamxp.preview_warning_textures import warning_pixels

    fmt = str(reference).removeprefix("@licenseplate-")
    if fmt.endswith(("-normal", "-specular", "-metallic")):
        return None
    fmt = "30-15" if fmt == "default" else fmt
    cfg = definition.get("config")
    # 2026-12-05: vehicles.lua setPlateText tries the stock template if the
    # chosen design lacks the requested format. The editor's sample renderer
    # otherwise paints the selected plate size onto arbitrary mod formats.
    if cfg is not None and fmt not in generator._CANVAS:
        cfg = None
        definition = {**definition, "design": "", "config": None}
    # 2026-10-28: Native assets use the archive's content identities; library
    # designs include the font/artwork fingerprints in the appearance recipe.
    if cfg is None:
        image, identity = native_plate_image(definition, fmt, archive, check, render=False)
    else:
        identity = ("beamxp", fmt, side == "rear", definition)
    key = json.dumps(identity, sort_keys=True)
    pixel_key = _IMAGES.get(key)
    pixels = cache.cached_pixels(pixel_key) if pixel_key else None
    if pixels is None:
        check()
        if cfg is not None:
            image = generator.render_plate_preview(cfg, definition["registration"], fmt=fmt, rear=side == "rear")
            pixels = np.asarray(image.convert("RGBA"))
        else:
            try:
                image, _identity = native_plate_image(definition, fmt, archive, check)
            except (MissingPlateFormat, UnsupportedPlateLogic, FileNotFoundError):
                pixels = warning_pixels(archive.archive_paths)
            else:
                pixels = np.asarray(image.convert("RGBA"))
        _IMAGES[key] = cache.store_pixels(pixels)
    _IMAGES.move_to_end(key)
    while len(_IMAGES) > 128:
        _IMAGES.popitem(last=False)
    return pixels
