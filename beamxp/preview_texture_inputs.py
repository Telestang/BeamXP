"""2026-11-18: Texture dependencies exclude unrelated scene/editor settings."""

import json

from beamxp.plates.settings import without_plate_artwork

OFFSETS = {'translateOffset', 'translateOffsetY', 'translateOffsetZ'}
VIEW_FLAGS = {'viewerVisible', 'viewerSolo'}


def texture_mode(mode):
    # 2026-11-18: Skip, Move and Mirror Move retain source geometry/UV handedness.
    # Their distinct poses still participate in column/fallback validation.
    return 'skip' if mode in {None, 'skip', 'translate', 'mirrorPosition'} else mode


def recipe(conversion, *, placement=True):
    # 2026-11-18: Trigger boxes and DDS encoding quality never feed source
    # pixels, glyph detection, UV surgery or the preview material compositor.
    result = without_plate_artwork(conversion)
    result.pop('triggers', None)
    result.pop('textureQuality', None)
    ignored = VIEW_FLAGS | (set() if placement else OFFSETS)
    result['parts'] = {mesh: {k: v for k, v in settings.items() if k not in ignored}
                       for mesh, settings in conversion.get('parts', {}).items()}
    if not placement:
        result["instanceTransforms"] = {
            key: {**{k: v for k, v in settings.items() if k not in OFFSETS and k != "mode"},
                  "mode": texture_mode(settings.get("mode", conversion.get("parts", {}).get(key.split("@@", 1)[0], {}).get("mode")))}
            for key, settings in result.get("instanceTransforms", {}).items()}
        result.pop('delta', None)
        for settings in result['parts'].values():
            settings['mode'] = texture_mode(settings.get('mode'))
    return result


def recipe_key(conversion):
    return json.dumps(recipe(conversion), sort_keys=True, default=str)


def reusable_placement(previous, conversion, payload):
    """2026-11-18: Reuse only a completed recipe with unchanged correction inputs."""
    if previous is None:
        return False
    old, new = recipe(previous), recipe(conversion)
    if old == new:
        return True
    if recipe(previous, placement=False) != recipe(conversion, placement=False):
        return False
    if old.get('delta') != new.get('delta'):
        return False
    # 2026-11-18: Explicit placement may change structural fallback selection
    # or a column's source/target clearance. Those need the complete resolver.
    parts = new.get('parts', {})
    if any(p.get('mode') in {'mirrorStructural', 'replaceSource'} for p in parts.values()):
        return False
    sensitive = payload.get('texture_placement_meshes')
    if sensitive is None:
        return False
    overrides = old.get("instanceTransforms", {})
    current = new.get("instanceTransforms", {})
    if any(overrides.get(k) != current.get(k) and k.split("@@", 1)[0] in sensitive
           for k in overrides.keys() | current.keys()):
        return False
    return all(not any(old.get('parts', {}).get(mesh, {}).get(k) != parts.get(mesh, {}).get(k) for k in OFFSETS | {'mode'})
               for mesh in sensitive)


def placement_dependencies(core, context, conversion, inputs, columns):
    # 2026-11-18: Even an absent column can become eligible when its wheel or
    # mirrored fascia returns to the required pose. Record those potential
    # inputs as well as existing clearance neighbours, including blank meshes.
    from beamxp.source_structure_cache import source_visual_rows_for_config

    sensitive = set(inputs.texture_correction_ids) & set(inputs.flexbody_meshes)
    sensitive.update(core.selected_steering_refs(conversion))
    for config in inputs.generated_variant_targets:
        _, (rows, errors) = source_visual_rows_for_config(core, context, config)
        if errors:
            return None
        sensitive.update(row.effective.get('mesh') for row in rows if row.section == 'props'
                         and (row.effective.get('func') == 'steering' or str(row.effective.get('func', '')).startswith('$')))
    for *_, surrounding in columns:
        sensitive.update(row[0] for row in surrounding)
    return sorted(sensitive - {None})
