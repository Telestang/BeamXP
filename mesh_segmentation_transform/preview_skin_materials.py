"""Resolve the fitted skin's correction inputs from the mounted material aliases."""

import copy

from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets


def fitted_skin_archive(archive, loaded, parts, suffixes):
    """Keep the exporter's shared mesh scope while resolving the preview's material variants."""
    # 2026-12-01: sections/licenseplatesSkins.lua/process installs a slot/name
    # via setSkin. The renderer looks up <material>.<slot>.<name> in slot
    # order. The exporter's implicit lookup also finds every alternative skin
    # for a base; only the fitted alternative can contribute preview glyphs.
    index = assets.archive_materials_by_alias(archive)
    groups = {group for part in {p.key: p for p in parts}.values()
              for group in assets._material_alias_groups_for_part(loaded, part)}
    decisions = {}

    def options(key):
        if key in decisions:
            return decisions[key]
        records = index.get(key, ())
        ordinary, variants = set(), set()
        for record in records:
            names = [assets._normalise_material_alias(alias) for alias in record.aliases
                     if key in assets._material_alias_lookup_keys(alias)]
            identity = (record.materials_member, record.key)
            if names and all(name.startswith((key + '.skin.', key + '.skin_')) for name in names):
                variants.add(identity)
            else:
                ordinary.add(identity)
        selected = ordinary
        if variants:
            for suffix in suffixes:
                exact = key + suffix.lower()
                matches = {(record.materials_member, record.key) for record in index.get(exact, ())
                           if any(assets._normalise_material_alias(alias) == exact for alias in record.aliases)}
                if fitted := matches & (ordinary | variants):
                    selected = fitted
        # 2026-12-01: A missing base leaves only implicitly matched skins.
        # The source preview's record_for resolves that tie by mount/file/key.
        if variants and not selected:
            fallback = min(records, key=lambda record: (
                record.archive_index, record.materials_member.count("/"),
                record.materials_member.lower(), record.key.lower()))
            selected = {(fallback.materials_member, fallback.key)}
        keep = selected
        decisions[key] = keep, (ordinary | variants) - keep
        return decisions[key]

    keep_anywhere, rejected = set(), {}
    for aliases in groups:
        keys = {key for alias in aliases for key in assets._material_alias_lookup_keys_with_switch_targets(archive, alias)}
        explicit = {assets._normalise_material_alias(alias) for alias in aliases}
        explicit.update(assets._normalise_material_alias(target) for key in keys
                        for target in archive.material_switch_targets.get(key, ()))
        # 2026-12-01: A directly authored variant can be painted next to a
        # base slot on the same part. Its implicit base is only a fallback.
        fallback = {base for name in explicit if index.get(name)
                    for base in assets._material_alias_lookup_keys(name)
                    if name.startswith((base + '.skin.', base + '.skin_'))} - explicit
        keep, drop = set(), set()
        for key in keys:
            used, unused = options(key)
            if key in fallback:
                drop.update(used)
            else:
                keep.update(used)
            drop.update(unused)
        keep_anywhere.update(keep)
        if excluded := drop - keep:
            rejected[aliases] = excluded
    if not rejected:
        return archive
    drop = set().union(*rejected.values()) - keep_anywhere
    scoped = copy.copy(archive)
    scoped.materials = tuple(record for record in archive.materials if (record.materials_member, record.key) not in drop)
    # 2026-12-01: A separately authored slot may explicitly bind a skin
    # excluded on a base-material surface in the very same correction.
    scoped.preview_skin_exclusions = {group: frozenset(remaining) for group, records in rejected.items()
                                      if (remaining := records - drop)}
    scoped.lookup_indexes = {}
    return scoped
