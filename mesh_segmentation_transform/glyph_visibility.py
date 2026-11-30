"""2026-11-22: Transparent atlas paint is not visible glyph evidence."""

from __future__ import annotations

import numpy as np
from PIL import Image


def decal_opacity_member(archive, layer_scope):
    """2026-11-30: A single aligned visibility mask can carry independent lettering."""
    from beamxp.preview_map_specs import MAP_SPECS, stages
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    material = next((r.source_material for r in getattr(archive, 'materials', ())
                     if (r.materials_member, r.key) == layer_scope), {})
    if not _uses_visibility(material):
        return None
    try:
        layers = stages(material)
    except (TypeError, ValueError, OverflowError):
        return None
    if len(layers) != 1:
        return None
    stage = layers[0]
    opacity = stage.get('opacityMap')
    # 2026-11-30: defaultMat.hlsl/processLayers samples opacityMap.x and blends
    # successive layers. Ardente's upholstery maps select layers of paint.
    # A single mask can describe the decal only when its recipients share UV0.
    if not isinstance(opacity, str) or not opacity.strip() or opacity.lstrip().startswith('@'):
        return None
    if str(stage.get('animFlags') or 0) not in {'0', '0.0'}:
        return None
    for names, uv, _ in MAP_SPECS:
        if any(stage.get(name) for name in names) and (
                str(stage.get(uv) or 0) not in {'0', '0.0'} or 'detail' in names[0].lower()):
            return None
    return rhd.resolve_archive_texture_member(archive, opacity, layer_scope[0])


def _uses_visibility(material):
    translucent = str(material.get('translucent', False)).lower() in {'true', '1'}
    alpha_test = str(material.get('alphaTest', False)).lower() in {'true', '1'}
    return alpha_test or (translucent and material.get('translucentBlendOp') != 'None')


def independent_marks(ledger, member, stage_keys, masks, flipped_islands, ordinary_boxes, config):
    """2026-11-30: Recheck decal ownership at the final layer's scale after mesh surgery."""
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.surgery_glyphs import evidence_detection

    for source, evidence in ledger.layers.items():
        if not evidence.independent_opacity or not evidence.regions:
            continue
        if (source != member.lower() and evidence.target_stage_keys is not None
                and not set(stage_keys).intersection(evidence.target_stage_keys)):
            continue
        scoped = evidence_detection(evidence, masks.mirror, config)
        boxes, rotations, inks = scoped.regions, scoped.rotations, scoped.masks
        if evidence.size != masks.mirror.shape[::-1]:
            boxes, rotations, _, inks = rhd.deduplicate_region_detections(
                boxes, rotations, inks, preserve_disjoint_marks=True)
        for box, rotation, ink in zip(boxes, rotations, inks):
            x, y, w, h = box
            window = np.s_[y:y + h, x:x + w]
            if flipped_islands[window].any() or masks.rigid[window].any():
                continue
            if not any(rhd._rectangles_overlap(box, other) for other in ordinary_boxes):
                yield box, rotation, ink


def visibility_sources(archive, candidates, texture_member):
    """2026-11-22: Only compare directly aligned, single-layer opacity maps."""
    from beamxp.preview_map_specs import MAP_SPECS, stages
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    records = {(r.materials_member, r.key): r.source_material for r in archive.materials}
    sources = set()
    checked = set()
    for _part, binding in candidates:
        stage_key = getattr(binding, 'stage_key', 'baseColorMap')
        key = (binding.materials_member, binding.material_key, stage_key)
        if key in checked:
            continue
        checked.add(key)
        material = records.get(key[:2], {})
        if not _uses_visibility(material):
            return ()
        layers = stages(material)
        if len(layers) != 1:
            return ()
        stage = layers[0]
        uv_field = next((uv for names, uv, _linear in MAP_SPECS if stage_key in names), None)
        # 2026-11-22: materialEditor.lua/getOrSetLayerData names the UV selectors;
        # defaultMat.hlsl/processLayers samples opacityMap.x on its own UV set.
        # UV1, animation and layer blending require a surface-space comparison.
        if (uv_field is None or int(stage.get(uv_field) or 0)
                or int(stage.get('opacityMapUseUV') or 0)
                or int(stage.get('animFlags') or 0) or stage.get('opacityDetailMap')):
            return ()
        reference = stage.get(stage_key)
        if not isinstance(reference, str) or rhd.resolve_archive_texture_member(
                archive, reference, binding.materials_member) != texture_member:
            return ()
        opacity = stage.get('opacityMap')
        if not isinstance(opacity, str) or opacity.lstrip().startswith('@'):
            return ()
        member = rhd.resolve_archive_texture_member(archive, opacity, binding.materials_member)
        if member is None or member == texture_member:
            return ()
        sources.add(member)
    return tuple(sorted(sources))


def visible_region_indices(archive, candidates, texture_member, regions, masks, size, config):
    """2026-11-22: Keep ordinary marks whose ink mostly survives authored opacity.

    This only rejects hidden colour/relief patches; it does not detect or donate
    opacity glyphs. Ordinary-first fallback still runs after all sibling maps.
    Any nonzero opacity counts, preserving translucent and antialiased strokes.
    """
    from beamxp.core.texture_cache import open_cached_texture_image
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.surgery_glyphs import glyph_overlap

    keep = list(range(len(regions)))
    if not regions:
        return keep
    sources = visibility_sources(archive, candidates, texture_member)
    if not sources:
        return keep
    visible = np.zeros(size[::-1], dtype=bool)
    for member in sources:
        with open_cached_texture_image(rhd.extract_archive_member(archive, member),
                                       enabled=config.enable_decoded_texture_cache) as image:
            # 2026-11-22: Use the red channel, not RGBA alpha or luminance.
            channel = image.convert('RGB').getchannel('R')
            if channel.size != size:
                channel = channel.resize(size, Image.Resampling.NEAREST)
            visible |= np.asarray(channel) > 0
    return [i for i, (bounds, mask) in enumerate(zip(regions, rhd._padded_masks(masks, len(regions))))
            if glyph_overlap(bounds, mask, visible) >= config.min_region_mirror_overlap]
