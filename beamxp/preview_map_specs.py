"""2026-10-28: Static material maps consumed by the preview shader."""

import struct

# 2026-10-28: Field names/UV selectors follow materialEditor.lua/getOrSetLayerData;
# channel roles and blending follow shadergen/defaultMat.hlsl/processLayers.
# Detail maps have independent UV selectors and share detailScale.
MAP_SPECS = (
    (("baseColorMap", "diffuseMap", "colorMap"), "diffuseMapUseUV", False),
    (("opacityMap",), "opacityMapUseUV", True),
    (("colorPaletteMap",), "colorPaletteMapUseUV", True),
    (("normalMap",), "normalMapUseUV", True),
    (("metallicMap",), "metallicMapUseUV", True),
    (("roughnessMap",), "roughnessMapUseUV", True),
    (("ambientOcclusionMap",), "ambientOcclusionMapUseUV", True),
    (("emissiveMap",), "emissiveMapUseUV", False),
    (("clearCoatMap",), "clearCoatMapUseUV", True),
    (("clearCoatRoughnessMap",), "clearCoatMapUseUV", True),
    (("baseColorDetailMap", "detailMap"), "detailMapUseUV", False),
    (("normalDetailMap", "detailNormalMap"), "normalDetailMapUseUV", True),
    (("metallicDetailMap",), "metallicDetailMapUseUV", True),
    (("roughnessDetailMap",), "roughnessDetailMapUseUV", True),
    (("ambientOcclusionDetailMap",), "ambientOcclusionDetailMapUseUV", True),
    (("opacityDetailMap",), "opacityDetailMapUseUV", True),
    (("specularMap", "specularityMap"), "specularMapUseUV", False),
    (("overlayMap",), "overlayMapUseUV", False),
    (("reflectivityMap",), "reflectivityMapUseUV", True),
    (("lightMap",), "lightMapUseUV", False),
)


def stages(material):
    values = [s for s in material.get("Stages") or [material] if isinstance(s, dict)]
    # 2026-11-01: materialEditor.lua/computeTotalTextureSize defaults PBR to
    # one active layer; legacy materials use up to four. Spare saved stages
    # are not active PBR layers (Hopper's engine retains roughness in stage 1).
    default = 1 if float(material.get("version") or 0) >= 1.5 else len(values)
    return values[:min(4, max(1, int(material.get("activeLayers") or default)))]


def references(material):
    return tuple(dict.fromkeys(str(value) for stage in stages(material) for names, _uv, _linear in MAP_SPECS
                               if (value := next((stage[n] for n in names if stage.get(n)), None))))


def normal_encoding(path):
    """2026-10-28: DDS format, never filename/colour heuristics, selects XY packing."""
    with open(path, "rb") as stream:
        header = stream.read(148)
    if header[:4] != b"DDS " or len(header) < 128:
        return 0
    fourcc = header[84:88]
    if fourcc == b"DXT5":
        return 2
    if fourcc in (b"ATI2", b"BC5U", b"BC5S"):
        return 1
    if fourcc == b"DX10" and len(header) >= 148 and struct.unpack_from("<I", header, 128)[0] in (82, 83, 84):
        return 1
    return 0
