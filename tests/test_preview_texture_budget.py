"""2026-10-28: Preserve inspection detail and reuse within a bounded GPU allocation."""

from dataclasses import replace

import numpy as np
from test_preview_lighting import draw, material
from test_textured_preview import textured_renderer as _textured_renderer

from beamxp import preview_texture_renderer
from beamxp.preview_layers import layer_plan
from beamxp.preview_texture_budget import (
    TextureAllocation,
    allocate_textures,
    texture_requirements,
)

textured_renderer = _textured_renderer


def test_native_sizes_are_not_capped_by_the_cpu_colour_composite_limit():
    requirements = {f"color{i}": TextureAllocation(4096, 4096) for i in range(8)}
    requirements.update({f"normal{i}": TextureAllocation(4096, 4096, components=2, priority=3) for i in range(8)})
    requirements.update({f"scalar{i}": TextureAllocation(2048, 2048, components=1, priority=1) for i in range(24)})
    allocations = allocate_textures(requirements, preview_texture_renderer.GPU_BYTES)
    assert allocations == requirements
    assert sum(spec.bytes for spec in allocations.values()) <= preview_texture_renderer.GPU_BYTES


def test_pressure_reduces_scalar_maps_before_colour_and_normals():
    color = TextureAllocation(2048, 2048)
    normal = replace(color, components=2, priority=3)
    scalar = replace(color, components=1, priority=1)
    requirements = {"color": color, "normal": normal, "roughness": scalar, "ao": scalar}
    budget = color.bytes + normal.bytes + 2 * scalar.reduced().bytes
    allocations = allocate_textures(requirements, budget)
    assert allocations["color"] == color
    assert allocations["normal"] == normal
    assert allocations["roughness"].size == allocations["ao"].size == (1024, 1024)
    assert sum(spec.bytes for spec in allocations.values()) == budget


def test_narrow_mip_chain_is_budgeted_exactly():
    assert TextureAllocation(1, 8, components=1).bytes == 8 + 4 + 2 + 1
    assert TextureAllocation(4, 4, depth=3).bytes == (16 + 4 + 1) * 4 * 3


def test_shared_scalar_and_palette_map_keeps_all_channels():
    plan = layer_plan({"material": {"version": 1.5, "Stages": [
        {"roughnessMap": "shared", "colorPaletteMap": "shared"}]},
        "maps": {"shared": {"key": "sample", "size": (32, 32)}}})
    requirements = texture_requirements([{"layers": plan, "stock_layers": plan}], 8192)
    assert requirements["linear:sample"].components == 4


def test_new_scalar_map_does_not_resize_or_upload_existing_colour(textured_renderer, monkeypatch):
    renderer, _ = textured_renderer
    monkeypatch.setattr(preview_texture_renderer, "GPU_BYTES", 6200)
    images = {"base": np.full((32, 32, 4), [100, 110, 120, 255], np.uint8),
              "rough": np.full((32, 32, 4), [128, 128, 128, 255], np.uint8)}
    source = material({"baseColorMap": "base"}, images)
    draw(renderer, [source])
    key = source["layers"]["keys"][0]
    resident = renderer.textures.resident[key]
    updated = material({"baseColorMap": "base", "roughnessMap": "rough"}, images)
    uploads = renderer.textures.set_materials([updated])
    assert len(uploads) == 1 and key not in uploads
    assert renderer.textures.resident[key] is resident and resident[0].size == (32, 32)
    assert renderer.textures.upload(uploads[0])
    assert renderer.textures.resident[uploads[0]][0].size == (16, 16)
    assert renderer.textures.resident[uploads[0]][0].components == 1
    assert renderer.textures.reduced_maps == 1
    assert renderer.textures.bytes <= 6200


def test_compact_normal_and_scalar_storage_matches_rgba_rendering(textured_renderer, monkeypatch):
    renderer, _ = textured_renderer
    source = material({"baseColorMap": "base", "normalMap": "normal", "roughnessMap": "rough"},
                      {"base": [100, 110, 120, 255], "normal": [210, 128, 0, 255], "rough": [100, 0, 0, 255]})
    source["recipe"]["maps"]["normal"]["normal_encoding"] = 1
    plan = layer_plan(source["recipe"])
    source.update(layers=plan, stock_layers=plan)
    compact = draw(renderer, [source])
    assert {texture.components for texture, _size in renderer.textures.resident.values()} == {1, 2, 4}
    compact_bytes = renderer.textures.bytes

    def rgba_requirements(materials, max_size):
        return {key: replace(spec, components=4) for key, spec in texture_requirements(materials, max_size).items()}

    monkeypatch.setattr(preview_texture_renderer, "texture_requirements", rgba_requirements)
    rgba = draw(renderer, [source])
    np.testing.assert_array_equal(compact, rgba)
    assert compact_bytes < renderer.textures.bytes
