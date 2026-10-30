"""2026-10-28: Allocate authored texture sizes without a scene-wide resolution cap."""

from dataclasses import dataclass, replace

from beamxp.preview_layers import gpu_keys
from beamxp.preview_materials import MAX_PREVIEW_SIZE


@dataclass(frozen=True)
class TextureAllocation:
    width: int
    height: int
    depth: int = 1
    components: int = 4
    priority: int = 4

    @property
    def size(self):
        return self.width, self.height

    @property
    def bytes(self):
        # 2026-10-28: Count every mip exactly, including narrow/non-square maps.
        width, height, pixels = self.width, self.height, 0
        while True:
            pixels += width * height
            if width == height == 1:
                return pixels * self.depth * self.components
            width, height = max(1, width // 2), max(1, height // 2)

    def reduced(self):
        return replace(self, width=max(1, self.width // 2), height=max(1, self.height // 2))


def texture_requirements(materials, max_size):
    result = {}

    def add(key, size, components=4, priority=4, depth=1):
        width, height = size
        scale = min(1., max_size / max(width, height))
        spec = TextureAllocation(max(1, round(width * scale)), max(1, round(height * scale)), depth, components, priority)
        previous = result.get(key)
        if previous:
            spec = TextureAllocation(max(spec.width, previous.width), max(spec.height, previous.height),
                                     max(spec.depth, previous.depth), max(spec.components, previous.components),
                                     max(spec.priority, previous.priority))
        result[key] = spec

    for material in materials:
        for stock in (False, True):
            plan = material.get("stock_layers" if stock else "layers")
            if not plan:
                size = material.get("stock_size" if stock else "size", material.get("size")) or (MAX_PREVIEW_SIZE,) * 2
                add(gpu_keys(material, stock)[0], size)
                continue
            if plan.get("array"):
                sizes = [plan["sizes"].get(key, (MAX_PREVIEW_SIZE,) * 2) for key in plan["keys"]]
                add(plan["array"], (max(w for w, h in sizes), max(h for w, h in sizes)), depth=len(sizes))
                continue
            for layer in plan["layers"]:
                for channel, key in enumerate(layer["maps"]):
                    if not key:
                        continue
                    components, priority = 4, 4
                    # 2026-10-28: These shader inputs sample only R. BC5 normals
                    # reconstruct Z from RG; RGB/DXT5 normals still need RGBA.
                    if channel in (1, 4, 5, 6, 8, 9, 12, 13, 14, 15):
                        components, priority = 1, 4 if channel in (1, 15) else 1
                    elif channel in (3, 11):
                        encoding = layer.get("formats", (0, 0))[int(channel == 11)]
                        components, priority = (2 if encoding == 1 else 4), 3
                    add(key, plan.get("sizes", {}).get(key, (MAX_PREVIEW_SIZE,) * 2), components, priority)
    return result


def allocate_textures(requirements, budget):
    allocations = dict(requirements)
    total = sum(spec.bytes for spec in allocations.values())
    # 2026-10-28: If native images exceed the bound, reduce individual maps.
    # Colour/opacity retain detail ahead of scalar lighting maps; unrelated
    # resident images keep their resolution and their existing GL objects.
    while total > budget:
        candidates = [key for key, spec in allocations.items() if max(spec.size) > 1]
        if not candidates:
            raise ValueError("Texture budget cannot hold even the smallest mip levels")
        key = max(candidates, key=lambda key: (max(allocations[key].size) / allocations[key].priority,
                                               allocations[key].bytes, key))
        old = allocations[key]
        allocations[key] = old.reduced()
        total -= old.bytes - allocations[key].bytes
    return allocations
