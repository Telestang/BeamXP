"""2026-10-26: Bounded texture residency and material draws on the GL thread."""

from __future__ import annotations

import json
import math
from collections import OrderedDict

import numpy as np
from PIL import Image

from beamxp.core.texture_cache import decoded_texture_cache
from beamxp.preview_layers import bind_layers, material_keys
from beamxp.preview_materials import MAX_PREVIEW_SIZE, match_surface

GPU_BYTES = 256 * 1024**2


class TextureRenderer:
    def __init__(self, renderer):
        self.owner = renderer
        self.ctx = renderer.ctx
        self.resident = OrderedDict()
        self.bytes = 0
        self.scene = None
        self.ibo = None
        self.vaos = ()
        self.pick_vaos = ()
        self.materials = ()
        self.batches = []
        self.visible = None
        self.fallback_count = 0
        self.matches = []
        self.upload_limit = MAX_PREVIEW_SIZE

    def clear_scene(self):
        for resource in (*self.vaos, *self.pick_vaos, self.ibo):
            if resource is not None:
                resource.release()
        self.vaos, self.ibo, self.scene = (), None, None
        self.pick_vaos = ()
        self.materials, self.batches, self.visible = (), [], None
        self.matches = []

    def create_scene(self, scene, converted, stock):
        self.scene = scene
        self.ibo = self.ctx.buffer(reserve=4)
        self.vaos = tuple(self.ctx.vertex_array(self.owner.prog, layout, index_buffer=self.ibo) for layout in (converted, stock))
        self.rebuild()

    def set_materials(self, materials):
        self.materials = materials
        self.matches = [(surface, material) for surface in self.scene.surfaces
                        if (material := match_surface(surface, materials))] if self.scene else []
        # 2026-10-27: A source reused by an unreflected placement keeps its
        # original material even if another placement has a corrected variant.
        self.matches = [(surface, {**material, "key": material["uncorrected_key"], "layers": material.get("uncorrected_layers")}
                         if "uncorrected_key" in material and self.scene.modes.get(surface.mesh) not in {"mirror", "mirrorStructural"}
                         else material) for surface, material in self.matches]
        used = [material for _surface, material in self.matches]
        needed = {key for material in used for stock in (False, True) for key in material_keys(material, stock)}
        sizes = {}
        for material in used:
            for stock in (False, True):
                plan = material.get("stock_layers" if stock else "layers")
                for key in material_keys(material, stock):
                    sizes[key] = (plan.get("sizes", {}).get(key) if plan else
                                  material.get("stock_size" if stock else "size", material.get("size"))) or (MAX_PREVIEW_SIZE,) * 2
        # 2026-10-27: Additional livery UV maps can exceed the resident budget.
        # Choose one resolution cap that fits both views before queuing uploads,
        # so upload order never decides which surfaces lose their textures.
        limit = MAX_PREVIEW_SIZE
        while limit > 1:
            total = 0
            for width, height in sizes.values():
                scale = min(1., limit / max(width, height))
                total += int(math.ceil(width * scale) * math.ceil(height * scale) * 16 / 3) + 4
            if total <= GPU_BYTES:
                break
            limit = max(1, limit // 2)
        resized = limit != self.upload_limit
        self.upload_limit = limit
        # 2026-10-26: Reuse textures across scene edits; evict old vehicle maps
        # before uploads. Mip levels count toward the resident GPU budget.
        for key in list(self.resident):
            if key not in needed or resized:
                texture, size = self.resident.pop(key)
                texture.release()
                self.bytes -= size
        self.rebuild()
        return list(dict.fromkeys(key for material in used
                                  for stock in (False, True) for key in material_keys(material, stock)
                                  if key not in self.resident))

    def create_pick_scene(self):
        renderer = self.owner
        self.pick_vaos = tuple(self.ctx.vertex_array(renderer.pick_prog, [
            (positions, "3f", "in_pos"), (renderer._vbo_pickid, "1f", "in_id"),
            (renderer._vbo_uv, "2f", "in_uv"),
            (renderer._vbo_uv1, "2f", "in_uv1"),
        ], index_buffer=self.ibo) for positions in (renderer._vbo_conv, renderer._vbo_stock))

    def upload(self, key):
        if key in self.resident:
            return True
        linear = key.startswith("linear:")
        pixels = decoded_texture_cache().cached_pixels(key.removeprefix("linear:"))
        if pixels is None:
            return False
        if max(pixels.shape[:2]) > self.upload_limit:
            image = Image.fromarray(pixels)
            image.thumbnail((self.upload_limit, self.upload_limit), Image.Resampling.LANCZOS)
            pixels = np.asarray(image)
        size = int(pixels.nbytes * 4 / 3) + 4
        if self.bytes + size > GPU_BYTES:
            return False
        # 2026-10-26: SRGB8_ALPHA8 decodes RGB for linear lighting/filtering;
        # the mask remains linear. The shader encodes RGB for the Tk image.
        texture = self.ctx.texture((pixels.shape[1], pixels.shape[0]), 4, pixels.tobytes(), alignment=1,
                                   internal_format=0x8058 if linear else 0x8C43)
        texture.build_mipmaps()
        texture.filter = (self.owner._moderngl.LINEAR_MIPMAP_LINEAR, self.owner._moderngl.LINEAR)
        texture.repeat_x = texture.repeat_y = True
        self.resident[key] = (texture, size)
        self.bytes += size
        return True

    def set_visible(self, names):
        self.visible = set(names)
        self.rebuild()

    def rebuild(self):
        if self.scene is None or self.ibo is None:
            return
        scene = self.scene
        visible = np.zeros(len(scene.triangles), dtype=bool)
        names = self.visible if self.visible is not None else set(scene.groups) - set(scene.trigger_names)
        for name in names:
            for t0, t1, _v0, _v1 in scene.groups.get(name, ()):
                visible[t0:t1] = True
        covered = np.zeros_like(visible)
        groups, plans_by_group = {}, {}
        for surface, material in self.matches:
            keys = (material["key"], material.get("stock_key", material["key"]))
            if any(key not in self.resident for stock in (False, True) for key in material_keys(material, stock)):
                continue
            indices = np.arange(surface.first, surface.end)[visible[surface.first:surface.end]]
            if not len(indices):
                continue
            plans = (material.get("layers"), material.get("stock_layers"))
            identity = (keys, material["cutoff"], material["translucent"], json.dumps(plans, sort_keys=True))
            plans_by_group[identity] = plans
            groups.setdefault(identity, []).append(indices)
            covered[indices] = True
        chunks = [scene.triangles[visible & ~covered].reshape(-1)]
        self.fallback_count = offset = chunks[0].size
        self.batches = []
        for identity, indices in groups.items():
            key, cutoff, translucent, _signature = identity
            triangles = scene.triangles[np.concatenate(indices)]
            points = triangles.reshape(-1)
            centers = tuple(vertices[points].mean(axis=0) for vertices in (scene.verts_converted, scene.verts_stock))
            self.batches.append((key, cutoff, translucent, offset, points.size, centers, plans_by_group[identity]))
            chunks.append(points)
            offset += points.size
        data = np.concatenate(chunks).astype(np.int32)
        self.ibo.orphan(max(data.nbytes, 4))
        if data.nbytes:
            self.ibo.write(data.tobytes())

    def render(self, stock, view, fbo, *, picking=False):
        if not self.vaos:
            return
        vao = (self.pick_vaos if picking else self.vaos)[int(stock)]
        program = self.owner.pick_prog if picking else self.owner.prog
        program["use_texture"].value = False
        if self.fallback_count:
            vao.render(vertices=self.fallback_count)
        program["albedo"].value = 0
        program["use_texture"].value = True
        # 2026-10-26: Blend transparent material batches back to front after
        # opaque surfaces. Depth writes stay off for the transparent pass.
        ordered = sorted(self.batches, key=lambda b: (b[2], float(view[2, :3] @ b[5][int(stock)])))
        for key, cutoff, translucent, first, count, _centers, plans in ordered:
            plan = plans[int(stock)]
            bind_layers(program, plan, self.resident)
            if not plan:
                self.resident[key[int(stock)]][0].use(location=0)
            program["alpha_cutoff"].value = cutoff
            fbo.depth_mask = picking or not translucent
            vao.render(vertices=count, first=first)
        fbo.depth_mask = True
        program["use_texture"].value = False
