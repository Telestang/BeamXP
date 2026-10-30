"""2026-10-26: Bounded texture residency and material draws on the GL thread."""

from __future__ import annotations

import json
from collections import OrderedDict

import numpy as np
from PIL import Image

from beamxp.core.texture_cache import decoded_texture_cache
from beamxp.preview_layers import bind_layers, gpu_keys
from beamxp.preview_materials import normalise
from beamxp.preview_texture_budget import (
    TextureAllocation,
    allocate_textures,
    texture_requirements,
)
from beamxp.preview_vehicle_state import RENDER_STATES

# 2026-10-28: The Store minimum is 4 GiB VRAM. Reserve at most half for
# preview textures, leaving room for framebuffers, geometry and the desktop.
GPU_BYTES = 2 * 1024**3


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
        self.allocations = {}
        self.resident_allocations = {}
        self.reduced_maps = 0
        self.arrays = {}
        self.state = "Ignition off"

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
        material_index = {}
        for material in materials:
            for node in material["nodes"]:
                for state in material.get("states", RENDER_STATES[1:]):
                    identity = (material["source_zip"], material["dae_member"], node, material["material"],
                                material.get("plate_side", ""), state)
                    material_index.setdefault(identity, material)
        uncorrected = {}
        # 2026-10-27: A source reused by an unreflected placement keeps its
        # original material even if another placement has a corrected variant.
        def matches(state):
            result = []
            for surface in self.scene.surfaces if self.scene else ():
                identity = (surface.source_zip, surface.dae_member, surface.node, normalise(surface.material))
                material = material_index.get((*identity, getattr(surface, "plate_side", ""), state)) or material_index.get((*identity, "", state))
                if material is None:
                    continue
                if "uncorrected_key" in material and self.scene.modes.get(surface.mesh) not in {"mirror", "mirrorStructural"}:
                    if id(material) not in uncorrected:
                        uncorrected[id(material)] = {**material, "key": material["uncorrected_key"], "layers": material.get("uncorrected_layers")}
                    material = uncorrected[id(material)]
                result.append((surface, material))
            return result

        by_state = {state: matches(state) for state in RENDER_STATES[1:]}
        self.matches = by_state.get(self.state, [])
        used = [material for _surface, material in self.matches]
        needed = {key for material in used for stock in (False, True) for key in gpu_keys(material, stock)}
        planned = list({id(material): material for state in by_state.values() for _surface, material in state}.values())
        self.arrays = {plan["array"]: plan for material in planned for field in ("layers", "stock_layers")
                       if (plan := material.get(field)) and plan.get("array")}
        # 2026-10-28: Count actual bindings in every inspection state, excluding
        # shadowed source descriptors. Native dimensions fit before any scaling;
        # state switches retain the same allocation for shared maps.
        requirements = texture_requirements(planned, self.ctx.info["GL_MAX_TEXTURE_SIZE"])
        self.allocations = allocate_textures(requirements, GPU_BYTES)
        self.reduced_maps = sum(self.allocations[key].size != requirements[key].size for key in needed)
        # 2026-10-26: Reuse textures across scene edits; evict old vehicle maps
        # before uploads. Mip levels count toward the resident GPU budget.
        for key in list(self.resident):
            if key not in needed or self.resident_allocations.get(key) != self.allocations.get(key):
                texture, size = self.resident.pop(key)
                self.resident_allocations.pop(key, None)
                texture.release()
                self.bytes -= size
        self.rebuild()
        return list(dict.fromkeys(key for material in used
                                  for stock in (False, True) for key in gpu_keys(material, stock)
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
        if key in self.arrays:
            return self.upload_array(key)
        linear = key.startswith("linear:")
        pixels = decoded_texture_cache().cached_pixels(key.removeprefix("linear:"))
        if pixels is None:
            return False
        allocation = self.allocations[key]
        if pixels.shape[1] > allocation.width or pixels.shape[0] > allocation.height:
            image = Image.fromarray(pixels)
            image.thumbnail(allocation.size, Image.Resampling.LANCZOS)
            pixels = np.asarray(image)
        pixels = np.ascontiguousarray(pixels[:, :, :allocation.components])
        size = TextureAllocation(pixels.shape[1], pixels.shape[0], components=allocation.components).bytes
        if self.bytes + size > GPU_BYTES:
            return False
        # 2026-10-26: SRGB8_ALPHA8 decodes RGB for linear lighting/filtering;
        # the mask remains linear. The shader encodes RGB for the Tk image.
        texture = self.ctx.texture((pixels.shape[1], pixels.shape[0]), allocation.components, pixels.tobytes(), alignment=1,
                                   internal_format={1: 0x8229, 2: 0x822B}.get(allocation.components, 0x8058 if linear else 0x8C43))
        texture.build_mipmaps()
        texture.filter = (self.owner._moderngl.LINEAR_MIPMAP_LINEAR, self.owner._moderngl.LINEAR)
        if self.ctx.max_anisotropy > 1:
            texture.anisotropy = min(8., self.ctx.max_anisotropy)
        texture.repeat_x = texture.repeat_y = True
        self.resident[key] = (texture, size)
        self.resident_allocations[key] = allocation
        self.bytes += size
        return True

    def upload_array(self, key):
        plan = self.arrays[key]
        allocation = self.allocations[key]
        width, height = allocation.size
        size = allocation.bytes
        if self.bytes + size > GPU_BYTES:
            return False
        texture = self.ctx.texture_array((width, height, allocation.depth), 4, alignment=1)
        for index, source in enumerate(plan["keys"]):
            pixels = decoded_texture_cache().cached_pixels(source.removeprefix("linear:"))
            if pixels is None:
                texture.release()
                return False
            image = Image.fromarray(pixels).resize((width, height), Image.Resampling.LANCZOS)
            texture.write(image.tobytes(), viewport=(0, 0, index, width, height, 1), alignment=1)
        texture.build_mipmaps()
        texture.filter = (self.owner._moderngl.LINEAR_MIPMAP_LINEAR, self.owner._moderngl.LINEAR)
        if self.ctx.max_anisotropy > 1:
            texture.anisotropy = min(8., self.ctx.max_anisotropy)
        texture.repeat_x = texture.repeat_y = True
        self.resident[key] = (texture, size)
        self.resident_allocations[key] = allocation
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
            if any(key not in self.resident for stock in (False, True) for key in gpu_keys(material, stock)):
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
            if not picking:
                gl = self.owner._moderngl
                blend = plan.get("blend") if plan else "LerpAlpha"
                self.ctx.blend_func = ((gl.SRC_ALPHA, gl.ONE) if blend == "AddAlpha" else
                                       (gl.DST_COLOR, gl.ZERO) if blend == "Mul" else
                                       (gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA))
            fbo.depth_mask = picking or not translucent
            vao.render(vertices=count, first=first)
        fbo.depth_mask = True
        if not picking:
            self.ctx.blend_func = self.owner._moderngl.SRC_ALPHA, self.owner._moderngl.ONE_MINUS_SRC_ALPHA
        program["use_texture"].value = False
