"""2026-10-26: Bounded texture residency and material draws on the GL thread."""

from __future__ import annotations

import json
import pickle
from collections import OrderedDict
from threading import Event

import numpy as np

from beamxp.core.texture_cache import decoded_texture_cache
from beamxp.preview_display_uv import display_reflections
from beamxp.preview_layers import bind_layers, gpu_keys, upgrade_sampler_plan
from beamxp.preview_materials import enabled, normalise
from beamxp.preview_texture_budget import (
    TextureAllocation,
    allocate_textures,
    texture_requirements,
)
from beamxp.preview_texture_edits import correction_meshes
from beamxp.preview_texture_uploads import (
    TextureUploadPreparation,
    UploadRequest,
    prepare_chunks,
)
from beamxp.preview_vehicle_state import RENDER_STATES

# 2026-10-28: The Store minimum is 4 GiB VRAM. Reserve at most half for
# preview textures, leaving room for framebuffers, geometry and the desktop.
GPU_BYTES = 2 * 1024**3


def _plate_culling(material):
    if not material.get("plate_side"):
        return False, False
    recipe = material.get("recipe", {})
    return tuple(not enabled(view.get("material", {}).get("doubleSided"))
                 for view in (recipe, material.get("stock_recipe", recipe)))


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
        self._bindings = {}
        self._planned_materials = None
        self._bound_scene = None
        self._bound_state = None
        self._batch_points = []
        self._batch_meshes = []
        self._pending_uploads = {}
        self._draw_plan_signatures = {}
        self._display_uv_geometry = {}
        self.pending_meshes = frozenset()
        self.pending_count = self.draw_count = 0
        self.shadow_revision = 0

    def clear_scene(self):
        self.cancel_uploads()
        self._display_uv_geometry.clear()
        for resource in (*self.vaos, *self.pick_vaos, self.ibo):
            if resource is not None:
                resource.release()
        self.vaos, self.ibo, self.scene = (), None, None
        self.pick_vaos = ()
        self.materials, self.batches, self.visible = (), [], None
        self.matches = []
        self._bound_scene = None
        self._batch_points, self._batch_meshes = [], []
        self.pending_count = self.draw_count = 0

    def set_pending_meshes(self, meshes):
        pending = None if meshes is None else frozenset(meshes)
        if pending == self.pending_meshes:
            return False
        previous, self.pending_meshes = self.pending_meshes, pending
        # 2026-11-08: Whole-scene waiting is a draw-state change: retain
        # geometry, batch indices and every resident texture untouched.
        if previous or pending:
            self.rebuild()
        else:
            self.shadow_revision += 1
        return True

    def create_scene(self, scene, converted, stock):
        self.scene = scene
        self._display_uv_geometry.clear()
        self.ibo = self.ctx.buffer(reserve=4)
        self.vaos = tuple(self.ctx.vertex_array(self.owner.prog, layout, index_buffer=self.ibo) for layout in (converted, stock))
        self.rebuild()

    def reposition(self, scene, changed_meshes):
        # 2026-11-07: The geometry updater verified identical topology and
        # addressing. Keep draw indices/bindings; refresh sorting centres only
        # for material batches containing a mesh that actually moved.
        previous = self.scene
        self.scene = scene
        for key in list(self._display_uv_geometry):
            if key[0].mesh in changed_meshes:
                del self._display_uv_geometry[key]
        if previous.surfaces == scene.surfaces and self._bound_scene is previous:
            self._bound_scene = scene
            if any(s.mesh in changed_meshes and (m.get("layers") or {}).get("display_slots") for s, m in self.matches):
                self.rebuild()
                return
            for index, (points, meshes) in enumerate(zip(self._batch_points, self._batch_meshes)):
                if meshes & changed_meshes:
                    centers = tuple(vertices[points].mean(axis=0) for vertices in (scene.verts_converted, scene.verts_stock))
                    batch = self.batches[index]
                    self.batches[index] = (*batch[:5], centers, *batch[6:])

    def set_materials(self, materials):
        self.materials = [upgrade_sampler_plan(material, self.owner.material_samplers) for material in materials]
        self._draw_plan_signatures = {}
        material_index = {}
        signatures, plans = {}, {}
        for material in self.materials:
            # 2026-11-07: Recipes drive preparation, not GPU binding. Shared
            # layer plans are fingerprinted once per update; inspect their
            # contents so even an in-place descriptor edit invalidates reuse.
            layers = []
            for field in ("layers", "stock_layers", "uncorrected_layers"):
                plan = material.get(field)
                if id(plan) not in plans:
                    plans[id(plan)] = pickle.dumps(plan, protocol=5)
                layers.append(plans[id(plan)])
            signatures[id(material)] = (pickle.dumps({field: material.get(field) for field in (
                "key", "stock_key", "uncorrected_key", "size", "stock_size", "cutoff", "translucent")},
                protocol=5), *layers, _plate_culling(material))
            for node in material["nodes"]:
                for state in material.get("states", RENDER_STATES[1:]):
                    identity = (material["source_zip"], material["dae_member"], node, material["material"],
                                material.get("plate_side", ""), state)
                    material_index.setdefault(identity, material)
        bindings, bound_signatures = {}, {}
        # 2026-10-27: A source reused by an unreflected placement keeps its
        # original material even if another placement has a corrected variant.
        eligible = correction_meshes(self.scene)

        def matches(state):
            result = []
            for surface in self.scene.surfaces if self.scene else ():
                identity = (surface.source_zip, surface.dae_member, surface.node, normalise(surface.material))
                material = material_index.get((*identity, getattr(surface, "plate_side", ""), state)) or material_index.get((*identity, "", state))
                if material is None:
                    continue
                mesh = self.scene.alias_to_mesh.get(surface.mesh, surface.mesh)
                original = "uncorrected_key" in material and (
                    self.scene.modes.get(surface.mesh) not in {"mirror", "mirrorStructural"}
                    or eligible is not None and mesh not in eligible
                    or getattr(self.scene, "texture_payload", {}).get("instance_texture_fixes", {}).get(surface.mesh) is False
                    and mesh not in getattr(self.scene, "corrected_geometry_meshes", ()))
                key = (*identity, getattr(surface, "plate_side", ""), state, original)
                signature = signatures[id(material)]
                cached = bindings.get(key) or self._bindings.get(key)
                if cached is None or cached[0] != signature:
                    chosen = ({**material, "key": material["uncorrected_key"], "layers": material.get("uncorrected_layers")}
                              if original else material)
                    cached = (signature, chosen)
                bindings[key] = cached
                material = cached[1]
                bound_signatures[id(material)] = (signature, original)
                result.append((surface, material))
            return result

        by_state = {state: matches(state) for state in RENDER_STATES[1:]}
        matched = by_state.get(self.state, [])
        unchanged = (self._bound_scene is self.scene and self._bound_state == self.state and self.matches == matched)
        self.matches = matched
        self._bindings = bindings
        used = [material for _surface, material in self.matches]
        needed = {key for material in used for stock in (False, True) for key in gpu_keys(material, stock)}
        planned = list({id(material): material for state in by_state.values() for _surface, material in state}.values())
        self.arrays = {plan["array"]: plan for material in planned for field in ("layers", "stock_layers")
                       if (plan := material.get(field)) and plan.get("array")}
        # 2026-10-28: Count actual bindings in every inspection state, excluding
        # shadowed source descriptors. Native dimensions fit before any scaling;
        # state switches retain the same allocation for shared maps.
        planned_key = (tuple(sorted({bound_signatures[id(material)] for material in planned})),
                       self.ctx.info["GL_MAX_TEXTURE_SIZE"], GPU_BYTES, texture_requirements, allocate_textures)
        # 2026-11-07: Placement-only edits retain the same material bindings and
        # GPU allocations. A correction transition replaces only its bindings;
        # unchanged surfaces retain their prepared descriptors and resident maps.
        if planned_key != self._planned_materials:
            self._requirements = texture_requirements(planned, self.ctx.info["GL_MAX_TEXTURE_SIZE"])
            self.allocations = allocate_textures(self._requirements, GPU_BYTES)
            self._planned_materials = planned_key
            unchanged = False
        self.reduced_maps = sum(self.allocations[key].size != self._requirements[key].size for key in needed)
        # 2026-10-26: Reuse textures across scene edits; evict old vehicle maps
        # before uploads. Mip levels count toward the resident GPU budget.
        for key in list(self.resident):
            if key not in needed or self.resident_allocations.get(key) != self.allocations.get(key):
                texture, size = self.resident.pop(key)
                self.resident_allocations.pop(key, None)
                texture.release()
                self.bytes -= size
        if not unchanged:
            self.rebuild()
        self._bound_scene, self._bound_state = self.scene, self.state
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
        """2026-11-07: Synchronous convenience for headless callers; Tk streams chunks."""
        if key in self.resident:
            return True
        try:
            for chunk in prepare_chunks(self.upload_request(key), decoded_texture_cache(), Event()):
                self.upload_chunk(chunk)
        except ValueError:
            self.cancel_uploads(key)
            return False
        return key in self.resident

    def upload_array(self, key):
        return self.upload(key)

    def upload_request(self, key):
        array = key in self.arrays
        return UploadRequest(key, self.allocations[key], tuple(self.arrays[key]["keys"]) if array else (key,), array)

    def create_upload_preparer(self):
        return TextureUploadPreparation(cache_factory=decoded_texture_cache)

    def cancel_uploads(self, key=None):
        for pending in list(self._pending_uploads):
            if key is None or pending == key:
                self._pending_uploads.pop(pending)[0].release()

    def upload_chunk(self, chunk):
        """2026-11-07: Only GL allocation/transfers run here, on the owning thread."""
        request = chunk.request
        key, allocation = request.key, request.allocation
        if key in self.resident:
            return True
        if self.allocations.get(key) != allocation:
            self.cancel_uploads(key)
            return False
        if key not in self._pending_uploads:
            if chunk.layer or chunk.y:
                return False
            size = TextureAllocation(chunk.width, chunk.height, allocation.depth, allocation.components).bytes
            if self.bytes + size > GPU_BYTES:
                return False
            if request.array:
                texture = self.ctx.texture_array((chunk.width, chunk.height, allocation.depth), 4, alignment=1)
            else:
                texture = self.ctx.texture((chunk.width, chunk.height), allocation.components, alignment=1,
                    internal_format={1: 0x8229, 2: 0x822B}.get(
                        allocation.components, 0x8058 if key.startswith("linear:") else 0x8C43))
            self._pending_uploads[key] = texture, size
        texture, size = self._pending_uploads[key]
        viewport = ((0, chunk.y, chunk.layer, chunk.width, chunk.rows, 1) if request.array else
                    (0, chunk.y, chunk.width, chunk.rows))
        texture.write(chunk.pixels, viewport=viewport, alignment=1)
        if not chunk.final:
            return False
        texture.build_mipmaps()
        texture.filter = (self.owner._moderngl.LINEAR_MIPMAP_LINEAR, self.owner._moderngl.LINEAR)
        if self.ctx.max_anisotropy > 1:
            texture.anisotropy = min(8., self.ctx.max_anisotropy)
        texture.repeat_x = texture.repeat_y = True
        self.resident[key] = (texture, size)
        self.resident_allocations[key] = allocation
        self.bytes += size
        self._pending_uploads.pop(key)
        return True

    def set_visible(self, names):
        self.visible = set(names)
        self.rebuild()

    def rebuild(self):
        if self.scene is None or self.ibo is None:
            return
        self.shadow_revision += 1
        scene = self.scene
        visible = np.zeros(len(scene.triangles), dtype=bool)
        names = self.visible if self.visible is not None else set(scene.groups) - set(scene.trigger_names)
        for name in names:
            for t0, t1, _v0, _v1 in scene.groups.get(name, ()):
                visible[t0:t1] = True
        pending = None
        if self.pending_meshes:
            pending = np.zeros_like(visible)
            for name in self.pending_meshes:
                for t0, t1, _v0, _v1 in scene.groups.get(name, ()):
                    pending[t0:t1] = True
        covered = np.zeros_like(visible)
        groups, plans_by_group, meshes_by_group = {}, {}, {}
        reflections = display_reflections(scene, self.matches, self._display_uv_geometry)
        for surface, material in self.matches:
            keys = (material["key"], material.get("stock_key", material["key"]))
            if any(key not in self.resident for stock in (False, True) for key in gpu_keys(material, stock)):
                continue
            indices = np.arange(surface.first, surface.end)[visible[surface.first:surface.end]]
            if pending is not None:
                indices = indices[~pending[indices]]
            if not len(indices):
                continue
            plans = (material.get("layers"), material.get("stock_layers"))
            signature = self._draw_plan_signatures.get(id(material))
            if signature is None:
                signature = self._draw_plan_signatures[id(material)] = json.dumps(plans, sort_keys=True)
            plate_surfaces = (None, None)
            if surface.first in scene.plate_winding:
                plate_surfaces = tuple(surface.first if cull else None for cull in _plate_culling(material))
            reflection = reflections.get(surface)
            identity = (keys, material["cutoff"], material["translucent"], signature, plate_surfaces, reflection)
            if reflection:
                plans = ({**plans[0], "display_reflection": reflection}, plans[1])
            plans_by_group[identity] = plans
            groups.setdefault(identity, []).append(indices)
            meshes_by_group.setdefault(identity, set()).add(surface.mesh)
            covered[indices] = True
        uncovered = visible & ~covered
        chunks = [scene.triangles[uncovered if pending is None else uncovered & ~pending].reshape(-1)]
        self.fallback_count, self.pending_count = chunks[0].size, 0
        if pending is not None:
            chunks.append(scene.triangles[visible & pending].reshape(-1))
            self.pending_count = chunks[1].size
        offset = self.fallback_count + self.pending_count
        self.batches = []
        self._batch_points, self._batch_meshes = [], []
        for identity, indices in groups.items():
            key, cutoff, translucent, _signature, plate_surfaces, _reflection = identity
            triangles = scene.triangles[np.concatenate(indices)]
            points = triangles.reshape(-1)
            centers = tuple(vertices[points].mean(axis=0) for vertices in (scene.verts_converted, scene.verts_stock))
            self.batches.append((key, cutoff, translucent, offset, points.size, centers, plans_by_group[identity], plate_surfaces))
            self._batch_points.append(points)
            self._batch_meshes.append(meshes_by_group[identity])
            chunks.append(points)
            offset += points.size
        data = np.concatenate(chunks).astype(np.int32)
        self.draw_count = data.size
        self.ibo.orphan(max(data.nbytes, 4))
        if data.nbytes:
            self.ibo.write(data.tobytes())

    def render(self, stock, view, fbo, *, picking=False, diagnostic=False, shadow=False):
        if not self.vaos:
            return
        vao = (self.pick_vaos if picking else self.vaos)[int(stock)]
        program = self.owner.pick_prog if picking else self.owner.prog
        program["use_texture"].value = False
        if self.pending_meshes is None:
            if not picking:
                program["pending_texture"].value = True
            if self.draw_count:
                vao.render(vertices=self.draw_count)
            if not picking:
                program["pending_texture"].value = False
            return
        if self.fallback_count:
            vao.render(vertices=self.fallback_count)
        if self.pending_count:
            if not picking:
                program["pending_texture"].value = True
            vao.render(vertices=self.pending_count, first=self.fallback_count)
            if not picking:
                program["pending_texture"].value = False
        program["albedo"].value = 0
        program["use_texture"].value = True
        # 2026-10-26: Blend transparent material batches back to front after
        # opaque surfaces. Depth writes stay off for the transparent pass.
        ordered = self.batches if shadow else sorted(self.batches, key=lambda b: (b[2], float(view[2, :3] @ b[5][int(stock)])))
        for key, cutoff, translucent, first, count, _centers, plans, plate_surfaces in ordered:
            plan = plans[int(stock)]
            if shadow and translucent:
                if plan and plan["blend"] in ("AddAlpha", "Mul"):
                    continue
                # 2026-12-07: A window material may include an opaque seal in
                # the same draw as the glass. Keep those texels in the caster.
                cutoff = max(cutoff, .92)
            sample_opacity = not shadow or (cutoff > 0 and not (plan and plan["opaque"]))
            if shadow:
                program["use_texture"].value = sample_opacity
            if sample_opacity:
                bind_layers(program, plan, self.resident)
                if not plan:
                    self.resident[key[int(stock)]][0].use(location=0)
                program["alpha_cutoff"].value = cutoff
            if not picking and not diagnostic:
                gl = self.owner._moderngl
                blend = plan.get("blend") if plan else "LerpAlpha"
                self.ctx.blend_func = ((gl.SRC_ALPHA, gl.ONE) if blend == "AddAlpha" else
                                       (gl.DST_COLOR, gl.ZERO) if blend == "Mul" else
                                       (gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA))
            fbo.depth_mask = picking or (not diagnostic and not translucent)
            winding = self.scene.plate_winding.get(plate_surfaces[int(stock)])
            if winding is not None:
                # 2026-11-25: The EU R4 backing occupies the same sheet as the
                # print. Respect the material's sidedness in both draw and pick.
                self.ctx.front_face = "cw" if winding[int(stock)] else "ccw"
                self.ctx.cull_face = "back"
                self.ctx.enable(self.owner._moderngl.CULL_FACE)
                try:
                    vao.render(vertices=count, first=first)
                finally:
                    self.ctx.disable(self.owner._moderngl.CULL_FACE)
                    self.ctx.front_face = "ccw"
            else:
                vao.render(vertices=count, first=first)
        fbo.depth_mask = not diagnostic
        if not picking and not diagnostic:
            self.ctx.blend_func = self.owner._moderngl.SRC_ALPHA, self.owner._moderngl.ONE_MINUS_SRC_ALPHA
        program["use_texture"].value = False
