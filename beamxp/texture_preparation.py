"""2026-10-26: Cancellable source preparation after the geometry preview loads."""

from __future__ import annotations

import tempfile
from concurrent.futures import CancelledError
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Event, Thread


@dataclass(frozen=True)
class TextureSource:
    source_zip: str
    dae_member: str
    nodes: tuple[str, ...]
    glyph_nodes: tuple[str, ...] = ()


def sources_from_payload(payload, correction_ids=()):
    """2026-10-26: Follow the resolved preview's actual source node references."""
    grouped = {}
    files = payload.get("dae_files", [])
    for instance in payload.get("instances", []):
        index = instance.get("dae")
        if not isinstance(index, int) or not 0 <= index < len(files):
            continue
        entry = files[index]
        if not entry.get("zip") or not entry.get("dae_path"):
            continue
        nodes, glyphs = grouped.setdefault((str(entry["zip"]), str(entry["dae_path"])), (set(), set()))
        names = {str(n) for n in instance.get("node_names", ()) if n}
        if instance.get("node"):
            names.add(str(instance["node"]))
        if instance.get("material_source_node"):
            names = {str(instance["material_source_node"])}
        nodes.update(names)
        if instance.get("mesh") in correction_ids and instance.get("view") != "stock":
            glyphs.update(names)
    return tuple(TextureSource(source, member, tuple(sorted(nodes)), tuple(sorted(glyphs)))
                 for (source, member), (nodes, glyphs) in sorted(grouped.items()))


def _binding_snapshot(binding, layer_snapshots):
    from dataclasses import asdict, replace

    # 2026-11-07: Layer bindings inherit the archive's frozen preview-layer
    # tuple. Retain that sharing in read-only diagnostics instead of deep-copying
    # its records for every mesh/map; keep each binding dictionary independent.
    layers = binding.preview_layers
    identity = id(layers)
    cached = layer_snapshots.get(identity)
    if cached is None:
        cached = (layers, tuple(asdict(layer) for layer in layers))
        layer_snapshots[identity] = cached
    result = asdict(replace(binding, preview_layers=()))
    result["preview_layers"] = cached[1]
    return result


def prepare_preview_textures(context, sources, cancelled: Event, *, asset_archives=None, on_materials=None,
                             prepare_glyphs=True, appearance=None, on_progress=None, material_overrides=(), racing_preview=None,
                             archive_identity=None, warm_correction_maps=True):
    """2026-10-26: Warm shared caches without writing conversion artifacts."""
    from dataclasses import asdict, replace

    from beamxp import hand_drive_core as core
    from beamxp.core.racing_texture_sources import stock_name
    from beamxp.core.texture_cache import decoded_texture_cache
    from beamxp.preview_material_cache import SourceMaterialCache
    from beamxp.preview_materials import prepare_materials
    from beamxp.preview_plates import plate_archives
    from beamxp.shape_materials import (
        load_shape_geometry,
        load_shape_materials,
        mounted_shape,
    )
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.surgery_glyphs import prepare_surgery_glyphs

    def check():
        if cancelled.is_set():
            raise CancelledError()

    check()
    assets = core.texture_correction_asset_archives(context) if asset_archives is None else asset_archives
    assets = [*plate_archives((appearance or {}).get("converted", {}).get("plates", {})), *assets]
    cache = decoded_texture_cache()
    config = replace(rhd.DEFAULT_RHD_CONFIG, detect_on_normal_map=True,
                     texture_job_workers=1, write_preview_png=False, write_debug_overlays=False)
    prepared = set()
    texture_assets, material_bindings = {}, []
    binding_layer_snapshots = {}
    material_definitions = {}
    part_textures = []
    render_materials = []
    errors, logs = [], []
    warnings = []
    evidence_layers = 0
    with tempfile.TemporaryDirectory(prefix="bxtex_") as temporary, ExitStack() as completed_materials:
        root = Path(temporary)
        archives = {}
        material_caches = {}
        for source_index, source in enumerate(sorted(sources, key=lambda s: not bool(s.glyph_nodes))):
            def progress(fraction, source_index=source_index):
                if on_progress is not None:
                    on_progress((source_index + fraction) / len(sources))

            check()
            if source.source_zip not in archives:
                workspace = root / str(len(archives))
                mounts = tuple(dict.fromkeys(Path(path) for path in (source.source_zip, *assets)))
                def scan(mounts=mounts, workspace=workspace):
                    return rhd.scan_vehicle_archive(mounts[0], workspace, mounts[1:], cancel_check=check,
                                                    include_surface_materials=True)
                if archive_identity is None:
                    archives[source.source_zip] = scan()
                else:
                    bank = SourceMaterialCache(tuple(archive_identity(path) for path in mounts))
                    archives[source.source_zip] = bank.archive(workspace, scan)
                    material_caches[source.source_zip] = bank
                    completed_materials.callback(bank.save)
            archive = archives[source.source_zip]
            check()
            needs_geometry = prepare_glyphs and bool(source.glyph_nodes)
            if needs_geometry:
                loaded = rhd.load_dae(rhd.extract_archive_member(
                    archive, source.dae_member, private_shape=True, cancel_check=check))
            else:
                owner, member = mounted_shape(archive, source.dae_member)
                loaded = load_shape_materials(owner, member, check, identity=archive.shape_identities.get(member))

            def selected(names, loaded=loaded):
                wanted = set(names)
                return [part for part in loaded.parts if wanted.intersection(
                    (part.key, part.node_id, part.node_name))]

            parts = selected(source.nodes)
            glyph_parts = selected(source.glyph_nodes)
            bindings = rhd.texture_bindings_for_parts(archive, loaded, parts, cancel_check=check)
            members_by_part = {part.key: set() for part in parts}
            for member, entries in bindings.items():
                for part, _binding in entries:
                    members_by_part[part.key].add(member)
            part_textures.extend({"source_zip": source.source_zip, "dae_member": source.dae_member,
                                  "names": (part.key, part.node_id, part.node_name),
                                  "members": tuple(sorted(members_by_part[part.key]))} for part in parts)
            need_glyph_bindings = (prepare_glyphs or warm_correction_maps
                                   or (racing_preview is not None and any(stock_name(m) for m in bindings)))
            glyph_bindings = (rhd.texture_bindings_for_parts(archive, loaded, glyph_parts, cancel_check=check)
                              if glyph_parts and need_glyph_bindings else {})

            known_maps = {}
            def decode(members, source=source, archive=archive, known_maps=known_maps, *, report=False):
                for member_index, member in enumerate(members):
                    check()
                    if report:
                        progress(.7 + .3 * member_index / len(members))
                    identity = (source.source_zip, member)
                    if identity in prepared:
                        continue
                    try:
                        known = known_maps.get(member)
                        if known and cache.contains(known["key"]):
                            key, size = known["key"], known["size"]
                        else:
                            path = rhd.extract_archive_member(archive, member)
                            pixels, key = cache.pixels_with_key(path)
                            size = (pixels.shape[1], pixels.shape[0])
                        texture_assets[identity] = {"source_zip": source.source_zip, "member": member,
                                                    "key": key, "size": size}
                        prepared.add(identity)
                    except Exception as exc:
                        errors.append(f"{member}: {exc}")

            remaining = parts
            early = ()
            if racing_preview is not None and any(stock_name(member) for member in glyph_bindings):
                racing_dae = loaded if needs_geometry else load_shape_geometry(archive, source.dae_member, check)
                racing_bindings = bindings
                if not needs_geometry:
                    # 2026-12-01: The racing atlas inspects real UV triangles
                    # and transforms. Keep the resolved bindings and attach
                    # their original geometry only for this inspection.
                    full_parts = {p.key: p for p in racing_dae.parts}
                    racing_bindings = {m: [(full_parts[p.key], b) for p, b in rows]
                                       for m, rows in bindings.items()}
                early, done = racing_preview.prepare(archive, racing_dae, racing_bindings, source, warnings=warnings,
                                                     source_cache=material_caches.get(source.source_zip))
                if done:
                    remaining = [part for part in parts if part.key not in done]
            materials = prepare_materials(archive, loaded, remaining, source, cache, check, errors,
                                          appearance=appearance, warnings=warnings,
                                          source_maps=known_maps,
                                          source_cache=material_caches.get(source.source_zip),
                                          on_progress=lambda fraction: progress(.7 * fraction),
                                          material_overrides=[entry[2:] for entry in material_overrides
                                                              if entry[:2] == (source.source_zip, source.dae_member)])
            if early:
                # 2026-11-24: COLLADA parts with overlapping aliases retain
                # their original binding precedence after the early handoff.
                order = {frozenset((p.key, p.node_id, p.node_name)): i for i, p in enumerate(parts)}
                materials = sorted((*early, *materials), key=lambda m: order[frozenset(m['nodes'])])
            for material in early:
                for item in material['recipe']['maps'].values():
                    known_maps[item['member']] = item
            render_materials.extend(materials)
            if on_materials is not None:
                on_materials({"render_materials": tuple(render_materials), "errors": tuple(errors), "warnings": tuple(warnings), "pending": True})
            if prepare_glyphs or warm_correction_maps:
                decode(glyph_bindings)
            if prepare_glyphs and glyph_bindings:
                from mesh_segmentation_transform import racing_texture_export as racing

                if any(stock_name(member) for member in glyph_bindings):
                    books = racing.cookbooks(archive, rhd.extract_archive_member, logs.append)
                    glyph_bindings, _ = racing.partition(glyph_bindings, books)
            if glyph_bindings and prepare_glyphs:
                evidence = prepare_surgery_glyphs(
                    glyph_bindings,
                    {"archive": archive, "loaded": loaded, "config": config,
                     "mser_config": rhd.DEFAULT_CONFIG, "relief_mser_config": rhd.DEFAULT_RELIEF_DETECTION_CONFIG,
                     "session": rhd.ProductionDetectionSession(), "cancel_check": check},
                    root / "detection", {}, logs.append, qualify_surgery=False, cancel_check=check,
                )
                evidence_layers += len(evidence)
            # 2026-12-01: Correction candidates include unequipped skins sharing
            # a mapTo. Keep their member names above for shared-atlas decisions.
            # The live renderer already prepared every active stock/converted
            # shader input. Decoding other candidates can evict those pixels.
            members = bindings if warm_correction_maps else (m for m in bindings if m in known_maps)
            decode(tuple(members), report=True)
            # 2026-10-26: Retain lightweight bindings, not LoadedDae/archive
            # objects or pixel arrays that would bypass the memory budget.
            for member, entries in bindings.items():
                if (source.source_zip, member) not in texture_assets:
                    continue
                for part, binding in entries:
                    material_bindings.append({"source_zip": source.source_zip, "dae_member": source.dae_member,
                                              "part": part.key, "binding": _binding_snapshot(binding, binding_layer_snapshots),
                                              "symbols": tuple(sorted(rhd.material_symbols_for_binding(loaded, binding)))})
            used_materials = {(binding.materials_member, binding.material_key)
                              for member, entries in bindings.items()
                              if warm_correction_maps or (source.source_zip, member) in texture_assets
                              for _part, binding in entries}
            for record in archive.materials:
                if (record.materials_member, record.key) in used_materials:
                    identity = (source.source_zip, record.materials_member, record.key, record.archive_index)
                    material_definitions[identity] = {"source_zip": source.source_zip, "material": asdict(record)}
            progress(1.)
        check()
    return {"textures": len(prepared), "evidence_layers": evidence_layers,
            "errors": tuple(errors), "warnings": tuple(warnings), "log": tuple(logs),
            "assets": tuple(texture_assets.values()), "bindings": tuple(material_bindings),
            "part_textures": tuple(part_textures),
            "materials": tuple(material_definitions.values()), "render_materials": tuple(render_materials)}


class LatestTexturePreparation:
    """2026-11-08: Latest scene wins; equivalent active texture work may finish."""

    def __init__(self, completed, prepare=prepare_preview_textures, *, progressive=False, racing_preview=False,
                 correction_progress=False):
        self._completed = completed
        self._prepare = prepare
        self._progressive = progressive
        self._racing_preview = racing_preview
        self._correction_progress = correction_progress
        self._condition = Condition()
        self._pending = None
        self._active = None
        self._active_context = None
        self._active_reuse = None
        self._active_source = None
        self._source_only = False
        self._active_geometry = None
        self._closed = False
        self._thread = Thread(target=self._run, name="beamxp-textures", daemon=True)
        self._thread.start()

    @property
    def busy(self):
        with self._condition:
            return self._active is not None or self._pending is not None

    def submit(self, key, context, sources, *, reuse_key=None, source_key=None):
        with self._condition:
            if self._closed:
                return
            reuse = (id(context), reuse_key) if reuse_key is not None else None
            # 2026-11-08: Keep an equivalent active correction alive. Its
            # completed caches feed the latest scene's placement on the next
            # pass; the old scene is never presented as the new request.
            source = (id(context), source_key) if source_key is not None else None
            # 2026-11-24: Finish decoding matching source materials when the
            # correction scope arrives. The next pass adopts that source cache.
            keep_source = source is not None and source == self._active_source and (
                self._source_only or getattr(sources, 'source_preview', False))
            geometry = getattr(sources, 'texture_geometry_edit_key', None)
            keep_geometry = geometry is not None and self._active_geometry == (id(context), geometry)
            # 2026-11-24: The latest layout must still validate adoption, but its
            # unchecked neighbour cannot invalidate the active job's source pixels.
            if not (keep_source or keep_geometry) and (reuse is None or self._active_reuse != reuse):
                self.cancel()
            elif self._pending is not None:
                self._pending[3].set()
            self._pending = (key, context, sources, Event(), reuse, source)
            self._condition.notify()

    def cancel(self):
        with self._condition:
            if self._active is not None:
                self._active.set()
            if self._pending is not None:
                self._pending[3].set()
            self._pending = None

    def close(self):
        with self._condition:
            self._closed = True
            self.cancel()
            self._condition.notify()

    def working_on_projects(self, projects):
        with self._condition:
            return any(context is not None and (projects is None or context.project_dir in projects) for context in
                       (self._active_context, self._pending[1] if self._pending else None))

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                key, context, sources, cancelled, reuse, source = self._pending
                self._pending = None
                self._active = cancelled
                self._active_context = context
                self._active_reuse = reuse
                self._active_source = source
                self._source_only = getattr(sources, 'source_preview', False)
                geometry = getattr(sources, 'texture_geometry_edit_key', None)
                self._active_geometry = (id(context), geometry) if geometry is not None else None
            result, error = None, None
            try:
                def publish(materials, key=key, cancelled=cancelled, reuse=reuse):
                    with self._condition:
                        if not self._closed and not cancelled.is_set():
                            # 2026-11-08: Progress belongs to the shared job;
                            # presentation of geometry still belongs only to
                            # the scene that requested it.
                            current_key = (self._pending[0] if reuse is not None
                                           and self._pending is not None and self._pending[4] == reuse
                                           and materials.get("progress_only") else key)
                            self._completed(current_key, materials, None)

                options = {"on_materials": publish} if self._progressive else {}
                if self._correction_progress:
                    options["on_correction_progress"] = publish
                if self._racing_preview and getattr(sources, 'source_material_pending', None):
                    options["on_racing_materials"] = publish
                result = self._prepare(context, sources, cancelled, **options)
            except CancelledError:
                pass
            except Exception as exc:
                error = str(exc)
            with self._condition:
                self._active = None
                self._active_context = None
                self._active_reuse = None
                self._active_source = None
                self._active_geometry = None
                superseded = self._pending is not None and (
                    (reuse is not None and self._pending[4] == reuse) or (
                        geometry is not None and context is self._pending[1]
                        and geometry == getattr(self._pending[2], 'texture_geometry_edit_key', None)))
                if not self._closed and not cancelled.is_set() and not superseded:
                    if (isinstance(result, dict) and 'source_material_pending' in result and self._pending is not None
                            and source is not None and source == self._pending[5]):
                        next_key, _, next_scene, *_ = self._pending
                        mask = getattr(next_scene, 'source_material_pending', None)
                        if mask is not None:
                            self._completed(next_key, {**result, 'source_material_pending': mask}, None)
                        continue
                    self._completed(key, result, error)
