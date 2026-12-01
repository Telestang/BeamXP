"""Present reviewed racing materials on source geometry while other corrections run."""

import logging
import tempfile
from collections import defaultdict
from pathlib import Path

from beamxp.core.racing_texture_sources import STOCK_SHA256, stock_name
from beamxp.core.texture_cache import PIXEL_CACHE_VERSION
from beamxp.preview_materials import corrected_materials, normalise, prepare_materials
from beamxp.preview_reuse import (
    materials_available,
    metadata_cache,
    metadata_key,
    source_signature,
)
from mesh_segmentation_transform.racing_texture_recipes import RECIPE_VERSION

# 2026-11-24: pixel_description() of the 13 reviewed RGBA outputs. These let
# preview reuse pixels produced by an earlier export, after validating the DDS.
REVIEWED_PIXEL_KEYS = {
    "generic_racing_interior_alcantar_b.color.dds": "7e072694e5346069b8ceb26f83d65092fb89156266dc54c9613eeeeceacfecea",
    "generic_racing_interior_alcantar_m.data.dds": "b280d21899eefe1402880c2276a2d894a9296907cbfe475edb90d5f9d0dacf93",
    "generic_racing_interior_alcantar_r.data.dds": "57b846c477bc09461a3c1ccc64f4cfadd806eed4b300bf40a59da976ed2600d8",
    "generic_racing_interior_alumin_b.color.dds": "0fee9ce3f488c928dd8d191abcc191d5b09fae1321584681b7dca83790405eeb",
    "generic_racing_interior_alumin_m.data.dds": "081fed361c581b24f61d05eabb29cf5fdfad3be0b781f5aae97e1df2c719bf46",
    "generic_racing_interior_alumin_r.data.dds": "5f640f1fa3e38750f56c3fe33cdf82afc7fd1e2ffaa3c572b7852baac526fcdc",
    "generic_racing_interior_b.color.dds": "a51c44f72e2b7a8bb14ae865750a5a773c8d4b048119397e39ca2e6697406b7f",
    "generic_racing_interior_m.data.dds": "b59f5433c3d9d1d394d99d37682e544d99ae50472fd1fbabd0edab584ac3b31a",
    "generic_racing_interior_r.data.dds": "6e39a0707dac97875a7e923f8445bc59e05c19df3ea390aaecde741889056e0f",
    "grp_gauges_b.color.dds": "0cb34585ed20705e8f4af554e2504e1bae957fcd838f4326615e83870af27731",
    "grp_gauges_glow.color.dds": "6698c3242bb6f0780cd3095fe87ae310dc776b7eec0f2d5a7fa5c66766587836",
    "grp_gauges_imperial_b.color.dds": "ff415abfafab03b65f41d3ad53b48f3e295d7f17bdf2ccc89894ba394ab5d830",
    "grp_gauges_imperial_glow.color.dds": "0e883fade3ae895d7b1c7d7836eeff7b77c864a105e6c25e504a8d5344a404ae",
}


class RacingPreview:
    def __init__(self, scene, identity, appearance, cache, check, publish):
        self.scene = scene
        self.identity = metadata_key('reviewed_racing_sources', (RECIPE_VERSION, PIXEL_CACHE_VERSION, STOCK_SHA256, identity))
        self.source_identity = source_signature(scene)
        self.overridden = {(archive, dae, node) for archive, dae, node, _, _ in self.source_identity[2]}
        self.appearance = appearance
        self.cache = cache
        self.check = check
        self.publish = publish
        self.metadata = metadata_cache()
        self.materials = []
        self.ready_surfaces = set()
        self.mesh_surfaces = defaultdict(set)
        self.pending_nodes = defaultdict(set)
        for surface in scene.surfaces:
            mesh = scene.alias_to_mesh.get(surface.mesh, surface.mesh)
            if mesh in scene.source_material_pending:
                self.pending_nodes[surface.source_zip, surface.dae_member].add(surface.node)
            self.mesh_surfaces[mesh].add((surface.source_zip, surface.dae_member, surface.node,
                                         surface.symbol, normalise(surface.material)))

    def key(self, source):
        return metadata_key('reviewed_racing_materials_v1', (self.identity, source.source_zip, source.dae_member,
                            source.glyph_nodes, sorted(self.pending_nodes[source.source_zip, source.dae_member]),
                            {k: sorted(v) for k, v in self.scene.texture_uv_scope.items()}))

    def show(self, source, result):
        if not result['materials']:
            return
        self.materials.extend(result['materials'])
        self.ready_surfaces.update((source.source_zip, source.dae_member, *surface) for surface in result['surfaces'])
        meshes = frozenset(mesh for mesh, surfaces in self.mesh_surfaces.items() if surfaces <= self.ready_surfaces)
        if meshes:
            self.check()
            self.publish({'racing_meshes': meshes, 'render_materials': tuple(self.materials), 'pending': True,
                          'source_material_identity': self.source_identity, 'texture_sources': self.scene.texture_sources,
                          'snapshot': self.scene.preview_snapshot})

    def restore(self, source):
        result = self.metadata.load(self.key(source))
        if result is None or not materials_available(result['materials']):
            return False
        self.show(source, result)
        return True

    def prepare(self, archive, loaded, bindings, source, *, originals=None, warnings=None, source_cache=None):
        """Return source descriptors already composed here for the main source pass."""
        try:
            return self._prepare(archive, loaded, bindings, source, originals, warnings, source_cache)
        except (OSError, ValueError) as exc:
            # 2026-11-24: Eviction or a changed DDS during composition leaves the
            # ordinary texture job responsible for retrying and reporting errors.
            logging.getLogger(__name__).debug("Early racing materials unavailable for %s: %s", source.dae_member, exc)
            return (), set()

    def _prepare(self, archive, loaded, bindings, source, originals, warnings, source_cache):
        from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
        from mesh_segmentation_transform import racing_texture_export as racing

        checked = set(source.glyph_nodes)
        if not any(stock_name(member) and any(checked.intersection((p.key, p.node_id, p.node_name)) for p, _ in entries)
                   for member, entries in bindings.items()):
            return (), set()
        books = racing.cookbooks(archive, rhd.extract_archive_member, lambda _: None)
        ordinary, reviewed = racing.partition(bindings, books)
        excluded = {p.key for entries in ordinary.values() for p, _ in entries}
        excluded_nodes = set(self.scene.texture_uv_scope)
        excluded_nodes.update(node for archive_path, dae, node in self.overridden
                              if (archive_path, dae) == (source.source_zip, source.dae_member))
        parts = {p.key: p for entries in reviewed.values() for p, _ in entries if p.key not in excluded
                 and excluded_nodes.isdisjoint((p.key, p.node_id, p.node_name))}
        if not parts:
            return (), set()
        self.check()
        reviewed = {m: rows for m, entries in reviewed.items()
                    if (rows := [(p, b) for p, b in entries if p.key in parts])}
        selected = {m: rows for m, entries in reviewed.items()
                    if (rows := [(p, b) for p, b in entries if checked.intersection((p.key, p.node_id, p.node_name))])}
        if not selected:
            return (), set()
        # 2026-11-24: Unreflected placements use source pixels for every UV.
        # Only reflected meshes need the rasterised mark-overlap test.
        inspect = checked | self.pending_nodes[source.source_zip, source.dae_member]
        visibility_parts = {p.key for p in parts.values() if not inspect.isdisjoint((p.key, p.node_id, p.node_name))}
        symbols, visible = racing.mesh_domains(loaded, reviewed, books, visibility_parts=visibility_parts)
        deferred = {part for (part, _, _), value in visible.items() if value is None}
        # 2026-11-24: Unchecked atlas neighbours can be adopted by the final job.
        # Only reveal their source layout early when every reviewed mark misses.
        deferred.update(key for (key, _, _), value in visible.items() if value
                        and checked.isdisjoint((key, parts[key].node_id, parts[key].node_name)))
        outputs = racing.output_bindings(loaded, selected, visible, books)
        nodes = {name for p in parts.values() for name in (p.key, p.node_id, p.node_name)}
        errors = []
        if originals is None:
            originals = prepare_materials(archive, loaded, list(parts.values()), source, self.cache, self.check,
                                          errors, appearance=self.appearance, warnings=warnings, source_cache=source_cache)
        else:
            originals = [m for m in originals if (m['source_zip'], m['dae_member']) == (source.source_zip, source.dae_member)
                         and not nodes.isdisjoint(m['nodes'])]
        if errors or not originals:
            return (), set()
        bundle = {'source': {'source_zip': source.source_zip, 'dae_member': source.dae_member},
                  'maps': self._active_maps(outputs, books, originals)}
        materials = [*corrected_materials(originals, [bundle], self.cache), *originals]
        surfaces = set()
        for material in originals:
            eligible = symbols.keys() & set(material['nodes']) - deferred
            for key in eligible:
                surfaces.update((node, symbol, material['material']) for node in material['nodes'] for symbol in symbols[key])
        result = {'materials': materials, 'surfaces': tuple(surfaces)}
        self.check()
        self.metadata.store(self.key(source), result)
        self.show(source, result)
        return originals, set(parts)

    def _active_maps(self, outputs, books, originals):
        wanted = {item['member'] for m in originals for item in m['recipe']['maps'].values()}
        maps = []
        for member in sorted(wanted.intersection(outputs)):
            self.check()
            name = stock_name(member)
            key = REVIEWED_PIXEL_KEYS.get(name) if (RECIPE_VERSION, PIXEL_CACHE_VERSION) == (1, 1) else None
            if key is None or not self.cache.contains(key):
                rgba, _ = books(member).render(name)
                key = self.cache.store_pixels(rgba)
            layers = defaultdict(set)
            for part, binding in outputs[member]:
                layers[binding.materials_member, binding.material_key, normalise(binding.dae_material)].add(part.key)
            for layer, keys in layers.items():
                maps.append({'member': member, 'key': key, 'parts': tuple(sorted(keys)), 'layers': [layer]})
        self.check()
        return maps

    def from_prepared(self, sources, prepared, assets):
        from beamxp.shape_materials import load_shape_geometry
        from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

        indexed = defaultdict(set)
        for row in prepared.get('part_textures', ()):
            if any(stock_name(member) for member in row['members']):
                indexed[row['source_zip'], row['dae_member']].update(filter(None, row['names']))
        missing = []
        for source in sources:
            names = indexed.get((source.source_zip, source.dae_member))
            if names and not names.isdisjoint(source.glyph_nodes) and not self.restore(source):
                missing.append((source, names))
        if not missing:
            return
        with tempfile.TemporaryDirectory(prefix='bxrace_') as root:
            archives = {}
            for source, names in missing:
                self.check()
                if source.source_zip not in archives:
                    archives[source.source_zip] = rhd.scan_vehicle_archive(
                        Path(source.source_zip), Path(root) / str(len(archives)), assets,
                        cancel_check=self.check, include_surface_materials=True)
                archive = archives[source.source_zip]
                loaded = load_shape_geometry(archive, source.dae_member, self.check)
                parts = [p for p in loaded.parts if not names.isdisjoint((p.key, p.node_id, p.node_name))]
                self.prepare(archive, loaded, rhd.texture_bindings_for_parts(archive, loaded, parts), source,
                             originals=prepared['render_materials'])
