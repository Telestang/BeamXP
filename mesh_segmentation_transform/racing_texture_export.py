"""Apply reviewed racing-atlas recipes to the meshes selected for correction."""

import hashlib
import json
from collections import defaultdict
from dataclasses import replace
from functools import cache

import numpy as np

from beamxp.core.racing_texture_sources import racing_checksums, stock_name
from mesh_segmentation_transform import racing_texture_recipes as recipes


def cookbooks(archive, extract, log):
    checked_archives = set()

    @cache
    def for_directory(directory):
        def resolve(reference):
            name = reference.rsplit("/", 1)[-1]
            nearby = f"{directory}/{name}" if directory else name
            member = archive.member_by_lower.get(nearby, reference)
            actual = archive.member_by_lower.get(member.lower())
            if actual is not None:
                source = archive.member_source_zips.get(actual, archive.path)
                if source not in checked_archives:
                    racing_checksums(source, refresh=True)
                    checked_archives.add(source)
            return extract(archive, member)
        return recipes.RacingRecipes(resolve, log)

    return lambda member: for_directory(member.lower().rpartition("/")[0])


def partition(bindings, cookbook_for):
    """Keep all skin variants on a DAE material on one geometry policy."""
    by_alias = defaultdict(set)
    known = {}
    for member, entries in bindings.items():
        known[member] = stock_name(member)
        for _, binding in entries:
            by_alias[binding.dae_material].add(member)
    approved = {alias for alias, members in by_alias.items()
                if all(known[m] for m in members) and all(cookbook_for(m).matches(known[m]) for m in sorted(members))}
    ordinary, reviewed = {}, {}
    for member, entries in bindings.items():
        for part, binding in entries:
            target = reviewed if binding.dae_material in approved else ordinary
            target.setdefault(member, []).append((part, binding))
    return ordinary, reviewed


def mesh_domains(loaded, bindings, cookbook_for, *, visibility_parts=None):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform.surgery_glyphs import glyph_overlap

    protected = defaultdict(set)
    visible = {}
    for member, entries in bindings.items():
        name = stock_name(member)
        gauges = name.startswith(recipes.GAUGES)
        for part, binding in entries:
            symbols = rhd.material_symbols_for_binding(loaded, binding)
            key = (part.key, symbols, gauges)
            if key in visible:
                continue
            protected[part.key].update(symbols)
            if visibility_parts is not None and part.key not in visibility_parts:
                continue
            uvs = rhd.uv_triangles_by_source(loaded, part, set(symbols))
            shape = (1024, 1024) if gauges else (2048, 4096)
            crop = rhd.rasterise_uv_triangles_crop(list(uvs.values()), np.broadcast_to(True, shape))
            reference = recipes.GAUGE_REF if gauges else recipes.INTERIOR_REFS[0]
            visible[key] = None if crop is None else any(
                glyph_overlap((x, y, right-x, bottom-y), region.mask, crop.mask, crop.bounds[:2]) > 0
                for region in cookbook_for(member).regions(reference) for x, y, right, bottom in (region.box,))
    return protected, visible


def mirror_whole(loaded, part, config):
    from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
        SymmetrySweepResult,
        geometric_face_islands,
        topology_for_part,
    )

    topology = topology_for_part(loaded, part)
    return SymmetrySweepResult(
        part=part, topology=topology, crease_max=config.crease_max, crease_min=config.crease_min,
        threshold_steps=0, thresholds=(), min_region_faces=config.min_region_faces,
        max_pseudo_aspect_ratio=config.max_pseudo_aspect_ratio, max_depth_ratio=config.max_candidate_depth_ratio,
        symmetry_tolerance_metres=config.symmetry_tolerance_metres,
        direct_symmetry_tolerance_metres=config.direct_symmetry_tolerance_metres,
        sample_spacing_metres=config.sample_spacing_metres, island_faces=tuple(geometric_face_islands(topology)),
        main_island_index=1, candidates=[], remaining_faces=tuple(range(len(topology.triangles))),
        levels=[], adopted_island_count=0, late_adopted_candidate_count=0, touching_union_candidate_count=0,
        adopted_child_count=0, adopted_triangle_count=0, processing_seconds=0, topology_seconds=0, sweep_seconds=0)


def protect_faces(loaded, sweeps, protected):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    for key, symbols in protected.items():
        sweep = sweeps[key]
        if not sweep.candidates:
            continue
        primitives = {(instance.geometry_id, index) for instance in sweep.part.instances
                      for index, primitive in enumerate(rhd.parse_geometry(loaded, instance.geometry_id).primitives)
                      if primitive.attributes.get("material") in symbols}
        faces = {i for i, ref in enumerate(sweep.topology.source_faces)
                 if (ref.geometry_id, ref.primitive_index) in primitives}
        retained = [candidate for candidate in sweep.candidates if faces.isdisjoint(candidate.faces)]
        sweeps[key] = replace(sweep, candidates=retained)


def output_bindings(loaded, bindings, visible, cookbook_for):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    outputs = {}
    for member, entries in bindings.items():
        name = stock_name(member)
        if cookbook_for(member).regions(name):
            for part, binding in entries:
                symbols = rhd.material_symbols_for_binding(loaded, binding)
                if visible[part.key, symbols, name.startswith(recipes.GAUGES)]:
                    outputs.setdefault(member, []).append((part, binding))
    return outputs


def export(member, entries, cookbook, archive, loaded, output, config, pixel_sink, log):
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    name = stock_name(member)
    regions = cookbook.regions(name)
    by_binding = defaultdict(dict)
    for part, binding in entries:
        by_binding[binding][part.key] = part
    # 2026-11-24: Share the generated pixels across all selected users, preserving
    # exact ownership when different material slots have different sets of meshes.
    groups = defaultdict(list)
    for binding, parts in by_binding.items():
        groups[tuple(sorted(parts))].extend((parts[key], binding) for key in sorted(parts))
    rgba, changed = cookbook.render(name)
    count = int(changed.sum())
    source = cookbook.paths[name]
    results = []
    # 2026-11-24: A mod and the shared archive can each bind a same-named map.
    # Keep these names distinct from each other and from ordinary corrections.
    digest = hashlib.sha256(member.lower().encode()).hexdigest()[:16]
    output_stem = f"racing_{digest}_{rhd._texture_stem(member)}"
    for index, candidates in enumerate(groups.values(), 1):
        parts = tuple({part.key: part for part, _ in candidates}.values())
        symbols = {s for _, b in candidates for s in rhd.material_symbols_for_binding(loaded, b)}
        aliases, report = rhd.texture_material_report(archive, candidates, symbols)
        layers = sorted({(b.materials_member, b.material_key) for _, b in candidates})
        kind = candidates[0][1].kind
        group = index if len(groups) > 1 else 0
        stem = output_stem + (f"_{group}" if group > 1 else "")
        png = dds = preview = None
        if pixel_sink is not None:
            pixel_sink(member, parts, rhd.pixel_layer_bindings(report, layers), rgba)
        else:
            png, dds, preview, _ = rhd.write_corrected_texture(source, rgba, changed, output, stem, kind, config, log)
        height, width = changed.shape
        flips = [{"name": r.name, "x": r.box[0], "y": r.box[1], "w": r.box[2]-r.box[0],
                  "h": r.box[3]-r.box[1], "axis": "horizontal" if r.axis == 1 else "vertical"} for r in regions]
        report.update(texture=member, recipe="shared_racing_interior_v1", source_sha256=recipes.STOCK_SHA256[name],
                      size=[width, height], layer_kind=kind, source_texture_path=str(source), changed_texels=count,
                      part_scope=sorted({key for p in parts for key in (p.key, p.node_id) if key}),
                      material_scope=sorted({rhd._normalise_material_alias(b.dae_material) for _, b in candidates}),
                      material_layer_scope=layers, part_group=group, output_stem=output_stem, mirrored_regions=len(flips),
                      in_place_flips=flips, island_flips=[], outputs={"png": str(png) if png else None,
                      "dds": str(dds) if dds else None, "preview": str(preview) if preview else None})
        (output / f"{stem}_rhd.plan.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        results.append(rhd.RhdTextureResult(
            texture_member=member, size=(width, height), parts_analysed=len(parts), mirrored_triangles=0,
            rigid_triangles=0, mirror_coverage=0, rigid_coverage=0, conflict_coverage=0,
            glyph_regions=len(flips), mirrored_glyph_regions=len(flips), material_aliases=aliases,
            png_path=png, dds_path=dds, report=report))
    return results
