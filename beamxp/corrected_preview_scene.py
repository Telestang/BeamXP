"""2026-10-27: Place the exporter's corrected pieces in the resolved preview."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from beamxp import mesh_preview
from beamxp.core.texture_cache import decoded_texture_cache
from beamxp.preview_materials import corrected_materials


def corrected_payload(scene, bundles):
    """2026-11-08: Resolve corrected instances before assembling any vertices."""
    payload = scene.texture_payload
    files = list(payload["dae_files"])
    geometry_by_source = {}
    adoptions_by_source = {}
    follow_corrections = {}
    assembler_ref = getattr(scene, "_assembly_cache", None)
    assembler = assembler_ref() if assembler_ref is not None else None
    for bundle in bundles:
        source = bundle["source"]
        for item in bundle["geometry"]:
            geometry = mesh_preview.load_dae_geometry(Path(bundle["directory"]) / item["path"])
            names = set(item["names"])
            for name in names:
                follow_corrections[name] = {'geometry': geometry, 'regions': item.get('follow_regions', {}),
                                             'mesh_adoption': item.get('mesh_adoption')}
            if assembler is not None:
                grouped = assembler.grouped_geometry(geometry, item["nodes"], names)
            else:
                entries, bindings = [], []
                for node in item["nodes"]:
                    entries.extend(geometry.nodes[node])
                    bindings.extend(geometry.node_bindings[node])
                grouped = replace(geometry, nodes={name: entries for name in names},
                                  node_bindings={name: bindings for name in names},
                                  node_matrices={name: np.eye(4) for name in names})
            for name in names:
                geometry_by_source[(source["source_zip"], source["dae_member"], name)] = grouped
                if item.get('mesh_adoption'):
                    adoptions_by_source[(source["source_zip"], source["dae_member"], name)] = item['mesh_adoption']

    instances = []
    corrected_meshes = set()
    reflection = np.diag([-1., 1., 1., 1.])
    for original in payload.get("instances", ()):
        entry = files[original["dae"]]
        names = original.get("node_names") or [original.get("node")]
        corrected_geometry = next((geometry_by_source[key] for name in names
                                   if (key := (str(entry.get("zip")), str(entry.get("dae_path")), name)) in geometry_by_source), None)
        adoption = next((adoptions_by_source[key] for name in names
                         if (key := (str(entry.get('zip')), str(entry.get('dae_path')), name)) in adoptions_by_source), None)
        if (adoption and original.get('kind') == 'prop' and original.get('mode') == 'mirror'
                and original.get('view') != 'stock'):
            from beamxp.mesh_adoption import preview_prop_matrix

            source_geometry = mesh_preview.load_dae_geometry(Path(entry['path']))
            node = next(name for name in names if name in source_geometry.node_matrices)
            matrix = preview_prop_matrix(original['matrix'], source_geometry.node_matrices[node], adoption)
            instances.append({**original, 'matrix': matrix.reshape(-1).tolist()})
            corrected_meshes.add(original['mesh'])
            continue
        # 2026-10-27: build_pipeline.integrate_texture_correction_artifacts
        # retains whole geometry for props and Swap Mesh. Only Mirror flexbodies
        # receive the stitched carrier/rigid pieces; their materials still update.
        if (corrected_geometry is None or original.get("mode") != "mirror"
                or original.get("kind") == "prop" or original.get("view") == "stock"):
            instances.append(original)
            continue
        source_geometry = mesh_preview.load_dae_geometry(Path(entry["path"]))
        corrected_meshes.add(original['mesh'])
        node = next(name for name in names if name in source_geometry.nodes and name in corrected_geometry.nodes)
        rebase = np.eye(4)
        if not original.get("keep_node_translation", True):
            rebase[:3, 3] = -source_geometry.node_matrices[node][:3, 3]
        # 2026-10-27: Exported pieces are already mirrored in authored world
        # metres. Undo that one reflection before the preview's existing final
        # placement matrix; preserve node-translation suppression and nudges.
        matrix = np.asarray(original["matrix"]).reshape(4, 4) @ rebase @ reflection
        index = len(files)
        files.append({**entry, "geometry": corrected_geometry})
        identity = original.get("instance_ref") or str(original["mesh"])
        if original.get("view") != "converted":
            instances.append({**original, "instance_ref": identity, "view": "stock"})
        instances.append({**original, "dae": index, "node": node, "node_names": [node],
                          "instance_ref": identity, "matrix": matrix.reshape(-1).tolist(),
                          "stock_matrix": matrix.reshape(-1).tolist(), "keep_node_translation": True,
                          "kind": "flex", "view": "converted"})
    from beamxp.trigger_follow import corrected_boxes

    return {**payload, "dae_files": files, "instances": instances,
            'trigger_boxes': corrected_boxes(payload.get('trigger_boxes', []), follow_corrections),
            "corrected_geometry_meshes": sorted(corrected_meshes)}


def apply_corrections(scene, source_materials, bundles, *, prepared_materials=None):
    materials = (list(prepared_materials) if prepared_materials is not None else
                 [*corrected_materials(source_materials, bundles, decoded_texture_cache()), *source_materials])
    for bundle in bundles:
        for material in (() if "maps" in bundle or prepared_materials is not None else bundle["materials"]):
            original = next((candidate for candidate in source_materials
                             if candidate["source_zip"] == material["source_zip"]
                             and candidate["dae_member"] == material["dae_member"]
                             and candidate["material"] == material["material"]
                             and set(candidate["nodes"]).intersection(material["nodes"])), None)
            # 2026-10-27: Stock pixels stay separate even when the converted
            # surface shares an atlas, so Original layout is a true comparison.
            corrected = {**material, "stock_key": original.get("stock_key", original["key"]) if original else material["key"],
                         "uncorrected_key": original["key"] if original else material["key"]}
            materials.insert(0, corrected)
    assembler_ref = getattr(scene, "_assembly_cache", None)
    assembler = assembler_ref() if assembler_ref is not None else None
    payload = corrected_payload(scene, bundles)
    corrected = assembler.build(payload) if assembler is not None else mesh_preview.build_scene(payload)
    corrected.texture_sources = scene.texture_sources
    corrected.texture_payload = scene.texture_payload
    corrected.pose_instances = payload.get('instances', ())
    corrected.texture_uv_scope = scene.texture_uv_scope
    corrected.corrected_geometry_meshes = payload['corrected_geometry_meshes']
    from beamxp.preview_texture_dependencies import inert_meshes
    corrected.texture_glyph_free_meshes = inert_meshes(scene.texture_payload, bundles)
    # 2026-11-19: A completed correction still belongs to the same source
    # recipe; keep its identity for subsequent resident edits and stale replies.
    for name in ("preview_entries", "preview_config_name", "preview_snapshot", "preview_identity",
                 "origin_repaired_meshes", "texture_geometry_edit_key", "texture_work_identity"):
        if hasattr(scene, name):
            setattr(corrected, name, getattr(scene, name))
    return corrected, tuple(materials)
