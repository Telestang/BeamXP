"""Connected surface islands of an authored mesh, shared by the editor and exporter."""

import copy
import hashlib
import json
import os
import tempfile
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from beamxp.core import dae, shape_source
from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.dae_scene import node_local_matrix


@dataclass(frozen=True)
class Island:
    key: str
    node: str
    geometries: tuple[str, ...]
    center: tuple[float, float, float]


def mesh_name(parent, key):
    return f"{parent}__bx_island_{key}"


def _components(faces, check):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # 2026-12-11: Position IDs split at material and UV seams. An entire
    # coincident geometric edge joins faces, including non-manifold edges.
    _, corners = np.unique(faces.reshape(-1, 3), axis=0, return_inverse=True)
    corners = corners.reshape(-1, 3)
    edges = np.sort(np.stack((corners, np.roll(corners, -1, axis=1)), axis=-1), axis=-1).reshape(-1, 2)
    owner = np.repeat(np.arange(len(faces)), 3)
    nonzero = edges[:, 0] != edges[:, 1]
    edges, owner = edges[nonzero], owner[nonzero]
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    same = np.all(edges[1:] == edges[:-1], axis=1)
    graph = coo_matrix((np.ones(np.count_nonzero(same), dtype=bool),
                        (owner[:-1][same], owner[1:][same])), shape=(len(faces), len(faces)))
    check()
    _, labels = connected_components(graph.tocsr(), directed=False)
    order = np.argsort(labels, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(labels[order])) + 1)


def _build(tree, obj, check, *, mesh=None):
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as collada

    root = tree.getroot()
    ns = root.tag.split("}")[0] + "}"
    source = dae.find_dae_node(root, obj.id)
    if source is None:
        raise ValueError(f"Missing source node for {obj.name}")
    loaded = collada.load_dae_tree(Path(obj.dae_path), tree)
    instances, chunks, refs = [], [], []

    def visit(node, relative):
        for instance in node.findall("{*}instance_geometry"):
            check()
            gid = instance.get("url", "").removeprefix("#")
            raw = collada.parse_geometry(loaded, gid)
            if len(raw.triangles):
                points = raw.vertices @ relative[:3, :3].T + relative[:3, 3]
                chunks.append(points[raw.triangles])
                refs.extend((len(instances), prim, tri) for prim, tri in raw.face_sources)
            instances.append((instance, gid, relative))
        for child in node.findall("{*}node"):
            visit(child, relative @ node_local_matrix(child))

    visit(source, np.eye(4))
    if not chunks:
        raise ValueError(f"{obj.name} has no triangle faces to edit")
    faces = np.concatenate(chunks)
    groups = _components(faces, check)
    out = ET.Element(root.tag, root.attrib)
    for element in root:
        if element.tag in {ns + k for k in ("asset", "library_materials", "library_effects", "library_images")}:
            out.append(element)
    library = ET.SubElement(out, ns + "library_geometries")
    scene = ET.SubElement(ET.SubElement(out, ns + "library_visual_scenes"), ns + "visual_scene", id="IslandScene")
    ET.SubElement(ET.SubElement(out, ns + "scene"), ns + "instance_visual_scene", url="#IslandScene")
    parents = {child: parent for parent in root.iter(ns + "node") for child in parent.findall(ns + "node")}
    ancestors = []
    ancestor = source
    while ancestor in parents:
        ancestor = parents[ancestor]
        ancestors.append(ancestor)
    parent_matrix = np.eye(4)
    for ancestor in reversed(ancestors):
        parent_matrix = parent_matrix @ node_local_matrix(ancestor)
    container = scene
    if ancestors:
        container = ET.SubElement(scene, ns + "node", id="IslandParent")
        ET.SubElement(container, ns + "matrix").text = " ".join(map(str, parent_matrix.flat))
    world = parent_matrix @ node_local_matrix(source)
    value_cache, used_ids, inventory = {}, set(), []
    for group in groups:
        check()
        points = np.unique(faces[group].reshape(-1, 3), axis=0)
        points[points == 0] = 0
        key = hashlib.sha256(points.astype("<f8").tobytes()).hexdigest()[:20]
        node_id = "bx_island_" + key
        if node_id in used_ids:
            raise ValueError(f"Ambiguous coincident islands on {obj.name}")
        used_ids.add(node_id)
        node = ET.SubElement(container, ns + "node", id=node_id, name=mesh_name(mesh or obj.name, key))
        for transform in source:
            if transform.tag in {ns + k for k in ("matrix", "translate", "rotate", "scale")}:
                node.append(copy.deepcopy(transform))
        spans = defaultdict(lambda: defaultdict(set))
        for index in group:
            instance, primitive, tri = refs[index]
            spans[instance][primitive].add(tri)
        geometry_ids = []
        for instance, selection in spans.items():
            original, gid, matrix = instances[instance]
            generated = f"{node_id}_g{instance}"
            relative = None if np.array_equal(matrix, np.eye(4)) else matrix
            geometry = collada._subset_geometry(loaded.geometries[gid], loaded.geometry_cache[gid],
                selection, generated, generated, loaded.namespace, used_ids,
                position_transform=relative, normal_transform=None if relative is None else np.linalg.pinv(relative[:3, :3]).T,
                source_value_cache=value_cache)
            library.append(geometry)
            binding = copy.deepcopy(original)
            binding.set("url", "#" + generated)
            node.append(binding)
            geometry_ids.append(generated)
        placed = (points @ world[:3, :3].T + world[:3, 3]) * loaded.unit_scale
        center = (placed.min(axis=0) + placed.max(axis=0)) * .5
        inventory.append((key, node_id, geometry_ids, center.tolist()))
    inventory.sort(key=lambda v: (-v[3][0], -v[3][2], v[3][1], v[0]))
    return out, inventory


def source_identity(context, mesh):
    obj = context.objects[mesh]
    source = obj.dae_source_zip or context.source_zip
    stat = source.stat()
    return source, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, obj.dae_path, obj.id


def island_source(context, mesh, check=lambda: None):
    obj = context.objects[mesh]
    identity = (*source_identity(context, mesh), mesh)
    source = identity[0]
    cache = context.__dict__.setdefault("_mesh_island_inventory", {})
    cached = cache.get(identity)
    if cached is not None and cached[0].is_file():
        return cached
    with zipfile.ZipFile(source) as archive:
        stamp = shape_source.member_identity(archive, obj.dae_path)
    key = hashlib.sha256(f"2/{stamp}/{obj.id}/{mesh}".encode()).hexdigest()
    folder = context.project_dir / "prepared" / "mesh_islands"
    path = folder / (key[:24] + ".zip")
    member = f"{context.vehicle_path.rstrip('/')}/bx_islands_{key[:16]}.dae"
    with preparation_lock(folder, key[:24], check):
        try:
            with zipfile.ZipFile(path) as archive:
                inventory = json.loads(archive.read("inventory.json"))
        except (FileNotFoundError, zipfile.BadZipFile, KeyError, ValueError):
            base = getattr(context, "_instance_mesh_sources", {}).get(mesh)
            if base:
                # 2026-12-11: Fitted copies have their own JBeam names but the
                # same faces. Reuse the completed split and rename only its nodes.
                base_archive, base_member, islands = island_source(context, base, check)
                with zipfile.ZipFile(base_archive) as archive:
                    document = ET.fromstring(archive.read(base_member))
                inventory = [(i.key, i.node, i.geometries, i.center) for i in islands]
                nodes = {n.get("id"): n for n in document.iterfind(".//{*}node")}
                for island in islands:
                    nodes[island.node].set("name", mesh_name(mesh, island.key))
            else:
                tree = dae.parse_dae(source, obj.dae_path, portable_images=True, cancel_check=check)
                document, inventory = _build(tree, obj, check, mesh=mesh)
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
                temporary = Path(stream.name)
            try:
                with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                    archive.writestr(member, ET.tostring(document, encoding="utf-8"))
                    archive.writestr("inventory.json", json.dumps(inventory))
                check()
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
    result = path, member, tuple(Island(k, n, tuple(g), tuple(c)) for k, n, g, c in inventory)
    if len(cache) >= 64:
        cache.pop(next(iter(cache)), None)
    cache[identity] = result
    return result
