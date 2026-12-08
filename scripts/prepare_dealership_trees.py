"""Prepare the five credited Sketchfab GLBs for the forecourt bake (offline, needs Open3D)."""

import argparse
import hashlib
import io
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MODELS = {
    "72d500aabad44f469e0bb564fdeb5a20": ("aliso", "Hanan Joel Ramirez Caballero", "https://skfb.ly/oArvP"),
    "5a90748a174b42ec8d31ebd12c8089cd": ("pine_tall", "BB ARTS", "https://skfb.ly/oxyG7"),
    "df42724e17eb4cfdb8b380ecc413b158": ("pine_dense", "BB ARTS", "https://skfb.ly/orp9z"),
    "caf081828df84d7cbb07b4107991facc": ("oak", "BB ARTS", "https://skfb.ly/orsVR"),
    "ca6352151d41470cb1b7a837e3b067e2": ("hill", "BB ARTS", None),
}
LICENCE = "https://creativecommons.org/licenses/by/4.0/"


def accessor(doc, blob, index):
    entry = doc["accessors"][index]
    view = doc["bufferViews"][entry["bufferView"]]
    dtype = np.dtype({5126: "<f4", 5123: "<u2", 5125: "<u4", 5121: "u1"}[entry["componentType"]])
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[entry["type"]]
    offset = view.get("byteOffset", 0) + entry.get("byteOffset", 0)
    return np.ndarray((entry["count"], width), dtype, blob, offset,
                      (view.get("byteStride", dtype.itemsize*width), dtype.itemsize))


def primitives(doc, blob, node_index, parent):
    node = doc["nodes"][node_index]
    # 2026-12-07: All five Sketchfab exports store their node transforms in matrix form.
    if {"rotation", "translation", "scale"} & node.keys():
        raise ValueError("Unexpected TRS node in tree export")
    world = parent @ np.array(node.get("matrix", np.eye(4))).reshape(4, 4).T
    if "mesh" in node:
        for part in doc["meshes"][node["mesh"]]["primitives"]:
            attrib = part["attributes"]
            xyz = accessor(doc, blob, attrib["POSITION"]) @ world[:3, :3].T + world[:3, 3]
            z_up = xyz[:, [0, 2, 1]].copy()
            z_up[:, 1] *= -1
            uv = accessor(doc, blob, attrib["TEXCOORD_0"])
            faces = accessor(doc, blob, part["indices"]).reshape(-1, 3)
            yield part["material"], z_up, uv, faces
    for child in node.get("children", ()):
        yield from primitives(doc, blob, child, world)


def preview_texture(doc, blob, mat, output):
    pbr = mat.get("pbrMetallicRoughness", {})
    specular = mat.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness", {})
    texture = pbr.get("baseColorTexture") or specular["diffuseTexture"]
    factor = np.asarray(pbr.get("baseColorFactor", specular.get("diffuseFactor", [1.]*4)))
    image = doc["images"][doc["textures"][texture["index"]]["source"]]
    view = doc["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    data = blob[start:start+view["byteLength"]]
    leaves = output.suffix == ".png"
    with Image.open(io.BytesIO(data)) as original:
        pixels = original.convert("RGBA" if leaves else "RGB")
        pixels.thumbnail((768, 768) if leaves else (512, 512), Image.Resampling.LANCZOS)
    values = np.array(pixels)
    if np.any(factor[:3] != 1.):
        rgb = values[..., :3] / 255.
        linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)*factor[:3]
        values[..., :3] = np.round(255*np.where(linear <= .0031308, 12.92*linear,
                                                1.055*linear**(1./2.4)-.055)).clip(0, 255)
    if leaves:
        # 2026-12-07: Bring the source cutout threshold to the preview's alpha midpoint.
        cutoff = mat.get("alphaCutoff", .5)
        values[..., 3] = np.clip(values[..., 3]*factor[3]*(.5/cutoff), 0, 255)
        # 2026-12-07: Premultiplied colour filters across the empty space
        # between needles without pulling black into the distant canopy.
        values[..., :3] = np.round(values[..., :3] * (values[..., 3:]/255.))
    Image.fromarray(values).save(output, **({} if leaves else {"quality": 91, "subsampling": 0}))
    return {"image_buffer_view": image["bufferView"], "embedded_sha256": hashlib.sha256(data).hexdigest()}


def reduced_branches(points, uv, faces, budget):
    import open3d as o3d

    if len(faces) <= budget:
        return points[faces], uv[faces]
    ids, remapped = np.unique(faces, return_inverse=True)
    original = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(points[ids]),
                                         o3d.utility.Vector3iVector(remapped.reshape(-1, 3)))
    query = o3d.t.geometry.RaycastingScene()
    query.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(original))
    original.remove_duplicated_vertices().remove_degenerate_triangles()
    reduced = original.simplify_quadric_decimation(budget)
    triangles = np.asarray(reduced.vertices)[np.asarray(reduced.triangles)]
    # 2026-12-07: Recover the bark UVs from the original surface. Query just
    # inside each new face so adjoining sides of the trunk keep their own seam.
    probes = .985*triangles + .015*triangles.mean(axis=1, keepdims=True)
    hit = query.compute_closest_points(probes.astype("f4").reshape(-1, 3))
    weights = hit["primitive_uvs"].numpy()
    barycentric = np.column_stack((1.-weights.sum(axis=1), weights))
    tex = (uv[faces[hit["primitive_ids"].numpy()]] * barycentric[..., None]).sum(axis=1)
    return triangles, tex.reshape(-1, 3, 2)


def simplified_bark(points, uv, faces):
    # 2026-12-07: Each source has a separate continuous main trunk. Keep its
    # original root ring, taper and UV seams; simplify the branches separately.
    xyz, welded = np.unique(points.round(6), axis=0, return_inverse=True)
    indices = welded[faces]
    edges = indices[:, [0, 1, 1, 2]].reshape(-1, 2)
    graph = coo_matrix((np.ones(len(edges), bool), edges.T), shape=(len(xyz), len(xyz)))
    _, components = connected_components(graph, directed=False)
    root_ids = np.unique(components[xyz[:, 2] < .005])
    group = components[indices[:, 0]]
    trunk = np.isin(group, root_ids)
    a, b, c = xyz[indices].transpose(1, 0, 2)
    area = np.bincount(group, weights=np.linalg.norm(np.cross(b-a, c-a), axis=1))
    # 2026-12-07: Thousands of tiny disconnected twigs exhaust a single
    # simplification budget. Reserve detail for the limbs supporting the crown.
    limbs = np.isin(group, np.argsort(area)[-48:]) & ~trunk
    parts = [(points[faces[trunk]], uv[faces[trunk]]),
             reduced_branches(points, uv, faces[limbs], 3500),
             reduced_branches(points, uv, faces[~(limbs | trunk)], 5200)]
    return tuple(np.vstack(group) for group in zip(*parts))


def alder_leaves(points, uv):
    # 2026-12-07: Each of Aliso's individual leaves has the same twenty-face
    # blade and painted outline. Fit a folded card to each original blade in UV
    # space. The midrib, direction, location and alpha silhouette survive.
    faces, tex = points.reshape(-1, 60, 3), uv.reshape(-1, 60, 2)
    if np.max(np.ptp(faces, axis=1)) > .03 or np.min(np.ptp(tex, axis=1)) < .60:
        raise ValueError("Unexpected Aliso leaf topology")
    def basis(coords):
        u, v = coords[..., 0]-.49, coords[..., 1]-.5
        return np.stack((np.ones_like(u), u, v, abs(u)), axis=-1)
    nodes = np.array([[u, v] for v in (0., 1.015) for u in (.13, .49, .86)])
    corners = basis(nodes) @ (np.linalg.pinv(basis(tex)) @ faces)
    indices = [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]]
    quads = corners[:, indices]
    coords = np.broadcast_to(nodes[indices], (*quads.shape[:-1], 2))
    return quads.reshape(-1, 3, 3), coords.reshape(-1, 3, 2)


def prepare(path, folder, evidence):
    raw = path.read_bytes()
    length, = struct.unpack_from("<I", raw, 12)
    doc = json.loads(raw[20:20+length])
    blob = memoryview(raw)[28+length:]
    extra = doc["asset"]["extras"]
    uid = extra["source"].rsplit("-", 1)[1]
    key, author, short_url = MODELS[uid]
    if key in evidence["downloaded_assets"] or "CC-BY-4.0" not in extra["license"]:
        raise ValueError(f"Unexpected duplicate or licence for {key}")
    groups = [[], []]
    for node in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        for material, xyz, uv, faces in primitives(doc, blob, node, np.eye(4)):
            groups[material].append((xyz, uv, faces))
    bark = np.vstack([p for p, _, _ in groups[0]])
    bottom = bark[:, 2].min()
    top = max(p[:, 2].max() for group in groups for p, _, _ in group)
    size = top-bottom
    base = bark[bark[:, 2] < bottom+.004*size]
    root = (base.min(axis=0)+base.max(axis=0))/2
    root[2] = bottom
    arrays = {}
    records = {}
    for index, (material, group) in enumerate(zip(("bark", "leaves"), groups, strict=True)):
        points = (np.vstack([p for p, _, _ in group])-root) / size
        uv = np.vstack([u for _, u, _ in group])
        offsets = np.cumsum([0]+[len(p) for p, _, _ in group[:-1]])
        faces = np.vstack([f.astype(np.int32)+int(o) for (_, _, f), o in zip(group, offsets)])
        if material == "bark":
            points, uv = simplified_bark(points, uv, faces)
        elif key == "aliso":
            points, uv = alder_leaves(points[faces], uv[faces])
        else:
            points, uv = points[faces], uv[faces]
        uv = uv.copy()
        uv[..., 1] = 1.-uv[..., 1]
        packed = np.concatenate((points, uv), axis=2).reshape(-1, 5).astype("f4")
        unique, ids = np.unique(packed, axis=0, return_inverse=True)
        arrays[material] = unique
        arrays[material+"_faces"] = ids.reshape(-1, 3).astype("uint16" if len(unique) <= 65536 else "uint32")
        texfile = folder / (key+("_bark.jpg" if index == 0 else "_leaves.png"))
        records[texfile] = preview_texture(doc, blob, doc["materials"][index], texfile)
    model = folder / (key+".npz")
    np.savez_compressed(model, **arrays)
    records[model] = {"source": "Rooted, Z-up, unit-height indexed mesh with the original UV layout."}
    evidence["downloaded_assets"][key] = {
        "title": extra["title"], "creator": author, "source": extra["source"], "credit_url": short_url or extra["source"],
        "licence": LICENCE, "glb_metadata": extra,
        "files": [{"downloaded_filename": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}],
    }
    for file, record in records.items():
        record.update(model=key, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        evidence["composites"]["assets/forecourt_materials/sketchfab_trees/"+file.name] = record
    print(key, *(len(arrays[k+"_faces"]) for k in ("bark", "leaves")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("glbs", type=Path, nargs=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    evidence = {"checked_on": "2026-12-07", "downloaded_assets": {}, "composites": {},
                "edits": "Resized colour textures, converted material factors and alpha thresholds, simplified bark, "
                         "refitted individual Aliso leaves, rotated and scaled each tree for the forecourt."}
    with tempfile.TemporaryDirectory(dir=args.output.parent) as staging:
        folder = Path(staging)
        for path in args.glbs:
            prepare(path, folder, evidence)
        for file in folder.iterdir():
            file.replace(args.output / file.name)
        receipt = folder / args.receipt.name
        receipt.write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8", newline="\n")
        receipt.replace(args.receipt)
