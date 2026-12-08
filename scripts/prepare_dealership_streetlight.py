"""Prepare colkaih's Street Lights.blend with Blender 4.2 in background mode.

blender -b --disable-autoexec "Street Lights.blend" -P scripts/prepare_dealership_streetlight.py
"""

from pathlib import Path
from xml.etree import ElementTree as ET

import bmesh
import bpy
import numpy as np

OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "forecourt_materials"
# 2026-12-06: The atlas rows run bottom to top, matching Blender's image and UV origins.
BANDS = {"steel": (0, 256), "cover": (256, 296), "case": (296, 368),
         "rubber": (368, 384), "lens": (384, 512)}


def write_atlas():
    rng = np.random.default_rng(25810)
    pixels = np.empty((512, 256, 4), np.float32)
    colors = {"steel": (151, 157, 155), "cover": (134, 141, 138), "case": (151, 156, 150),
              "rubber": (58, 60, 56), "lens": (205, 208, 201)}
    for name, (lo, hi) in BANDS.items():
        y, x = np.mgrid[0:hi-lo, 0:256]
        grain = rng.normal(0, 1.8, x.shape)
        if name in ("steel", "cover"):
            # 2026-12-06: Small irregular grains suggest a galvanised finish at vehicle scale.
            centres = rng.uniform(-6, 6, (2, (hi-lo)//10 + 3, 28))
            tone = rng.normal(0, 5, centres.shape[1:])
            distance = np.full(x.shape, np.inf)
            for dy in range(3):
                for dx in range(3):
                    row, col = y//10 + dy, x//10 + dx
                    d = (x - (col-1)*10 - centres[0, row, col])**2 + (y - (row-1)*10 - centres[1, row, col])**2
                    grain = np.where(d < distance, tone[row, col], grain)
                    distance = np.minimum(distance, d)
            grain += rng.normal(0., 2., x.shape)
        elif name == "lens":
            grain += 5 * np.cos(x * np.pi / 3) + 3 * np.cos(y * np.pi / 2)
            grain += 15 * np.exp(-((y-64)/24)**2) - 10 * ((y-64)/64)**2
        pixels[lo:hi, :, :3] = np.clip(colors[name] + grain[..., None], 0, 255) / 255
    pixels[..., 3] = 1
    atlas = bpy.data.images.new("Streetlight finish", 256, 512, alpha=False)
    atlas.colorspace_settings.name = "Non-Color"
    atlas.pixels.foreach_set(pixels.ravel())
    atlas.filepath_raw = str(OUTPUT / "streetlight.png")
    atlas.file_format = "PNG"
    atlas.save()
    return atlas


def atlas_uv(band, xyz, normal):
    x, y, z = xyz.T
    if band == "steel":
        horizontal = y if abs(normal[0]) >= abs(normal[1]) else x
        u, v = .5 + horizontal / .17, z / 6
    elif band == "cover":
        u, v = .5 + x / .15, (z-.28) / .54
    else:
        u, v = (x+.07) / .71, .5 + y / .35
    lo, hi = BANDS[band]
    return np.column_stack(((3 + u.clip(0, 1) * 249) / 256,
                            (lo + 3 + v.clip(0, 1) * (hi-lo-7)) / 512))


def build_lamp():
    pole = bpy.data.objects["6M_Lamppost_Pole.002"]
    head = bpy.data.objects["LampTop2A"]
    parts = []
    for instance in (pole, head):
        for obj in instance.instance_collection.objects:
            if obj.name == "Lamp02_LampPlane.001":
                continue  # 2026-12-06: The unlit diffuser covers the internal emissive plane.
            bm = bmesh.new()
            bm.from_mesh(obj.data)
            bmesh.ops.dissolve_limit(bm, angle_limit=np.deg2rad(.5), verts=list(bm.verts),
                                     edges=list(bm.edges), delimit={"MATERIAL"})
            mesh = bpy.data.meshes.new(obj.name + "_day")
            bm.to_mesh(mesh)
            bm.free()
            matrix = instance.matrix_world @ obj.matrix_world
            mesh.transform(matrix)
            xyz = np.array([tuple(v.co) for v in mesh.vertices])
            xyz[:, :2] -= tuple(pole.matrix_world.translation)[:2]
            parts.append((instance == pole, obj, mesh, xyz))

    base = min(xyz[:, 2].min() for _, _, _, xyz in parts)
    extension = 6. - (max(xyz[:, 2].max() for _, _, _, xyz in parts) - base)
    verts, faces, uvs = [], [], []
    for is_pole, obj, mesh, xyz in parts:
        xyz[:, 2] -= base
        # 2026-12-06: Extend only the long straight shaft to reach six metres.
        # Keep the service door, lower taper, connection and lantern at source scale.
        xyz[:, 2] += extension * (((xyz[:, 2]-.95) / (5.073-.95)).clip(0, 1) if is_pole else 1.)
        offset = len(verts)
        verts.extend(xyz)
        mesh.calc_loop_triangles()
        for tri in mesh.loop_triangles:
            ids = list(tri.vertices)
            material = obj.material_slots[tri.material_index].name
            band = {"PostSteel": "steel", "BlackPaint": "rubber", "MainLampCase": "case",
                    "BlackMaterial": "rubber", "CentrepieceGlass": "lens"}[material]
            if obj.name == "MaintenanceCover":
                band = "cover"
            faces.append([offset + i for i in ids])
            uvs.extend(atlas_uv(band, xyz[ids], tri.normal))
        bpy.data.meshes.remove(mesh)
    mesh = bpy.data.meshes.new("Streetlight")
    mesh.from_pydata(verts, [], faces)
    mesh.uv_layers.new(name="Finish").data.foreach_set("uv", np.asarray(uvs, np.float32).ravel())
    obj = bpy.data.objects.new("Streetlight", mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def main():
    lamp = build_lamp()
    mat = bpy.data.materials.new("Streetlight daylight")
    mat.use_nodes = True
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = write_atlas()
    mat.node_tree.links.new(tex.outputs["Color"], mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    lamp.data.materials.append(mat)
    bpy.ops.object.select_all(action="DESELECT")
    lamp.select_set(True)
    bpy.context.view_layer.objects.active = lamp
    path = OUTPUT / "streetlight.dae"
    bpy.ops.wm.collada_export(filepath=str(path), selected=True, use_texture_copies=False)
    # 2026-12-06: Blender emits an absolute image URI. Keep the model portable.
    document = ET.parse(path)
    ET.register_namespace("", "http://www.collada.org/2005/11/COLLADASchema")
    document.find(".//{*}library_images/{*}image/{*}init_from").text = "streetlight.png"
    with path.open("w", encoding="utf-8", newline="\n") as out:
        document.write(out, encoding="unicode", xml_declaration=True)


if __name__ == "__main__":
    main()
