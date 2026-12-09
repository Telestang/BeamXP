"""Bake the Perryngton dealership yard from the level and its BeamXP sign add-on."""

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import defaultdict
from itertools import pairwise
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicHermiteSpline
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    grey_closing,
    map_coordinates,
    maximum_filter,
    zoom,
)
from scipy.spatial import Delaunay

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beamxp.core.sjson import decode
from beamxp.mesh_preview import geometry_from_root
from beamxp.preview_dealership import (
    COURTYARD_SURFACE,
    FOLIAGE_SURFACE,
    MARKING_RGB,
    STREET_SURFACE,
)
from beamxp.preview_projection_lighting import STREET_LAMP_SURFACE
from scripts.forecourt_lighting import LIGHT_CHANNELS, bake_lighting
from scripts.forecourt_props import (
    TREE_TEXTURES,
    plant_trees,
    surface_sampler,
    turn,
    tyre_stack,
    workshop_prop_pixels,
    yard_litter,
)
from scripts.forecourt_weathering import (
    GUTTER,
    WeatheringAtlas,
    asphalt_deposits,
    paving_deposits,
    wall_contact_distance,
)


def shopfront_uv(x, y):
    # 2026-12-07: The 1634 x 962 artwork fills the last 1020 px of factory2's 2023 px atlas.
    return (1003 + x * (1020 / 1634)) / 2023, 1 - y / 962


LEVEL = "levels/perryngton"
GARAGE = LEVEL + "/art/shapes/customobjects/js_auto_repairs/js_auto_repairs.dae"
BOARDS = "art/shapes/beamxp_automotive/beamxp_automotive_boards.dae"
UNIT_404_ATLAS = LEVEL + "/art/shapes/customobjects/factory2/wall_2_1.jpg"
UNIT_404_FRONT = Path(__file__).resolve().parents[1] / "assets" / "unit_404_front.webp"
# 2026-12-07: The recessed wall spans x=1047.5..1600.9 below y=596.9 in
# facade pixels. Centre the full window on it, clear of the pier and lintel.
UNIT_404_WINDOW = (1053, 601, 1596, 742)
# 2026-12-07: Placement bounds in the 1634 x 962 right-hand shopfront projection.
# The glazed entrance has a wider lintel than its frame.
UNIT_404_DETAILS = (
    (574, 240, 1116, 416),  # gable fittings and painted number
    (105, 451, 438, 499), (112, 499, 440, 946),  # glazed entrance
    (764, 596, 886, 940), UNIT_404_WINDOW,  # service door and window
    (1136, 749, 1488, 912), (625, 534, 647, 603),  # letting board and junction box
)
# 2026-12-07: Top-left positions in the packed detail sheet, including a
# six-texel gutter around each island for mipmapping.
UNIT_404_PACKED_ORIGINS = ((6, 6), (560, 6), (561, 66), (901, 66), (6, 194), (6, 347), (370, 347))
FORECOURT_MATERIALS = UNIT_404_FRONT.parent / "forecourt_materials"
HEDGE_MODEL = FORECOURT_MATERIALS / "yughues_hedge" / "HedgeLong.obj"
MAP_STREETLIGHT = LEVEL + "/art/shapes/customobjects/misc/streetlight_uk/streetlight_uk.dae"
# 2026-12-06: Average stretcher lengths across each scan and bed courses
# from bottom to top, measured from its mortar joints.
BRICK_REPEATS = {
    "red_brick": (6., 20), "factory_brick": (5.375, 16),
    "yellow_brick": (6.5, 26), "brick_wall_11": (15., 48),
    "dark_brick_wall": (4.3, 12),
}
BUILDING_MASONRY = {
    ("js_auto_repairs", "material_3"): "red_brick",
    ("factory6", "wall_17_1"): "factory_brick",
    ("factory6", "wall_18"): "factory_brick",
    ("factory7", "wall_17_2"): "yellow_brick",
    ("factory7", "Photo_Texture"): "yellow_brick",
    ("factory2", "Photo_Texture_1"): "brick_wall_11",
    ("factory2", "Photo_Texture_2"): "brick_wall_11",
}
# 2026-12-06: These UV islands are the modelled openings in the original
# warehouse photo atlases. Coordinates include the second V tile of factory7.
WAREHOUSE_DOORS = {
    ("factory6", "wall_18"): (("steel_door", (.436, -.002, .619, .662)), ("flashing", (.449, .777, .612, .874))),
    ("factory7", "Photo_Texture"): (("warehouse_shutter", (.000, .999, .272, 1.412)), ("steel_door", (.806, 1., .919, 1.417))),
}
# 2026-12-06: Tile widths are metres. Profiles run along V on the sheet
# scans and across U on the roller curtains. Colours are dry paint or metal.
FINISHES = {
    "workshop_roof": ("box_profile_metal_sheet", 2., (100, 110, 116)),
    "workshop_siding": ("box_profile_metal_sheet", 2., (185, 185, 172)),
    "workshop_shutter": ("painted_metal_shutter", 2., (161, 165, 161)),
    "warehouse_roof": ("corrugated_iron", 1.1, (139, 136, 123)),
    "unit_roof": ("box_profile_metal_sheet", 2., (142, 151, 145)),
    "rooflight": ("box_profile_metal_sheet", 2., (174, 185, 176)),
    "flashing": ("box_profile_metal_sheet", 2., (130, 137, 136)),
    "steel_door": ("box_profile_metal_sheet", 2., (78, 102, 114)),
    "warehouse_shutter": ("worn_shutter", 1.37, (104, 113, 117)),
    "unit_render": ("plastered_wall_02", 2.2, (161, 157, 146)),
    "roof_felt": ("bitumen", 20., None),
}
BUILDING_FINISHES = {
    ("js_auto_repairs", "material_1"): "workshop_siding",
    ("js_auto_repairs", "logo"): "workshop_siding",
    ("js_auto_repairs", "material_2"): "workshop_shutter",
    ("js_auto_repairs", "shutter_channel"): "flashing",
    ("js_auto_repairs", "material_4"): "workshop_roof",
    ("js_auto_repairs", "_0135_DarkGray.001"): "roof_felt",
    ("js_auto_repairs", "_0132_LightGray"): "flashing",
    ("factory6", "_Metal_Corrogated_Shiny__4"): "warehouse_roof",
    ("factory6", "_Metal_Corrogated_Shiny__3"): "warehouse_roof",
    ("factory6", "_Metal_Corrogated_Shiny_.001"): "warehouse_roof",
    ("factory6", "wall_18_1"): "flashing",
    ("factory6", "wall_18_2"): "flashing",
    ("factory7", "wall_18_1.001"): "flashing",
    ("factory7", "_auto__3"): "roof_felt",
    ("factory2", "wall_8_dark"): "flashing",
}
# 2026-12-06: Lower edges of the original metal bargeboards, in atlas UVs.
# The last column of each photo shows the flat roof adjoining the gable.
GABLE_TRIM = {
    ("factory2", "wall_2_1"): (shopfront_uv(107, 404), shopfront_uv(830, 95), shopfront_uv(1597, 420), .56),
    ("factory6", "wall_17_1"): ((0., .585), (.491, .954), (.978, .585), .651),
    ("factory7", "wall_17_2"): ((0., .530), (.350, .850), (.697, .530), .972),
}
# 2026-12-06: The marked aerial square, in metres along the garage axes,
# runs from the neighbouring workshop roofs to the hedge across the road.
GROUND_MIN = np.array([-16., -34.])
GROUND_MAX = np.array([34., 16.])
CORNER_RADIUS = 6.
STREET_ID = "b7e98d52-808b-4d91-9890-0cd3748b36d8"
ENTRANCE_ID = "2d9e0bdf-8ea6-4b05-8bcc-c0ccaacf66ba"
LANE_WIDTH = 3.5
CENTRE_LINE_REPEAT = 6.
STREET_WEAR_MAP = "aerial_asphalt_01_diff_2k.jpg"
CROSSFALL = .025
KERB_HEIGHT = .125
KERB_WIDTH = .15
FOOTWAY_WIDTH = 2.6
# 2026-12-06: The paving scan contains three flags along U and six staggered courses across V.
FLAG_REPEAT = (.900 * 3, .600 * 6)
KERB_JOINT = .004
KERB_PITCH = .914 + KERB_JOINT
KERB_REPEAT = 3 * KERB_PITCH
GROUND_MAPS = {
    "footway": ("concrete_pavement_diff_2k.jpg", "concrete_pavement_nor_gl_2k.jpg"),
    "kerb": ("granular_concrete_diff_2k.jpg", "granular_concrete_nor_gl_2k.jpg"),
    "grass": ("Grass004_2K-JPG_Color.jpg", "Grass004_2K-JPG_NormalGL.jpg",
              "Grass004_2K-JPG_AmbientOcclusion.jpg"),
}
# 2026-12-07: Source foliage midtone, desired midtone (8-bit luma) and amount
# of shared leaf colour. The verge sees more sky than a dense conifer crown.
PLANT_COLOURS = {
    "grass": (100, 99, .53),
    "roadside_hedge": (60, 75, .81),
    "oak_leaves": (113, 97, .68),
    "pine_dense_leaves": (55, 70, .80),
    "pine_tall_leaves": (68, 76, .62),
    "aliso_leaves": (51, 80, .76),
    "hill_leaves": (46, 74, .76),
}
VERGE_HEIGHT = .10
COPING_LENGTH = .60
COPING_OVERHANG = .035
COPING_JOINT = .008
COPING_REPEAT = 3 * COPING_LENGTH
ENTRANCE_RADIUS = 2.5
VERGE_EARTH_WIDTH = .20
YARD_PIXELS_PER_METRE = 24
# 2026-12-06: 2400_A.pc's 15x7 ETK wheels place tyre centres at ±(.48+.235)
# front and ±(.48+.245) rear. The pair around row 860 of the 1K photo measures
# 128 pixels perpendicular to the marks. Keep this calibration fixed in the yard.
WEAR_METRES_PER_PIXEL = 1.44 / 128
COURT_TRACK_PLACEMENTS = ((-1.7, -12.8, -32., 1.50), (5.3, -8.1, 175., .85))


def yard_clip_planes(floor_z=-np.inf):
    # 2026-12-06: Twelve chords per quarter circle keep the baked mesh
    # within 1.3 cm of the curved fade at a six-metre radius.
    segments_per_corner = 12
    step = (np.pi / 2) / segments_per_corner
    midpoints = (np.arange(4 * segments_per_corner) + .5) * step
    arcs = np.column_stack((np.cos(midpoints), np.sin(midpoints)))
    centres = np.where(arcs > 0, GROUND_MAX - CORNER_RADIUS, GROUND_MIN + CORNER_RADIUS)
    arc_limits = (arcs * centres).sum(axis=1) + CORNER_RADIUS * np.cos(step / 2)
    normals = np.vstack((np.eye(2), -np.eye(2), arcs))
    normals = np.column_stack((normals, np.zeros(len(normals))))
    return np.vstack((normals, [0., 0., -1.])), np.r_[GROUND_MAX, -GROUND_MIN, arc_limits, -floor_z]


PERIMETER_PLANES = yard_clip_planes()


def plant_colour_pixels(material, pixels):
    source_mid, target_mid, strength = PLANT_COLOURS[material]
    rgb = pixels[..., :3].astype(np.float32)
    # 2026-12-07: The tree atlases store premultiplied RGB for mip filtering.
    # The hedge is straight RGBA. Grade visible colour in the same space for both.
    premultiplied = material in TREE_TEXTURES
    if premultiplied:
        alpha = pixels[..., 3:4].astype(np.float32) / 255.
        np.divide(rgb, alpha, out=rgb, where=alpha > 0.)
    weights = np.float32([.2126, .7152, .0722])
    luma = (rgb @ weights)[..., None]
    leaf = np.float32([82., 99., 64.])
    leaf /= leaf @ weights
    toned = target_mid * (luma / source_mid) ** .90
    graded = toned * ((1. - strength) * rgb / np.maximum(luma, .001) + strength * leaf)
    if material != "roadside_hedge":
        # 2026-12-07: Keep photographed twigs and dry blades on the leaf cards
        # and turf. The hedge atlas also has a blue cast in its deep shadows.
        weight = np.clip((rgb[..., 1:2] - rgb[..., :1]) / np.maximum(luma, 1.) * 8. + .18, 0., 1.)
        graded = rgb + weight * (graded - rgb)
    np.clip(graded, 0., 255., out=graded)
    if premultiplied:
        graded *= alpha
    result = pixels.copy()
    result[..., :3] = np.rint(graded).astype(np.uint8)
    return result


def image_bytes(pixels, *, lossless=False):
    stream = io.BytesIO()
    image = Image.fromarray(pixels)
    if image.mode == "RGB" and min(image.size) > 1 and not lossless:
        image.save(stream, "JPEG", quality=93, subsampling=0)
    else:
        image.save(stream, "PNG")
    return np.frombuffer(stream.getvalue(), np.uint8)


class Assets:
    def __init__(self, archive):
        self.archive = archive
        self.members = {n.lower(): n for n in archive.namelist()}
        self.images = {}
        self.materials = {}

    def definitions(self, folder):
        if folder not in self.materials:
            rows = decode(self.archive.read(folder + "/main.materials.json").decode("utf-8-sig"))
            self.materials[folder] = {key: mat["Stages"][0] for mat in rows.values() if mat.get("Stages")
                                      for key in (mat.get("name"), mat.get("mapTo")) if key}
        return self.materials[folder]

    def resolve(self, folder, ref):
        if not ref:
            return None
        path = ref.lstrip("/") if "/" in ref else f"{folder}/{ref}"
        for candidate in (path, path + ".jpg", path + ".png", str(PurePosixPath(path).with_suffix(".dds"))):
            if candidate.lower() in self.members:
                return self.members[candidate.lower()]
        return None

    def image(self, member, size, mode="RGB"):
        key = member, size, mode
        if key not in self.images:
            with Image.open(io.BytesIO(self.archive.read(member))) as image:
                image.thumbnail((size, size), Image.Resampling.LANCZOS)
                self.images[key] = np.asarray(image.convert(mode).transpose(Image.Transpose.FLIP_TOP_BOTTOM))
        return self.images[key]

    def model(self, member):
        root = ET.fromstring(self.archive.read(member))
        geometry = geometry_from_root(root)
        folder = member.rsplit("/", 1)[0]
        stages = self.definitions(folder)
        images = {n.get("id"): n.findtext("{*}init_from") for n in root.findall(".//{*}library_images/{*}image")}
        effects = {n.get("id"): n for n in root.findall(".//{*}library_effects/{*}effect")}
        diffuse = {}
        for mat in root.findall(".//{*}library_materials/{*}material"):
            effect = effects[mat.find("{*}instance_effect").get("url").lstrip("#")]
            colour = effect.findtext(".//{*}diffuse/{*}color")
            ref = None
            sampler = effect.find(".//{*}diffuse/{*}texture")
            if sampler is not None:
                params = {p.get("sid"): p for p in effect.findall("{*}profile_COMMON/{*}newparam")}
                surface = params[sampler.get("texture")].findtext("{*}sampler2D/{*}source")
                ref = images.get(params[surface].findtext("{*}surface/{*}init_from"))
            diffuse[mat.get("name")] = (ref, np.fromstring(colour, sep=" ")[:3] if colour else [1., 1., 1.])

        # 2026-12-05: The map's Torque DAE detail nodes have a numeric size suffix.
        details = {int(match[1]): n.get("name") for n in root.findall(".//{*}visual_scene//{*}node")
                   if n.find("{*}instance_geometry") is not None and (match := re.search(r"_a(\d+)$", n.get("name", "")))}
        node = details[max(details)]
        size = 1024 if member == BOARDS else 512 if member == GARAGE else 384
        for (world, gid), bindings in zip(geometry.nodes[node], geometry.node_bindings[node]):
            vertices, triangles = geometry.geoms[gid]
            positions = vertices @ world[:3, :3].T + world[:3, 3]
            for first, end, symbol in geometry.symbols[gid]:
                name, uv_set = bindings[symbol]
                stage = stages.get(name, {})
                ref, colour = diffuse[name]
                authored = stage.get("baseColorMap") or stage.get("colorMap")
                source = self.resolve(folder, authored) or self.resolve(folder, ref)
                if source == UNIT_404_ATLAS:
                    key, pixels = (source, None), None
                elif source:
                    pixels = self.image(source, size)
                    opacity = self.resolve(folder, stage.get("opacityMap"))
                    if opacity:
                        pixels = np.dstack((pixels, self.image(opacity, size, "L")))
                    key = (source, opacity)
                else:
                    if authored or ref:
                        raise ValueError(f"Missing {name} texture in {member}: {authored or ref}")
                    factor = stage.get("baseColorFactor") or stage.get("diffuseColor") or colour
                    pixels = np.uint8(np.clip(np.round(np.array(factor[:3]) * 255), 0, 255)).reshape(1, 1, 3)
                    key = tuple(pixels.ravel())
                ids = triangles[first:end]
                yield name, key, positions[ids], geometry.uvs[gid][uv_set][ids], pixels


def remove_unit_404_shutter_box(points, uv):
    # 2026-12-06: Factory2's narrow shutter has a projecting head joined to the
    # pier on its right. Collapse it onto that seam in DAE-local coordinates,
    # extending the wall UVs and retaining the pier's exposed return.
    housing = ((points >= [29.40, -36.07, 3.689]) & (points <= [30.501, -35.88, 4.030])).all(axis=2)
    seam = housing & (points[..., 0] > 30.49)
    move = housing & ~seam
    if not move.any() or not seam.any():
        return points, uv
    seam_vertices = np.unique(points[seam], axis=0)
    offsets_yz = points[move][:, None, 1:] - seam_vertices[None, :, 1:]
    points[move] = seam_vertices[np.square(offsets_yz).sum(axis=2).argmin(axis=1)]
    uv[..., 0][move] = uv[..., 0][seam][0]
    area = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    keep = ~move.any(axis=1) | (np.linalg.norm(area, axis=1) > 1e-8)
    return points[keep], uv[keep]


def flatten_unit_404_fittings(points, uv):
    # 2026-12-06: The two rectangular fittings left of UNIT 404 occupy holes
    # in the gable. Their fronts carry the wall UVs, but their undersides use
    # a different material, so discard the returns from both material batches.
    front = ((points >= [30.32, -35.97, 4.99]) & (points <= [31.77, -35.94, 5.48])).all(axis=2)
    panels = front.all(axis=1)
    sides = front.any(axis=1) & ~panels
    if not sides.any():
        return points, uv
    if panels.any():
        rim = np.unique(points[sides][~front[sides]], axis=0)
        corners = points[panels]
        offsets = corners[..., None, [0, 2]] - rim[:, [0, 2]]
        points[panels] = rim[np.square(offsets).sum(axis=-1).argmin(axis=-1)]
    return points[~sides], uv[~sides]


def repair_unit_404_fascias(points, uv):
    # 2026-12-06: Factory2 projects each horizontal fascia return onto a
    # single atlas row. The UV row distinguishes the underside from the top
    # of the pier at the same height. Both ledges use the upper trim's metal.
    for height, atlas_v, normal_z in ((4.900, .55033, 1), (4.673, .52286, -1),
                                      (3.513, .39203, 1), (3.413, .37951, -1)):
        cap = ((abs(points[..., 2] - height) < .001) & (abs(uv[..., 1] - atlas_v) < .0001)).all(axis=1)
        corners = points[cap]
        # 2026-12-06: The outer lip runs from (25.965, -36.118) at a slight
        # angle to local X. Sample into the weathered metal strip with depth.
        inset = corners[..., 1] - (-36.118 + .00264 * (corners[..., 0] - 25.965))
        uv[cap, :, 1] = 1. - (444. - 50. * inset) / 962.
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        reverse = np.flatnonzero(cap)[normals[:, 2] * normal_z < 0]
        points[reverse] = points[reverse, ::-1]
        uv[reverse] = uv[reverse, ::-1]
    return points, uv


def building_exterior(meshes):
    # 2026-12-05: The Perryngton warehouses export both windings of most faces.
    # Choose the exposed side in the object's own geometry, once at bake time.
    triangles = np.vstack([points for _, _, points, _, _ in meshes])
    groups = defaultdict(list)
    for i, points in enumerate(triangles):
        groups[tuple(sorted(map(tuple, points.round(5))))].append(i)
    shell = triangles[[indices[0] for indices in groups.values()]]
    a = shell[:, 0]
    edge1, edge2 = shell[:, 1]-a, shell[:, 2]-a
    normals = np.cross(edge1, edge2)
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
    centres = shell.mean(axis=1)
    exposure = np.zeros(len(shell))
    paired = np.array([len(indices) > 1 for indices in groups.values()])
    # 2026-12-05: Trace toward the open air from each shared triangle. Exclude
    # rays from underground, where several of the authored shells have open bases.
    for elevation in (0.04, .55, 1.15):
        for yaw in np.arange(12) * (np.pi / 6):
            direction = np.array([np.cos(yaw)*np.cos(elevation), np.sin(yaw)*np.cos(elevation), np.sin(elevation)])
            cross = np.cross(direction, edge2)
            det = np.einsum("ij,ij->i", edge1, cross)
            inv = np.divide(1., det, out=np.zeros_like(det), where=abs(det) > 1e-9)
            cosines = normals @ direction
            for i in np.flatnonzero(paired & (abs(cosines) > .05)):
                offset = centres[i] - a
                u = np.einsum("ij,ij->i", offset, cross) * inv
                q = np.cross(offset, edge1)
                v = (q @ direction) * inv
                depth = np.einsum("ij,ij->i", edge2, q) * inv
                if not np.any((depth > .005) & (u >= 0) & (v >= 0) & (u + v <= 1)):
                    exposure[i] += cosines[i]
    keep = np.ones(len(triangles), bool)
    model_centre = (shell.min(axis=(0, 1)) + shell.max(axis=(0, 1))) / 2
    for i, indices in enumerate(groups.values()):
        if not paired[i]:
            continue
        facing = np.cross(triangles[indices, 1]-triangles[indices, 0],
                          triangles[indices, 2]-triangles[indices, 0]) @ normals[i]
        if min(facing) < 0 < max(facing):
            keep[indices] = False
            outward = exposure[i] or (centres[i] - model_centre) @ normals[i] or 1.
            keep[indices[np.argmax(facing * outward)]] = True
    unit_404 = any(key[0] == UNIT_404_ATLAS for _, key, _, _, _ in meshes)
    first = 0
    for name, key, points, uv, pixels in meshes:
        mask = keep[first:first+len(points)]
        if mask.any():
            exterior, texcoords = points[mask], uv[mask]
            if unit_404:
                exterior, texcoords = flatten_unit_404_fittings(exterior, texcoords)
            if key[0] == UNIT_404_ATLAS:
                exterior, texcoords = remove_unit_404_shutter_box(exterior, texcoords)
                exterior, texcoords = repair_unit_404_fascias(exterior, texcoords)
            yield name, key, exterior, texcoords, pixels
        first += len(points)


def brick_pixels(scan):
    with Image.open(FORECOURT_MATERIALS / f"{scan}_diff_1k.jpg") as colour:
        rgb = np.asarray(colour.convert("RGB"), dtype=np.float32)
    with Image.open(FORECOURT_MATERIALS / f"{scan}_nor_gl_1k.jpg") as normal:
        normals = np.asarray(normal.convert("RGB"), dtype=np.float32) / 127.5 - 1.
    # 2026-12-06: Broad light patches in a small scan repeat visibly across a
    # whole gable. Flatten that cast while keeping individual brick colours.
    luma = rgb.mean(axis=2)
    low = Image.fromarray(luma).resize((32, 32), Image.Resampling.BOX)
    low = gaussian_filter(np.asarray(low), 3., mode="wrap")
    cast = zoom(low, np.divide(luma.shape, low.shape), order=1, mode="grid-wrap", grid_mode=True)
    rgb *= ((cast.mean() + 2.) / (cast + 2.))[..., None] ** .85
    relief = normals @ np.array([-.28, .68, .68], dtype=np.float32)
    daylight = 1. + .36 * (relief - np.median(relief))
    return np.rint(rgb * daylight[..., None]).clip(0, 255).astype(np.uint8)[::-1]


def brick_tile_size(scan, *, bed=False):
    stretchers, courses = BRICK_REPEATS[scan]
    # 2026-12-06: UK coordinating sizes include the 10 mm mortar joint.
    return np.array([stretchers * .225, courses * (.1125 if bed else .075)])


def masonry_uv(points, scan):
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    tangent = np.column_stack((-normals[:, 1], normals[:, 0]))
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    dominant = np.argmax(abs(tangent), axis=1)
    tangent[tangent[np.arange(len(tangent)), dominant] < 0] *= -1
    run = np.einsum("tvi,ti->tv", points[..., :2], tangent)
    uv = np.stack((run, points[..., 2]), axis=-1) / brick_tile_size(scan)
    tops = abs(normals[:, 2]) > np.linalg.norm(normals[:, :2], axis=1)
    uv[tops] = points[tops, :, :2] / brick_tile_size(scan, bed=True)
    return uv


def finish_pixels(finish):
    scan, _, tint = FINISHES[finish]
    with Image.open(FORECOURT_MATERIALS / f"{scan}_diff_1k.jpg") as colour:
        rgb = np.asarray(colour.convert("RGB"), dtype=np.float32)
    if tint is None:
        return rgb.astype(np.uint8)[::-1]
    with Image.open(FORECOURT_MATERIALS / f"{scan}_nor_gl_1k.jpg") as normal:
        normals = np.asarray(normal.convert("RGB"), dtype=np.float32) / 127.5 - 1.
    luma = rgb @ np.float32([.25, .57, .18])
    grain = (luma / max(1., np.median(luma))).clip(.48, 1.55)
    relief = normals @ np.float32([-.44, .52, .72])
    relief -= np.median(relief)
    if finish == "flashing":
        # 2026-12-06: The pressed-edge trim uses smooth sheet from between ribs.
        flat = np.abs(normals[..., 0]).mean(axis=0)
        start = np.convolve(flat, np.ones(48), mode="valid").argmin()
        grain = np.tile(grain[:, start:start + 48], (1, 4))
    else:
        grain *= 1. + .46 * relief
    pixels = Image.fromarray((grain[..., None] * tint).clip(0, 255).astype(np.uint8))
    # 2026-12-06: The service bays fill the view immediately behind the
    # parked car. Keep the fine slat edges at source resolution there.
    if finish != "workshop_shutter":
        pixels.thumbnail((512, 512), Image.Resampling.LANCZOS)
    return np.asarray(pixels)[::-1]


def finish_uv(points, finish):
    normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    # 2026-12-06: The horizontal tangent follows the ridge or wall. The
    # other axis follows the fall of the roof or the height of the wall.
    along = np.column_stack((-normal[:, 1], normal[:, 0], np.zeros(len(points))))
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-12)
    dominant = np.argmax(abs(along), axis=1)
    along[along[np.arange(len(points)), dominant] < 0] *= -1
    up = np.cross(normal, along)
    up[up[:, 2] < 0] *= -1
    uv = np.stack((np.einsum("tvi,ti->tv", points, along),
                   np.einsum("tvi,ti->tv", points, up)), axis=-1)
    flat = abs(normal[:, 2]) > .9999
    uv[flat] = points[flat, :, :2]
    return uv / FINISHES[finish][1]


def unit_404_details(points, uv, scale, detail_uv):
    with Image.open(UNIT_404_FRONT) as art:
        original = art.convert("RGB")
    # 2026-12-07: Fit the panel projection to the largest front-facing triangle
    # on this gable. This matches the adjoining mesh's actual scale, phase and axes.
    normal = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    front = (uv[..., 0].mean(axis=1) > 1003 / 2023) & (-normal[:, 1] > .99 * np.linalg.norm(normal, axis=1))
    face = np.flatnonzero(front)[np.argmax(-normal[front, 1])]
    panel_uv = finish_uv(points[face:face+1] * scale, "unit_render")[0]
    projection = np.linalg.solve(np.column_stack((uv[face], np.ones(3))), panel_uv)
    tile = finish_pixels("unit_render")
    # 2026-12-07: Only the openings, signs and fittings use this sheet. Bare
    # wall triangles use unit_render directly. Add panel gutters for filtering.
    sheet = Image.new("RGB", original.size, tuple(np.median(tile, axis=(0, 1)).astype(int)))
    for box in UNIT_404_DETAILS:
        x0, y0, x1, y1 = box
        pad = 8
        y, x = np.mgrid[y0-pad:y1+pad, x0-pad:x1+pad]
        u, v = shopfront_uv(x + .5, y + .5)
        coords = u[..., None] * projection[0] + v[..., None] * projection[1] + projection[2]
        samples = (coords[..., 1] * tile.shape[0] - .5, coords[..., 0] * tile.shape[1] - .5)
        panels = np.stack([map_coordinates(channel, samples, order=1, mode="grid-wrap")
                           for channel in tile.transpose(2, 0, 1)], axis=-1)
        sheet.paste(Image.fromarray(panels), (x0-pad, y0-pad))
    for box in UNIT_404_DETAILS[1:]:
        source = (1041, 595, 1584, 736) if box == UNIT_404_WINDOW else box
        sheet.paste(original.crop(source), box)

    paint_unit_404_gable(sheet, original)
    return pack_unit_404_details(sheet, detail_uv)


def paint_unit_404_gable(sheet, original):
    # 2026-12-07: Keep the original fittings and cable on the gable. Their
    # silhouettes exclude the rain streaks photographed on the surrounding panels.
    mask = Image.new("L", original.size)
    draw = ImageDraw.Draw(mask)
    for bounds in ((581, 344, 612, 405), (658, 344, 685, 404), (805, 270, 849, 306),
                   (1049, 265, 1075, 285)):
        draw.rounded_rectangle(bounds, radius=2, fill=255)
    draw.ellipse((886, 245, 921, 281), fill=255)
    draw.line([(1073, 279), (1081, 279), (1086, 285), (1086, 391),
               (1088, 400), (1094, 407), (1104, 412), (1111, 414)], fill=255, width=3)
    sheet.paste(original, mask=mask)

    # 2026-12-07: Separate the existing rasterised SVG ink from the old wall
    # using the unlettered JPEG and the exposure/paint colours in unit_404_signs.svg.
    # The lettering keeps its exact shape and faded opacity on the new substrate.
    box = (772, 331, 1074, 400)
    y, x = np.mgrid[box[1]:box[3], box[0]:box[2]]
    radius = np.hypot((x+.5-898)/216, (y+.5-362)/60)
    shade = np.interp(radius, [0., .58, .84, 1.], [.075, .075, .045, 0.])[..., None]
    with Image.open(UNIT_404_FRONT.with_name("unit_404_cladding.jpg")) as clean:
        wall = np.asarray(clean.crop(box)) * (1. - shade) + np.array([53, 51, 48]) * shade
    paint = np.array([52., 54., 49.])
    contrast = wall - paint
    alpha = ((wall - np.asarray(original.crop(box))) * contrast).sum(axis=2) / np.maximum(1., (contrast**2).sum(axis=2))
    alpha = np.where(alpha > .025, alpha.clip(0., 1.), 0.)[..., None]
    panel = np.asarray(sheet.crop(box))
    sheet.paste(Image.fromarray(np.rint(panel * (1.-alpha) + paint * alpha).astype("uint8")), box)


def pack_unit_404_details(sheet, detail_uv):
    size = (1032, 519)
    packed = Image.new("RGB", size, sheet.getpixel((0, 0)))
    source = np.empty_like(detail_uv)
    source[..., 0] = (detail_uv[..., 0] * 2023 - 1003) * (1634 / 1020)
    source[..., 1] = (1. - detail_uv[..., 1]) * 962
    centres = source.mean(axis=1)
    coords = source.copy()
    for (x0, y0, x1, y1), (px, py) in zip(UNIT_404_DETAILS, UNIT_404_PACKED_ORIGINS, strict=True):
        packed.paste(sheet.crop((x0-6, y0-6, x1+6, y1+6)), (px-6, py-6))
        inside = ((centres >= (x0-1e-5, y0-1e-5)) & (centres <= (x1+1e-5, y1+1e-5))).all(axis=1)
        coords[inside] = source[inside] + (px-x0, py-y0)
    coords /= size
    coords[..., 1] = 1. - coords[..., 1]
    return coords, np.asarray(packed)[::-1]


def split_polygon(poly, distance):
    if distance.max() <= 0:
        return poly, poly[:0]
    if distance.min() >= 0:
        return poly[:0], poly
    previous = np.roll(poly, 1, axis=0)
    starts = np.roll(distance, 1)
    sides = [], []
    for a, b, da, db in zip(previous, poly, starts, distance):
        if da * db < 0:
            crossing = a + (b - a) * (da / (da - db))
            sides[0].append(crossing)
            sides[1].append(crossing)
        if db <= 0:
            sides[0].append(b)
        if db >= 0:
            sides[1].append(b)
    return [np.asarray(side) for side in sides]


def gable_materials(points, uv, surface):
    left, ridge, right, flat = GABLE_TRIM[surface]

    batches = [], []
    for tri, tex in zip(points, uv):
        remainder = np.column_stack((tri, tex))
        previous_tile = tex[:, 0].max() < 0
        if tex[:, 1].max() < min(left[1], right[1]) or (previous_tile and surface[0] == "factory7"):
            batches[0].append(remainder)
            continue
        # 2026-12-06: The reverse factory6 gable uses the previous U tile.
        offset = float(previous_tile)
        for a, b in ((left, ridge), (ridge, right), ((right[0], flat), (2., flat))):
            if len(remainder) < 3:
                break
            part, remainder = split_polygon(remainder, remainder[:, 3] + offset - b[0])
            if len(part) < 3:
                continue
            height = a[1] + (part[:, 3] + offset - a[0]) * (b[1] - a[1]) / (b[0] - a[0])
            for batch, poly in zip(batches, split_polygon(part, part[:, 4] - height)):
                batch.extend(np.array((poly[0], p, q)) for p, q in pairwise(poly[1:]))
    for trim, batch in enumerate(batches):
        if batch:
            faces = np.asarray(batch)
            yield trim, faces[..., :3], faces[..., 3:]


def atlas_regions(points, uv, regions, base):
    """Cut each labelled rectangle out of the authored UVs, preserving winding and area."""
    batches = defaultdict(list)
    for tri, tex in zip(points, uv):
        remaining = [np.column_stack((tri, tex))]
        for material, (u0, v0, u1, v1) in regions:
            outside = []
            for poly in remaining:
                u, v = poly[:, 3:].T
                if u.max() < u0 or u.min() > u1 or v.max() < v0 or v.min() > v1:
                    outside.append(poly)
                    continue
                for axis, sign, boundary in ((3, -1, u0), (3, 1, u1), (4, -1, v0), (4, 1, v1)):
                    poly, rest = split_polygon(poly, sign * (poly[:, axis] - boundary))
                    if len(rest) >= 3:
                        outside.append(rest)
                    if len(poly) < 3:
                        break
                if len(poly) >= 3:
                    batches[material].append(poly)
            remaining = outside
        batches[base].extend(remaining)
    for material, polygons in batches.items():
        faces = [np.array((poly[0], p, q)) for poly in polygons for p, q in pairwise(poly[1:])]
        if faces:
            faces = np.asarray(faces)
            yield material, faces[..., :3], faces[..., 3:]


def orient_vent_caps(points, uv):
    # 2026-12-06: The hexagonal vent caps have an overhanging ring. The
    # exterior pass can choose its sky-facing copy. A cap and its adjoining
    # upright wall must traverse their shared edge in opposite directions.
    _, indices = np.unique(points.reshape(-1, 3).round(5), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    flat = np.ptp(points[..., 2], axis=1) < 1e-5
    wall_edges = {(a, b) for i, j, k in faces[~flat] for a, b in ((i, j), (j, k), (k, i))}
    reverse = []
    for index in np.flatnonzero(flat):
        i, j, k = faces[index]
        if (i, j) in wall_edges or (j, k) in wall_edges or (k, i) in wall_edges:
            reverse.append(index)
    points, uv = points.copy(), uv.copy()
    points[reverse] = points[reverse, ::-1]
    uv[reverse] = uv[reverse, ::-1]
    return points, uv


def building_materials(surface, points, uv):
    if surface == ("factory7", "Material.003"):
        # 2026-12-06: Only the sliver at the foot of the vent maps all three
        # corners to the atlas origin. The other five exterior faces have UVs.
        mapped = np.any(uv != 0., axis=(1, 2))
        points, uv = points[mapped], uv[mapped]
    if surface in (("factory6", "wall_18_1"), ("factory7", "wall_18_1.001")):
        points, uv = orient_vent_caps(points, uv)
    if surface == ("factory2", "wall_2_1"):
        details = []
        for x0, y0, x1, y1 in UNIT_404_DETAILS:
            details.append((None, (*shopfront_uv(x0, y1), *shopfront_uv(x1, y0))))
        regions = (*details,
            ("flashing", (*shopfront_uv(55, 452), *shopfront_uv(1601, 415))),
            ("flashing", (*shopfront_uv(646, 596), *shopfront_uv(1602, 583))),
            ("gable", (*shopfront_uv(107, 421), *shopfront_uv(1597, 0))),
            ("flashing", (.1779, .4128, .3105, .4529)),
            ("warehouse_shutter", (.1779, .125, .3105, .4128)),
            ("flashing", (-np.inf, -np.inf, np.inf, .027)),
        )
        for material, part, coords in atlas_regions(points, uv, regions, "unit_render"):
            if material == "gable":
                for trim, cut, mapped in gable_materials(part, coords, surface):
                    yield "flashing" if trim else "unit_render", cut, mapped
            else:
                yield material, part, coords
    elif surface == ("factory2", "__auto_"):
        normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        slope = normals[:, 2] / np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
        pitched = (slope > .65) & (slope < .9999)
        flat = slope >= .9999
        yield "flashing", points[~(pitched | flat)], uv[~(pitched | flat)]
        yield "roof_felt", points[flat], uv[flat]
        # 2026-12-06: Roof runs occupy two different islands in this atlas.
        lights = [("rooflight", (u, v, u + .031, v + .023))
                  for u, start in ((.182, .213), (.249, .213), (.776, .614), (.848, .614))
                  for v in start + np.arange(5) * .079]
        yield from atlas_regions(points[pitched], uv[pitched], lights, "unit_roof")
    elif surface in (("factory7", "_Metal_Corrogated_Shiny__1.001"), ("factory7", "_auto__2")):
        band = (.43, .74) if surface[1].endswith(".001") else (.36, .66)
        lights = [("rooflight", (u, band[0], u + .13, band[1])) for u in (.09, .43, .77)]
        yield from atlas_regions(points, uv, lights, "unit_roof")
    elif surface in GABLE_TRIM:
        for trim, part, coords in gable_materials(points, uv, surface):
            yield "flashing" if trim else BUILDING_MASONRY[surface], part, coords
    elif surface in WAREHOUSE_DOORS:
        # 2026-12-06: The door geometry has separate islands; projecting the
        # rectangles onto the rest of the wall would paint doors on the brick.
        remaining = np.ones(len(points), bool)
        for finish, (u0, v0, u1, v1) in WAREHOUSE_DOORS[surface]:
            door = ((uv >= (u0, v0)) & (uv <= (u1, v1))).all(axis=(1, 2))
            if surface[0] == "factory6" and finish == "steel_door":
                # 2026-12-06: Two leaves share a single quad bounded by the
                # modelled frame. Give their meeting stile its own metal cover.
                yield from atlas_regions(points[door], uv[door], (
                    ("flashing", (.528, .031, .531, .656)),
                    ("flashing", (.532, .220, .538, .249)),
                ), finish)
            else:
                yield finish, points[door], uv[door]
            remaining &= ~door
        yield BUILDING_MASONRY[surface], points[remaining], uv[remaining]
    else:
        yield BUILDING_FINISHES.get(surface, BUILDING_MASONRY.get(surface)), points, uv


def dealership_materials(model, meshes, scale):
    for name, key, points, uv, pixels in meshes:
        for material, part, coords in building_materials((model, name), points, uv):
            if not len(part):
                continue
            if material is None and key[0] == UNIT_404_ATLAS:
                coords, pixels = unit_404_details(points, uv, scale, coords)
                yield material, "unit_404_details", part, coords, pixels
            else:
                yield material, key, part, coords, pixels


def shutter_channels(points, scale):
    # 2026-12-06: Each rectangular garage curtain spans two triangles with
    # the same jambs. Fit the guides to the opening in garage-local metres.
    metric = points * scale
    jambs = np.column_stack((metric[..., 0].min(axis=1), metric[..., 0].max(axis=1)))
    bottom, top = metric[..., 2].min(), metric[..., 2].max()
    y = metric[..., 1].min() - .018
    faces = []
    for left, right in np.unique(jambs.round(5), axis=0):
        for x0, x1, z0, z1 in ((left, left + .05, bottom, top), (right - .05, right, bottom, top),
                               (left + .05, right - .05, top - .06, top)):
            front = np.array([[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]])
            back = front + [0, .018, 0]
            returns = np.stack((np.roll(front, -1, axis=0), front, back, np.roll(back, -1, axis=0)), axis=1)
            for quad in (front, *returns):
                faces.extend(quad[[0, 1, 2, 0, 2, 3]].reshape(2, 3, 3))
    return np.asarray(faces) / scale


def reception_shell(meshes, scale):
    # 2026-12-06: js_auto_repairs has both black panes on one material, with
    # a white frame batch and two threshold faces sharing the roof-edge grey.
    for name, key, points, uv, pixels in meshes:
        if name in ("_0129_WhiteSmoke", "_0137_Black"):
            continue
        if name == "material_2":
            channels = shutter_channels(points, scale)
            yield "shutter_channel", key, channels, np.zeros(channels.shape[:2] + (2,)), pixels
        if name == "_0132_LightGray":
            threshold = np.isclose(points[..., 2], 0.).all(axis=1)
            points, uv = points[~threshold], uv[~threshold]
        if name == "material_3":
            y = points[..., 1]
            old_reveals = (y.max(axis=1) < .061) & (np.ptp(y, axis=1) > .01)
            points, uv = points[~old_reveals].copy(), uv[~old_reveals]
            front = np.isclose(points[..., 1], 0.)
            z = points[..., 2]
            z[front & np.isclose(z, 1.712)] = 1.845
            z[front & np.isclose(z, 0.)] = -.135
            # 2026-12-06: Aperture jambs in the source DAE. The workshop's
            # nonuniform Y scale made the old glass recess nearly 300 mm deep.
            for left, right, sill in ((.314085, 1.362085, .848), (1.662086, 2.517086, -.135)):
                rim = np.array([[left, 0., sill], [right, 0., sill],
                                [right, 0., 1.845], [left, 0., 1.845]])
                back = rim + [0., .070 / scale[1], 0.]
                sides = np.stack((rim, np.roll(rim, -1, axis=0), np.roll(back, -1, axis=0), back), axis=1)
                reveal = sides[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, 3)
                yield name, key, reveal, np.zeros(reveal.shape[:2] + (2,)), pixels
        yield name, key, points, uv, pixels


def textured_fixture(model, node, texture):
    root = ET.parse(FORECOURT_MATERIALS / model).getroot()
    geometry = geometry_from_root(root)
    with Image.open(FORECOURT_MATERIALS / texture) as atlas:
        pixels = np.asarray(atlas.transpose(Image.Transpose.FLIP_TOP_BOTTOM))
    for matrix, gid in geometry.nodes[node]:
        vertices, faces = geometry.geoms[gid]
        points = vertices @ matrix[:3, :3].T + matrix[:3, 3]
        yield points[faces], geometry.uvs[gid][0][faces], pixels


def reception_joinery():
    return textured_fixture("reception_joinery.dae", "Reception", "reception_joinery.jpg")


def street_bin(height):
    # 2026-12-07: Against the street side of the forecourt wall. The kerb at
    # this station is about 1.45 m beyond the outside of the bin.
    x, y = 15.04, -14.
    with np.load(FORECOURT_MATERIALS / "litter_bin.npz", allow_pickle=False) as mesh:
        vertices, faces = mesh["vertices"], mesh["faces"]
    xyz = turn(vertices[:, :3], -3.1) + [x, y, height(x, y)]
    with Image.open(FORECOURT_MATERIALS / "litter_bin.jpg") as image:
        pixels = np.asarray(image.transpose(Image.Transpose.FLIP_TOP_BOTTOM))
    return xyz[faces], vertices[:, 3:][faces], pixels


def coping_pixels():
    with Image.open(FORECOURT_MATERIALS / "concrete_floor_01_diff_1k.jpg") as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    grain = rgb.mean(axis=2) - rgb.mean()
    finish = .56 * grain - .36 * np.maximum(grain - 18., 0.)
    stone = np.array([157., 154., 149.]) + finish[..., None]
    # 2026-12-06: Three precast units share the tile. Run the 8 mm mortar
    # joint across both slopes and down the cheeks at the same station.
    texel = COPING_REPEAT / rgb.shape[1]
    along = (np.arange(rgb.shape[1]) + .5) * texel
    distance = abs((along + COPING_LENGTH / 2) % COPING_LENGTH - COPING_LENGTH / 2)
    joint = np.clip((COPING_JOINT / 2 - distance) / texel + .5, 0., 1.)
    form_tone = np.array([0., -3., 2.])[(along / COPING_LENGTH).astype(int)]
    stone += form_tone[None, :, None]
    mortar = np.array([111., 109., 104.]) + .20 * grain[..., None]
    return np.rint(stone + (mortar - stone) * joint[None, :, None]).clip(0, 255).astype(np.uint8)[::-1]


def wall_mesh(row, to_local, scan):
    nodes = np.asarray(row["nodes"])
    centres = to_local(nodes[:, :3])
    up = nodes[:, 5:8]
    tangent = np.gradient(centres, axis=0)
    right = np.cross(tangent, up)
    right /= np.linalg.norm(right, axis=1, keepdims=True)
    half_width = right * nodes[:, 3:4] / 2
    top_left, top_right = centres - half_width, centres + half_width
    bottom_left, bottom_right = top_left - up * nodes[:, 4:5], top_right - up * nodes[:, 4:5]
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centres[:, :2], axis=0), axis=1))]
    # 2026-12-05: MeshRoad nodes give the top centre, width, downward depth and up vector.
    def strip(a, b, ua, ub):
        faces = np.stack([a[:-1], b[:-1], b[1:], a[1:]], axis=1)
        uv = np.stack([ua[:-1], ub[:-1], ub[1:], ua[1:]], axis=1)
        ids = [0, 1, 2, 0, 2, 3]
        return faces[:, ids].reshape(-1, 3, 3), uv[:, ids].reshape(-1, 3, 2)

    def brick_coords(edge):
        return np.column_stack((length, edge[:, 2])) / brick_tile_size(scan)

    for a, b in ((bottom_left, top_left), (top_right, bottom_right)):
        yield "brick", *strip(a, b, brick_coords(a), brick_coords(b))

    # 2026-12-06: A twice-weathered coping has a central ridge, two falls
    # and a drip overhang. Only the underside outside the brickwork is exposed.
    half = nodes[:, 3] / 2
    outer = half + COPING_OVERHANG
    profile = ((-half, 0.), (-outer, 0.), (-outer, .045), (-outer + .005, .050),
               (0., .080), (outer - .005, .050), (outer, .045), (outer, 0.), (half, 0.))
    edges = [centres + right * np.asarray(offset)[..., None] + up * height
             for offset, height in profile]
    along = length - length[-1] - COPING_JOINT / 2
    across = np.zeros(len(nodes))
    for a, b in pairwise(edges):
        ua = np.column_stack((along, across)) / COPING_REPEAT
        across += np.linalg.norm(b - a, axis=1)
        ub = np.column_stack((along, across)) / COPING_REPEAT
        yield "coping", *strip(a, b, ua, ub)

    for i in (0, -1):
        rim = np.array([edge[i] for edge in edges[1:-1]])
        end = np.stack((np.broadcast_to(centres[i], rim[1:].shape), rim[:-1], rim[1:]), axis=1)
        if i == 0:
            end = end[:, ::-1]
        delta = end - centres[i]
        uv = np.stack((COPING_LENGTH / 2 + delta @ right[i], .75 + delta @ up[i]), axis=-1)
        yield "coping", end, uv / COPING_REPEAT


def terrain_height_sampler(assets, terrain, garage_pos, rotation):
    member = terrain["terrainFile"].lstrip("/")
    info = json.loads(assets.archive.read(str(PurePosixPath(member).with_suffix(".terrain.json"))))
    size, step = info["size"], terrain.get("squareSize", 1.)
    terrain_pos = np.array(terrain["position"])
    # 2026-12-05: terrain9.terrain.json describes a row-major uint16 height field
    # after the five-byte header. Read only the rows bordering our terrain patch.
    corners = np.array([[x, y] for x in (GROUND_MIN[0], GROUND_MAX[0]) for y in (GROUND_MIN[1], GROUND_MAX[1])])
    def grid_xy(xy):
        return ((xy @ rotation[:2, :2]) + garage_pos[:2] - terrain_pos[:2]) / step
    indices = grid_xy(corners)
    x0, y0 = np.floor(indices.min(axis=0)).astype(int) - 1
    x1, y1 = np.ceil(indices.max(axis=0)).astype(int) + 2
    with assets.archive.open(member) as stream:
        stream.seek(5 + y0 * size * 2)
        heights = np.frombuffer(stream.read((y1-y0)*size*2), "<u2").reshape(-1, size)[:, x0:x1].astype(float)
    heights *= terrain["maxHeight"] / 65535.
    heights += terrain_pos[2] - garage_pos[2]
    def height(xy):
        xy = grid_xy(xy) - [x0, y0]
        return map_coordinates(heights, xy.T[::-1], order=1, mode="nearest")
    return height


def roadside_hedge(height):
    positions, texcoords = [], []
    polygons = defaultdict(list)
    for line in HEDGE_MODEL.read_text(encoding="ascii").splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "v":
            positions.append(tuple(map(float, fields[1:4])))
        elif fields[0] == "vt":
            texcoords.append(tuple(map(float, fields[1:3])))
        elif fields[0] == "f":
            corners = [tuple(int(i) - 1 for i in v.split("/")[:2]) for v in fields[1:]]
            polygons[tuple(sorted(v for v, _ in corners))].append(corners)
    # 2026-12-06: The textured core already depicts the dense inner foliage.
    # Thin the projecting leaves for the preview, keeping both windings of
    # each selected card so it still reads from either side of the road.
    rng = np.random.default_rng(47)
    triangles = []
    for faces in polygons.values():
        if len(faces) == 2 and rng.random() > .30:
            continue
        for corners in faces:
            triangles.extend((corners[0], a, b) for a, b in pairwise(corners[1:]))
    indices = np.asarray(triangles)
    points = np.asarray(positions)[indices[..., 0]]
    uv = np.asarray(texcoords)[indices[..., 1]]
    # 2026-12-06: HedgeLong is Y-up, with a 16-unit square core and the
    # crown at Y=32. Match its upright proportions to a roadside shrub.
    x, y, z = points.transpose(2, 0, 1)
    floor = np.array([[0., 0., -1.]]), np.array([0.])
    variants = []
    for across, along in ((x, -z), (z, x), (-x, z), (-z, -x)):
        # 2026-12-06: Neighbouring cores meet at the two end faces. Drop
        # these faces and leaf triangles buried entirely inside the row.
        end_faces = (along == -8.).all(axis=1) | (along == 8.).all(axis=1)
        exposed = ~end_faces & ((abs(across) >= 8.).any(axis=1) | (y >= 32.).any(axis=1))
        section = np.stack((across / 16., (along + 8.) / 16., y / 32.), axis=-1)
        variants.append(clip_to_yard(section[exposed], uv[exposed], floor))

    # 2026-12-06: Garage-local planting line on the far verge. Extend both
    # ends through the rounded crop so the hedge shares the perimeter fade.
    path_y = [-37., -18., -1., 19.]
    path_x = [28.3, 29.8, 30.6, 30.1]
    ends = np.linspace(path_y[0], path_y[-1], 54)
    for i, (start, end) in enumerate(pairwise(ends)):
        section, coords = variants[i % len(variants)]
        station = start + section[..., 1] * (end - start)
        width = 1.14 + .08 * np.sin(station * .46)
        across = np.interp(station, path_y, path_x) + width * section[..., 0]
        xy = np.stack((across, station), axis=-1)
        ground = height(xy.reshape(-1, 2)).reshape(station.shape)
        top = 1.56 + .09 * np.sin(station * .32)
        yield np.dstack((xy, ground + top * section[..., 2])), coords


def street_surfaces(nodes_xy, height):
    # 2026-12-06: The Perryngton street passes the entire yard between two
    # improvedSpline nodes. Their neighbours supply the bend past the lamps.
    y = np.arange(GROUND_MIN[1] - 2., GROUND_MAX[1] + 3., 2.)
    knots = np.r_[0., np.cumsum(np.sqrt(np.linalg.norm(np.diff(nodes_xy, axis=0), axis=1)))]
    curve = CubicHermiteSpline(knots, nodes_xy, np.gradient(nodes_xy, knots, axis=0))
    span, = np.flatnonzero((nodes_xy[:-1, 1] <= y[0]) & (nodes_xy[1:, 1] >= y[-1]))
    samples = np.linspace(knots[span], knots[span + 1], 257)
    station = np.interp(y, curve(samples)[:, 1], samples)
    centre = curve(station)
    tangent = curve(station, 1)
    across = np.column_stack((tangent[:, 1], -tangent[:, 0])) / np.linalg.norm(tangent, axis=1, keepdims=True)
    along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centre, axis=0), axis=1))]

    def line(offset, z=None):
        xy = centre + offset * across
        return np.column_stack((xy, height(xy) if z is None else z))

    def triangles(columns):
        grid = np.stack(columns, axis=1)
        corners = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=2)
        return corners[:, :, [0, 1, 2, 0, 2, 3]].reshape(-1, 3, grid.shape[-1])

    back = line(-LANE_WIDTH - KERB_WIDTH - FOOTWAY_WIDTH)
    kerb_back = line(-LANE_WIDTH - KERB_WIDTH)
    channel_z = kerb_back[:, 2] - KERB_HEIGHT
    kerb_lip = line(-LANE_WIDTH, kerb_back[:, 2])
    near = line(-LANE_WIDTH, channel_z)
    crown = line(0., channel_z + CROSSFALL * LANE_WIDTH)
    far = line(LANE_WIDTH, channel_z)
    verge_lip = line(LANE_WIDTH + .25, channel_z + VERGE_HEIGHT)
    verge_back = line(LANE_WIDTH + 1.)

    # 2026-12-06: The outer terrain, footway, kerb, carriageway and verge
    # share their seam vertices. There is no terrain sheet across the trough.
    x = np.arange(GROUND_MIN[0], GROUND_MAX[0] + 1., 2.)
    def terrain_column(x_coord):
        xy = np.column_stack((np.full_like(y, x_coord), y))
        return np.column_stack((xy, height(xy)))
    left = [terrain_column(v) for v in x[x < back[:, 0].min()]]
    right = [terrain_column(v) for v in x[x > verge_back[:, 0].max()]]
    outer = np.concatenate((triangles([*left, back]), triangles([verge_back, *right])))
    verge = triangles([far, verge_lip, verge_back])
    road = triangles([near, crown, far])
    road_uv = triangles([np.column_stack((np.full_like(along, u), along))
                         for u in (0., .5, 1.)])
    footway = triangles([back, kerb_back])
    kerb = triangles([kerb_back, kerb_lip, near])
    kerb_station = np.r_[0., np.cumsum(np.linalg.norm(np.diff(kerb_back, axis=0), axis=1))]

    def strip_uv(repeat, offsets):
        return triangles([np.column_stack((kerb_station / repeat, np.full_like(kerb_station, v)))
                          for v in offsets])

    footway_uv = strip_uv(FLAG_REPEAT[0], [FOOTWAY_WIDTH / FLAG_REPEAT[1], 0.])
    kerb_uv = strip_uv(KERB_REPEAT, [0., KERB_WIDTH / (KERB_WIDTH + KERB_HEIGHT), 1.])
    return {
        "forecourt": (outer, (outer[..., :2] - GROUND_MIN) / (GROUND_MAX - GROUND_MIN)),
        "verge": (verge, (verge[..., :2] - GROUND_MIN) / (GROUND_MAX - GROUND_MIN)),
        "road": (road, road_uv),
        "footway": (footway, footway_uv),
        "kerb": (kerb, kerb_uv),
    }


def paint_worn_stripe(mask, start, end, width, ppm, origin, seed):
    """Rasterise one seeded paint stroke, in metres, into the coverage mask."""
    start, end = np.asarray(start), np.asarray(end)
    length = np.linalg.norm(end - start)
    lo = np.maximum(0, np.floor((np.minimum(start, end) - width / 2 - origin) * ppm)).astype(int)
    hi = np.minimum(mask.shape[::-1], np.ceil((np.maximum(start, end) + width / 2 - origin) * ppm)).astype(int)
    if np.any(hi <= lo) or length <= 0:
        return
    # 2026-12-06: Integrate ragged edges and pinholes before reducing them to
    # the destination texels. The lower-resolution bay mask needs this at oblique angles.
    samples = 4
    nx, ny = hi - lo
    x = origin[0] - start[0] + (lo[0] + (np.arange(nx * samples) + .5) / samples) / ppm
    y = origin[1] - start[1] + (lo[1] + (np.arange(ny * samples)[:, None] + .5) / samples) / ppm
    tangent = (end - start) / length
    along = x * tangent[0] + y * tangent[1]
    across = y * tangent[0] - x * tangent[1]
    inset = np.minimum(width / 2 - abs(across), np.minimum(along, length - along))

    rng = np.random.default_rng(seed)
    fade_stations = np.linspace(0., length, max(3, round(length / .55)))
    opacity = np.interp(along, fade_stations, rng.uniform(.86, .99, len(fade_stations)))
    scuff = np.zeros_like(along)
    for _ in range(rng.integers(2, 6)):
        centre = rng.uniform(0., length)
        side = rng.uniform(-width / 2, width / 2)
        length_radius = rng.uniform(.045, .16)
        width_radius = rng.uniform(.025, .07)
        distance_sq = ((along - centre) / length_radius) ** 2 + ((across - side) / width_radius) ** 2
        np.maximum(scuff, (1. - distance_sq).clip(0., 1.), out=scuff)
    grain = gaussian_filter(rng.standard_normal(inset.shape, dtype=np.float32), max(.6, .012 * ppm * samples))
    grain /= max(float(grain.std()), 1e-6)
    edge = (1. - inset / .025).clip(0., 1.)
    chips = ((grain + .85 * edge + 1.2 * scuff - 1.85) * 1.8).clip(0., 1.)
    coverage = (inset >= 0) * opacity * (1. - .9 * chips) * (1. - .42 * scuff)
    texels = coverage.reshape(ny, samples, nx, samples).mean(axis=(1, 3))
    region = mask[lo[1]:hi[1], lo[0]:hi[0]]
    np.maximum(region, np.rint(255 * texels).astype(np.uint8), out=region)


def marked_asphalt(length):
    with Image.open(FORECOURT_MATERIALS / STREET_WEAR_MAP) as image:
        scan = np.asarray(image.convert("L"), np.float32)
    # 2026-12-06: The 30 m scan repeats after 30 * sqrt(5) metres along a
    # 2:1 diagonal. Parallel passes are 13.4 m apart, wider than the full road.
    ppm = 64
    width, height = round(2 * LANE_WIDTH * ppm), round(length * ppm)
    across = (np.arange(width) + .5) / ppm - LANE_WIDTH
    along = (np.arange(height)[:, None] + .5) / ppm
    u = 7. + (2. * along - across) / np.sqrt(5.)
    v = 11. + (along + 2. * across) / np.sqrt(5.)
    # 2026-12-06: Reduce the narrow skid marks from the photographed apron.
    # The renderer supplies the stone at vehicle scale from the shared yard aggregate.
    background = gaussian_filter(scan, 20., mode="wrap")
    local_wear = gaussian_filter(scan, 1., mode="wrap") - background
    wear = background + np.clip(local_wear, -10., 15.)
    tone = map_coordinates(wear, (v * scan.shape[0] / 30., u * scan.shape[1] / 30.),
                           order=1, mode="grid-wrap")
    rgb = np.float32([92., 91., 90.]) + .50 * (tone - np.median(wear))[..., None]
    paint = np.zeros((height, width), np.uint8)
    # 2026-12-06: Four metres of paint and two metres of gap follow the
    # existing centre-line phase, including the partial dash at the atlas edge.
    for index, centre in enumerate(np.arange(.30, length + 2., CENTRE_LINE_REPEAT)):
        paint_worn_stripe(paint, (0., centre - 2.), (0., centre + 2.), .10, ppm,
                          np.array([-LANE_WIDTH, 0.]), (404, index))
    rgb += (np.float32(MARKING_RGB) - rgb) * (paint.astype(np.float32) / 255.)[..., None]
    return rgb.round().clip(0, 255).astype(np.uint8)


def ground_pixels(material):
    def read_map(filename):
        with Image.open(FORECOURT_MATERIALS / filename) as image:
            if material == "kerb":
                # 2026-12-06: Unfold the exposed top and face onto one strip of the aggregate scan.
                height = round(image.width * (KERB_WIDTH + KERB_HEIGHT) / KERB_REPEAT)
                image = image.crop((0, image.height // 2, image.width, image.height // 2 + height))
            else:
                image = image.resize((1536, 1536), Image.Resampling.LANCZOS)
            return np.asarray(image, np.float32)

    colour_map, normal_map, *occlusion = GROUND_MAPS[material]
    rgb = read_map(colour_map)
    normals = read_map(normal_map) / 127.5 - 1.
    relief = normals @ np.float32([-.32, -.58, .75])
    rgb *= (1. + .42 * (relief - np.median(relief)))[..., None]
    if material == "grass":
        rgb *= (.86 + .14 * read_map(occlusion[0]) / 255.)[..., None]
    else:
        # 2026-12-06: Neutralise the warm scan cast while retaining weathering and aggregate.
        mean = rgb.mean(axis=(0, 1))
        target = [145., 143., 137.] if material == "footway" else [154., 152., 146.]
        rgb += np.float32(target) - mean
    rgb = rgb[::-1]
    if material == "kerb":
        height, width = rgb.shape[:2]
        texel = KERB_REPEAT / width
        u = (np.arange(width) + .5) * texel
        v = (np.arange(height) + .5)[:, None] * (KERB_WIDTH + KERB_HEIGHT) / height
        distance = abs((u + KERB_PITCH / 2) % KERB_PITCH - KERB_PITCH / 2)
        joint = ((KERB_JOINT / 2 - distance) / texel + .5).clip(0., 1.)
        rgb += np.array([1., -3., 2.])[(u / KERB_PITCH).astype(int)][None, :, None]
        rgb += (4. * np.exp(-abs(v - KERB_WIDTH) / .005)
                - 12. * ((v - KERB_WIDTH) / KERB_HEIGHT).clip(0., 1.) ** 2)[..., None]
        rgb *= (1. - .36 * joint)[None, :, None]
    return rgb.round().clip(0, 255).astype(np.uint8)


def asphalt_aggregate():
    # 2026-12-06: Bake the two-metre scan's GL normals under the scene's fixed
    # daylight. Half grey represents the average stone colour in the shader.
    with Image.open(FORECOURT_MATERIALS / "asphalt_track_diff_1k.jpg") as image:
        colour = np.asarray(image, np.float32)
    with Image.open(FORECOURT_MATERIALS / "asphalt_track_nor_gl_1k.jpg") as image:
        normal = np.asarray(image, np.float32) / 127.5 - 1.
    grain = (colour / colour.mean(axis=(0, 1))) ** .72
    relief = (normal @ np.array([-.32, -.58, .75], np.float32) - .75) * .6
    tile = 127.5 * grain * (1. + relief[..., None])
    return np.rint(tile[::-1]).clip(0, 255).astype(np.uint8)


def entrance_verge(paving, entrance, yard):
    # 2026-12-06: Closing the union with a circular disc produces tangent
    # returns even where the Perryngton entrance meets the court obliquely.
    ppm = YARD_PIXELS_PER_METRE
    if not entrance.any() or not yard.any():
        return np.zeros(paving.shape, np.float32), np.zeros(paving.shape, np.uint8)
    from_drive = distance_transform_edt(entrance < .5) / ppm
    from_yard = distance_transform_edt(yard <= 0.) / ppm
    taper = ((7. - np.maximum(from_drive, from_yard)) / 2.).clip(0., 1.)
    radius = ENTRANCE_RADIUS * ppm
    pad = int(np.ceil(radius)) + 2
    surface = np.pad(paving >= 128, pad, mode="edge")
    expanded = distance_transform_edt(~surface) <= radius
    inside = distance_transform_edt(expanded)[pad:-pad, pad:-pad] - radius
    fill = (inside + .5).clip(0., 1.) * taper
    np.maximum(paving, np.rint(255 * fill).astype(np.uint8), out=paving)

    # 2026-12-06: Rise along the first 20 cm of grass, then ease the shoulder
    # back into the field. Exposed earth follows the same sloping grass edge.
    distance = np.maximum(distance_transform_edt(paving < 128) - .5, 0.) / ppm
    lip = (distance / VERGE_EARTH_WIDTH).clip(0., 1.)
    shoulder = ((1.05 - distance) / .65).clip(0., 1.)
    height = VERGE_HEIGHT * taper * lip * shoulder
    earth = taper * (1. - lip) * (distance > 0.)
    return height.astype(np.float32), np.rint(255 * earth).astype(np.uint8)


def strip_edge(points, uv, axis, value):
    select = np.isclose(uv[..., axis], value)
    stations, indices = np.unique(uv[..., 1-axis][select], return_index=True)
    return stations, points[select, :2][indices]


def paint_street_verge(mask, road, uv):
    """Blend the pavement into exposed earth and grass along the outer road edge."""
    # 2026-12-06: U=1 follows the actual asphalt/grass seam. The crowned strip
    # runs in increasing yard Y and extends past both ends of the baked mask.
    _, edge = strip_edge(road, uv, 0, 1.)
    ppm = YARD_PIXELS_PER_METRE
    y = GROUND_MIN[1] + (np.arange(mask.shape[0]) + .5) / ppm
    edge_x = np.interp(y, edge[:, 1], edge[:, 0])
    normal_x = 1. / np.hypot(1., np.gradient(edge_x, 1. / ppm))
    # 2026-12-06: Include one texel beneath the asphalt for filtering at the seam.
    first_col = max(0, int(np.floor((edge_x.min() - GROUND_MIN[0]) * ppm)) - 2)
    last_col = min(mask.shape[1], int(np.ceil(
        (edge_x.max() + VERGE_EARTH_WIDTH / normal_x.min() - GROUND_MIN[0]) * ppm)))
    if last_col <= first_col:
        return
    x = GROUND_MIN[0] + (np.arange(first_col, last_col) + .5) / ppm
    distance = (x - edge_x[:, None]) * normal_x[:, None]
    region = mask[:, first_col:last_col]
    earth = 1. - distance / VERGE_EARTH_WIDTH
    pavement = .5 - distance * ppm
    for channel, weight in ((3, earth), (0, pavement)):
        coverage = np.where(distance >= -1. / ppm, weight.clip(0., 1.), 0.)
        np.maximum(region[..., channel], np.rint(255 * coverage).astype(np.uint8), out=region[..., channel])


def shape_entrance_verges(points, lift):
    # 2026-12-06: Refine only at the shoulders. Dyadic edge samples coincide
    # on neighbouring floor triangles and the surrounding floor stays in place.
    steps = 16
    fractions = np.array([(i, j) for i in range(steps+1) for j in range(steps+1-i)]) / steps
    weights = np.column_stack((1.-fractions.sum(axis=1), fractions))
    samples = weights @ points
    grid = (samples[..., :2] - GROUND_MIN) * YARD_PIXELS_PER_METRE - .5
    coords = grid[..., ::-1].transpose(2, 0, 1)
    heights = map_coordinates(lift, coords, order=1, mode="nearest")
    support = maximum_filter(lift, size=13) > 0
    refine = map_coordinates(support, coords, order=0, mode="nearest")
    affected = refine.any(axis=1)
    samples[..., 2] += heights
    pieces = [points[~affected]]
    corners = (weights == 1.).any(axis=1)
    for verts, keep in zip(samples[affected], refine[affected]):
        keep = keep | corners
        faces = Delaunay(fractions[keep]).simplices
        pieces.append(verts[keep][faces])
    return np.concatenate(pieces)


def courtyard_wear(size):
    with Image.open(FORECOURT_MATERIALS / "aerial_asphalt_01_diff_1k.jpg") as image:
        tile_size = round(image.width * WEAR_METRES_PER_PIXEL * YARD_PIXELS_PER_METRE)
        tile = np.asarray(image.convert("L").resize((tile_size, tile_size), Image.Resampling.LANCZOS), np.float32)
    # 2026-12-06: Use the unmarked asphalt tone throughout the yard, reserving
    # the photographed pair for individual manoeuvres instead of tiling skids.
    background = gaussian_filter(grey_closing(tile, size=(9, 9), mode="wrap"), 1.6, mode="wrap")
    background += np.median(tile) - np.median(background)
    row, col = np.ogrid[:size[1], :size[0]]
    grain = np.clip(tile - gaussian_filter(tile, 1.2, mode="wrap"), -9., 9.)
    cleaned = background + .55 * grain
    tone = (.65 * cleaned[-row % tile_size, col % tile_size]
            + .35 * cleaned[col % tile_size, (row + tile_size//3) % tile_size])
    x = GROUND_MIN[0] + (col + .5) / YARD_PIXELS_PER_METRE
    y = GROUND_MIN[1] + (row + .5) / YARD_PIXELS_PER_METRE
    residual = np.minimum(gaussian_filter(tile, .65) - gaussian_filter(tile, 3.5), 0.)
    # 2026-12-06: Isolate the two sweeps near the lower left of the original
    # scan. Their photographed edges and breaks survive without crossing arcs.
    v, u = (np.indices(tile.shape) + .5) * (1024. / tile_size)
    distance = np.minimum(abs(u - (249. - .52*(v-820.))), abs(u - (384. - .50*(v-820.))))
    track = residual * ((23.-distance)/12.).clip(0., 1.)
    # 2026-12-06: The repair joint crosses both tyres at row 766. Blend along
    # each tyre's tangent across that row so the joint isn't stamped with it.
    repair = (1. - abs(v-766.)/15.).clip(0., 1.)
    row_shift = round(21. * tile_size / 1024.)
    shift = (row_shift, -round(row_shift * .51))
    adjacent = (np.roll(track, shift, axis=(0, 1))
                + np.roll(track, (-shift[0], -shift[1]), axis=(0, 1))) * .5
    track += repair * (adjacent - track)
    track *= ((v-635.)/95.).clip(0., 1.) * ((1022.-v)/72.).clip(0., 1.)
    for anchor_x, anchor_y, angle, strength in COURT_TRACK_PLACEMENTS:
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        dx, dy = x-anchor_x, y-anchor_y
        source_u = 291. + (c*dx + s*dy) / WEAR_METRES_PER_PIXEL
        source_v = 860. + (s*dx - c*dy) / WEAR_METRES_PER_PIXEL
        coords = np.stack((source_v, source_u)) * (tile_size / 1024.) - .5
        tone += strength * map_coordinates(track, coords, order=1, mode="constant")
    # 2026-12-06: Keep one length of the photographed pavement repair across
    # the quieter end of the yard, feathering its ends into the base course.
    seam = residual * ((21. - abs(v-766.))/9.).clip(0., 1.)
    seam *= ((u-120.)/75.).clip(0., 1.) * ((990.-u)/80.).clip(0., 1.)
    tone += map_coordinates(seam, np.broadcast_arrays(
        (766. - (y + 20.) / WEAR_METRES_PER_PIXEL) * tile_size / 1024. - .5,
        (550. + (x - 4.) / WEAR_METRES_PER_PIXEL) * tile_size / 1024. - .5,
    ), order=1, mode="constant")
    return tone


def paint_bay_dividers(mask, road, xy, lengths, widths):
    spacing = road["textureLength"]
    if spacing <= 0:
        return
    identity = str(road["persistentId"]).encode() if road.get("persistentId") else xy.astype("<f8").tobytes()
    row_seed = int.from_bytes(hashlib.sha256(identity).digest()[:4], "little")
    # 2026-12-06: The original dividers cross the six-metre strip near the
    # end of each three-metre bay. Measure along the entire row through bends.
    for index, station in enumerate(np.arange(.97 * spacing, lengths[-1], spacing)):
        seg = np.searchsorted(lengths, station, side="right") - 1
        segment_length = lengths[seg + 1] - lengths[seg]
        fraction = (station - lengths[seg]) / segment_length
        delta = xy[seg + 1] - xy[seg]
        centre = xy[seg] + delta * fraction
        depth = widths[seg] + fraction * (widths[seg + 1] - widths[seg])
        offset = np.array([-delta[1], delta[0]]) * (depth / (2 * segment_length))
        paint_worn_stripe(mask, centre - offset, centre + offset, .15, YARD_PIXELS_PER_METRE,
                          GROUND_MIN, (row_seed, index))


def road_mask(rows, to_local):
    # 2026-12-06: R is the paved footprint, G the bay paint and B the
    # photographed broad wear, all registered to the same yard coordinates.
    pixels_per_metre = YARD_PIXELS_PER_METRE
    size = np.ceil((GROUND_MAX - GROUND_MIN) * pixels_per_metre).astype(int)
    result = np.zeros((size[1], size[0], 4), np.uint8)
    entrance = np.zeros(result.shape[:2], np.float32)
    yard = np.zeros_like(entrance)
    scale = size / (GROUND_MAX - GROUND_MIN)
    for road in rows:
        material = road.get("material")
        if (road["class"] != "DecalRoad" or road.get("persistentId") == STREET_ID
                or material not in ("road_asphalt_2lane", "line_parking1")):
            continue
        nodes = np.asarray(road["nodes"])
        xy = to_local(nodes[:, :3])[:, :2]
        lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if material == "line_parking1":
            paint_bay_dividers(result[..., 1], road, xy, lengths, nodes[:, 3])
            continue
        for i, (start, end) in enumerate(pairwise(xy)):
            margin = max(nodes[i:i+2, 3]) / 2.
            lo = np.maximum(0, np.floor((np.minimum(start, end)-margin-GROUND_MIN)*scale)).astype(int)
            hi = np.minimum(size, np.ceil((np.maximum(start, end)+margin-GROUND_MIN)*scale)).astype(int)
            if any(hi <= lo):
                continue
            length = lengths[i+1] - lengths[i]
            if length < 1e-6:
                continue
            along = (end-start) / length
            yy, xx = np.ogrid[lo[1]:hi[1], lo[0]:hi[0]]
            dx = (xx+.5)/scale[0] + GROUND_MIN[0] - start[0]
            dy = (yy+.5)/scale[1] + GROUND_MIN[1] - start[1]
            dist = dx*along[0] + dy*along[1]
            t = dist / length
            side = -dx*along[1] + dy*along[0]
            width = nodes[i, 3] + t.clip(0., 1.)*(nodes[i+1, 3]-nodes[i, 3])
            area = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
            region = result[area]
            # 2026-12-06: Round internal joins cover the wedges between bent
            # segments. Only the two ends of a DecalRoad stop square.
            inset = width / 2 - np.hypot(side, dist - dist.clip(0., length))
            if i == 0:
                inset = np.minimum(inset, dist)
            if i == len(xy)-2:
                inset = np.minimum(inset, length-dist)
            coverage = (inset * pixels_per_metre + .5).clip(0., 1.)
            np.maximum(region[..., 0], np.rint(255 * coverage).astype(np.uint8), out=region[..., 0])
            if road.get("persistentId") == ENTRANCE_ID:
                np.maximum(entrance[area], coverage, out=entrance[area])
            else:
                np.maximum(yard[area], (inset / 1.5).clip(0., 1.), out=yard[area])
    lift, earth = entrance_verge(result[..., 0], entrance, yard)
    result[..., 3] = earth
    yard_tone = courtyard_wear(size)
    drive_weight = gaussian_filter(entrance, .45 * pixels_per_metre) * (1. - yard)
    drive_tone = 25. + .50 * yard_tone
    tone = yard_tone + drive_weight * (drive_tone - yard_tone)
    result[..., 2] = np.where(result[..., 0] > 0, np.rint(tone), 96).astype(np.uint8)
    return result, lift


def clip_to_yard(points, uv, planes=PERIMETER_PLANES):
    normals, limits = planes
    vertex_inside = points @ normals.T <= limits
    inside_planes = vertex_inside.all(axis=1)
    inside = inside_planes.all(axis=1)
    if inside.all():
        return points, uv
    overlaps = vertex_inside.any(axis=1).all(axis=1)
    cut = []
    for index in np.flatnonzero(overlaps & ~inside):
        polygon = np.column_stack((points[index], uv[index]))
        # 2026-12-06: Interpolate position and material UVs at the perimeter
        # and floor cuts while retaining the source face's winding.
        for plane in np.flatnonzero(~inside_planes[index]):
            normal, limit = normals[plane], limits[plane]
            result = []
            previous = polygon[-1]
            start = limit - previous[:3] @ normal
            for vertex in polygon:
                end = limit - vertex[:3] @ normal
                if start * end < 0:
                    crossing = previous + (vertex - previous) * (start / (start - end))
                    result.append(crossing)
                if end >= 0:
                    result.append(vertex)
                previous = vertex
                start = end
            polygon = result
            if len(polygon) < 3:
                break
        for second, third in pairwise(polygon[1:]):
            cut.append((polygon[0], second, third))
    if not cut:
        return points[inside], uv[inside]
    clipped = np.asarray(cut)
    np.clip(clipped[..., :2], GROUND_MIN, GROUND_MAX, out=clipped[..., :2])
    areas = np.cross(clipped[:, 1, :3]-clipped[:, 0, :3], clipped[:, 2, :3]-clipped[:, 0, :3])
    clipped = clipped[np.any(np.abs(areas) > 1e-10, axis=1)]
    return np.concatenate((points[inside], clipped[..., :3])), np.concatenate((uv[inside], clipped[..., 3:]))


def texture_inventory(arrays, uses, level, signs, weathered_surfaces):
    """Fingerprint the encoded images and the inputs of the surfaces surviving the crop."""
    folder = "assets/forecourt_materials/"
    archives = {"map": level, "add-on": signs}
    compound = {
        "forecourt": [folder + "asphalt_track_diff_1k.jpg", folder + "asphalt_track_nor_gl_1k.jpg"],
        "road": [folder + STREET_WEAR_MAP],
        **{key: [folder + name for name in maps] for key, maps in GROUND_MAPS.items()},
        "coping": [folder + "concrete_floor_01_diff_1k.jpg"],
        "reception_joinery": [folder + "reception_joinery.jpg"],
        "streetlight": [folder + "streetlight.png"],
        "litter_bin": [folder + "litter_bin.jpg"],
        "roadside_hedge": [folder + "yughues_hedge/diffuse.tga"],
        **{key: [folder + "sketchfab_trees/" + filename] for key, filename in TREE_TEXTURES.items()},
        "workshop_props": [],
        "road_mask": [folder + "aerial_asphalt_01_diff_1k.jpg"],
        "unit_404_details": ["assets/unit_404_front.webp", "assets/unit_404_cladding.jpg",
                             folder + "plastered_wall_02_diff_1k.jpg", folder + "plastered_wall_02_nor_gl_1k.jpg"],
    }
    inputs, outputs = {}, {}

    def record(slot, material, sources, surfaces):
        for ref in sources:
            if ref in inputs:
                continue
            if ":" in ref:
                archive, member = ref.split(":", 1)
                data = archives[archive].read(member)
            else:
                data = (FORECOURT_MATERIALS.parents[1] / ref).read_bytes()
            inputs[ref] = hashlib.sha256(data).hexdigest()
        outputs[slot] = {"material": material, "sha256": hashlib.sha256(arrays[slot]).hexdigest(),
                         "image_inputs": sources, "used_on": sorted(surfaces)}

    for index, (key, surfaces) in enumerate(uses.items()):
        if isinstance(key, str):
            material, sources = key, compound[key]
        elif key[0] == "tile":
            material = key[1]
            scan = FINISHES[material][0] if material in FINISHES else material
            sources = [folder + scan + "_diff_1k.jpg"]
            if material not in FINISHES or FINISHES[material][2] is not None:
                sources.append(folder + scan + "_nor_gl_1k.jpg")
        elif isinstance(key[0], str):
            material = key[0]
            archive = "add-on" if BOARDS in surfaces else "map"
            sources = [archive + ":" + member for member in key if member]
        else:
            material, sources = "solid RGB " + ", ".join(str(int(c)) for c in key), []
        record(f"image_{index}", material, sources, surfaces)
        if material == "workshop_props":
            outputs[f"image_{index}"]["recipe"] = "scripts/forecourt_props.py"
    record("grass", "terrain grass", compound["grass"], ["forecourt and verge"])
    record("road_mask", "paving, parking paint, tyre wear and verge mask", compound["road_mask"], ["forecourt and verge"])
    record("weathering", "building, paving and asphalt weathering masks", [], weathered_surfaces)
    outputs["weathering"]["recipe"] = "scripts/forecourt_weathering.py"
    record("lighting", "static forecourt irradiance", [], set().union(*uses.values()))
    outputs["lighting"]["channels"] = LIGHT_CHANNELS
    outputs["lighting"]["recipe"] = "scripts/forecourt_lighting.py"
    for info in outputs.values():
        if "recipe" in info:
            source = (FORECOURT_MATERIALS.parents[1] / info["recipe"]).read_text(encoding="utf-8")
            info["recipe_sha256"] = hashlib.sha256(source.encode()).hexdigest()
    return {"archives": {k: Path(z.filename).name for k, z in archives.items()},
            "image_input_sha256": dict(sorted(inputs.items())), "textures": outputs,
            "runtime_texture_sha256": {folder + "daylight_sky.jpg":
                                       hashlib.sha256((FORECOURT_MATERIALS / "daylight_sky.jpg").read_bytes()).hexdigest()}}


def ground_weather_charts(sections, mask, contacts, height, geometry, centre):
    ppm = YARD_PIXELS_PER_METRE
    stations, kerb_back = strip_edge(*sections["footway"], 1, 0.)
    stations *= FLAG_REPEAT[0]
    _, foot_back = strip_edge(*sections["footway"], 1, FOOTWAY_WIDTH/FLAG_REPEAT[1])
    _, kerb = strip_edge(*sections["road"], 0, 0.)
    _, verge = strip_edge(*sections["road"], 0, 1.)
    walls = wall_contact_distance(contacts, height, GROUND_MIN, mask.shape[:2], ppm)
    asphalt = asphalt_deposits(mask[..., 0] >= 128, walls, foot_back, kerb, verge, stations, KERB_PITCH, GROUND_MIN, ppm)
    spans = []
    for key in ("forecourt", "road"):
        for vertices in geometry[key]:
            xy = (vertices[:, :2]+centre[:2]-GROUND_MIN)*ppm + GUTTER
            spans.append((xy, vertices[:, 6:], slice(None)))
    yield np.pad(asphalt, ((GUTTER, GUTTER), (GUTTER, GUTTER), (0, 0)), mode="edge"), spans

    flags = (FLAG_REPEAT[0]/3, FLAG_REPEAT[1]/6)
    concrete, start, density = paving_deposits(stations, kerb_back, foot_back, FOOTWAY_WIDTH,
                                              KERB_WIDTH, KERB_HEIGHT, flags, KERB_PITCH, walls, GROUND_MIN, ppm)
    spans = []
    for key, repeat in (("footway", FLAG_REPEAT), ("kerb", (KERB_REPEAT, -(KERB_WIDTH+KERB_HEIGHT)))):
        for vertices in geometry[key]:
            coords = vertices[:, 3:5]*repeat*density-start
            spans.append((coords, vertices[:, 6:], slice(None)))
    yield concrete, spans


def bake(map_path, signs_path, output):
    arrays, batches, geometry = {}, [], defaultdict(list)
    uses = defaultdict(set)
    weathering = WeatheringAtlas()
    ground_contacts = []
    def store_mesh(key, points, uv, pixels, surface):
        if not len(points):
            return
        uses[key].add(surface)
        if key not in geometry:
            if key in PLANT_COLOURS:
                pixels = plant_colour_pixels(key, pixels)
            arrays["image_" + str(len(geometry))] = image_bytes(pixels, lossless=key == "unit_404_details")
        normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
        vertices = np.zeros((*points.shape[:2], 8), dtype="f4")
        vertices[..., :3] = points-centre
        vertices[..., 3:5] = uv
        geometry[key].append(vertices.reshape(-1, 8))
        if key[0] == "tile" or key == "coping":
            weathering.add(surface, points, normals, vertices[..., 6:], coping=key == "coping",
                           masonry=key[0] == "tile" and key[1] in BRICK_REPEATS, flashing=key == ("tile", "flashing"))
            if key[0] == "tile" and (key[1] in BRICK_REPEATS or key[1] in ("flashing", "unit_render", "workshop_siding")):
                ground_contacts.append(points[abs(normals[:, 2]) < .35])
        elif key == "unit_404_details":
            # 2026-12-07: The gable island contains both the wall and the faded ink.
            # Its wear must meet the adjoining panels across that texture boundary.
            x0, y0, x1, y1 = UNIT_404_DETAILS[0]
            px, py = UNIT_404_PACKED_ORIGINS[0]
            u, v = uv.mean(axis=1).T
            x, y = u*pixels.shape[1], (1.-v)*pixels.shape[0]
            eligible = (x >= px-.001) & (x <= px+x1-x0+.001) & (y >= py-.001) & (y <= py+y1-y0+.001)
            weathering.add(surface, points, normals, vertices[..., 6:], eligible=eligible)
        elif surface == BOARDS and key[0] == "art/shapes/beamxp_automotive/fascia.color.dds":
            weathering.add(surface, points, normals, vertices[..., 6:], sign=True)

    def add_scenery(key, points, uv, pixels, surface):
        points, uv = clip_to_yard(points, uv, scenery_planes)
        store_mesh(key, points, uv, pixels, surface)

    with zipfile.ZipFile(map_path) as level, zipfile.ZipFile(signs_path) as signs:
        assets = Assets(level)
        rows = [json.loads(line) for member in level.namelist() if member.endswith("/items.level.json")
                for line in level.read(member).splitlines() if line.strip()]
        garage, = [row for row in rows if row.get("shapeName") == "/" + GARAGE]
        garage_pos = np.array(garage["position"])
        rotation = np.array(garage["rotationMatrix"]).reshape(3, 3)
        def to_local(world):
            return (world - garage_pos) @ rotation.T

        # 2026-12-05: beamxpPerryngtonSigns.lua::mountSigns applies the complete garage transform.
        boards = list(Assets(signs).model(BOARDS))
        fascia, = [points * garage["scale"] for name, _, points, _, _ in boards if name == "beamxp_perryngton_fascia"]
        centre_x = (fascia[..., 0].min() + fascia[..., 0].max()) / 2
        centre = np.array([centre_x, 0., 0.])
        arrays["bounds_xy"] = np.array([GROUND_MIN-centre[:2], GROUND_MAX-centre[:2]], dtype="f4")
        arrays["corner_radius"] = np.float32(CORNER_RADIUS)
        terrain, = [row for row in rows if row["class"] == "TerrainBlock"]
        height = terrain_height_sampler(assets, terrain, garage_pos, rotation)
        street, = [r for r in rows if r.get("persistentId") == STREET_ID]
        sections = street_surfaces(to_local(np.asarray(street["nodes"])[:, :3])[:, :2], height)
        road_uv = sections["road"][1]
        road_length = CENTRE_LINE_REPEAT * np.ceil(road_uv[..., 1].max() / CENTRE_LINE_REPEAT)
        road_uv[..., 1] /= road_length
        mask, lift = road_mask(rows, to_local)
        paint_street_verge(mask, *sections["road"])
        arrays["road_mask"] = image_bytes(mask, lossless=True)
        surfaces = {"forecourt": asphalt_aggregate(), "road": marked_asphalt(road_length),
                    "footway": ground_pixels("footway"), "kerb": ground_pixels("kerb")}
        for key, (points, uv) in sections.items():
            if key == "forecourt":
                points = shape_entrance_verges(points, lift)
                uv = (points[..., :2] - GROUND_MIN) / (GROUND_MAX - GROUND_MIN)
            points, uv = clip_to_yard(points, uv)
            if key == "forecourt":
                scenery_planes = yard_clip_planes(floor_z=points[..., 2].min())
            material = "forecourt" if key == "verge" else key
            store_mesh(material, points, uv, surfaces[material], key)
        arrays["grass"] = image_bytes(plant_colour_pixels("grass", ground_pixels("grass")))
        distances = np.arange(0, -GROUND_MIN[1]+1)
        arrays["parking_heights"] = height(np.column_stack((np.full_like(distances, centre_x), -distances))).astype("f4")

        models, tiles = {}, {}
        streetlight = tuple(textured_fixture("streetlight.dae", "Streetlight", "streetlight.png"))
        def add_building_tile(material, points, uv, surface):
            points, uv = clip_to_yard(points, uv, scenery_planes)
            if len(points):
                if material not in tiles:
                    tiles[material] = (brick_pixels if material in BRICK_REPEATS else finish_pixels)(material)
                store_mesh(("tile", material), points, uv, tiles[material], surface)

        for row in rows:
            if row["class"] != "TSStatic" or row["__parent"] not in ("Other Buildings", "StreetLights"):
                continue
            member = row["shapeName"].lstrip("/")
            local = to_local(np.array(row["position"]))
            if not (-75 < local[0] < 24 and -63 < local[1] < 30):
                continue
            matrix = np.array(row.get("rotationMatrix", np.eye(3))).reshape(3, 3) @ rotation.T
            if member == MAP_STREETLIGHT:
                # 2026-12-06: Both models face +X in pole space. Keep the map
                # heading and seat the new column at the resurfaced footway.
                local[2] = height(local[None, :2])[0] - .01
                for points, uv, pixels in streetlight:
                    add_scenery("streetlight", points @ matrix + local, uv, pixels,
                                "assets/forecourt_materials/streetlight.dae")
                continue
            if member not in models:
                meshes = assets.model(member)
                if row["__parent"] == "Other Buildings":
                    meshes = building_exterior(list(meshes))
                if member == GARAGE:
                    meshes = reception_shell(meshes, garage["scale"])
                models[member] = list(dealership_materials(PurePosixPath(member).stem, meshes, row.get("scale", 1)))
            for material, key, points, uv, pixels in models[member]:
                if row["__parent"] == "Other Buildings" and material is None and key == (255, 255, 255):
                    continue
                metric = points * row.get("scale", 1)
                placed = metric @ matrix + local
                if material is None:
                    add_scenery(key, placed, uv, pixels, member)
                else:
                    project = masonry_uv if material in BRICK_REPEATS else finish_uv
                    add_building_tile(material, placed, project(metric, material), member)
        with Image.open(HEDGE_MODEL.with_name("diffuse.tga")) as hedge:
            foliage = np.asarray(hedge.transpose(Image.Transpose.FLIP_TOP_BOTTOM))
        for points, uv in roadside_hedge(height):
            add_scenery("roadside_hedge", points, uv, foliage,
                        HEDGE_MODEL.relative_to(FORECOURT_MATERIALS.parents[1]).as_posix())
        # 2026-12-06: The fitted assembly is authored in garage-space metres.
        for points, uv, pixels in reception_joinery():
            add_scenery("reception_joinery", points, uv, pixels, "assets/forecourt_materials/reception_joinery.dae")
        # 2026-12-06: The sign backs are mounted flush against the shopfront.
        # Keep the printed faces and exposed edges. The backing would otherwise
        # appear as a solid black rectangle from inside the garage.
        front = np.cross(fascia[0, 1]-fascia[0, 0], fascia[0, 2]-fascia[0, 0])
        for _, key, points, uv, pixels in boards:
            points = points * garage["scale"]
            normals = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
            exposed = normals @ front >= 0
            if exposed.any():
                add_scenery(key, points[exposed], uv[exposed], pixels, BOARDS)
        coping = coping_pixels()
        for row in rows:
            if row.get("name") not in ("NewMeshRoad4", "NewMeshRoad612", "NewMeshRoad6121"):
                continue
            for material, points, uv in wall_mesh(row, to_local, "dark_brick_wall"):
                if material == "coping":
                    add_scenery(material, points, uv, coping, row["name"])
                else:
                    add_building_tile("dark_brick_wall", points, uv, row["name"])
        uses["forecourt"].add("road (fine asphalt aggregate)")
        # 2026-12-07: Seat the small props on the actual cropped and resurfaced
        # ground. The raw terrain can sit above a gutter or below a raised verge.
        floor = np.vstack([v[:, :3] for key in sections if key != "verge" for v in geometry[key]])
        prop_height = surface_sampler(floor.reshape(-1, 3, 3) + centre)
        tree_dir = FORECOURT_MATERIALS / "sketchfab_trees"
        for key, points, uv, species in plant_trees(tree_dir, prop_height):
            with Image.open(tree_dir / TREE_TEXTURES[key]) as image:
                pixels = np.asarray(image.transpose(Image.Transpose.FLIP_TOP_BOTTOM))
            add_scenery(key, points, uv, pixels, "assets/forecourt_materials/sketchfab_trees/" + species + ".npz")
        props = workshop_prop_pixels()
        for surface, meshes in (("reception tyre stack", tyre_stack(prop_height)),
                                ("loose litter", yard_litter(prop_height))):
            for points, uv in meshes:
                add_scenery("workshop_props", points, uv, props, surface)
        add_scenery("litter_bin", *street_bin(prop_height), "assets/forecourt_materials/litter_bin.npz")
        ground = ground_weather_charts(sections, mask, ground_contacts, height, geometry, centre)
        arrays["weathering"] = image_bytes(weathering.bake(height, ground))
        weathering.surfaces.update(("footway", "kerb", "crowned road", "forecourt and entrance asphalt"))
        modes = {"forecourt": COURTYARD_SURFACE, "road": STREET_SURFACE}
        modes.update({key: FOLIAGE_SURFACE for key, file in TREE_TEXTURES.items() if file.endswith(".png")})
        for i, (key, chunks) in enumerate(geometry.items()):
            batches.append(("image_" + str(i), sum(map(len, chunks)), modes.get(key, 0)))
        vertices = np.vstack([chunk for chunks in geometry.values() for chunk in chunks]).astype("f4")
        # 2026-12-08: Preserve one draw range per physical streetlight. The
        # preview locates each lantern using its authored diffuser UV band.
        render_batches = []
        for (key, chunks), batch in zip(geometry.items(), batches, strict=True):
            if key == "streetlight":
                render_batches.extend((batch[0], len(chunk), STREET_LAMP_SURFACE) for chunk in chunks)
            else:
                render_batches.append(batch)
        arrays["lighting"] = image_bytes(bake_lighting(vertices, render_batches, arrays))
        inventory = texture_inventory(arrays, uses, level, signs, weathering.surfaces)
    np.savez_compressed(output, vertices=vertices, batches=json.dumps(render_batches), **arrays)
    Path(output).with_suffix(".textures.json").write_text(
        json.dumps(inventory, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map", type=Path)
    parser.add_argument("signs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bake(args.map, args.signs, args.output)
