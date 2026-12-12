"""Package the BeamXP forecourt bake as a locally playable BeamNG Freeroam level."""

import argparse
import io
import json
import math
import os
import sys
import tempfile
import uuid
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import moderngl
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beamxp import mesh_preview
from beamxp import preview_dealership as yard
from beamxp.preview_projection_lighting import (
    LENS_UV_MIN,
    STREET_LAMP_SURFACE,
    STREET_RANGE,
)
from mesh_segmentation_transform.mirror_texture_for_rhd import write_dds

LEVEL = "levels/beamxp_forecourt"
ART = f"{LEVEL}/art/forecourt"
TITLE = "BeamXP Automotive Forecourt"
# 2026-12-11: The road dips to -0.487 m. Leave roughly 11 cm of rise there.
FLOOR = -0.60
APRON_WIDTH = 6.0


def write_texture(out, name, image, *, opacity=False):
    # 2026-12-11: BeamNG's Texture Cooker uses BC7 sRGB for base/detail colour
    # and linear BC4 for opacity. Materials reference .png even when shipping DDS.
    stem = f"{ART}/{name}.{'data' if opacity else 'color'}"
    size = tuple(max(16, 2 ** round(math.log2(dim))) for dim in image.size)
    if image.size != size:
        image = image.resize(size, Image.Resampling.BILINEAR if opacity else Image.Resampling.LANCZOS)
    with tempfile.TemporaryDirectory() as temporary:
        cooked = Path(temporary) / "texture.dds"
        write_dds(cooked, np.asarray(image.convert("RGBA")), codec="bc4" if opacity else "bc7_srgb")
        out.write(cooked, stem + ".dds")
    return f"/{stem}.png"


def bake_ground(ctx, asset):
    # 2026-12-09: Run the preview's actual paint, turf and weathering shader in
    # yard coordinates. Neutral light leaves the sun and headlights to BeamNG.
    vertices, batches, grass, mask, weather, _, _, bounds, _ = asset
    vs = """#version 330
        uniform vec4 plot; in vec3 pos; in vec2 uv; in vec2 wear;
        out vec2 texcoord, weather_coord, relative_position, yard_xy;
        centroid out vec4 light; centroid out vec2 light_uv;
        out vec3 world_position, shadow_coord;
        void main(){
            world_position=pos; yard_xy=pos.xy; texcoord=uv; weather_coord=wear;
            relative_position=vec2(0); shadow_coord=vec3(0); light=vec4(1); light_uv=vec2(-1);
            gl_Position=vec4(2.*(pos.xy-plot.xy)/(plot.zw-plot.xy)-1., 0., 1.);
        }"""
    prog = ctx.program(vertex_shader=vs, fragment_shader=yard.FRAGMENT_SHADER)
    target = ctx.simple_framebuffer((4096, 4096))
    target.use()
    target.clear(0.3, 0.36, 0.24)
    ctx.disable(moderngl.CULL_FACE | moderngl.DEPTH_TEST | moderngl.BLEND)
    prog["plot"].value = tuple(bounds.ravel())
    prog["bounds_xy"].value = (-1000, -1000, 1000, 1000)
    prog["samples"].value = 1
    prog["half_size"].value = (1, 1)
    prog["paint_colour"].value = tuple(x / 255 for x in yard.MARKING_RGB)
    prog["lamp_cookies"].value = 7
    textures = []

    def bind(name, unit, pixels, repeat):
        texture = ctx.texture(pixels.shape[1::-1], pixels.shape[2], pixels, alignment=1)
        textures.append(texture)
        texture.build_mipmaps()
        texture.repeat_x = texture.repeat_y = repeat
        texture.use(unit)
        prog[name].value = unit

    bind("grass", 1, grass, True)
    bind("road_mask", 2, mask, False)
    bind("weathering", 4, weather, False)
    offset = 0
    for mode, count, pixels in batches:
        v = vertices[offset : offset + count]
        offset += count
        if mode not in (yard.COURTYARD_SURFACE, yard.STREET_SURFACE):
            continue
        if mode == yard.COURTYARD_SURFACE:
            bind("asphalt_grain", 3, pixels, True)
        bind("albedo", 0, pixels, mode == yard.COURTYARD_SURFACE)
        prog["surface_mode"].value = mode
        buf = ctx.buffer(v.tobytes())
        vao = ctx.vertex_array(prog, [(buf, "3f 2f 4x 2f", "pos", "uv", "wear")])
        vao.render()
        vao.release()
        buf.release()
    result = Image.frombytes("RGB", target.size, target.read(alignment=1)).transpose(
        Image.Transpose.FLIP_TOP_BOTTOM
    )
    for tex in textures:
        tex.release()
    target.release()
    prog.release()
    return result


def overview(asset):
    renderer = mesh_preview.create_renderer()
    try:
        v = np.zeros((3, 3), "f4")
        scene = mesh_preview.SceneData(
            v, v, np.array([[0, 1, 2]], "i4"), np.zeros(3, "f4"), {"origin": [(0, 1, 0, 3)]}, {"origin": "skip"}
        )
        renderer.upload_scene(scene)
        renderer.set_visible(set())
        shop = renderer.dealership = yard.DealershipRenderer(renderer.ctx, asset)
        shop.park(scene)
        axes = np.array([[yard.INWARD[1], -yard.INWARD[0]], yard.INWARD])
        look = np.array([-3.0, -1.5, 1.9])
        delta = np.array([5.0, -19.0, 6.1]) - look
        target = shop.origin + np.r_[(look[:2] + [0, shop.setback]) @ axes, look[2] - shop.parking_height]
        dx, dy = delta[:2] @ axes
        distance = np.linalg.norm(delta)
        return renderer.render(
            1280,
            720,
            target=target,
            yaw=math.atan2(dx, -dy),
            pitch=math.asin(delta[2] / distance),
            distance=distance,
            show_textures=True,
        )
    finally:
        renderer.ctx.release()


def collada(name, parts):
    root = ET.Element("COLLADA", xmlns="http://www.collada.org/2005/11/COLLADASchema", version="1.4.1")
    add = ET.SubElement
    asset = add(root, "asset")
    for field in ("created", "modified"):
        add(asset, field).text = "2026-12-09T00:00:00Z"
    add(asset, "unit", name="meter", meter="1")
    add(asset, "up_axis").text = "Z_UP"
    effects, materials = add(root, "library_effects"), add(root, "library_materials")
    shapes = add(root, "library_geometries")
    scene = add(add(root, "library_visual_scenes"), "visual_scene", id="Scene", name="Scene")
    for material, arrays in parts.items():
        fx = add(add(effects, "effect", id=material + "_fx"), "profile_COMMON")
        diffuse = add(add(add(fx, "technique", sid="common"), "lambert"), "diffuse")
        add(diffuse, "color").text = "1 1 1 1"
        add(add(materials, "material", id=material, name=material), "instance_effect", url="#" + material + "_fx")
        faces = np.concatenate(arrays).reshape(-1, 3, 7)
        # 2026-12-09: Split large foliage into ordinary mesh nodes below a
        # 16-bit primitive's vertex limit. All nodes share the same detail size.
        for index, start in enumerate(range(0, len(faces), 16000)):
            f = faces[start : start + 16000]
            normals = np.cross(f[:, 1, :3] - f[:, 0, :3], f[:, 2, :3] - f[:, 0, :3])
            lens = np.linalg.norm(normals, axis=1)
            keep = lens > 1e-9
            if not keep.any():
                continue
            f = f[keep]
            normal = (normals[keep] / lens[keep, None]).repeat(3, axis=0)
            rows, indices = np.unique(
                np.column_stack((f.reshape(-1, 7), normal)).round(6), axis=0, return_inverse=True
            )
            stem = f"{name}_{material}_{index}_mesh"
            mesh = add(add(shapes, "geometry", id=stem, name=stem), "mesh")
            for suffix, columns, labels in (
                ("p", rows[:, :3], "XYZ"),
                ("n", rows[:, 7:], "XYZ"),
                ("uv", rows[:, 3:5], "ST"),
                ("wear", rows[:, 5:7], "ST"),
            ):
                sid = stem + suffix
                source = add(mesh, "source", id=sid)
                values = add(source, "float_array", id=sid + "a", count=str(columns.size))
                values.text = " ".join(f"{value:.7g}" for value in columns.ravel())
                accessor = add(
                    add(source, "technique_common"),
                    "accessor",
                    source="#" + sid + "a",
                    count=str(len(rows)),
                    stride=str(len(labels)),
                )
                for label in labels:
                    add(accessor, "param", name=label, type="float")
            add(add(mesh, "vertices", id=stem + "v"), "input", semantic="POSITION", source="#" + stem + "p")
            tri = add(mesh, "triangles", material=material, count=str(len(f)))
            for semantic, suffix, extra in (
                ("VERTEX", "v", {}),
                ("NORMAL", "n", {}),
                ("TEXCOORD", "uv", {"set": "0"}),
                ("TEXCOORD", "wear", {"set": "1"}),
            ):
                add(tri, "input", semantic=semantic, source="#" + stem + suffix, offset="0", **extra)
            add(tri, "p").text = " ".join(map(str, indices.ravel().tolist()))
            node = add(scene, "node", id=stem + "0", name=stem + "0")
            inst = add(node, "instance_geometry", url="#" + stem)
            bind = add(add(inst, "bind_material"), "technique_common")
            add(bind, "instance_material", symbol=material, target="#" + material)
    add(add(root, "scene"), "instance_visual_scene", url="#Scene")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def apron(ground, bounds):
    # 2026-12-09: Extrude only the outer cut, including its rounded corners.
    # Interior transitions between tarmac, kerbs and slabs keep their own heights.
    from scripts.prepare_dealership_scene import (
        CORNER_RADIUS,
        GROUND_MAX,
        GROUND_MIN,
        PERIMETER_PLANES,
    )

    normals, limits = PERIMETER_PLANES
    centre = bounds.mean(axis=0)
    corners = np.vstack(ground).reshape(-1, 3, 7)[:, :, :3]
    edges = np.concatenate([corners[:, [i, (i + 1) % 3]] for i in range(3)])
    midpoint = edges.mean(axis=1)[:, :2]
    normals = normals[:-1, :2]
    offset = limits[:-1] - normals @ ((GROUND_MIN + GROUND_MAX) / 2)
    on_cut = np.max((midpoint - centre) @ normals.T - offset, axis=1) > -0.0002
    a, b = edges[on_cut].transpose(1, 0, 2)

    def shoulder(points):
        half = (bounds[1] - bounds[0]) / 2 - CORNER_RADIUS
        delta = points[:, :2] - centre
        outward = delta - np.clip(delta, -half, half)
        xy = points[:, :2] + APRON_WIDTH * outward / np.maximum(np.linalg.norm(outward, axis=1)[:, None], 1e-8)
        return np.column_stack((xy, np.full(len(xy), FLOOR)))

    ao, bo = shoulder(a), shoulder(b)
    pos = np.concatenate([np.stack(side, axis=1) for side in ((b, a, ao), (b, ao, bo))])
    reverse = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])[:, 2] < 0
    pos[reverse] = pos[reverse, ::-1]
    pos = pos.reshape(-1, 3)
    return np.column_stack((pos, pos[:, :2] / 1.4, np.zeros((len(pos), 2))))


def write_level(out):
    asset = yard.load_forecourt()
    vertices, batches, grass, mask, weather, _, heights, bounds, _ = asset
    source = ROOT / "assets/perryngton_forecourt.textures.json"
    inventory = json.loads(source.read_text(encoding="utf-8"))["textures"]
    with np.load(source.with_suffix("").with_suffix(".npz")) as packed:
        slots = json.loads(packed["batches"].item())

    def put(path, payload):
        out.writestr(f"{LEVEL}/{path}", payload)

    put("mainLevel.lua", (ROOT / "assets/forecourt_map/mainLevel.lua").read_bytes())
    ctx = moderngl.create_standalone_context()
    try:
        paving = write_texture(out, "ground", bake_ground(ctx, asset))
    finally:
        ctx.release()
    preview = io.BytesIO()
    overview(asset).save(preview, format="JPEG", quality=95, subsampling=0)
    put("preview.jpg", preview.getvalue())
    turf = write_texture(out, "verge", Image.fromarray(grass[::-1]))

    # 2026-12-09: defaultMat.hlsl/processLayers reads baseColorDetailMap on
    # the selected UV set. Encode the low-frequency grime in its neutral-.5 space.
    def encode_wear():
        weights = np.array([[-0.10, -0.10, -0.10], [-0.07, -0.052, -0.10], [0.09, 0.08, 0.065]], dtype="f4") / 255
        linear = np.clip(0.5 + weather @ weights, 0, 1)
        srgb = (255 * (1.055 * linear ** (1 / 2.4) - 0.055)).round().astype("u1")
        return write_texture(out, "surface_wear", Image.fromarray(srgb[::-1]))

    detail = encode_wear()
    materials, shapes, lamps = {}, defaultdict(lambda: defaultdict(list)), []
    ground = []
    prefix = "bxp_fc_"

    def material(label, colour, surface="ASPHALT", **stage):
        key = prefix + label
        materials[key] = {
            "name": key,
            "class": "Material",
            "mapTo": key,
            "version": 1.5,
            "groundType": surface,
            "Stages": [{"baseColorMap": colour, "roughnessFactor": 0.88, **stage}],
        }
        return key

    asphalt = material("paved", paving)
    verge = material("planted", paving, "GRASS")
    outside = material("turf", turf, "GRASS")
    offset = 0
    for (slot, _, _), (mode, count, pixels) in zip(slots, batches, strict=True):
        v = vertices[offset : offset + count, [0, 1, 2, 3, 4, 6, 7]].copy()
        offset += count
        label = inventory[slot]["material"]
        if mode in (yard.STREET_SURFACE, yard.COURTYARD_SURFACE):
            v[:, 3:5] = (v[:, :2] - bounds[0]) / (bounds[1] - bounds[0])
            ground.append(v)
            faces = v.reshape(-1, 3, 7)
            uv = faces[:, :, 3:5].mean(axis=1)
            coords = np.clip((uv * mask.shape[1::-1]).astype(int), 0, np.array(mask.shape[1::-1]) - 1)
            paved = (mask[coords[:, 1], coords[:, 0], 0] >= 128) | (mode == yard.STREET_SURFACE)
            for key, selected in ((asphalt, paved), (verge, ~paved)):
                if selected.any():
                    shapes["grounds"][key].append(faces[selected].reshape(-1, 7))
            continue
        key = prefix + slot
        if key not in materials:
            image = Image.fromarray(pixels[::-1])
            alpha = image.getchannel("A") if image.mode == "RGBA" else None
            rgb = np.array(image.convert("RGB"))
            if alpha is not None and mode == yard.FOLIAGE_SURFACE:
                rgb = np.clip(
                    rgb.astype("f4") * 255 / np.maximum(np.asarray(alpha)[:, :, None], 1), 0, 255
                ).astype("u1")
            stage = {}
            if alpha is not None:
                stage["opacityMap"] = write_texture(out, slot + "_alpha", alpha, opacity=True)
            if (v[:, 5] > 0).any():
                stage.update(baseColorDetailMap=detail, detailMapUseUV=1, detailScale=[1, 1])
            colour = write_texture(out, slot, Image.fromarray(rgb))
            material(slot, colour, "CONCRETE", **stage)
            if alpha is not None:
                materials[key].update(alphaTest=True, alphaRef=90, doubleSided=True)
        if mode == STREET_LAMP_SURFACE:
            glass = (v.reshape(-1, 3, 7)[:, :, 4] > LENS_UV_MIN).all(axis=1)
            lens = v.reshape(-1, 3, 7)[glass].reshape(-1, 7)
            lamps.append(((lens[:, :3].min(0) + lens[:, :3].max(0)) * 0.5).tolist())
            bulb = material(
                "lamp_glass",
                materials[key]["Stages"][0]["baseColorMap"],
                emissiveFactor=[1, 1, 1],
                emissiveIntensityNits=900,
                instanceEmissive=True,
            )
            fixture = shapes[f"lantern_{len(lamps)}"]
            fixture[key].append(v.reshape(-1, 3, 7)[~glass].reshape(-1, 7))
            fixture[bulb].append(lens)
        elif label in ("footway", "kerb"):
            ground.append(v)
            shapes["grounds"][key].append(v)
        elif label == "roadside_hedge" or mode == yard.FOLIAGE_SURFACE:
            shapes["foliage"][key].append(v)
        elif label.endswith("_bark") or label in ("litter_bin", "workshop_props"):
            shapes[label][key].append(v)
        else:
            shapes["buildings"][key].append(v)
    shapes["grounds"][outside].append(apron(ground, bounds))
    put("art/forecourt/main.materials.json", json.dumps(materials, indent=2))
    objects = []

    def obj(name, kind, **fields):
        return dict(
            name=name,
            **{"class": kind},
            persistentId=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{LEVEL}/{name}")),
            **fields,
        )

    for shape, parts in shapes.items():
        put(f"art/forecourt/{shape}.dae", collada(shape, parts))
        collision = "None" if shape in ("foliage", "workshop_props") else "Visible Mesh Final"
        fields = {}
        if shape.startswith("lantern_"):
            fields.update(nightEmissive="1", nightEmissiveColor="1 0.78 0.53", useInstanceRenderData=True)
        objects.append(
            obj(
                "Forecourt_" + shape,
                "TSStatic",
                shapeName=f"/{ART}/{shape}.dae",
                collisionType=collision,
                **fields,
            )
        )
    objects.append(
        obj(
            "Meadow",
            "GroundPlane",
            position=[0, 0, FLOOR],
            material=outside,
            squareSize=32,
            scaleU=1.4,
            scaleV=1.4,
        )
    )
    # 2026-12-09: core/environment.lua::refreshnightLightsObjects registers
    # nightLight on LightBase and nightEmissive on TSStatic independently.
    for i, (x, y, z) in enumerate(lamps, 1):
        objects.append(
            obj(
                f"Forecourt_light_{i}",
                "SpotLight",
                position=[x, y, z - 0.09],
                isEnabled=False,
                nightLight="1",
                color=[1, 0.78, 0.53, 1],
                intensity=2600,
                range=STREET_RANGE,
                innerAngle=70,
                outerAngle=152,
                castShadows=True,
                rotationMatrix=[1, 0, 0, 0, 0, -1, 0, 1, 0],
            )
        )
    objects.extend(
        [
            obj(
                "theLevelInfo",
                "LevelInfo",
                visibleDistance=1800,
                fogDensity=0.00055,
                fogAtmosphereHeight=180,
                globalEnviromentMap="BNG_Sky_01_cubemap",
                gravity=-9.81,
            ),
            obj(
                "sunsky",
                "ScatterSky",
                skyBrightness=40,
                flareType="BNG_Sunflare_3",
                enableFogFallBack=False,
                moonMat="Moon_Mat",
                useNightCubemap=True,
                nightCubemap="nightCubemap",
                moonAngularSize=0.67,
                **{
                    field: f"art/sky_gradients/default/gradient_{file}.png"
                    for field, file in (
                        ("ambientScaleGradientFile", "ambient"),
                        ("sunScaleGradientFile", "sunscale"),
                        ("fogScaleGradientFile", "fog"),
                        ("colorizeGradientFile", "colorize"),
                        ("nightGradientFile", "ambient"),
                        ("nightFogGradientFile", "fog"),
                    )
                },
            ),
            obj("tod", "TimeOfDay", time=0.12, startTime=0.12, play=False, axisTilt=20),
            obj(
                "ForecourtClouds",
                "CloudLayer",
                texture="art/skies/clouds/clouds_normal_displacement.png",
                coverage=0.6,
                windSpeed=0.35,
            ),
            obj("PlayerDropPoints", "SimGroup"),
        ]
    )

    def rows(path, entries):
        put(path, "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in entries))

    rows("main/items.level.json", [obj("MissionGroup", "SimGroup")])
    rows("main/MissionGroup/items.level.json", [dict(item, __parent="MissionGroup") for item in objects])
    spawn = obj(
        "spawn_forecourt",
        "SpawnSphere",
        position=[0, -8, round(float(heights[8]) + 0.35, 3)],
        dataBlock="SpawnSphereMarker",
        radius=2,
        rotationMatrix=[0, -1, 0, 1, 0, 0, 0, 0, 1],
        __parent="PlayerDropPoints",
    )
    rows("main/MissionGroup/PlayerDropPoints/items.level.json", [spawn])
    put(
        "info.json",
        json.dumps(
            {
                "title": TITLE,
                "description": "A small British workshop yard and its adjoining street.",
                "size": [50, 50],
                "biome": "British industrial estate",
                "roads": "Paved forecourt and street",
                "authors": "BeamXP / Telestang; Perryngton location by Xertyk",
                "previews": ["preview.jpg"],
                "defaultSpawnPointName": spawn["name"],
                "spawnPoints": [
                    {
                        "objectname": spawn["name"],
                        "translationId": "Workshop forecourt",
                        "previews": ["preview.jpg"],
                    }
                ],
                "supportsTraffic": False,
            },
            indent=2,
        ),
    )
    notes = (ROOT / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8").split("Perryngton dealership\n", 1)[1]
    put(
        "CREDITS.txt",
        "BeamXP Automotive Forecourt\nLocal map conversion of the BeamXP preview scene.\n"
        "The recorded Perryngton permission is for the BeamXP preview.\n\nOriginal scene credits\n" + notes,
    )


def build(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as out:
            write_level(out)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "dist/beamxp_forecourt.zip")
    build(parser.parse_args().output)
