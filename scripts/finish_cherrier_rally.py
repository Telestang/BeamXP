"""Finish the converted Cherrier rally configs after bundling.

Pass --stock vivace.zip and --input/--output for the Vivace standalone,
Tograc standalone or combined pack to fit the rally liveries, paint and dealer plates.
"""

import argparse
import io
import json
import math
import shutil
import sys
import tempfile
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beamxp.core import sjson
from beamxp.plates import generator
from beamxp.plates.bundled_fonts import UK_FONT_FILE
from mesh_segmentation_transform.mirror_texture_for_rhd import write_dds
from scripts.bundle_cherrier_rhd import PLATE, png_bytes

ROOT = "vehicles/vivace/"
CONFIGS = {
    "asphalt_SQ_rhd": "scotland",
    "gravel_SQ_rhd": "scotland",
    "tograc_amrally_DCT_rhd": "wales",
}
SKINS = {"scotland": "rally", "wales": "rally_b"}
PAINT = {"scotland": "Scottish NGRC1 Rally", "wales": "Welsh Amateur Rally"}
ARTWORK = Path(__file__).with_name("artwork")
PALETTES = {
    "asphalt_SQ_rhd": ("Saltire Blue", (("Rally Cobalt", "1558AB"), ("Midnight Blue", "13294C"), ("Ice Blue", "B8E5FA"))),
    "gravel_SQ_rhd": ("Heather Purple", (("Highland Violet", "7541AA"), ("Dark Damson", "392449"), ("Heather Lilac", "D6B5EE"))),
    "tograc_amrally_DCT_rhd": ("Welsh Green", (("Dragon Green", "116448"), ("Flag White", "FAFAF8"), ("Warm Ivory", "FFF0CB"))),
}
# 2026-11-27: The decals follow the UV1 layout of these stock colour and paint maps.
MAPS = {
    "scotland": (
        ("rally_b.color.dds", "51c163115dff143c37f396f4aa45f8fadec3b05b8ac2ad1aa0aaa45cc3b038b1"),
        ("rally_color_uv1.color.dds", "71df913fa77179edf4e173dcf3cc6d11b41a882b028b8a4ecbf0bac00994e665"),
        ("rally_m.data.DDS", "707e93912f3deeffa720e69150cc6e1d747ebfef2369383bbb8088f85ec181fa"),
    ),
    "wales": (
        ("rally_b_uv1.color.dds", "ad54cbadb5f15ae16869a771f2f984a9cf80451c441dce41c190e4a0df9f628a"),
        ("rally_b_color_uv1.color.dds", "6807e5be497bc0d323084cff06c21d320faac3d91e15ffd0baf17d193d1d1625"),
        ("rally_b_m.data.DDS", "9644668dc2e2dc91768ba866cdaa7e7b2cfad16c332620fc4f4fb1dd935dd2e6"),
    ),
}
INK = (0, 0, 0, 0)
BODY = (255, 0, 0, 255)
STRIPE = (0, 255, 0, 255)
SPONSOR = (0, 0, 255, 255)
WHITE = (255, 255, 255)
DARK = (47, 50, 55)


def encoded(value):
    return json.dumps(value, indent=2, ensure_ascii=False).encode()


def lettering(message, font, *, face=WHITE, outline=None):
    face_font = ImageFont.truetype(font, 110)
    stroke = 5 if outline is not None else 0
    left, top, right, bottom = face_font.getbbox(message, stroke_width=stroke)
    im = Image.new("RGBA", (right - left + 4, bottom - top + 4))
    ImageDraw.Draw(im).text((2 - left, 2 - top), message, font=face_font,
                            fill=face, stroke_width=stroke, stroke_fill=outline)
    return im


class Decals:
    """Author new colour, paint-mask and finish decals in stock UV1 coordinates."""

    def __init__(self, stock_palette):
        self.stock_palette = stock_palette
        self.colour = Image.new("RGB", stock_palette.size, "white")
        self.paint = Image.new("RGBA", stock_palette.size, BODY)
        self.opacity = Image.new("L", stock_palette.size)
        self.metal = Image.new("L", stock_palette.size, 255)

    def clear(self, box, paint):
        # 2026-11-27: The Vivace signatures cross the paint stripes. Stock stores
        # their underlying paint channels even where the old ink suppresses their alpha.
        if paint == "underlying":
            tile = self.stock_palette.crop(box)
            tile.putalpha(255)
        else:
            tile = paint
        self.paint.paste(tile, box)
        self.opacity.paste(255, box)
        self.metal.paste(255, box)

    def stamp(self, image, center, across, down, *, paint=INK, metallic=0):
        # Map the decal's own reading direction onto the authored UV axes.
        basis = np.column_stack((across, down))
        origin = np.asarray(center) - basis.sum(axis=1) / 2
        corners = [origin, origin + across, origin + down, origin + across + down]
        low = np.floor(np.min(corners, axis=0)).astype(int)
        high = np.ceil(np.max(corners, axis=0)).astype(int)
        mapping = np.diag(image.size) @ np.linalg.inv(basis)
        coeffs = np.column_stack((mapping, mapping @ (low - origin))).ravel()
        tile = image.transform(tuple(high - low), Image.Transform.AFFINE,
                               coeffs, Image.Resampling.BICUBIC)
        coverage = tile.getchannel("A")
        xy = tuple(low)
        box = (*low, *high)
        self.colour.paste(tile.convert("RGB"), xy, coverage)
        self.paint.paste(paint, box, coverage)
        self.metal.paste(metallic, box, coverage)
        self.opacity.paste(255, box, coverage)

    def angled(self, image, center, size, degrees, **kwargs):
        angle = math.radians(degrees)
        c, s = math.cos(angle), math.sin(angle)
        w, h = size
        self.stamp(image, center, (c*w, s*w), (-s*h, c*h), **kwargs)

    def maps(self, prefix, sources):
        # 2026-11-27: Use the stock skin's existing paint layer. Sparse DDS encoding
        # preserves the source compression and authored mips everywhere outside the decals.
        output = {}
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            for (name, decal, codec), source in zip((
                ("ink.color.dds", self.colour, "bc7_srgb"),
                ("paint.color.dds", self.paint, "bc7_srgb"),
                ("metal.data.dds", self.metal, "bc4"),
            ), sources, strict=True):
                original = work / ("stock-" + name)
                original.write_bytes(source)
                with Image.open(original) as stock:
                    base = stock.convert(decal.mode)
                size = base.size
                if size != decal.size:
                    base = base.resize(decal.size, Image.Resampling.NEAREST)
                base.paste(decal, (0, 0), self.opacity)
                ready = base.resize(size, Image.Resampling.BOX).convert("RGBA")
                mask = self.opacity.resize(size, Image.Resampling.BOX)
                dest = work / name
                write_dds(dest, np.asarray(ready), codec=codec, source=original,
                          changed=np.asarray(mask) > 0)
                output[prefix + name] = dest.read_bytes()
        return output


def scottish_decals(layer):
    # 2026-11-27: Upper UV island is vivace_door_FR. Its number board is inverted.
    for name, center, across, down in (
        ("H. Aggis", (1908, 393), (-320, -32), (-10, -48)),
        ("C. Ranachan", (1908, 1649), (320, -32), (-10, 48)),
    ):
        layer.stamp(Image.new("RGBA", (32, 16), DARK), center, across, down)
        text = lettering(name.upper(), "ariali.ttf")
        layer.stamp(text, center, np.asarray(across)*.91, np.asarray(down)*.62)
    for name, box, center, degrees in (
        ("H. Aggis", (1353, 386, 1540, 484), (1446, 434), -169),
        ("C. Ranachan", (1306, 1549, 1557, 1662), (1431, 1605), -11),
    ):
        layer.clear(box, "underlying")
        layer.angled(lettering(name, "BRUSHSCI.TTF", outline=(45, 47, 51)),
                     center, (box[2]-box[0]-18, 56), degrees)
    with Image.open(ARTWORK / "scotland.png") as saltire:
        for y in (857, 1186):
            layer.clear((3295, y-39, 3364, y+39), BODY)
            layer.angled(saltire, (3329, y), (65, 42), -90)


def welsh_decals(layer):
    # Public-domain flag from https://commons.wikimedia.org/wiki/File:Flag_of_Wales.svg
    with Image.open(ARTWORK / "wales.png") as flag_image:
        flag = flag_image.convert("RGBA")
    for name, box, flag_center, name_center, angle in (
        ("R. Arebit", (1929, 407, 2165, 462), (2134, 440), (2029, 430), -176),
        ("G. Lamorgan", (1917, 1594, 2150, 1647), (1950, 1624), (2060, 1617), -4),
    ):
        layer.clear(box, STRIPE)
        layer.angled(flag, flag_center, (42, 26), angle)
        layer.angled(lettering(name, "ROCKBI.TTF", outline=(58, 33, 37)),
                     name_center, (151 if name == "R. Arebit" else 164, 25), angle)

    # Paint the sponsor with the third selectable vehicle colour, as on the donor.
    for box, center, degrees in (
        ((2163, 249, 2506, 390), (2335, 320), -169),
        ((2167, 1657, 2511, 1798), (2339, 1728), -11),
    ):
        # Only the blue sponsor ink interrupts the red field under this wordmark.
        paint = np.array(layer.stock_palette.crop(box))
        paint[paint[:, :, 2] > paint[:, :, 1]] = BODY
        paint[:, :, 3] = 255
        layer.clear(box, Image.fromarray(paint))
        sponsor(layer, center, (314, 91), degrees)

    rear = (3272, 815, 3359, 1323)
    layer.clear(rear, BODY)
    sponsor(layer, (3298, 1255), (126, 33), -100)
    layer.angled(lettering("…Rhowch y slogan Cymraeg yma", "FORTE.TTF"),
                 (3332, 1038), (413, 28), -90, paint=SPONSOR, metallic=255)

    header = welsh_number_board_header()
    for center, across, down in (
        ((1753, 334), (-190, 0), (0, -18)),
        ((1752, 1718), (190, 0), (0, 18)),
        ((1069, 896), (-22, 109), (-10, -2)),
    ):
        layer.stamp(Image.new("RGBA", (16, 8), WHITE), center, across, down)
        layer.stamp(header, center, across, down)


def sponsor(layer, center, size, degrees):
    emblem = Image.new("RGBA", (640, 184))
    draw = ImageDraw.Draw(emblem)
    draw.polygon([(49, 26), (215, 20), (210, 29), (70, 33)], fill=WHITE)
    draw.polygon([(422, 20), (590, 13), (569, 23), (417, 29)], fill=WHITE)
    small = lettering("G A R E J", "AGENCYB.TTF").resize((170, 31), Image.Resampling.LANCZOS)
    emblem.alpha_composite(small, (230, 5))
    title = lettering("Bara Brith", "MAGNETOB.TTF").resize((614, 107), Image.Resampling.LANCZOS)
    emblem.alpha_composite(title, (8, 38))
    draw.polygon([(67, 166), (193, 148), (374, 143), (584, 144),
                  (607, 137), (582, 155), (371, 154), (189, 159)], fill=WHITE)

    shadow = Image.new("RGBA", emblem.size, (50, 24, 29))
    offset = Image.new("L", emblem.size)
    offset.paste(emblem.getchannel("A").filter(ImageFilter.MaxFilter(9)), (4, 5))
    shadow.putalpha(offset)
    layer.angled(shadow, center, size, degrees)
    layer.angled(emblem, center, size, degrees, paint=SPONSOR, metallic=255)


def welsh_number_board_header():
    strip = Image.new("RGBA", (600, 58), WHITE)
    draw = ImageDraw.Draw(strip)
    for x, colour in ((6, "#20634c"), (25, "#a72a36")):
        draw.polygon([(x+11, 6), (x+26, 6), (x+14, 51), (x, 51)], fill=colour)
    championship = lettering("Pencampwriaeth", "ROCKBI.TTF", face=(36, 36, 36))
    strip.alpha_composite(championship.resize((276, 43), Image.Resampling.LANCZOS), (60, 8))
    draw.polygon([(360, 2), (599, 2), (587, 56), (345, 56)], fill="#194b3c")
    event = lettering("RALI CYMRU", "AGENCYB.TTF")
    strip.alpha_composite(event.resize((215, 42), Image.Resampling.LANCZOS), (364, 7))
    return strip


def livery_files(stock, country):
    maps = []
    for base, expected in MAPS[country]:
        name = ROOT + "vivace_skin_" + base
        data = stock.read(name)
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Stock livery has changed. Review UV positions in {name}.")
        maps.append(data)
    with Image.open(io.BytesIO(maps[1])) as image:
        layer = Decals(image.convert("RGBA"))
    (scottish_decals if country == "scotland" else welsh_decals)(layer)
    skin = "cherrier_rhd_rally_" + country
    prefix = ROOT + skin + "/"
    files = layer.maps(prefix, maps)
    materials = sjson.decode(stock.read(ROOT + "skin.materials.json").decode("utf-8-sig"))
    material = materials["vivace.skin." + SKINS[country]]
    material["mapTo"] = material["name"] = "vivace.skin." + skin
    surface = material["Stages"][1]
    surface.update(baseColorMap="/" + prefix + "ink.color.png",
                   colorPaletteMap="/" + prefix + "paint.color.png",
                   metallicMap="/" + prefix + "metal.data.png")
    files[prefix + skin + ".materials.json"] = encoded({material["name"]: material})
    part = sjson.decode(stock.read(ROOT + "vivace_skins.jbeam").decode("utf-8-sig"))["vivace_skin_" + SKINS[country]]
    part["globalSkin"] = skin
    part["information"].update(name=PAINT[country] + " Livery (Colorable)", authors="BeamNG, Telestang")
    files[ROOT + skin + ".jbeam"] = encoded({skin: part})
    return files


def update_tree(node, old, skin):
    if not isinstance(node, dict):
        return False
    found = False
    for key in ("chosenPartName", "partName"):
        if node.get(key) in (old, skin):
            node[key] = skin
            found = True
    if isinstance(node.get("partPath"), str):
        node["partPath"] = "/".join(skin if s == old else s for s in node["partPath"].split("/"))
    for child in node.get("children", {}).values():
        found = update_tree(child, old, skin) or found
    return found


def dealer_part_id(country):
    return "cherrier_rhd_plateset_" + country


def regional_plate_files(archive, country):
    part = json.loads(archive.read("vehicles/common/cherrier_rhd_licenseplate.jbeam"))[PLATE]
    original = part["licenseplate_path"]
    directory = original.rsplit("/", 2)[0] + "/dealer_" + country + "/"
    legacy = json.loads(archive.read(original))
    native = json.loads(archive.read(original.replace(".json", ".sktemplate.json")))
    name = f"BeamXP Dealer ({country.title()})"
    part["information"]["name"] = legacy["name"] = native["name"] = name
    part["licenseplate_path"] = directory + "licensePlate.json"
    code = {"scotland": "SCO", "wales": "CYM"}[country]
    font = generator.resolve_font_path({"source": "library", "name": UK_FONT_FILE})
    outputs = {}
    for fmt, layout in legacy["data"]["format"].items():
        base = layout["diffuse"]["backgroundImg"]
        target = directory + base.rsplit("/", 1)[1]
        if native["format"][fmt]["background"] != base:
            raise ValueError(f"Dealer templates disagree on the {fmt} background")
        with Image.open(io.BytesIO(archive.read(base))) as source:
            plate = source.convert("RGBA")
        band = generator._render_side_band({
            "sideBand": generator.BAND_CUSTOM, "bandColor": "#" + bytes(plate.getpixel((0, 0))[:3]).hex(),
            "bandImage": str(ARTWORK / (country + ".png")), "bandCode": code,
        }, plate.size, font, layout["diffuse"]["fillStyle"])
        plate.paste(band, (0, 0))
        outputs[target] = png_bytes(plate)
        layout["diffuse"]["backgroundImg"] = native["format"][fmt]["background"] = target
    outputs[part["licenseplate_path"]] = encoded(legacy)
    outputs[directory + "licensePlate.sktemplate.json"] = encoded(native)
    part_id = dealer_part_id(country)
    outputs[f"vehicles/common/{part_id}.jbeam"] = encoded({part_id: part})
    return outputs


def multi_paint_setup(config):
    title, colours = PALETTES[config]
    setup = {"name": title}
    for index, (name, rgb) in enumerate(colours, 1):
        setup[f"paint{index}"] = {
            "name": "Cherrier RHD " + name, "class": "hidden",
            "baseColor": [round(channel / 255, 6) for channel in bytes.fromhex(rgb)] + [1],
            "metallic": 0.08 if index == 3 else 0.22, "roughness": 0.4,
            "clearcoat": 0.85, "clearcoatRoughness": 0.12,
        }
    return setup


def fit_part(document, slot_name, old, new, config):
    found = update_tree(document.get("partsTree"), old, new)
    values = document.get("parts", {})
    for slot, value in values.items():
        if slot.strip("/").split("/")[-1] == slot_name:
            if value not in (new, old):
                raise ValueError(f"Unexpected {slot_name} on {config}: {value}")
            values[slot] = new
            found = True
    if not found:
        raise ValueError(f"No matching {slot_name} on {config}")


def changes(archive, stock):
    updates = {}
    regions = set()
    for config, country in CONFIGS.items():
        path = ROOT + config + ".pc"
        if path not in archive.namelist():
            continue
        old = "vivace_skin_" + SKINS[country]
        skin = "cherrier_rhd_rally_" + country
        document = sjson.decode(archive.read(path).decode("utf-8-sig"))
        fit_part(document, "paint_design", old, skin, config)
        fit_part(document, "licenseplate_design_2_1", PLATE, dealer_part_id(country), config)
        updates[path] = encoded(document)
        info_path = ROOT + "info_" + config + ".json"
        info = sjson.decode(archive.read(info_path).decode("utf-8-sig"))
        info["defaultMultiPaintSetup"] = multi_paint_setup(config)
        updates[info_path] = encoded(info)
        thumbnail = ARTWORK / (config + ".jpg")
        if thumbnail.is_file():
            updates[ROOT + thumbnail.name] = thumbnail.read_bytes()
        regions.add(country)
    if not regions:
        raise ValueError("No converted Vivace or Tograc rally config found")
    for country in sorted(regions):
        updates.update(regional_plate_files(archive, country))
        updates.update(livery_files(stock, country))
    return updates


def finish(source, destination, stock_path):
    if destination.resolve() == stock_path.resolve():
        raise ValueError("Choose a mod ZIP as the destination. The stock vehicle is an input.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        staged = Path(stage) / destination.name
        with ZipFile(stock_path) as stock, ZipFile(source) as original:
            updates = changes(original, stock)
            with ZipFile(staged, "w", compression=ZIP_DEFLATED, compresslevel=4) as output:
                output.comment = original.comment
                for info in original.infolist():
                    if info.filename in updates:
                        continue
                    with original.open(info) as src, output.open(info, "w") as dst:
                        shutil.copyfileobj(src, dst)
                for name, payload in updates.items():
                    output.writestr(name, payload)
        with ZipFile(staged) as check:
            if len(check.namelist()) != len(set(check.namelist())) or check.testzip():
                raise ValueError(f"Invalid finished ZIP: {staged}")
        staged.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", type=Path, required=True, help="Stock vivace.zip")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    finish(args.input, args.output, args.stock)
