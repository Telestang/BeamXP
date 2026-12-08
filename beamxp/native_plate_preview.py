"""2026-10-28: Pillow rendering of native plate backgrounds and text layouts.

This covers static plate templates and legacy bitmap-font designs. Game Lua
template logic is not executed by the preview.
"""

import io
import re

from PIL import Image, ImageColor, ImageDraw, ImageFont

from beamxp.core.sjson import decode

DEFAULT_DESIGN = "vehicles/common/licenseplates/default/licensePlate-default.sktemplate.json"
_GERMAN_LOGIC = "vehicles/common/licenseplates/driver_training/licensePlateGermany"
_FONTS = {
    "plate": ("default/platefont.json", "default/platefont_d.png"),
    "plateFE": ("driver_training/platefont_FE.json", "driver_training/platefont_FE_d.png"),
    "plateIT": ("italy/platefont_IT.json", "italy/platefont_IT_d.png"),
}


class MissingPlateFormat(ValueError):
    pass


class UnsupportedPlateLogic(ValueError):
    pass


def _hash(text):
    value = 5381
    for byte in text.encode("utf-8"):
        value = (value * 33 + byte) % 2147483647
    return value


def _generated(spec, seed):
    # 2026-10-28: skiaTemplate.lua/seededRandom and generateVarText.
    count = 0

    def choose(values):
        nonlocal count
        count += 1
        return values[_hash(f"{seed}:{count}") % len(values)] if values else ""

    if spec.get("preset"):
        values = spec["preset"]
        return values[_hash(seed) % len(values)]
    pattern = spec.get("default", "")
    if isinstance(pattern, list):
        pattern = choose(pattern)
    return re.sub(r"\{(\w+)\}", lambda m: choose(spec.get("charsets", {}).get(m[1], "")), str(pattern))


def _number(value, default=0):
    if isinstance(value, list):
        value = value[0] if value else default
    return float(value) if value is not None else float(default)


class _Assets:
    def __init__(self, archive, check):
        self.archive, self.check = archive, check

    def path(self, name):
        from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets
        self.check()
        if hasattr(self.archive, "asset_path"):
            return self.archive.asset_path(name)
        member = self.archive.member_by_lower.get(str(name).lstrip("/").lower())
        if member is None:
            member = assets.resolve_archive_texture_member(self.archive, str(name), DEFAULT_DESIGN)
        if member is None:
            raise FileNotFoundError(name)
        return assets.extract_archive_member(self.archive, member)

    def json(self, name):
        try:
            return decode(self.path(name).read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return None

    def image(self, name):
        from beamxp.core.texture_image import open_texture_image
        with open_texture_image(self.path(name)) as image:
            return image.convert("RGBA")


def _legacy(design, assets):
    src = design.get("data", design)
    formats = src.get("format", {"30-15": src})
    result = {"format": {}, "vars": {}}
    gen = src.get("gen", {})
    if gen.get("pattern"):
        patterns = gen["pattern"]
        convert = lambda p: re.sub(r"%(\w)", lambda m: "{" + ("c" if m[1] == "l" else m[1]) + "}", p)
        result["vars"]["plate"] = {"default": [convert(p) for p in patterns] if isinstance(patterns, list) else convert(patterns),
                                    "charsets": {"d": "0123456789", "D": "123456789", "c": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                                                 **gen.get("patternData", {})}}
    for key, fmt in formats.items():
        diffuse, text = fmt.get("diffuse", {}), fmt.get("text", {})
        size = fmt.get("size", [512, 256])
        layout = fmt.get("characterLayout")
        metrics = assets.json(layout) if layout and layout.endswith(".json") else {}
        common = (metrics or {}).get("common", {})
        line_height, base = _number(common.get("lineHeight"), 80), _number(common.get("base"), 80)
        font = layout or "plate"
        scale = _number(text.get("scale"), 1)
        children = []

        def node(label, value, x, y, scale, spacing=0, offset=0, *, children=children, font=font,
                 diffuse=diffuse, line_height=line_height, text=text, fmt=fmt, size=size, base=base):
            children.append({"text": value, "name": label, "font": font, "fontAtlas": diffuse.get("spriteImg"),
                             "fontSize": round(line_height * scale), "color": text.get("color", "black"),
                             "letterSpacing": spacing, "atlasYOffset": offset, "fit": "shrink", "anchorX": x,
                             "anchorBias": fmt.get("bias", text.get("bias", text.get("anchorBias", .5))),
                             "style": {"position": "absolute", "left": 0, "right": 0,
                                       "top": round(y * size[1] - 1.5 * line_height + base),
                                       "height": round(line_height * scale)}})

        converted = {"size": size, "background": diffuse.get("backgroundImg") or diffuse.get("fillStyle", "white"),
                     "limit": text.get("limit", 0), "limit2": text.get("limit2", 0), "root": {"children": children}}
        if text.get("lines"):
            converted["segments"] = [line.get("limit", [0, 0]) for line in text["lines"]]
            for i, line in enumerate(text["lines"], 1):
                pos = line.get("pos", [.5, .5, 1])
                node(f"seg{i}", "{seg" + str(i) + "}", *pos, _number(line.get("xAdv")) + 2, _number(line.get("yMain")))
        elif text.get("limit2"):
            node("line1", "{line1}", _number(text.get("x"), .5), _number(text.get("y"), .5), scale)
            node("line2", "{line2}", _number(text.get("x2", text.get("x")), .5), _number(text.get("y2"), .5), scale)
        elif "y" in text:
            node("plate", "{plate}", _number(text.get("x"), .5), _number(text.get("y"), .5), scale)
        else:
            children.append({"text": "{plate}", "font": font, "fontAtlas": diffuse.get("spriteImg"),
                             "fontSize": round(line_height * scale), "color": text.get("color", "black"),
                             "style": {"width": "94%"}, "fit": "shrink"})
        result["format"][key] = converted
    return result


def _design(path, assets):
    # 2026-10-28: licensePlateDesign.lua/loadDesign prefers sktemplate and
    # merges only missing formats from its legacy sibling.
    path = path or DEFAULT_DESIGN
    sk = path if path.endswith(".sktemplate.json") else path.removesuffix(".json") + ".sktemplate.json"
    modern, legacy = assets.json(sk), assets.json(sk.replace(".sktemplate.json", ".json"))
    if legacy:
        legacy = legacy if legacy.get("version", 0) >= 3 else _legacy(legacy, assets)
    if modern:
        return {**modern, "format": {**(legacy or {}).get("format", {}), **modern.get("format", {})}}
    return legacy


def _text_image(node, text, assets):
    font_name = node.get("font", "plate")
    size, spacing = max(1, round(node.get("fontSize", 80))), float(node.get("letterSpacing", 0))
    color = ImageColor.getcolor(node.get("color", "black"), "RGBA")
    if font_name in _FONTS:
        layout, atlas = ("vehicles/common/licenseplates/" + p for p in _FONTS[font_name])
    else:
        layout, atlas = font_name, node.get("fontAtlas")
    if layout.endswith((".ttf", ".otf")):
        font = ImageFont.truetype(io.BytesIO(assets.path(layout).read_bytes()), size)
        advances = [font.getlength(ch) + spacing for ch in text]
        image = Image.new("RGBA", (max(1, round(sum(advances))), max(size * 2, 1)))
        draw, x = ImageDraw.Draw(image), 0
        for ch, advance in zip(text, advances):
            draw.text((x, 0), ch, font=font, fill=color)
            x += advance
        return image
    data = assets.json(layout)
    if not data:
        raise ValueError(f"Unsupported plate font: {font_name}")
    if not atlas:
        atlas = layout.rsplit("/", 1)[0] + "/" + data["pages"][0]["file"]
    sprite = assets.image(atlas)
    chars = data.get("chars", {})
    chars = chars.get("char", []) if isinstance(chars, dict) else chars
    glyphs = {int(g["id"]): g for g in chars}
    height = _number(data.get("common", {}).get("lineHeight"), 80)
    scale = size / height
    advances = [(_number(glyphs.get(ord(ch), {}).get("xadvance"), height / 2) * scale + spacing) for ch in text]
    image = Image.new("RGBA", (max(1, round(sum(advances) + size)), max(1, size * 2)))
    x = 0.
    for ch, advance in zip(text, advances):
        glyph = glyphs.get(ord(ch))
        if glyph and int(glyph.get("width", 0)) > 0 and int(glyph.get("height", 0)) > 0:
            gx, gy, w, h = (int(glyph[k]) for k in ("x", "y", "width", "height"))
            crop = sprite.crop((gx, gy, gx + w, gy + h)).resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
            ink = Image.new("RGBA", crop.size, color)
            ink.putalpha(crop.getchannel("A"))
            image.alpha_composite(ink, (round(x + _number(glyph.get("xoffset")) * scale),
                                       round((_number(glyph.get("yoffset")) + node.get("atlasYOffset", 0)) * scale)))
        x += advance
    return image.crop((0, 0, max(1, round(sum(advances))), size))


def _render(design, fmt, text, assets):
    block = design["format"][fmt]
    size = tuple(int(v) for v in block.get("size", [512, 256]))
    background = block.get("background", "white")
    try:
        image = Image.new("RGBA", size, ImageColor.getcolor(background, "RGBA"))
    except ValueError:
        image = assets.image(background).resize(size, Image.Resampling.LANCZOS)
    text = text[:int(design.get("vars", {}).get("plate", {}).get("maxLength", 32))]
    limit, limit2 = int(block.get("limit", 0)), int(block.get("limit2", 0))
    variables = {"plate": text, "line1": text[:limit] if limit else text,
                 "line2": text[limit:limit + limit2] if limit2 else text[limit:] if limit else ""}
    variables.update({f"seg{i}": text[int(start):int(end)] for i, (start, end) in enumerate(block.get("segments", ()), 1)})
    variables.update({key: _generated(spec, text + ":" + key) for key, spec in design.get("vars", {}).items() if key != "plate"})

    def length(value, available):
        return float(value[:-1]) * available / 100 if isinstance(value, str) and value.endswith("%") else float(value)

    def draw(node, box, root=False):
        if design.get("logic") == _GERMAN_LOGIC and node.get("name") in ("plateRow", "line1Row"):
            # 2026-12-08: licensePlateGermany.lua::resolve splits the first row
            # at '*' for the inspection sticker. The static registration uses
            # the template's FE glyphs and leaves a space at that position.
            prefix = next((child for child in node.get("children", ()) if child.get("name") == "prefix"), None)
            if prefix is None:
                raise UnsupportedPlateLogic("German plate template has no prefix text")
            variables["registration"] = variables["line1"].replace("*", " ", 1)
            node = {**prefix, "text": "{registration}", "style": node.get("style", {}), "fit": "shrink"}
        x, y, w, h = box
        style = node.get("style", {})
        if not root:
            nw = length(style.get("width", w - float(style.get("left", 0)) - float(style.get("right", 0))), w)
            nh = length(style.get("height", node.get("fontSize", h)), h)
            x += length(style.get("left", (w - nw) / 2), w)
            y += length(style.get("top", (h - nh) / 2), h)
            w, h = nw, nh
        if "text" in node:
            value = re.sub(r"\{(\w+)\}", lambda match: str(variables.get(match[1], "")), node["text"])
            ink = _text_image(node, value, assets)
            if ink.width > w and node.get("fit") == "shrink":
                ink = ink.resize((max(1, round(w)), max(1, round(ink.height * w / ink.width))), Image.Resampling.LANCZOS)
            left = x + w * float(node.get("anchorX", .5)) - ink.width * float(node.get("anchorBias", .5))
            image.alpha_composite(ink, (round(left), round(y + (h - ink.height) / 2)))
        elif node.get("color"):
            ImageDraw.Draw(image).rectangle((x, y, x + w, y + h), fill=node["color"])
        pad = [float(style.get("padding" + side, style.get("padding", 0))) for side in ("Left", "Top", "Right", "Bottom")]
        for child in node.get("children", ()):
            draw(child, (x, y, w, h) if child.get("style", {}).get("position") == "absolute" else
                 (x + pad[0], y + pad[1], w - pad[0] - pad[2], h - pad[1] - pad[3]))

    draw(block["root"], (0, 0, *size), True)
    return image


def native_plate_image(definition, fmt, archive, check, *, render=True):
    stamps = [(str(path), path.stat().st_size, path.stat().st_mtime_ns) for path in archive.archive_paths]
    identity = ("native-2", fmt, definition, stamps)
    if not render:
        return None, identity
    assets = _Assets(archive, check)
    design = _design(definition.get("design"), assets) or _design(DEFAULT_DESIGN, assets)
    if not design:
        raise FileNotFoundError(DEFAULT_DESIGN)
    spec = design.get("vars", {}).get("plate", {})
    text = definition.get("registration") or _generated(spec, definition.get("seed", "BeamXP")) or "BEAMNG"
    if fmt not in design.get("format", {}) and definition.get("design"):
        design = _design(DEFAULT_DESIGN, assets)
    if not design or fmt not in design.get("format", {}):
        raise MissingPlateFormat(f"No plate design for format {fmt}")
    if design.get("logic") and design["logic"] != _GERMAN_LOGIC:
        raise UnsupportedPlateLogic(f"Unsupported plate template logic: {design['logic']}")
    return _render(design, fmt, text, assets), identity
