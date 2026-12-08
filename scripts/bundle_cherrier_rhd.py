"""Package the four Cherrier conversions using the finished Ardente and Percheron ZIPs
and the Vivace and Tograc BeamXP exports. Pass --standalone-dir to produce matching
standalones with the shared plate design and all assets each vehicle needs.
"""

import argparse
import copy
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from xml.etree import ElementTree as ET

from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beamxp import hand_drive_core as core
from beamxp.core import sjson
from beamxp.plates import generator
from beamxp.plates.wordmark import wordmark_layout

PLATE = "cherrier_rhd_plateset_uk_modern"
PLATE_NAME = "BeamXP Dealer"
PLATE_ROOT = "vehicles/common/licenseplates/cherrier_rhd"
DAE = "{http://www.collada.org/2005/11/COLLADASchema}"
ET.register_namespace("", DAE[1:-1])
BRANCH = re.compile(r"beamxp_[0-9a-f]+_rhd_[0-9a-f]+")
TEXT = {".json", ".jbeam", ".pc", ".html", ".lua", ".js"}
UK_SET = "_plateset_uk_modern_ardente"


def encoded(value):
    return json.dumps(value, ensure_ascii=False, indent=2).encode()


def rename_text(mapping):
    mapping = {a: b for a, b in mapping.items() if a and a != b}
    if not mapping:
        return lambda text: text
    pattern = re.compile(r"(?<![\w])(?:" + "|".join(map(re.escape, sorted(mapping, key=len, reverse=True))) + r")(?![\w])")
    return lambda text: pattern.sub(lambda hit: mapping[hit.group()], text)


def model_file(name, model):
    path = PurePosixPath(name)
    return str(path.with_name(model + "_" + path.name))


def digest(data):
    return hashlib.sha256(data).digest()


def png_bytes(image):
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def dealer_plate_art(archive, plate_directory):
    design = json.loads(archive.read(plate_directory + "/licensePlate.json"))
    formats = design.get("data", design).get("format", {})
    template = plate_directory + "/licensePlate.sktemplate.json"
    native = json.loads(archive.read(template))["format"] if template in archive.namelist() else {}
    art = {}
    for fmt, block in formats.items():
        path = block["diffuse"]["backgroundImg"]
        with Image.open(io.BytesIO(archive.read(path))) as original:
            plate = original.convert("RGBA")
        center = round(plate.width * block["text"]["x"])
        # 2026-11-26: Read beside the imprint so an already-branded UK Modern
        # input uses the same stroke position as an unbranded input.
        sample_top = plate.height * 3 // 4
        sample_x = plate.width // 3
        column = plate.crop((sample_x, sample_top, sample_x + 1, plate.height)).convert("RGB")
        paper = plate.getpixel((sample_x, plate.height - 1))
        stroke = ImageChops.difference(column, Image.new("RGB", column.size, paper[:3])).getbbox()
        rows = (sample_top + stroke[1], sample_top + stroke[3]) if stroke else None
        mark, position, gap = wordmark_layout(plate.size, center, rows)
        if gap:
            plate.paste(paper, gap)
        imprint = Image.new("RGBA", mark.size, paper)
        imprint.paste(block["text"]["color"], (0, 0), mark)
        plate.paste(imprint, position)
        art[path] = png_bytes(plate)

        # 2026-11-26: Both plate faces can share the same border maps. Rebuild
        # the relief from the interrupted stroke so its two ends catch the light.
        for channel in ("bump", "specular"):
            border_path = block.get(channel, {}).get("backgroundImg")
            if not gap or not border_path or border_path in art:
                continue
            with Image.open(io.BytesIO(archive.read(border_path))) as source:
                border = source.convert("RGBA")
            alpha = border.getchannel("A")
            alpha.paste(0, gap)
            border.putalpha(alpha)
            if channel == "bump":
                emboss = native.get(fmt, {}).get("emboss", 4.0)
                strength = generator._effective_emboss_strength({"embossStrength": emboss / 4.0})
                border = generator._normal_from_alpha(border, strength)
            art[border_path] = png_bytes(border)
    return art


class Source:
    def __init__(self, model, archive):
        self.model = model
        self.archive = archive
        self.names = set(archive.namelist())
        if len(self.names) != len(archive.namelist()):
            raise ValueError(f"Duplicate archive entries in {archive.filename}")
        self.paths = {}
        self.parts = {}
        self.meshes = {}
        self.materials = {}
        self.private = {}
        self.files = set()
        self.jbeams = {}
        self.definitions = {}
        self.plate_root = ""
        for name in sorted(self.names):
            if name.endswith(".jbeam"):
                bodies = core.build_part_body_index({name: self.read(name).decode("utf-8-sig")})
                self.jbeams[name] = bodies
                for part, (body, _) in bodies.items():
                    if part.endswith(UK_SET) and "licenseplate_path" in body:
                        path = sjson.decode("{" + body + "}")[part]["licenseplate_path"]
                        self.plate_directory = str(PurePosixPath(path).parent)
                        self.plate_root = str(PurePosixPath(self.plate_directory).parent)
                        self.parts[part] = PLATE
            if name.endswith("materials.json"):
                self.definitions[name] = sjson.decode(self.read(name).decode("utf-8-sig"))
        if not self.plate_root:
            raise ValueError(f"No UK Modern design in {archive.filename}")

    def read(self, name):
        return self.archive.read(name)

    def path(self, name):
        if name.startswith(self.plate_directory + "/"):
            return PLATE_ROOT + "/uk_modern" + name[len(self.plate_directory):]
        if name.startswith(self.plate_root + "/"):
            return PLATE_ROOT + name[len(self.plate_root):]
        return self.paths.get(name, name)

    def rewrite_paths(self, text):
        return self.path_edit(text)


def texture_paths(sources):
    known, paths = {}, {}
    for source in sources:
        for name in sorted(source.names):
            if not name.lower().endswith((".dds", ".png")) or name.startswith("mod_info/"):
                continue
            target = source.path(name)
            data = source.read(name)
            signature = digest(data)
            if name.endswith(".dds"):
                target = known.setdefault(signature, target)
            if target in paths and paths[target] != signature:
                target = model_file(target, source.model)
            source.paths[name] = target
            paths[target] = signature
        source.path_edit = rename_text({**source.paths, source.plate_directory: PLATE_ROOT + "/uk_modern", source.plate_root: PLATE_ROOT})


def material_names(sources):
    families = {}
    for source in sources:
        local = defaultdict(dict)
        for name, definitions in source.definitions.items():
            for key, value in definitions.items():
                base = key.split(".")[0]
                resolved = json.loads(source.rewrite_paths(json.dumps(value)))
                previous = local[base].setdefault(key, resolved)
                if previous != resolved:
                    raise ValueError(f"Conflicting materials inside {source.model}: {name} / {key}")
        for base, family in local.items():
            previous = families.setdefault(base, family)
            # 2026-11-26: Engine skin/glow variants extend the base name. Keep the
            # entire family together when any common skin actually differs.
            if any(previous[key] != family[key] for key in previous.keys() & family.keys()):
                replacement = source.model + "_" + base
                for key in family:
                    source.materials[key] = replacement + key[len(base):]
                source.materials[base] = replacement
            else:
                previous.update(family)


def mesh_signature(root, node, geometries):
    item = copy.deepcopy(node)
    for field in ("id", "name", "sid"):
        item.attrib.pop(field, None)
    parts = []
    for inst in item.iter(DAE + "instance_geometry"):
        g = geometries[inst.get("url")[1:]]
        inst.attrib.pop("name", None)
        inst.set("url", str(len(parts)))
        # 2026-11-26: XML IDs are local to this file. Normalize the geometry's
        # IDs and links together while retaining vertex, UV and normal data.
        ids = {e.get("id"): f"id_{i}" for i, e in enumerate(g.iter()) if e.get("id")}
        h = hashlib.sha256()
        for el in g.iter():
            attrs = {}
            for k, v in el.attrib.items():
                if k == "name" and el is g:
                    continue
                if k == "id":
                    v = ids[v]
                elif v.startswith("#"):
                    v = "#" + ids.get(v[1:], v[1:])
                attrs[k] = v
            h.update(repr((el.tag, sorted(attrs.items()), (el.text or "").strip(), len(el))).encode())
        parts.append(h.digest())
    asset = root.find(DAE + "asset")
    convention = tuple(ET.tostring(asset.find(DAE + field)) if asset is not None and
                       asset.find(DAE + field) is not None else b"" for field in ("unit", "up_axis"))
    return digest(ET.tostring(item).strip() + b"".join(parts + list(convention)))


def dae_assets(sources, put):
    used, identical = {}, {}
    materials_by_file = {}
    for source in sources:
        for name in sorted(n for n in source.names if n.lower().endswith(".dae")):
            raw = source.read(name)
            same = (name, digest(raw), tuple(sorted(source.materials.items())))
            if same in identical:
                aliases, files = identical[same]
                source.meshes.update(aliases)
                source.files.update(files)
                continue
            root = ET.fromstring(raw)
            # 2026-11-26: DAE material id/symbol references are local. BeamNG
            # resolves the library material name against the vehicle material map.
            modified = False
            for material in root.iter(DAE + "material"):
                old = material.get("name")
                if old in source.materials:
                    material.set("name", source.materials[old])
                    modified = True
            if modified:
                # 2026-11-26: BeamNG imports COLLADA primitive symbols as well as
                # material names. Keep IDs, local targets and bindings consistent.
                for el in root.iter():
                    for attr in ("id", "material", "symbol", "target", "url"):
                        value = el.get(attr, "")
                        token = value.removeprefix("#").removesuffix("-material")
                        if token in source.materials and (value.endswith("-material") or attr in ("material","symbol")):
                            el.set(attr, value.replace(token, source.materials[token], 1))
            scenes = root.find(DAE + "library_visual_scenes")
            library = root.find(DAE + "library_geometries")
            geometries = {g.get("id"): g for g in library}
            aliases = {}
            files = set()
            target_file = name
            if any(name in previous.names for previous in sources[:sources.index(source)]):
                target_file = model_file(name, source.model)
            namespace = "/".join(name.split("/")[:2])
            for scene in scenes:
                for node in list(scene):
                    if node.tag != DAE + "node" or node.find(DAE + "instance_geometry") is None:
                        continue
                    mesh = node.get("name") or node.get("id")
                    key = namespace, mesh
                    # 2026-11-26: Bound material names participate in equivalence
                    # even when the source files used the same local material IDs.
                    used_mats = {el.get("target", "")[1:] for el in node.iter(DAE + "instance_material")}
                    bindings = tuple((el.get("id"), el.get("name")) for el in root.iter(DAE + "material")
                                     if el.get("id") in used_mats)
                    sign = mesh_signature(root, node, geometries), bindings
                    prior = used.setdefault(key, {})
                    if sign in prior:
                        aliases[mesh], shared_file = prior[sign]
                        files.add(shared_file)
                        scene.remove(node)
                        modified = True
                    else:
                        target = source.model + "_" + mesh if prior else mesh
                        if target != mesh:
                            aliases[mesh] = target
                            node.set("id", target)
                            node.set("name", target)
                            for inst in node.iter(DAE + "instance_geometry"):
                                if inst.get("name") == mesh:
                                    inst.set("name", target)
                            modified = True
                        prior[sign] = target, target_file
            source.meshes.update(aliases)
            identical[same] = aliases, files
            source.files.update(files)
            if next(scenes.iter(DAE + "instance_geometry"), None) is None:
                continue
            if modified:
                wanted = {el.get("url", "")[1:] for el in scenes.iter(DAE + "instance_geometry")}
                for g in list(library):
                    if g.get("id") not in wanted:
                        library.remove(g)
                raw = ET.tostring(root, encoding="utf-8", xml_declaration=True)
            files.add(target_file)
            source.files.add(target_file)
            materials_by_file[target_file] = {mat.get("name") for mat in root.iter(DAE + "material")}
            put(target_file, raw)
    return materials_by_file


def part_names(sources):
    seen = set()
    for source in sources:
        for bodies in source.jbeams.values():
            for key, (body, _) in bodies.items():
                if key in seen and key not in source.parts:
                    source.parts[key] = source.model + "_" + key
                seen.add(key)
                if source.model not in {"vivace", "percheron"}:
                    for slot in BRANCH.findall(body):
                        source.private[slot] = source.model + "_" + slot
        bodies = [body for entries in source.jbeams.values() for body, _ in entries.values()]
        types = {t for body in bodies for t in core.transform_helpers.extract_part_slot_types(body)}
        sockets = {t for body in bodies for slot in core.extract_slot_defs(body)
                   for t in (slot.slot_type, *slot.allow_types, *slot.deny_types)}
        # 2026-11-26: A generated part can have the same ID as its stock socket.
        # Only the part is owned here when its mount is outside the archive.
        source.external_slots = (types - sockets) & source.parts.keys()
        source.restore_slots = rename_text({source.parts[k]: k for k in source.external_slots})
        # 2026-12-04: rear_window_sticker.apply_to_build names the optional glass
        # after the original part (including lightweight variants). Read that ID
        # before a shared Vivace/Tograc clone acquires a model prefix in the pack.
        source.plain_glass = {}
        for name, entries in source.jbeams.items():
            if PurePosixPath(name).name != "beamxp_stickers.jbeam":
                continue
            for clone in entries:
                match = re.fullmatch(r"(.+)_beamxp_sticker_[0-9a-f]{12}", clone)
                if match:
                    original = match[1]
                    source.plain_glass[source.parts.get(clone, clone)] = source.parts.get(original, original)


# 2026-11-26: A mesh and its owning part can have the same spelling.
# JBeam geometry columns and slot choices have distinct namespaces.
def rewrite_part(body, source, parts_only, mesh_symbols, material_symbols):
    result = parts_only(source.rewrite_paths(body))
    if source.external_slots:
        result = re.sub(r'("slotType"\s*:\s*)("(?:[^"\\]|\\.)*"|\[[^\]]*\])',
                        lambda m: m[1] + source.restore_slots(m[2]), result, count=1)
    for section in ("props", "flexbodies", "mirrors", "glowMap", "glowmap"):
        original = core.transform_helpers.extract_named_array(body, section)
        if original is not None:
            result = core.transform_helpers.replace_array_region(result, section,
                lambda _text, original=original: mesh_symbols(source.rewrite_paths(original)))
    for section in ("glowMap", "glowmap"):
        original = core.transform_helpers.extract_keyed_object(body, section)
        if original:
            result = result.replace(parts_only(source.rewrite_paths(original)),
                                    material_symbols(source.rewrite_paths(original)), 1)
    return result


def rewrite_config(text, parts_only, source):
    result = parts_only(text)
    if not source.external_slots and not (source.plain_glass and "_beamxp_sticker_" in result):
        return result
    pc = sjson.decode(result)
    restore = source.restore_slots
    plain = source.plain_glass
    if "parts" in pc:
        pc["parts"] = {restore(path): plain.get(part, part) for path, part in pc["parts"].items()}

    def restore_tree(node):
        if not isinstance(node, dict):
            return
        for field in ("id", "path"):
            if isinstance(node.get(field), str):
                node[field] = restore(node[field])
        chosen = node.get("chosenPartName")
        if chosen in plain:
            node["chosenPartName"] = plain[chosen]
        if isinstance(node.get("partPath"), str):
            path, sep, part = node["partPath"].rpartition("/")
            node["partPath"] = restore(path) + sep + plain.get(part, part)
        if isinstance(node.get("children"), dict):
            node["children"] = {restore(slot): child for slot, child in node["children"].items()}
            for child in node["children"].values():
                restore_tree(child)

    restore_tree(pc.get("partsTree"))
    return json.dumps(pc, indent=2, ensure_ascii=False)

def archive_pack(sources, output, filename):
    texture_paths(sources)
    material_names(sources)
    part_names(sources)
    written = {}
    counts = Counter()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        def put(path, data):
            sig = digest(data)
            if path.lower() in written:
                if written[path.lower()] != sig:
                    raise ValueError(f"Conflicting output file {path}")
                return
            written[path.lower()] = sig
            archive.writestr(path, data)
            counts[PurePosixPath(path).suffix.lower()] += 1

        dae_materials = dae_assets(sources, put)
        materials, used_parts = {}, set()
        for source in sources:
            dealer_art = dealer_plate_art(source.archive, source.plate_directory) if source.model == "vivace" else {}
            symbols = rename_text({**source.private, **source.materials, **source.parts, **source.meshes})
            parts_only = rename_text({**source.private, **source.parts})
            mesh_symbols = rename_text({**source.materials, **source.meshes})
            material_symbols = rename_text(source.materials)
            for name in sorted(source.names):
                dest = source.path(name)
                ext = PurePosixPath(name).suffix.lower()
                if name.endswith("/") or ext == ".dae" or name.startswith("mod_info/"):
                    continue
                if name.startswith("handedness_conversion/"):
                    # 2026-11-26: Standalones retain their individual importable recipes.
                    continue
                if name.startswith(source.plate_root + "/") and source.model != "vivace":
                    continue
                if name in source.definitions:
                    for key, doc in source.definitions[name].items():
                        target = source.materials.get(key, key)
                        edited = json.loads(source.rewrite_paths(json.dumps(doc)))
                        for field in ("name", "mapTo"):
                            if edited.get(field) in source.materials:
                                edited[field] = source.materials[edited[field]]
                        prior = materials.setdefault(target, (dest, edited, set()))
                        if prior[1] != edited:
                            raise ValueError(f"Conflicting material {target}")
                        prior[2].add(source.model)
                    continue
                if name in source.jbeams:
                    bodies = []
                    for part, (body, _) in source.jbeams[name].items():
                        target = source.parts.get(part, part)
                        if target == PLATE:
                            if source.model == "vivace":
                                plate = sjson.decode("{" + body + "}")[part]
                                plate["information"]["name"] = PLATE_NAME
                                plate["licenseplate_path"] = source.rewrite_paths(plate["licenseplate_path"])
                                put("vehicles/common/cherrier_rhd_licenseplate.jbeam", encoded({PLATE: plate}))
                            continue
                        namespace = name.split("/")[1], target
                        if namespace in used_parts:
                            raise ValueError(f"Duplicate part {namespace}")
                        used_parts.add(namespace)
                        bodies.append(rewrite_part(body, source, parts_only, mesh_symbols, material_symbols))
                    if bodies:
                        member = model_file(name, source.model)
                        source.files.add(member)
                        put(member, ("{\n" + ",\n".join(bodies) + "\n}\n").encode())
                    continue
                source.files.add(dest)
                if dest.lower() in written and name.startswith(("lua/", "scripts/")):
                    if written[dest.lower()] == digest(source.read(name)):
                        continue
                    if name == "lua/ge/extensions/beamxpPlateLoader.lua" and source.model == "percheron":
                        continue
                data = dealer_art[name] if name in dealer_art else source.read(name)
                if ext in TEXT:
                    text = source.rewrite_paths(data.decode("utf-8-sig"))
                    if ext == ".pc":
                        text = rewrite_config(text, parts_only, source)
                    elif not name.startswith(source.plate_root + "/"):
                        text = symbols(text)
                    if name.startswith(source.plate_directory + "/") and ext == ".json":
                        document = json.loads(text)
                        document["name"] = PLATE_NAME
                        data = encoded(document)
                    else:
                        data = text.encode()
                put(dest, data)
        # 2026-11-26: A shared DAE can supply meshes to several ZIPs. Include
        # its material families and their images wherever the mesh file travels.
        mesh_owners = defaultdict(set)
        for source in sources:
            for member in source.files & dae_materials.keys():
                for material in dae_materials[member]:
                    mesh_owners[material].add(source.model)
        by_file = defaultdict(dict)
        for key, (path, value, owners) in materials.items():
            owners.update(mesh_owners[key.split(".")[0]])
            by_file[path, tuple(sorted(owners))][key] = value
        image_paths = {n.lower(): n for n in archive.namelist() if n.lower().endswith((".png", ".dds"))}
        groups_per_path = Counter(path for path, _ in by_file)
        for (original, owners), document in by_file.items():
            path = original if groups_per_path[original] == 1 else model_file(original, "_".join(owners))
            put(path, encoded(document))
            images = referenced_images(document, image_paths)
            for source in sources:
                if source.model in owners:
                    source.files.add(path)
                    source.files.update(images)
        shared = {path for path in archive.namelist() if path.startswith(PLATE_ROOT + "/")}
        shared.add("vehicles/common/cherrier_rhd_licenseplate.jbeam")
        for source in sources:
            source.files.update(shared)
        title = "Cherrier RHD Mod Pack"
        description = (f"{counts['.pc']} right-hand-drive configurations for the Cherrier "
                       f"Ardente, Tograc, Vivace and Percheron. Includes {PLATE_NAME} plates "
                       "and the Ardente JDM interior and Japanese plate option.")
        member = "mod_info/CHERRIERRHD/"
        put(member + "info.json", encoded({
            "tagid": "CHERRIERRHD", "title": title, "name": title, "username": "Telestang",
            "authors": "Telestang", "category_title": "Configurations", "filename": filename,
            "description": description, "message": description, "tag_line": description,
            "path": "CHERRIERRHD/", "icon": "preview.jpg",
        }))
        preview = next(n for n in sources[0].names if n.startswith("mod_info/") and n.endswith("/preview.jpg"))
        put(member + "preview.jpg", sources[0].read(preview))
    return counts


def referenced_images(value, images):
    if isinstance(value, dict):
        value = value.values()
    elif isinstance(value, str):
        path = value.lstrip("/")
        member = images.get(path.lower())
        if member is None and path.lower().endswith(".png"):
            member = images.get(path[:-4].lower() + ".dds")
        return {member} if member else set()
    elif not isinstance(value, list):
        return set()
    return {image for child in value for image in referenced_images(child, images)}


def write_standalones(sources, pack, directory):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as pending:
        for source in sources:
            dest = Path(pending) / Path(source.archive.filename).name
            with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
                for name in sorted(source.files):
                    archive.writestr(name, pack.read(name))
                for name in sorted(n for n in source.names if n.startswith(("mod_info/", "handedness_conversion/"))):
                    data = source.read(name)
                    if name.startswith("mod_info/") and name.endswith("/info.json"):
                        data = data.replace(b"UK Modern plates", (PLATE_NAME + " plates").encode())
                    archive.writestr(name, data)
            with zipfile.ZipFile(dest) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f"Standalone ZIP failed its CRC check: {dest}")
        for verified in Path(pending).iterdir():
            verified.replace(directory / verified.name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    models = ("vivace", "tograc", "ardente", "percheron")
    for model in models:
        ap.add_argument("--" + model, required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--standalone-dir", type=Path, help="Also write four self-contained ZIPs that can be enabled together")
    args = ap.parse_args()
    output = args.output.resolve()
    inputs = {getattr(args, model).resolve() for model in models}
    if output in inputs:
        ap.error("Choose a separate output path to keep all four standalones.")
    if args.standalone_dir:
        destinations = {(args.standalone_dir / p.name).resolve() for p in inputs}
        if len(destinations) != len(models) or destinations & (inputs | {output}):
            ap.error("The four standalone outputs need distinct filenames and a separate destination from the inputs and pack.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        sources = [Source(model, stack.enter_context(zipfile.ZipFile(getattr(args, model)))) for model in models]
        with NamedTemporaryFile(dir=output.parent, suffix=".pending", delete=False) as f:
            pending = Path(f.name)
        try:
            counts = archive_pack(sources, pending, output.name)
            with zipfile.ZipFile(pending) as z:
                if z.testzip() is not None:
                    raise ValueError("Combined ZIP failed its CRC check")
                if args.standalone_dir:
                    write_standalones(sources, z, args.standalone_dir)
            pending.replace(output)
            print(output, output.stat().st_size, dict(counts))
        finally:
            pending.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
