"""2026-10-26: Assemble Ashley's 21+1 Percheron builds and supplied UK assets.

Inputs are immutable; --work must be a new directory. No installation is done.
The XL410 input must be rebuilt with the connected-assembly structural fixes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beamxp import hand_drive_core as core
from beamxp.core import sjson

URI = "http://www.collada.org/2005/11/COLLADASchema"
NS = {"c": URI}
ET.register_namespace("", URI)
VEH = "vehicles/percheron/"
XL_CONFIG = "xl450_4x2_6_fifthwheel_m_rhd"
DEFAULT_REGISTRATION = "CH26 PCN"


def tag(name):
    return "{" + URI + "}" + name


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def set_default_registration(payload, registration=DEFAULT_REGISTRATION):
    for name in list(payload):
        if name.endswith(".pc"):
            config = json.loads(payload[name])
            config["licenseName"] = registration
            payload[name] = json_bytes(config)
        elif name in {"handedness_conversion/conversion.json", "handedness_conversion/xl410/conversion.json"}:
            conversion = json.loads(payload[name])
            for settings in conversion["variants"].values():
                settings["registration"] = registration
            conversion["plates"]["plate"]["config"]["eu"]["pattern"] = registration
            payload[name] = json_bytes(conversion)


def xml_bytes(root):
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_zip(path):
    with zipfile.ZipFile(path) as archive:
        assert len(archive.namelist()) == len(set(archive.namelist())), path
        return {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}


def parts(data):
    return sjson.decode(data.decode("utf-8-sig"))


def replace_tokens(text, mapping):
    if not mapping:
        return text
    # 2026-10-26: @licenseplate-<format> is allocated by the engine, not a
    # material identifier. Preserve complete runtime tags when namespacing art.
    pattern = r"@[A-Za-z0-9_.-]+|(?<![A-Za-z0-9_])(?:" + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)) + r")(?![A-Za-z0-9_])"
    return re.sub(pattern, lambda match: mapping.get(match[0], match[0]), text)


def rewrite_assets(payload, tokens, paths=None):
    paths = paths or {}
    result = {}
    for name, data in payload.items():
        if name.endswith((".json", ".jbeam", ".dae", ".pc", ".html", ".js", ".lua")):
            text = data.decode("utf-8-sig")
            # 2026-10-26: Texture names may use the engine's PNG alias for a
            # bundled DDS. Rewrite both spellings with a single substitution.
            path_map = dict(paths)
            path_map.update({k[:-4] + ".png": v[:-4] + ".png" for k, v in paths.items() if k.endswith(".dds")})
            # 2026-10-26: One pass protects full asset paths from a second
            # material-name substitution inside their filenames.
            text = replace_tokens(text, {**tokens, **path_map})
            data = text.encode("utf-8")
        target = paths.get(name, name)
        assert target not in result, target
        result[target] = data
    return result


def namespace_mesh_expression(value, mapping):
    outcomes = core.expression_alternatives(value, {})
    if not outcomes or not any(name in mapping for name in outcomes):
        return value
    assert all(name in mapping and mapping[name].startswith(name) for name in outcomes), value
    suffixes = {mapping[name][len(name):] for name in outcomes}
    assert len(suffixes) == 1, value
    suffix = suffixes.pop()
    trailing = re.fullmatch(r"(.*\.\.)(\"[^\"]*\"|'[^']*')", value)
    if trailing:
        literal = core.evaluate_jbeam_expression("$=" + trailing[2], {})
        assert isinstance(literal, str)
        result = trailing[1] + json.dumps(literal + suffix)
    else:
        result = "$=(" + value[2:] + ").." + json.dumps(suffix)
    assert set(core.expression_alternatives(result, {})) == {mapping[name] for name in outcomes}
    return result


def namespace_xl(payload):
    identifiers = set()
    for name, data in payload.items():
        if name.endswith(".jbeam"):
            identifiers.update(parts(data))
        elif name.startswith(VEH) and name.endswith(".materials.json"):
            for key, material in json.loads(data).items():
                identifiers.add(key)
                identifiers.update(material[k] for k in ("name", "mapTo") if isinstance(material.get(k), str))
        elif name.startswith(VEH) and name.endswith(".dae"):
            root = ET.fromstring(data)
            identifiers.update(node.get("name") for node in root.findall(".//c:visual_scene//c:node", NS) if node.get("name"))
    # 2026-10-26: licenseplatesSkins.lua forms material.skin_<slot>.<name>
    # dynamically. Namespace the base, retaining the skin suffix verbatim.
    tokens = {name: name.split(".skin_", 1)[0] + "__xl410" +
              (".skin_" + name.split(".skin_", 1)[1] if ".skin_" in name else "")
              for name in identifiers}
    config_files = {VEH + XL_CONFIG + extension for extension in (".pc", ".jpg", ".png")}
    config_files.add(VEH + "info_" + XL_CONFIG + ".json")
    paths = {name: VEH + "xl410_assets/" + name[len(VEH):]
             for name in payload if name.startswith(VEH) and name not in config_files}
    result = rewrite_assets(payload, tokens, paths)
    for filename, data in list(result.items()):
        if not filename.endswith(".jbeam"):
            continue
        documents = parts(data)
        for document in documents.values():
            for section in ("flexbodies", "props"):
                table = document.get(section, [])
                if table and "mesh" in table[0]:
                    column = table[0].index("mesh")
                    for row in table[1:]:
                        if isinstance(row, list) and len(row) > column:
                            mesh = row[column]
                            if isinstance(mesh, str) and mesh.startswith("$=") and "random" in mesh:
                                row[column] = namespace_mesh_expression(mesh, tokens)
        result[filename] = json_bytes(documents)
    result = {name: data for name, data in result.items() if not name.startswith("mod_info/")}
    for name in list(result):
        if name.startswith("handedness_conversion/"):
            result["handedness_conversion/xl410/" + name[len("handedness_conversion/"):]] = result.pop(name)
    return result, {"identifiers": tokens, "paths": paths}


def door_primitives(root, name):
    node = next(n for n in root.findall(".//c:visual_scene//c:node", NS) if n.get("name") == name)
    matrix = np.fromstring(node.find("c:matrix", NS).text, sep=" ").reshape(4, 4)
    gid = node.find("c:instance_geometry", NS).get("url")[1:]
    geometry = next(g for g in root.findall(".//c:geometry", NS) if g.get("id") == gid)
    sources = {source.get("id"): np.fromstring(source.find("c:float_array", NS).text, sep=" ").reshape(
        -1, int(source.find(".//c:accessor", NS).get("stride"))) for source in geometry.findall("c:mesh/c:source", NS)}
    vertices = {v.get("id"): v.find("c:input", NS).get("source")[1:] for v in geometry.findall("c:mesh/c:vertices", NS)}
    result = []
    for primitive in geometry.findall("c:mesh/c:triangles", NS):
        if primitive.get("material") != "percheron_body_paint-material":
            continue
        inputs = primitive.findall("c:input", NS)
        stride = max(int(i.get("offset")) for i in inputs) + 1
        indices = np.fromstring(primitive.find("c:p", NS).text, sep=" ", dtype=int).reshape(-1, 3, stride)
        vertex = next(i for i in inputs if i.get("semantic") == "VERTEX")
        points = sources[vertices[vertex.get("source")[1:]]][indices[:, :, int(vertex.get("offset"))]]
        points = points @ matrix[:3, :3].T + matrix[:3, 3]
        uvs = {i.get("set", "0"): sources[i.get("source")[1:]][indices[:, :, int(i.get("offset"))]]
               for i in inputs if i.get("semantic") == "TEXCOORD"}
        result.append((geometry, primitive, points, uvs, indices))
    return result


def patch_doors(payload, stock):
    source = ET.fromstring(stock.read(VEH + "percheron.dae"))
    root = ET.fromstring(payload[VEH + "percheron_handdrive.dae"])
    report = {}
    for side in ("L", "R"):
        name = "percheron_door_" + side
        targets = door_primitives(root, name + "_xp_rhd")
        originals = door_primitives(source, name)
        assert len(targets) == len(originals) == 1
        geometry, primitive, points, old_uvs, indices = targets[0]
        _, _, stock_points, stock_uvs, _ = originals[0]
        assert points.shape == stock_points.shape
        distance, matches = cKDTree(stock_points.mean(1)).query(points.mean(1))
        corner_distance = np.linalg.norm(points[:, :, None] - stock_points[matches][:, None], axis=3)
        corners = corner_distance.argmin(2)
        assert len(set(matches)) == len(matches)
        assert all(len(set(row)) == 3 for row in corners)
        # 2026-10-26: The stock door exteriors differ at 14 triangles by at
        # most 4.1 mm. One-to-one triangle/corner correspondence preserves
        # seams; only UVs are copied, never the slightly different geometry.
        assert distance.max() < 0.002 and corner_distance.min(2).max() < 0.005
        mesh = geometry.find("c:mesh", NS)
        untouched = [ET.tostring(child) for child in mesh if child is not primitive]
        for uv_input in primitive.findall("c:input", NS):
            if uv_input.get("semantic") != "TEXCOORD":
                continue
            uv_set = uv_input.get("set", "0")
            values = stock_uvs[uv_set][matches[:, None], corners]
            assert values.shape == old_uvs[uv_set].shape
            source_id = geometry.get("id") + "-uk-exterior-uv" + uv_set
            template = next(s for s in mesh.findall("c:source", NS) if s.get("id") == uv_input.get("source")[1:])
            new_source = copy.deepcopy(template)
            new_source.set("id", source_id)
            array = new_source.find("c:float_array", NS)
            array.set("id", source_id + "-array")
            array.set("count", str(values.size))
            array.text = " ".join(format(float(value), ".9g") for value in values.ravel())
            accessor = new_source.find(".//c:accessor", NS)
            accessor.set("source", "#" + source_id + "-array")
            accessor.set("count", str(values.shape[0] * 3))
            mesh.insert(0, new_source)
            uv_input.set("source", "#" + source_id)
            indices[:, :, int(uv_input.get("offset"))] = np.arange(len(points) * 3).reshape(-1, 3)
        primitive.find("c:p", NS).text = " ".join(map(str, indices.ravel()))
        assert all(item in [ET.tostring(child) for child in mesh] for item in untouched)
        report[name] = {"triangles": len(points), "uvSets": sorted(stock_uvs),
                        "maxCornerDifferenceMetres": float(corner_distance.min(2).max()),
                        "interiorUnchanged": True}
    payload[VEH + "percheron_handdrive.dae"] = xml_bytes(root)
    return report


def patch_gauges(payload):
    count = 0
    for filename in list(payload):
        if not filename.endswith(".jbeam"):
            continue
        documents = parts(payload[filename])
        changed = False
        for name, document in documents.items():
            if "analogOdometer" not in document:
                continue
            assert name == "percheron_gauges_xp_rhd", name
            header = document["props"][0]
            speed = [row for row in document["props"][1:] if isinstance(row, list) and row[0] == "wheelspeed"]
            assert len(speed) == 1
            row = speed[0]
            assert row[header.index("rotation")]["z"] == -7.4
            row[header.index("rotation")]["z"] = -3.1224
            for key, value in (("min", 0), ("max", 80), ("offset", -43.206), ("multiplier", 2.236936)):
                row[header.index(key)] = value
            document.setdefault("glowMap", {})["percheron_gauges_80mph"] = {
                "simpleFunction": "lowhighbeam_filament", "off": "percheron_gauges_80mph",
                "on": "percheron_gauges_80mph_on", "materialEmissiveScaling": {"on_max": 1}}
            document["analogOdometer"]["configuration"]["unit"] = "imperial"
            # 2026-10-26: genericGauges.lua/initSecondStage tableMerges this
            # configuration over UI settings before calling the screen setup.
            # The LCD uses uiUnitLength for cruise speed, trip and range.
            document["gauge"]["configuration"]["uiUnitLength"] = "imperial"
            count += 1
            changed = True
        if changed:
            payload[filename] = json_bytes(documents)
    assert count == 1
    root = ET.fromstring(payload[VEH + "percheron_handdrive.dae"])
    node = next(n for n in root.findall(".//c:visual_scene//c:node", NS) if n.get("name") == "percheron_gauges_cluster_xp_rhd")
    geometry_id = node.find("c:instance_geometry", NS).get("url")[1:]
    geometry = next(g for g in root.findall(".//c:geometry", NS) if g.get("id") == geometry_id)
    bindings = [b for b in node.findall(".//c:instance_material", NS) if b.get("symbol") == "percheron_gauges-material"]
    assert len(bindings) == 1
    bindings[0].set("symbol", "percheron_gauges_80mph-material")
    bindings[0].set("target", "#percheron_gauges_80mph-material")
    primitives = [p for p in geometry.find("c:mesh", NS) if p.get("material") == "percheron_gauges-material"]
    assert len(primitives) == 1
    primitives[0].set("material", "percheron_gauges_80mph-material")
    library = root.find("c:library_materials", NS)
    material = copy.deepcopy(next(m for m in library if m.get("id") == "percheron_gauges-material"))
    material.set("id", "percheron_gauges_80mph-material")
    material.set("name", "percheron_gauges_80mph")
    library.append(material)
    payload[VEH + "percheron_handdrive.dae"] = xml_bytes(root)


def add_chassis(payload, post_build):
    directory = post_build / "chassis_8x8_rhd"
    documents = parts((directory / "percheron_8x8_rhd.jbeam").read_bytes())
    names = {name: name.replace("_8x8_", "_uk_") for name in documents}
    meshes = {row[0] for document in documents.values() for row in document["flexbodies"][1:] if isinstance(row, list)}
    names.update({name: name.replace("_8x8_", "_uk_") for name in meshes})
    documents = json.loads(replace_tokens(json.dumps(documents), names))
    for document in documents.values():
        document["information"]["name"] = document["information"]["name"].replace("8x8 RHD", "UK RHD")
        if "slots2" in document:
            for row in document["slots2"][1:]:
                if isinstance(row, list):
                    row[4] = row[4].replace("8x8 RHD", "UK RHD")
    payload[VEH + "jbeam/percheron_uk_chassis.jbeam"] = json_bytes(documents)
    payload[VEH + "percheron_uk_chassis.dae"] = replace_tokens(
        (directory / "percheron_8x8_rhd.dae").read_text(encoding="utf-8"), names).encode("utf-8")
    report = {}
    for filename in list(payload):
        if not filename.endswith(".pc"):
            continue
        pc = json.loads(payload[filename])
        assert pc.get("format") == 2 and "partsTree" not in pc
        chosen = pc["parts"]
        assert chosen.get("percheron_downpipe") == "percheron_downpipe"
        assert str(chosen.get("percheron_exhaust_filter")).startswith("percheron_exhaust_filter")
        chosen["percheron_downpipe"] = "percheron_downpipe_uk_xp_rhd"
        chosen["percheron_exhaust_filter"] = "percheron_exhaust_filter_uk_xp_rhd"
        tanks = chosen.get("percheron_airtanks_R")
        if tanks:
            assert tanks == "percheron_airtanks_R"
            chosen["percheron_airtanks_R"] = "percheron_airtanks_R_uk_xp_rhd"
        else:
            assert Path(filename).stem == XL_CONFIG
        payload[filename] = json_bytes(pc)
        report[Path(filename).stem] = {"downpipe": chosen["percheron_downpipe"],
                                      "filter": chosen["percheron_exhaust_filter"],
                                      "airTanks": chosen.get("percheron_airtanks_R") or chosen.get("percheron_batterybox_airtanks")}
    assert len(report) == 22
    return report


def localize_rear_plates(payload):
    prefix = "vehicles/common/licenseplates/bhdc/"
    tokens = {}
    for name, data in payload.items():
        if not name.startswith(prefix):
            continue
        if name.endswith(".dae"):
            root = ET.fromstring(data)
            for node in root.findall(".//c:visual_scene//c:node", NS):
                if node.get("name"):
                    tokens[node.get("name")] = "percheron_uk_" + node.get("name")
        elif name.endswith(".materials.json"):
            for key, material in json.loads(data).items():
                for identifier in (key, material["name"], material["mapTo"]):
                    tokens[identifier] = "percheron_uk_" + identifier
    paths = {name: VEH + "beamxp_plates/" + name[len(prefix):] for name in payload if name.startswith(prefix)}
    return rewrite_assets(payload, tokens, paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main-build", "xl410-build", "stock", "post-build", "work", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    assert not args.output.exists(), args.output
    args.work.mkdir(parents=True, exist_ok=False)
    main_payload, xl_payload = read_zip(args.main_build), read_zip(args.xl410_build)
    xl_report = json.loads(xl_payload[VEH + "jbeam/structure_fixes.report.json"])
    required = {"percheron_fueltank_R_350", "percheron_fueltank_R_350_mount", "percheron_airtanks_battery",
                "percheron_battery_box", "percheron_battery_box_mounts", "percheron_battery_box_steps",
                "percheron_sideskirt_L_mount_F", "percheron_sideskirt_R_mount_F"}
    fixed = {mesh for config in xl_report["configs"].values() for decision in config["candidates"]
             if decision["status"] == "fixed" for mesh in decision["meshes"]}
    assert required <= fixed, required - fixed
    with zipfile.ZipFile(args.stock) as stock:
        doors = {"main21": patch_doors(main_payload, stock), "xl410": patch_doors(xl_payload, stock)}
        patch_gauges(main_payload)
        patch_gauges(xl_payload)
        reference = args.post_build / "speedo_80mph/apply_speedo_80mph.py"
        spec = importlib.util.spec_from_file_location("percheron_speedo_reference", reference)
        speedo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(speedo)
        main_payload.update(speedo.encode_textures(stock, Path(__file__).resolve().parents[1], args.work))
        main_payload[VEH + "percheron_speedo_80mph.materials.json"] = speedo.build_materials(stock)
    xl_payload, namespace = namespace_xl(xl_payload)
    for name, data in xl_payload.items():
        if name in main_payload and main_payload[name] != data and name.endswith(".png"):
            original = np.asarray(Image.open(BytesIO(main_payload[name])).convert("RGBA"))
            rebuilt = np.asarray(Image.open(BytesIO(data)).convert("RGBA"))
            assert np.array_equal(original, rebuilt), name
            continue
        assert name not in main_payload or main_payload[name] == data, name
        main_payload[name] = data
    chassis = add_chassis(main_payload, args.post_build)
    payload = localize_rear_plates(main_payload)
    set_default_registration(payload)
    configs = sorted(Path(name).stem for name in payload if name.endswith(".pc"))
    assert len(configs) == 22
    report_path = VEH + "jbeam/structure_fixes.report.json"
    report = json.loads(payload[report_path])
    extra = json.loads(payload[namespace["paths"][report_path]])
    assert not report["configs"].keys() & extra["configs"].keys()
    report["configs"].update(extra["configs"])
    chassis_parts = parts(payload[VEH + "jbeam/percheron_uk_chassis.jbeam"])
    for config, outcome in report["configs"].items():
        installed = chassis[config + "_rhd"]
        components = {"percheron_exhaust_box": "percheron_exhaust_filter_uk_xp_rhd",
                      "percheron_downpipe": "percheron_downpipe_uk_xp_rhd"}
        if installed["airTanks"] == "percheron_airtanks_R_uk_xp_rhd":
            components["percheron_airtanks_R"] = installed["airTanks"]
        for decision in outcome["candidates"]:
            decision["meshes"] = [mesh for mesh in decision["meshes"] if mesh not in components]
        outcome["candidates"] = [decision for decision in outcome["candidates"] if decision["meshes"]]
        for mesh, part in components.items():
            node_ids = [row[0] for row in chassis_parts[part]["nodes"][1:] if isinstance(row, list)]
            moved = {"exh4", "exh5"} if mesh == "percheron_downpipe" else set(node_ids)
            outcome["movedNodes"] = sorted(set(outcome["movedNodes"]) | moved)
            source_part = part.removesuffix("_uk_xp_rhd")
            outcome["generatedParts"][source_part] = part
            outcome["changedParts"] = sorted(set(outcome["changedParts"]) | {source_part})
            outcome["candidates"].append({"meshes": [mesh], "nodes": node_ids, "status": "separate",
                "reason": "Installed the authored UK physical assembly; recorded in postBuild.chassis."})
    report["postBuild"] = {"chassis": chassis, "doors": doors,
                           "instruments": "0-80 mph primary dial, calibrated needle, miles for odometer/trip/range and mph cruise display"}
    payload[report_path] = json_bytes(report)
    from scripts.repair_percheron_uk_visuals import repair

    with zipfile.ZipFile(args.stock) as stock:
        repair(payload, stock, args.work)
    report = json.loads(payload[report_path])
    for name in list(payload):
        if name.startswith("mod_info/") and name.endswith("info.json"):
            info = json.loads(payload[name])
            info["filename"] = args.output.name
            info["title"] = info["name"] = "Percheron BeamXP UK RHD — 22 configurations"
            description = "[b]Percheron UK RHD[/b]\n22 configurations with the UK exhaust route, mirrored chassis equipment, mph instruments and bundled UK Modern plates. Requires the stock Percheron.\n[list]\n" + "\n".join("[*]" + config for config in configs) + "\n[/list]"
            for key in ("message", "text", "description"):
                info[key] = description
            payload[name] = json_bytes(info)
    provenance = {"date": "2026-10-26", "configs": configs, "defaultRegistration": DEFAULT_REGISTRATION, "inputs": {
        str(path): digest(path) for path in (args.main_build, args.xl410_build, args.stock)},
        "xl410Namespace": namespace, "postBuild": report["postBuild"],
        "plans": ["handedness_conversion/conversion.json", "handedness_conversion/xl410/conversion.json"]}
    payload["handedness_conversion/uk_final_manifest.json"] = json_bytes(provenance)
    payload["handedness_conversion/README_UK.txt"] = (
        b"Percheron UK RHD: 22 configurations.\n"
        b"Use this ZIP instead of the separate 21-config and XL410 conversion ZIPs. Requires the stock Percheron.\n"
        b"UK Modern artwork, fonts, plate meshes and materials are bundled.\n"
        b"The two source conversion plans are retained separately: their per-mesh choices differ.\n"
        b"The experimental JBeam feature fixes XL410's fuel tank, battery/air tanks and complete sideskirt latches.\n"
        b"The UK finishing pass installs the authored downpipe and reflected exhaust/tanks, mph instruments and exterior-only door UVs.\n"
        b"The previously accepted key/pedal/stalk visual-only fallbacks remain.\n"
    )
    stage = args.work / "unpacked"
    for name, data in payload.items():
        destination = stage / name
        assert destination.resolve().is_relative_to(stage.resolve())
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in sorted(payload.items()):
            archive.writestr(name, data)
    with zipfile.ZipFile(args.output) as archive:
        assert archive.testzip() is None
    (args.work / "manifest.json").write_bytes(json_bytes(provenance))
    print(f"Wrote {len(configs)} configs: {args.output}", flush=True)


if __name__ == "__main__":
    main()
