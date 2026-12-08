import json
from contextlib import ExitStack
from io import BytesIO
from zipfile import ZipFile

from PIL import Image, ImageChops

from scripts.bundle_cherrier_rhd import PLATE, Source, archive_pack, write_standalones


def test_standalones_share_plate_and_preserve_conflicting_vehicle_parts(tmp_path):
    models = ("vivace", "ardente")
    stock_glass = {"vivace": "tailgate_glass", "ardente": "tailgate_glass_lightweight"}
    sticker_glass = {part: part + "_beamxp_sticker_0123456789ab" for part in stock_glass.values()}
    design = "bhdc_plateset_uk_modern_ardente"
    plate_path = "vehicles/common/licenseplates/example/uk/licensePlate.json"
    background = plate_path.replace("licensePlate.json", "front.png")
    blank_plate = Image.new("RGBA", (1024, 196), "white")
    blank_plate.paste("#101010", (118, 184, 1018, 190))
    png = BytesIO()
    blank_plate.save(png, "PNG")
    shared_mesh = "vehicles/vivace/equipment.dae"
    geom = ('<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema">'
            '<library_geometries><geometry id="g"/></library_geometries>'
            '<library_materials><material id="paint" name="paint"/></library_materials>'
            '<library_visual_scenes><visual_scene><node id="switch" name="switch">'
            '<instance_geometry url="#g"/></node></visual_scene></library_visual_scenes></COLLADA>')
    with ExitStack() as stack:
        sources = []
        for model in models:
            path = tmp_path / (model + ".zip")
            with ZipFile(path, "w") as z:
                def put(name, value, archive=z):
                    archive.writestr(name, json.dumps(value))

                put("vehicles/vivace/jbeam/generated.jbeam", {
                    "seat": {"slotType": "seat", "information": {"name": model}},
                    design: {"slotType": "licenseplate_design_2_1", "information": {"name": "UK Modern"},
                             "licenseplate_path": plate_path},
                })
                put("vehicles/vivace/beamxp_stickers.jbeam", {
                    clone: {"slotType": "tailgate_glass", "information": {"name": "Glass (BeamXP sticker)"}}
                    for clone in sticker_glass.values()
                })
                glass = sticker_glass[stock_glass[model]]
                put("vehicles/vivace/" + model + ".pc", {
                    "parts": {"seat": "seat", "design": design, "tailgate_glass": glass,
                              "/body/tailgate_glass/": glass},
                })
                put("vehicles/vivace/" + model + "_tree.pc", {
                    "partsTree": {"children": {"tailgate_glass": {
                        "chosenPartName": glass, "partPath": "/tailgate_glass/" + glass,
                    }}},
                })
                put(plate_path, {"name": "UK Modern", "data": {"format": {"52-11": {
                    "diffuse": {"backgroundImg": background}, "text": {"x": 0.555, "color": "#101010"},
                }}}})
                z.writestr(background, png.getvalue())
                z.writestr(shared_mesh, geom)
                put("vehicles/vivace/main.materials.json", {"paint": {"name": "paint"}})
                z.writestr("mod_info/" + model + "/preview.jpg", b"thumbnail")
            sources.append(Source(model, stack.enter_context(ZipFile(path))))
        combined = tmp_path / "pack.zip"
        archive_pack(sources, combined, combined.name)
        with ZipFile(combined) as pack:
            write_standalones(sources, pack, tmp_path / "out")

    mounted = {}
    for model in models:
        with ZipFile(tmp_path / "out" / (model + ".zip")) as z:
            assert shared_mesh in z.namelist()
            assert {p for p in z.namelist() if p.endswith(".pc")} == {
                "vehicles/vivace/" + model + ".pc", "vehicles/vivace/" + model + "_tree.pc",
            }
            pc = json.loads(z.read("vehicles/vivace/" + model + ".pc"))
            plain = stock_glass[model]
            assert pc["parts"]["tailgate_glass"] == pc["parts"]["/body/tailgate_glass/"] == plain
            tree = json.loads(z.read("vehicles/vivace/" + model + "_tree.pc"))
            selected = tree["partsTree"]["children"]["tailgate_glass"]
            assert selected == {"chosenPartName": plain, "partPath": "/tailgate_glass/" + plain}
            choices = json.loads(z.read("vehicles/vivace/" + model + "_beamxp_stickers.jbeam"))
            option = sticker_glass[plain] if model == "vivace" else model + "_" + sticker_glass[plain]
            assert choices[option]["slotType"] == "tailgate_glass"
            seat = pc["parts"]["seat"]
            jbeam = json.loads(z.read("vehicles/vivace/jbeam/" + model + "_generated.jbeam"))
            assert jbeam[seat]["information"]["name"] == model
            assert jbeam[seat]["slotType"] == "seat"
            assert pc["parts"]["design"] == PLATE
            plate = json.loads(z.read("vehicles/common/cherrier_rhd_licenseplate.jbeam"))[PLATE]
            design = json.loads(z.read(plate["licenseplate_path"]))
            assert design["name"] == plate["information"]["name"] == "BeamXP Dealer"
            art = design["data"]["format"]["52-11"]["diffuse"]["backgroundImg"]
            with Image.open(BytesIO(z.read(art))) as branded:
                change = ImageChops.difference(branded.convert("RGB"), blank_plate.convert("RGB")).getbbox()
                assert branded.getpixel((change[0] - 1, 186)) == (16, 16, 16, 255)
                assert branded.getpixel((change[0], 186)) == (255, 255, 255, 255)
                assert branded.getpixel((change[2] - 1, 186)) == (255, 255, 255, 255)
                assert branded.getpixel((change[2], 186)) == (16, 16, 16, 255)
            assert change and change[1] < 184 < 190 < change[3] < blank_plate.height
            assert abs((change[1] + change[3]) / 2 - (184 + 190) / 2) <= 0.5
            assert abs((change[0] + change[2]) / 2 - 0.555 * blank_plate.width) < 1
            for name in z.namelist():
                assert mounted.setdefault(name, z.read(name)) == z.read(name)
