from __future__ import annotations

import json
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from beamxp.core.material_script import parse_material_script
from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
    ArchiveTextureBinding,
    scan_vehicle_archive,
)
from mesh_segmentation_transform.mirror_texture_for_rhd import (
    companion_maps_for_binding,
    material_texture_layers_for_binding,
)


class MaterialScriptTests(unittest.TestCase):
    def test_literal_fields_stages_comments_and_inheritance(self):
        materials = parse_material_script('''
            // singleton Material(ignored) { mapTo = "wrong"; };
            singleton Material(interior) {
                mapTo = "interior";
                diffuseMap[1] = "vehicles/car/cockpit_d.dds";
                diffuseMap[0] = "vehicles/common/null.dds";
                normalMap[1] = "vehicles/car/cockpit_n.dds";
                specularPower[1] = "32";
                diffuseColor[1] = "1 1 1 1";
                dynamicCubemap = true; alphaRef = 0;
                /* cubemap = "wrong"; */
                cubemap = "global_cubemap_metalblurred";
            };
            singleton Material("interior.on" : interior) {
                mapTo = "interior.on";
                diffuseMap[1] = "vehicles/car/cockpit_g.dds";
                emissive[1] = "1";
            };
            singleton Cubemap(other) { faces[0] = "unrelated"; };
        ''')
        self.assertEqual(set(materials), {"interior", "interior.on"})
        source = materials["interior"]
        self.assertEqual(source["version"], 1.0)
        self.assertEqual(source["Stages"][0]["diffuseMap"], "vehicles/common/null.dds")
        self.assertEqual(source["Stages"][1]["diffuseMap"], "vehicles/car/cockpit_d.dds")
        self.assertEqual(source["Stages"][1]["diffuseColor"], "1 1 1 1")
        self.assertTrue(source["dynamicCubemap"])
        self.assertEqual(source["cubemap"], "global_cubemap_metalblurred")
        child = materials["interior.on"]
        self.assertEqual(child["Stages"][1]["normalMap"], "vehicles/car/cockpit_n.dds")
        self.assertEqual(child["Stages"][1]["diffuseMap"], "vehicles/car/cockpit_g.dds")

    def test_strings_are_not_comments_or_declarations(self):
        materials = parse_material_script(r'''
            echo("singleton Material(fake) { mapTo = 1; };");
            singleton Material(real) {
                mapTo = "real";
                diffuseMap[0] = "dir//atlas.dds";
                annotation = "brace } and escaped \" quote";
            };
        ''')
        self.assertEqual(set(materials), {"real"})
        self.assertEqual(materials["real"]["Stages"][0]["diffuseMap"], "dir//atlas.dds")

    def test_unsupported_expressions_and_declarations_are_reported(self):
        for text in (
            'singleton Material(bad) { diffuseMap[0] = $path @ "atlas.dds"; };',
            'singleton Material(bad : missing) { mapTo = "bad"; };',
            'singleton Material(bad) { diffuseMap[0] = "unterminated; };',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_material_script(text)

    def test_archive_resolves_legacy_layers_companions_and_json_override(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "vehicle.zip"
            member = "vehicles/car/materials.cs"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("vehicles/car/car.dae", "<COLLADA/>")
                archive.writestr("vehicles/car/main.materials.json", json.dumps({
                    "replaced": {"mapTo": "replaced", "Stages": [{"colorMap": "modern.dds"}]},
                }))
                archive.writestr(member, '''
                    singleton Material(interior) {
                        mapTo = "interior";
                        diffuseMap[0] = "cockpit_d.dds";
                        normalMap[0] = "cockpit_n.dds";
                        specularMap[0] = "cockpit_s.dds";
                        translucentBlendOp = "None";
                    };
                    singleton Material(replaced) {
                        mapTo = "replaced"; diffuseMap[0] = "old.dds";
                    };
                    singleton Material(screen) {
                        mapTo = "screen"; diffuseMap[0] = "@screen_canvas";
                    };
                ''')
                for name in ("cockpit_d", "cockpit_n", "cockpit_s", "modern", "old"):
                    archive.writestr(f"vehicles/car/{name}.dds", b"texture")
            vehicle = scan_vehicle_archive(path, root / "work")
            self.assertEqual(vehicle.material_errors, ())
            self.assertEqual([record.key for record in vehicle.materials], ["interior", "replaced"])
            self.assertEqual(vehicle.materials[1].base_colour_reference, "modern.dds")
            self.assertIn("screen_canvas", vehicle.runtime_material_aliases)
            binding = ArchiveTextureBinding("interior", "interior", member, "cockpit_d.dds", "vehicles/car/cockpit_d.dds")
            layers = material_texture_layers_for_binding(vehicle, binding)
            self.assertEqual({layer.stage_key for layer in layers}, {"diffuseMap", "normalMap", "specularMap"})
            companions = companion_maps_for_binding(vehicle, binding)
            self.assertEqual({layer.member for layer in companions}, {
                "vehicles/car/cockpit_n.dds", "vehicles/car/cockpit_s.dds",
            })


if __name__ == "__main__":
    unittest.main()
