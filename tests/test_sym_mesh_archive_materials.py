from __future__ import annotations

import json
import os
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np

from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
    ArchiveMaterialPreviewLayer,
    ArchiveMaterialRecord,
    ArchiveTextureBinding,
    DaePart,
    GeometryInstance,
    LoadedDae,
    VehicleArchive,
    _blend_archive_preview_texture,
    _material_alias_groups_for_part,
    archive_materials_by_alias,
    archive_records_for_binding,
    archive_texture_choices_for_part,
    extract_archive_member,
    resolve_archive_texture_member,
    scan_vehicle_archive,
)


def test_shape_slot_uses_mapped_material_with_colliding_object_name(tmp_path, monkeypatch):
    from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

    legacy = ArchiveMaterialRecord("panel", "panel", "old_panel", "main.materials.json", "missing.dds")
    fitted = ArchiveMaterialRecord("current", "current", "panel", "main.materials.json", "current.dds")
    skin = replace(fitted, key="trim", name="trim", map_to="panel.skin.red", base_colour_reference="red.dds")
    archive = VehicleArchive(path=tmp_path / "car.zip", members=("current.dds", "red.dds"),
                             member_by_lower={name: name for name in ("current.dds", "red.dds")},
                             member_sizes={}, dae_members=(), materials=(legacy, fitted, skin), workspace=tmp_path)
    groups = [("panel", "panel-material")]
    monkeypatch.setattr(assets, "_material_alias_groups_for_part", lambda *args: groups)
    assert {choice.material_key for choice in archive_texture_choices_for_part(archive, None, None)} == {"current", "trim"}
    assert not archive.unresolved_texture_references
    groups[:] = [("old_panel",)]
    assert not archive_texture_choices_for_part(archive, None, None)
    assert archive.unresolved_texture_references == {"missing.dds"}


def test_empty_material_declaration_keeps_the_same_objects_authored_fields():
    def glass(folder, file, fields, archive=0):
        return ArchiveMaterialRecord("glass", "glass", "glass", f"vehicles/{folder}/{file}.materials.json",
                                     "", source_material={"name": "glass", "mapTo": "glass", **fields},
                                     archive_index=archive)

    from types import SimpleNamespace

    empty = glass("car", "empty", {"Stages": [{}, {}, {}, {}]})
    exterior = glass("car", "materials/glass", {"translucent": True, "Stages": [{"opacityMap": "mask.png"}]})
    solid = glass("other", "main", {})
    dependency = glass("car", "other", {}, archive=1)
    archive = SimpleNamespace(materials=(), surface_materials=(empty, exterior, solid, dependency))
    assert archive_materials_by_alias(archive, include_surfaces=True)["glass"] == [exterior, solid, dependency]


def test_archive_inventory_reuses_declarations_in_both_mount_orders(tmp_path, monkeypatch):
    from concurrent.futures import CancelledError
    from unittest.mock import Mock

    import pytest

    from beamxp.core import constants
    from mesh_segmentation_transform import archive_material_inventory as inventory

    monkeypatch.setattr(constants, 'USER_DATA_DIR', tmp_path / "data")
    source = tmp_path / "car.zip"
    common = tmp_path / "common.zip"
    def write(path, name):
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("car.dae", "<COLLADA/>")
            archive.writestr("main.materials.json", json.dumps({
                name: {"mapTo": "lamp", "Stages": [{"baseColorMap": f"/{name}.dds"}]},
                "glass": {"Stages": [{"baseColorFactor": [.1, .1, .1, 1]}]},
            }))
            archive.writestr("lights.jbeam", json.dumps({"part": {"glowMap": {
                "lamp": {"off": name, "simpleFunction": f"{name}_on"}}}}))
            archive.writestr("broken.materials.json", "{")
    write(source, "dash")
    write(common, "rear")
    read = Mock(wraps=inventory._read_inventory)
    monkeypatch.setattr(inventory, '_read_inventory', read)
    first = scan_vehicle_archive(source, tmp_path, (common,))
    assert first.material_switch_targets["lamp"] == ("dash",)
    assert len(first.material_errors) == 2
    second = scan_vehicle_archive(common, tmp_path, (source,), include_surface_materials=True)
    assert second.material_switch_targets["lamp"] == ("rear",)
    assert second.material_switch_triggers["lamp"] == ("rear_on",)
    assert second.material_errors == first.material_errors[::-1]
    assert [(r.key, r.archive_index) for r in second.surface_materials] == [
        ("rear", 0), ("glass", 0), ("dash", 1), ("glass", 1)]
    assert read.call_count == 2
    stamp = source.stat().st_mtime_ns
    write(source, "face")
    os.utime(source, ns=(stamp, stamp))
    def cancel():
        raise CancelledError()
    with pytest.raises(CancelledError):
        scan_vehicle_archive(source, tmp_path, (common,), cancel_check=cancel)
    changed = scan_vehicle_archive(source, tmp_path, (common,))
    assert changed.material_switch_targets["lamp"] == ("face",)
    assert read.call_count == 3


def _bound_surface_fixture(**kwargs) -> LoadedDae:
    """2026-11-01: Give material-lookup fixtures surfaces using their slots."""
    loaded = LoadedDae(**kwargs)
    root = loaded.tree.getroot()
    library = root.find('library_geometries')
    if library is None:
        library = ET.SubElement(root, 'library_geometries')
    for instance in root.iter("instance_geometry"):
        geometry_id = instance.get("url", "").lstrip("#")
        geometry = library.find(f"geometry[@id='{geometry_id}']")
        if geometry is None:
            geometry = ET.SubElement(library, 'geometry', id=geometry_id)
        loaded.geometries[geometry_id] = geometry
        mesh = ET.SubElement(geometry, "mesh")
        for binding in instance.iter("instance_material"):
            triangles = ET.SubElement(mesh, "triangles", material=binding.get("symbol", ""), count="1")
            ET.SubElement(triangles, "p").text = "0 1 2"
    return loaded


class SymMeshArchiveMaterialTests(unittest.TestCase):
    def test_material_lookups_follow_mounted_inputs_across_workspaces(self):
        material = ArchiveMaterialRecord("dash", "display", "display", "main.materials.json", "map.dds")
        surface = replace(material, key="screen", base_colour_reference="")
        wrapped = "deep/wrapper/vehicles/car/map.dds"
        other = "mod/vehicles/car/map.dds"
        archive = VehicleArchive(Path("car.zip"), (other, wrapped), {}, {}, (), (material,), Path("one"),
                                 member_archive_indices={wrapped: 0, other: 1}, surface_materials=(material, surface))
        another = replace(archive, workspace=Path("two"), unresolved_texture_references=set())
        binding = ArchiveTextureBinding("display", "dash", "main.materials.json", "map.dds", wrapped)
        reference = "/vehicles/car/map.dds"
        self.assertEqual(resolve_archive_texture_member(archive, reference, binding.materials_member), wrapped)
        self.assertEqual(resolve_archive_texture_member(another, reference, binding.materials_member), wrapped)
        self.assertIsNone(resolve_archive_texture_member(another, "/missing.dds", binding.materials_member))
        self.assertFalse(archive.unresolved_texture_references)
        aliases = archive_materials_by_alias(archive)
        self.assertIs(aliases, archive_materials_by_alias(another))
        self.assertEqual(aliases["display"], [material])
        self.assertEqual(archive_materials_by_alias(another, include_surfaces=True)["display"], [material, surface])
        records = archive_records_for_binding(archive, binding)
        self.assertEqual(records, [material])
        self.assertIs(records, archive_records_for_binding(another, binding))
        changed = replace(archive, materials=(surface,))
        self.assertEqual(archive_materials_by_alias(changed)["display"], [surface])
        self.assertEqual(archive_records_for_binding(changed, binding), ())

    def test_material_usage_is_scoped_to_each_geometry_instance(self) -> None:
        tree = ET.ElementTree(ET.fromstring('''<COLLADA>
          <library_materials>
            <material id="a" name="lamp_switch"/><material id="b" name="panel"/>
            <material id="unused" name="unrelated_colour"/>
          </library_materials>
          <library_visual_scenes><visual_scene><node id="part">
            <instance_geometry url="#first"><bind_material><technique_common>
              <instance_material symbol="shared" target="#a"/>
              <instance_material symbol="other" target="#unused"/>
            </technique_common></bind_material></instance_geometry>
            <instance_geometry url="#second"><bind_material><technique_common>
              <instance_material symbol="shared" target="#b"/>
              <instance_material symbol="other" target="#b"/>
              <instance_material symbol="empty" target="#unused"/>
            </technique_common></bind_material></instance_geometry>
          </node></visual_scene></library_visual_scenes>
        </COLLADA>'''))
        loaded = LoadedDae(path=Path('test.dae'), tree=tree, namespace='', unit_scale=1,
                           parts=[], geometries={
                               'first': ET.fromstring('<geometry><mesh><triangles material="shared" count="1"/></mesh></geometry>'),
                               'second': ET.fromstring('<geometry><mesh><polylist material="shared" count="1"/>'
                                                      '<polygons material="other" count="1"/>'
                                                      '<triangles material="empty" count="0"/></mesh></geometry>'),
                           })
        part = DaePart(key='part', label='part', node_id='part', node_name='part', matrix=np.eye(4),
                       instances=(GeometryInstance('first'), GeometryInstance('second')))
        before = ET.tostring(tree.getroot())
        self.assertEqual(_material_alias_groups_for_part(loaded, part),
                         (('lamp_switch', 'a', 'shared'), ('panel', 'b', 'shared'), ('panel', 'b', 'other')))
        self.assertEqual(before, ET.tostring(loaded.tree.getroot()))

    def test_runtime_only_material_aliases_are_indexed(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "runtime.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("vehicles/car/car.dae", "<COLLADA/>")
                archive.writestr(
                    "vehicles/car/main.materials.json",
                    """{
                      "car_screen_live": {
                        "name": "car_screen_live",
                        "mapTo": "car_screen_live",
                        "Stages": [{"colorMap": "@car_screen_canvas"}]
                      }
                    }""",
                )

            scanned = scan_vehicle_archive(archive_path, root / "scan")

        self.assertEqual(
            scanned.runtime_material_aliases,
            ("car_screen_canvas", "car_screen_live"),
        )
        self.assertEqual(scanned.materials, ())

    def test_beamng_sjson_materials_are_indexed(self) -> None:
        """Material discovery accepts the same comments/commas as BeamNG."""

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "runtime_sjson.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("vehicles/car/car.dae", "<COLLADA/>")
                archive.writestr(
                    "vehicles/car/screens.materials.json",
                    """{
                      // BeamNavigator paints this texture at runtime.
                      "car_nav_screen": {
                        "name": "car_nav_screen",
                        "mapTo": "car_nav_screen",
                        "Stages": [
                          { "colorMap": "@car_nav_screen", },
                        ],
                      },
                      /* Static siblings in the same file must survive too. */
                      "car_screen_frame": {
                        "name": "car_screen_frame",
                        "mapTo": "car_screen_frame",
                        "Stages": [
                          {
                            "baseColorMap":
                              "/vehicles/car/car_screen_frame_b.color.png",
                          },
                        ],
                      },
                    }""",
                )

            scanned = scan_vehicle_archive(archive_path, root / "scan")

        self.assertIn("car_nav_screen", scanned.runtime_material_aliases)
        self.assertEqual(
            [material.key for material in scanned.materials],
            ["car_screen_frame"],
        )
        self.assertEqual(scanned.material_errors, ())

    def test_source_glowmap_alias_wins_dependency_name_collision(self) -> None:
        """Generic glow handles in stock archives must not pollute a mod.

        Material names live in BeamNG's mounted namespace, but a source mod
        overrides dependencies.  Common glow handles such as ``auto_D`` occur
        in many vehicles; unioning every dependency's states makes one shifter
        a candidate for unrelated gauge atlases and loses its own UV-scoped
        state correction among them.
        """

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_zip = root / "source.zip"
            dependency_zip = root / "dependency.zip"
            with zipfile.ZipFile(source_zip, "w") as archive:
                archive.writestr("vehicles/mod/mod.dae", "<COLLADA/>")
                archive.writestr(
                    "vehicles/mod/mod.jbeam",
                    """{
                      "mod": {
                        "glowMap": {
                          "auto_D": {
                            "simpleFunction": "mod_gear",
                            "off": "mod_text",
                            "on": "mod_text_on"
                          }
                        }
                      }
                    }""",
                )
            with zipfile.ZipFile(dependency_zip, "w") as archive:
                archive.writestr(
                    "vehicles/common/common.jbeam",
                    """{
                      "common": {
                        "glowMap": {
                          "auto_D": {
                            "simpleFunction": "common_gear",
                            "off": "common_gauges",
                            "on": "common_gauges_on"
                          }
                        }
                      }
                    }""",
                )

            scanned = scan_vehicle_archive(
                source_zip,
                root / "scan",
                asset_archives=(dependency_zip,),
            )

        self.assertEqual(
            scanned.material_switch_targets["auto_d"],
            ("mod_text", "mod_text_on"),
        )
        self.assertEqual(
            [
                (state.state, state.material)
                for state in scanned.material_switch_states["auto_d"]
            ],
            [("off", "mod_text"), ("on", "mod_text_on")],
        )
        self.assertEqual(
            scanned.material_switch_triggers["auto_d"],
            ("mod_gear",),
        )

    def test_materials_and_textures_resolve_from_dependency_archives(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_zip = root / "source.zip"
            common_zip = root / "common.zip"
            with zipfile.ZipFile(source_zip, "w") as archive:
                archive.writestr(
                    "vehicles/mod/mod.dae",
                    """<COLLADA>
                      <library_materials>
                        <material id="Generic_racing_interior-material" name="Generic_racing_interior"/>
                      </library_materials>
                      <library_visual_scenes>
                        <visual_scene>
                          <node id="mod_switches" name="mod_switches">
                            <instance_geometry url="#Mesh_001-mesh">
                              <bind_material>
                                <technique_common>
                                  <instance_material
                                    symbol="Generic_racing_interior-material"
                                    target="#Generic_racing_interior-material"/>
                                </technique_common>
                              </bind_material>
                            </instance_geometry>
                          </node>
                        </visual_scene>
                      </library_visual_scenes>
                    </COLLADA>""",
                )
            with zipfile.ZipFile(common_zip, "w") as archive:
                archive.writestr(
                    "vehicles/common/racinginterior/main.materials.json",
                    """{
                      "Generic_racing_interior": {
                        "name": "Generic_racing_interior",
                        "mapTo": "Generic_racing_interior",
                        "Stages": [
                          {
                            "baseColorMap": "/vehicles/common/racinginterior/generic_racing_interior_b.color.png"
                          }
                        ]
                      }
                    }""",
                )
                archive.writestr(
                    "vehicles/common/racinginterior/generic_racing_interior_b.color.dds",
                    b"dds bytes",
                )

            tree = ET.ElementTree(
                ET.fromstring(
                    zipfile.ZipFile(source_zip).read("vehicles/mod/mod.dae")
                )
            )
            loaded = _bound_surface_fixture(
                path=Path("vehicles/mod/mod.dae"),
                tree=tree,
                namespace="",
                unit_scale=1.0,
                parts=[],
                geometries={},
            )
            part = DaePart(
                key="mod_switches",
                label="mod_switches",
                node_id="mod_switches",
                node_name="mod_switches",
                matrix=np.eye(4),
                instances=(GeometryInstance("Mesh_001-mesh"),),
            )
            archive = scan_vehicle_archive(
                source_zip,
                root / "workspace",
                asset_archives=[common_zip],
            )

            choices = archive_texture_choices_for_part(archive, loaded, part)

            self.assertEqual(len(choices), 1)
            self.assertEqual(choices[0].material_key, "Generic_racing_interior")
            self.assertEqual(
                choices[0].texture_member,
                "vehicles/common/racinginterior/generic_racing_interior_b.color.dds",
            )
            extracted = extract_archive_member(archive, choices[0].texture_member)
            self.assertEqual(extracted.read_bytes(), b"dds bytes")

    def test_skin_material_variants_match_base_dae_material(self) -> None:
        tree = ET.ElementTree(
            ET.fromstring(
                """<COLLADA>
                  <library_materials>
                    <material id="etk800_interior-material" name="etk800_interior"/>
                  </library_materials>
                  <library_geometries>
                    <geometry id="Mesh_139-mesh"/>
                  </library_geometries>
                  <library_visual_scenes>
                    <visual_scene>
                      <node id="etk800_dash" name="etk800_dash">
                        <instance_geometry url="#Mesh_139-mesh">
                          <bind_material>
                            <technique_common>
                              <instance_material
                                symbol="etk800_interior-material"
                                target="#etk800_interior-material"/>
                            </technique_common>
                          </bind_material>
                        </instance_geometry>
                      </node>
                    </visual_scene>
                  </library_visual_scenes>
                </COLLADA>"""
            )
        )
        loaded = _bound_surface_fixture(
            path=Path("vehicles/etk800/etk800.dae"),
            tree=tree,
            namespace="",
            unit_scale=1.0,
            parts=[],
            geometries={},
        )
        part = DaePart(
            key="etk800_dash",
            label="etk800_dash",
            node_id="etk800_dash",
            node_name="etk800_dash",
            matrix=np.eye(4),
            instances=(GeometryInstance("Mesh_139-mesh"),),
        )
        texture_members = (
            "vehicles/etk800/etk800_interior_black_b.color.DDS",
            "vehicles/etk800/etk800_interior_beige_b.color.DDS",
            "vehicles/etk800/etk800_interior_brown_b.color.DDS",
        )
        archive = VehicleArchive(
            path=Path("etk800.zip"),
            members=texture_members,
            member_by_lower={member.lower(): member for member in texture_members},
            member_sizes={},
            dae_members=("vehicles/etk800/etk800.dae",),
            materials=(
                ArchiveMaterialRecord(
                    key="etk800_interior",
                    name="etk800_interior",
                    map_to="etk800_interior",
                    materials_member="vehicles/etk800/main.materials.json",
                    base_colour_reference="/vehicles/etk800/etk800_interior_black_b.color.png",
                ),
                ArchiveMaterialRecord(
                    key="etk800_interior.skin_interior.beige",
                    name="etk800_interior.skin_interior.beige",
                    map_to="etk800_interior.skin_interior.beige",
                    materials_member="vehicles/etk800/skin.materials.json",
                    base_colour_reference="/vehicles/etk800/etk800_interior_beige_b.color.png",
                    preview_layers=(
                        ArchiveMaterialPreviewLayer(
                            base_colour_reference="/vehicles/etk800/etk800_interior_beige_b.color.png",
                            base_colour_factor=(0.25, 0.25, 0.25, 1.0),
                            opacity_reference="/vehicles/etk800/etk800_interior_c.data.png",
                        ),
                    ),
                ),
                ArchiveMaterialRecord(
                    key="etk800_interior.skin_interior.brown",
                    name="etk800_interior.skin_interior.brown",
                    map_to="etk800_interior.skin_interior.brown",
                    materials_member="vehicles/etk800/skin.materials.json",
                    base_colour_reference="/vehicles/etk800/etk800_interior_brown_b.color.png",
                ),
            ),
            workspace=Path("."),
        )

        choices = archive_texture_choices_for_part(archive, loaded, part)

        self.assertEqual(
            [choice.material_key for choice in choices],
            [
                "etk800_interior",
                "etk800_interior.skin_interior.beige",
                "etk800_interior.skin_interior.brown",
            ],
        )
        self.assertEqual(len(choices[1].preview_layers), 1)

        from mesh_segmentation_transform.preview_skin_materials import (
            fitted_skin_archive,
        )

        def fitted(suffixes):
            scoped = fitted_skin_archive(archive, loaded, [part], suffixes)
            return [choice.material_key for choice in archive_texture_choices_for_part(scoped, loaded, part)]

        self.assertEqual(fitted([]), ['etk800_interior'])
        self.assertEqual(fitted(['.skin_interior.absent']), ['etk800_interior'])
        self.assertEqual(fitted(['.skin_interior.beige', '.skin_interior.brown']),
                         ['etk800_interior.skin_interior.brown'])
        # 2026-12-01: A real state switch and an explicitly bound variant remain
        # reachable even when a different skin was fitted through the slot tree.
        archive.material_switch_targets['etk800_interior'] = ('etk800_interior.skin_interior.beige',)
        self.assertEqual(fitted(['.skin_interior.brown']),
                         ['etk800_interior.skin_interior.beige', 'etk800_interior.skin_interior.brown'])
        self.assertEqual(len(archive_texture_choices_for_part(archive, loaded, part)), 3)
        archive.material_switch_targets.clear()
        from dataclasses import replace
        from unittest.mock import patch

        from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets

        explicit = replace(part, key='trim')
        def groups(_loaded, mesh):
            return (('etk800_interior.skin_interior.beige',),) if mesh.key == 'trim' else (('etk800_interior',),)
        with patch.object(assets, '_material_alias_groups_for_part', groups):
            scoped = fitted_skin_archive(archive, loaded, [part, explicit], [])
            self.assertEqual([choice.material_key for choice in archive_texture_choices_for_part(scoped, loaded, part)],
                             ['etk800_interior'])
            self.assertEqual([choice.material_key for choice in archive_texture_choices_for_part(scoped, loaded, explicit)],
                             ['etk800_interior.skin_interior.beige'])
            self.assertTrue(scoped.preview_skin_exclusions)
        skin_only = replace(archive, materials=archive.materials[1:])
        fallback = fitted_skin_archive(skin_only, loaded, [part], [])
        self.assertEqual([choice.material_key for choice in archive_texture_choices_for_part(fallback, loaded, part)],
                         ['etk800_interior.skin_interior.beige'])
        no_variants = replace(archive, materials=archive.materials[:1])
        self.assertIs(fitted_skin_archive(no_variants, loaded, [part], []), no_variants)

    def test_runtime_state_material_variants_match_base_dae_material(self) -> None:
        tree = ET.ElementTree(
            ET.fromstring(
                """<COLLADA>
                  <library_materials>
                    <material id="lc500_centralscreen-material" name="lc500_centralscreen"/>
                  </library_materials>
                  <library_visual_scenes>
                    <visual_scene>
                      <node id="lc500_shifter" name="lc500_shifter">
                        <instance_geometry url="#Mesh_001-mesh">
                          <bind_material>
                            <technique_common>
                              <instance_material
                                symbol="lc500_centralscreen-material"
                                target="#lc500_centralscreen-material"/>
                            </technique_common>
                          </bind_material>
                        </instance_geometry>
                      </node>
                    </visual_scene>
                  </library_visual_scenes>
                </COLLADA>"""
            )
        )
        loaded = _bound_surface_fixture(
            path=Path("vehicles/lc500/lc500.dae"),
            tree=tree,
            namespace="",
            unit_scale=1.0,
            parts=[],
            geometries={},
        )
        part = DaePart(
            key="lc500_shifter",
            label="lc500_shifter",
            node_id="lc500_shifter",
            node_name="lc500_shifter",
            matrix=np.eye(4),
            instances=(GeometryInstance("Mesh_001-mesh"),),
        )
        archive = VehicleArchive(
            path=Path("lc500.zip"),
            members=("vehicles/lc500/textures/lc500_bootscreen.png",),
            member_by_lower={
                "vehicles/lc500/textures/lc500_bootscreen.png": "vehicles/lc500/textures/lc500_bootscreen.png",
            },
            member_sizes={},
            dae_members=("vehicles/lc500/lc500.dae",),
            materials=(
                ArchiveMaterialRecord(
                    key="lc500_centralscreen_on",
                    name="lc500_centralscreen_on",
                    map_to="lc500_centralscreen_on",
                    materials_member="vehicles/lc500/main.materials.json",
                    base_colour_reference="/vehicles/lc500/textures/lc500_bootscreen.png",
                ),
            ),
            workspace=Path("."),
        )

        choices = archive_texture_choices_for_part(archive, loaded, part)

        self.assertEqual([choice.material_key for choice in choices], ["lc500_centralscreen_on"])

    def test_glowmap_switch_targets_match_unrelated_lit_material_name(self) -> None:
        tree = ET.ElementTree(
            ET.fromstring(
                """<COLLADA>
                  <library_materials>
                    <material id="lc500_intlowbeam-material" name="lc500_intlowbeam"/>
                  </library_materials>
                  <library_visual_scenes>
                    <visual_scene>
                      <node id="lc500_interior" name="lc500_interior">
                        <instance_geometry url="#Mesh_001-mesh">
                          <bind_material>
                            <technique_common>
                              <instance_material
                                symbol="lc500_intlowbeam-material"
                                target="#lc500_intlowbeam-material"/>
                            </technique_common>
                          </bind_material>
                        </instance_geometry>
                      </node>
                    </visual_scene>
                  </library_visual_scenes>
                </COLLADA>"""
            )
        )
        loaded = _bound_surface_fixture(
            path=Path("vehicles/lc500/lc500.dae"),
            tree=tree,
            namespace="",
            unit_scale=1.0,
            parts=[],
            geometries={},
        )
        part = DaePart(
            key="lc500_interior",
            label="lc500_interior",
            node_id="lc500_interior",
            node_name="lc500_interior",
            matrix=np.eye(4),
            instances=(GeometryInstance("Mesh_001-mesh"),),
        )
        archive = VehicleArchive(
            path=Path("lc500.zip"),
            members=("vehicles/lc500/textures/dashlights.png",),
            member_by_lower={
                "vehicles/lc500/textures/dashlights.png": "vehicles/lc500/textures/dashlights.png",
            },
            member_sizes={},
            dae_members=("vehicles/lc500/lc500.dae",),
            materials=(
                ArchiveMaterialRecord(
                    key="lc500_dashlights",
                    name="lc500_dashlights",
                    map_to="lc500_dashlights",
                    materials_member="vehicles/lc500/main.materials.json",
                    base_colour_reference="/vehicles/lc500/textures/dashlights.png",
                ),
            ),
            workspace=Path("."),
            material_switch_targets={
                "lc500_intlowbeam": ("invis", "lc500_dashlights"),
            },
        )

        choices = archive_texture_choices_for_part(archive, loaded, part)

        self.assertEqual([choice.material_key for choice in choices], ["lc500_dashlights"])

    def test_shared_glowmap_target_keeps_every_dae_material_binding(self) -> None:
        tree = ET.ElementTree(
            ET.fromstring(
                """<COLLADA>
                  <library_materials>
                    <material id="lc500_intsignal_L-material" name="lc500_intsignal_L"/>
                    <material id="lc500_intsignal_R-material" name="lc500_intsignal_R"/>
                  </library_materials>
                  <library_visual_scenes>
                    <visual_scene>
                      <node id="lc500_interior" name="lc500_interior">
                        <instance_geometry url="#Mesh_001-mesh">
                          <bind_material>
                            <technique_common>
                              <instance_material
                                symbol="lc500_intsignal_L-material"
                                target="#lc500_intsignal_L-material"/>
                              <instance_material
                                symbol="lc500_intsignal_R-material"
                                target="#lc500_intsignal_R-material"/>
                            </technique_common>
                          </bind_material>
                        </instance_geometry>
                      </node>
                    </visual_scene>
                  </library_visual_scenes>
                </COLLADA>"""
            )
        )
        loaded = _bound_surface_fixture(
            path=Path("vehicles/lc500/lc500.dae"),
            tree=tree,
            namespace="",
            unit_scale=1.0,
            parts=[],
            geometries={},
        )
        part = DaePart(
            key="lc500_interior",
            label="lc500_interior",
            node_id="lc500_interior",
            node_name="lc500_interior",
            matrix=np.eye(4),
            instances=(GeometryInstance("Mesh_001-mesh"),),
        )
        texture_member = "vehicles/lc500/textures/dashlights.png"
        archive = VehicleArchive(
            path=Path("lc500.zip"),
            members=(texture_member,),
            member_by_lower={texture_member: texture_member},
            member_sizes={},
            dae_members=("vehicles/lc500/lc500.dae",),
            materials=(
                ArchiveMaterialRecord(
                    key="lc500_dashlights",
                    name="lc500_dashlights",
                    map_to="lc500_dashlights",
                    materials_member="vehicles/lc500/main.materials.json",
                    base_colour_reference=f"/{texture_member}",
                ),
            ),
            workspace=Path("."),
            material_switch_targets={
                "lc500_intsignal_l": ("invis", "lc500_dashlights"),
                "lc500_intsignal_r": ("invis", "lc500_dashlights"),
            },
        )

        choices = archive_texture_choices_for_part(archive, loaded, part)

        self.assertEqual(
            [choice.dae_material for choice in choices],
            ["lc500_intsignal_L", "lc500_intsignal_R"],
        )
        self.assertEqual(
            [choice.material_key for choice in choices],
            ["lc500_dashlights", "lc500_dashlights"],
        )

    def test_emissive_only_material_is_indexed_as_texture_choice(self) -> None:
        with TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            archive_path = workspace / "lc500.zip"
            with zipfile.ZipFile(archive_path, "w") as zf:
                zf.writestr(
                    "vehicles/lc500/main.materials.json",
                    """{
                      "lc500_gauges_needle_on": {
                        "name": "lc500_gauges_needle_on",
                        "mapTo": "lc500_gauges_needle_on",
                        "class": "Material",
                        "Stages": [
                          {
                            "emissiveMap": "/vehicles/lc500/textures/lc500_gauges_needle.png",
                            "opacityMap": "/vehicles/lc500/textures/lc500_gauges_needle.png"
                          }
                        ]
                      }
                    }""",
                )
                zf.writestr("vehicles/lc500/textures/lc500_gauges_needle.png", b"png")
                zf.writestr("vehicles/lc500/lc500.dae", "<COLLADA/>")
                zf.writestr(
                    "vehicles/lc500/lc500.jbeam",
                    """{
                      "lc500": {
                        "glowMap": {
                          "lc500_gauges_needle": {
                            "simpleFunction": "running",
                            "off": "invis",
                            "on": "lc500_gauges_needle_on"
                          },
                          "lc500_centralscreen": {
                            "simpleFunction": {"ignitionLevel": 0.5},
                            "off": "lc500_screens_off",
                            "on": "lc500_centralscreen_on",
                            "on_intense": "lc500_GPS"
                          }
                        }
                      }
                    }""",
                )

            archive = scan_vehicle_archive(archive_path, workspace / "scan")

        self.assertEqual(
            [record.key for record in archive.materials],
            ["lc500_gauges_needle_on"],
        )
        self.assertEqual(
            archive.material_switch_targets["lc500_gauges_needle"],
            ("invis", "lc500_gauges_needle_on"),
        )
        self.assertEqual(
            [
                (state.state, state.material)
                for state in archive.material_switch_states["lc500_gauges_needle"]
            ],
            [("off", "invis"), ("on", "lc500_gauges_needle_on")],
        )
        self.assertEqual(
            archive.material_switch_triggers["lc500_gauges_needle"],
            ("running",),
        )
        self.assertEqual(
            archive.material_switch_triggers["lc500_centralscreen"],
            ("ignitionLevel",),
        )

    def test_blender_duplicate_material_suffix_matches_base_material_once(self) -> None:
        tree = ET.ElementTree(
            ET.fromstring(
                """<COLLADA>
                  <library_materials>
                    <material id="lc500_paint_001-material" name="lc500_paint.001"/>
                  </library_materials>
                  <library_visual_scenes>
                    <visual_scene>
                      <node id="lc500_bumper_F_001" name="lc500_bumper_F.001">
                        <instance_geometry url="#bumper_f_high_003-mesh">
                          <bind_material>
                            <technique_common>
                              <instance_material
                                symbol="lc500_paint_001-material"
                                target="#lc500_paint_001-material"/>
                            </technique_common>
                          </bind_material>
                        </instance_geometry>
                      </node>
                    </visual_scene>
                  </library_visual_scenes>
                </COLLADA>"""
            )
        )
        loaded = _bound_surface_fixture(
            path=Path("vehicles/lc500/lc500.dae"),
            tree=tree,
            namespace="",
            unit_scale=1.0,
            parts=[],
            geometries={},
        )
        part = DaePart(
            key="lc500_bumper_F_001",
            label="lc500_bumper_F.001",
            node_id="lc500_bumper_F_001",
            node_name="lc500_bumper_F.001",
            matrix=np.eye(4),
            instances=(GeometryInstance("bumper_f_high_003-mesh"),),
        )
        archive = VehicleArchive(
            path=Path("lc500.zip"),
            members=("vehicles/lc500/textures/pbr/midsize_main_c.data.DDS",),
            member_by_lower={
                "vehicles/lc500/textures/pbr/midsize_main_c.data.dds": "vehicles/lc500/textures/pbr/midsize_main_c.data.DDS",
            },
            member_sizes={},
            dae_members=("vehicles/lc500/lc500.dae",),
            materials=(
                ArchiveMaterialRecord(
                    key="lc500_paint",
                    name="lc500_paint",
                    map_to="lc500_paint",
                    materials_member="vehicles/lc500/main.materials.json",
                    base_colour_reference="/vehicles/lc500/textures/pbr/midsize_main_c.data.DDS",
                ),
            ),
            workspace=Path("."),
        )

        choices = archive_texture_choices_for_part(archive, loaded, part)

        self.assertEqual([choice.material_key for choice in choices], ["lc500_paint"])

    def test_preview_texture_layers_are_baked_for_blender(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow is required for layered preview baking")

        with TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            base = workspace / "vehicles/bolide/bolide_interior_b.color.DDS"
            mask = workspace / "vehicles/bolide/bolide_interior_c.data.DDS"
            base.parent.mkdir(parents=True)
            Image.new("RGBA", (1, 1), (200, 160, 120, 255)).save(base)
            Image.new("L", (1, 1), 255).save(mask)
            source_zip = workspace / "bolide.zip"
            with zipfile.ZipFile(source_zip, "w") as source:
                source.write(base, base.relative_to(workspace).as_posix())
                source.write(mask, mask.relative_to(workspace).as_posix())

            archive = VehicleArchive(
                path=source_zip,
                members=(
                    "vehicles/bolide/bolide_interior_b.color.DDS",
                    "vehicles/bolide/bolide_interior_c.data.DDS",
                ),
                member_by_lower={
                    "vehicles/bolide/bolide_interior_b.color.dds": "vehicles/bolide/bolide_interior_b.color.DDS",
                    "vehicles/bolide/bolide_interior_c.data.dds": "vehicles/bolide/bolide_interior_c.data.DDS",
                },
                member_sizes={
                    "vehicles/bolide/bolide_interior_b.color.DDS": base.stat().st_size,
                    "vehicles/bolide/bolide_interior_c.data.DDS": mask.stat().st_size,
                },
                dae_members=("vehicles/bolide/bolide.dae",),
                materials=(),
                workspace=workspace,
            )
            binding = ArchiveTextureBinding(
                dae_material="bolide_interior",
                material_key="bolide_interior",
                materials_member="vehicles/bolide/main.materials.json",
                texture_reference="/vehicles/bolide/bolide_interior_b.color.png",
                texture_member="vehicles/bolide/bolide_interior_b.color.DDS",
                preview_layers=(
                    ArchiveMaterialPreviewLayer(
                        base_colour_reference="/vehicles/bolide/bolide_interior_b.color.png",
                        base_colour_factor=(0.25, 0.25, 0.25, 1.0),
                        opacity_reference="/vehicles/bolide/bolide_interior_c.data.png",
                    ),
                ),
            )

            output = _blend_archive_preview_texture(base, archive, binding)

            self.assertNotEqual(output, base)
            with Image.open(output) as image:
                self.assertEqual(image.convert("RGBA").getpixel((0, 0)), (50, 40, 30, 255))

    def test_shared_base_texture_variants_survive_when_preview_layers_differ(self) -> None:
        tree = ET.ElementTree(
            ET.fromstring(
                """<COLLADA>
                  <library_materials>
                    <material id="bolide_interior-material" name="bolide_interior"/>
                  </library_materials>
                  <library_visual_scenes>
                    <visual_scene>
                      <node id="bolide_dash" name="bolide_dash">
                        <instance_geometry url="#Mesh_030-mesh">
                          <bind_material>
                            <technique_common>
                              <instance_material
                                symbol="bolide_interior-material"
                                target="#bolide_interior-material"/>
                            </technique_common>
                          </bind_material>
                        </instance_geometry>
                      </node>
                    </visual_scene>
                  </library_visual_scenes>
                </COLLADA>"""
            )
        )
        loaded = _bound_surface_fixture(
            path=Path("vehicles/bolide/bolide.dae"),
            tree=tree,
            namespace="",
            unit_scale=1.0,
            parts=[],
            geometries={},
        )
        part = DaePart(
            key="bolide_dash",
            label="bolide_dash",
            node_id="bolide_dash",
            node_name="bolide_dash",
            matrix=np.eye(4),
            instances=(GeometryInstance("Mesh_030-mesh"),),
        )
        archive = VehicleArchive(
            path=Path("bolide.zip"),
            members=("vehicles/bolide/bolide_interior_b.color.DDS",),
            member_by_lower={
                "vehicles/bolide/bolide_interior_b.color.dds": "vehicles/bolide/bolide_interior_b.color.DDS",
            },
            member_sizes={},
            dae_members=("vehicles/bolide/bolide.dae",),
            materials=(
                ArchiveMaterialRecord(
                    key="bolide_interior",
                    name="bolide_interior",
                    map_to="bolide_interior",
                    materials_member="vehicles/bolide/main.materials.json",
                    base_colour_reference="/vehicles/bolide/bolide_interior_b.color.png",
                    preview_layers=(
                        ArchiveMaterialPreviewLayer(
                            base_colour_reference="/vehicles/bolide/bolide_interior_b.color.png",
                            base_colour_factor=(0.25, 0.25, 0.25, 1.0),
                            opacity_reference="/vehicles/bolide/bolide_interior_c.data.png",
                        ),
                    ),
                ),
                ArchiveMaterialRecord(
                    key="bolide_interior.skin_interior.cream",
                    name="bolide_interior.skin_interior.cream",
                    map_to="bolide_interior.skin_interior.cream",
                    materials_member="vehicles/bolide/skin.materials.json",
                    base_colour_reference="/vehicles/bolide/bolide_interior_b.color.png",
                    preview_layers=(
                        ArchiveMaterialPreviewLayer(
                            base_colour_reference="/vehicles/bolide/bolide_interior_b.color.png",
                            base_colour_factor=(0.8, 0.7, 0.6, 1.0),
                            opacity_reference="/vehicles/bolide/bolide_interior_c.data.png",
                        ),
                    ),
                ),
            ),
            workspace=Path("."),
        )

        choices = archive_texture_choices_for_part(archive, loaded, part)

        self.assertEqual(
            [choice.material_key for choice in choices],
            ["bolide_interior", "bolide_interior.skin_interior.cream"],
        )



class OpacityFallbackChoiceTests(unittest.TestCase):
    """2026-10-22: the Percheron's ``percheron_chrome`` badge has no colour
    texture -- PERCHERON is its opacity cut-out and normal relief -- so the
    opacity map is searched, but only for a part with nothing else to search."""

    MEMBERS = (
        "vehicles/truck/truck_logo_op.data.dds",
        "vehicles/truck/truck_logo_nm.normal.dds",
        "vehicles/truck/truck_paint_b.color.dds",
    )

    def test_a_colourless_material_is_indexed_through_its_opacity_map(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "truck.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("vehicles/truck/truck.dae", "<COLLADA/>")
                for member in self.MEMBERS:
                    archive.writestr(member, b"dds")
                archive.writestr(
                    "vehicles/truck/main.materials.json",
                    """{
                      "truck_chrome": {
                        "name": "truck_chrome", "mapTo": "truck_chrome",
                        "Stages": [{
                          "baseColorFactor": [0.8, 0.8, 0.8, 1],
                          "normalMap": "/vehicles/truck/truck_logo_nm.normal.png",
                          "opacityMap": "/vehicles/truck/truck_logo_op.data.png"
                        }]
                      },
                      "truck_plastic": {
                        "name": "truck_plastic", "mapTo": "truck_plastic",
                        "Stages": [{"baseColorFactor": [0.1, 0.1, 0.1, 1]}]
                      }
                    }""",
                )
            scanned = scan_vehicle_archive(archive_path, root / "scan")

        self.assertEqual(
            [(record.key, record.base_colour_reference, record.opacity_fallback)
             for record in scanned.materials],
            [("truck_chrome", "/vehicles/truck/truck_logo_op.data.png", True)],
        )

    @staticmethod
    def _part(*materials: str) -> tuple[LoadedDae, DaePart]:
        library = "".join(
            f'<material id="{material}-material" name="{material}"/>' for material in materials
        )
        bindings = "".join(
            f'<instance_material symbol="{material}-material" target="#{material}-material"/>'
            for material in materials
        )
        tree = ET.ElementTree(ET.fromstring(
            f"""<COLLADA>
              <library_materials>{library}</library_materials>
              <library_geometries><geometry id="Mesh_1-mesh"/></library_geometries>
              <library_visual_scenes><visual_scene>
                <node id="truck_badge" name="truck_badge">
                  <instance_geometry url="#Mesh_1-mesh">
                    <bind_material><technique_common>{bindings}</technique_common></bind_material>
                  </instance_geometry>
                </node>
              </visual_scene></library_visual_scenes>
            </COLLADA>"""
        ))
        loaded = _bound_surface_fixture(
            path=Path("vehicles/truck/truck.dae"), tree=tree, namespace="",
            unit_scale=1.0, parts=[], geometries={},
        )
        part = DaePart(
            key="truck_badge", label="truck_badge", node_id="truck_badge",
            node_name="truck_badge", matrix=np.eye(4),
            instances=(GeometryInstance("Mesh_1-mesh"),),
        )
        return loaded, part

    def _archive(self) -> VehicleArchive:
        return VehicleArchive(
            path=Path("truck.zip"),
            members=self.MEMBERS,
            member_by_lower={member.lower(): member for member in self.MEMBERS},
            member_sizes={},
            dae_members=("vehicles/truck/truck.dae",),
            materials=(
                ArchiveMaterialRecord(
                    key="truck_chrome", name="truck_chrome", map_to="truck_chrome",
                    materials_member="vehicles/truck/main.materials.json",
                    base_colour_reference="/vehicles/truck/truck_logo_op.data.png",
                    opacity_fallback=True,
                ),
                ArchiveMaterialRecord(
                    key="truck_paint", name="truck_paint", map_to="truck_paint",
                    materials_member="vehicles/truck/main.materials.json",
                    base_colour_reference="/vehicles/truck/truck_paint_b.color.png",
                ),
            ),
            workspace=Path("."),
        )

    def test_a_part_with_nothing_else_to_search_falls_back_to_opacity(self) -> None:
        loaded, part = self._part("truck_chrome")
        choices = archive_texture_choices_for_part(self._archive(), loaded, part)
        self.assertEqual(
            [(choice.material_key, choice.texture_member) for choice in choices],
            [("truck_chrome", "vehicles/truck/truck_logo_op.data.dds")],
        )

    def test_a_part_with_a_colour_layer_never_reaches_the_fallback(self) -> None:
        loaded, part = self._part("truck_paint", "truck_chrome")
        choices = archive_texture_choices_for_part(self._archive(), loaded, part)
        self.assertEqual([choice.material_key for choice in choices], ["truck_paint"])

    def test_unused_colour_slot_does_not_suppress_used_opacity_material(self) -> None:
        loaded, part = self._part("truck_paint", "truck_chrome")
        mesh = loaded.geometries['Mesh_1-mesh'].find('mesh')
        mesh.remove(mesh.find("triangles[@material='truck_paint-material']"))
        choices = archive_texture_choices_for_part(self._archive(), loaded, part)
        self.assertEqual([(choice.material_key, choice.texture_member) for choice in choices],
                         [('truck_chrome', 'vehicles/truck/truck_logo_op.data.dds')])

    def test_a_fallback_record_is_never_another_states_detection_map(self) -> None:
        from mesh_segmentation_transform.mirror_texture_for_rhd import (
            _material_state_detection_maps,
        )

        archive = self._archive()
        record = next(record for record in archive.materials if record.opacity_fallback)
        replaced = ArchiveMaterialRecord(
            key=record.key, name=record.name, map_to=record.map_to,
            materials_member=record.materials_member,
            base_colour_reference=record.base_colour_reference,
            source_material={"Stages": [{"opacityMap": record.base_colour_reference}]},
            opacity_fallback=True,
        )
        self.assertEqual(
            _material_state_detection_maps(archive, [replaced], "on", "other.dds", set()), []
        )


class ExtensionlessTextureReferenceTests(unittest.TestCase):
    """A material may name a texture without naming its file type.

    The Audi R8's `r8_intsym` points at
    `/vehicles/r8/aud_r8v10plus_16_symbols_001_diff` and the engine renders the
    `.png` beside it -- `resourceChecker/resourceUtil.lua` lists the extensions
    it treats as variants of one stem. We used to expand extensions only when
    the reference already carried one, so a bare stem resolved to nothing and
    the caller skipped the layer silently: 31 references on the R8, including
    both interior symbol atlases, so the console lettering shipped mirrored.
    """

    def _archive(self, members, root):
        archive_path = root / "textures.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("vehicles/car/car.dae", "<COLLADA/>")
            for member in members:
                archive.writestr(member, b"x")
        return scan_vehicle_archive(archive_path, root / "scan")

    def _resolve(self, members, reference):
        with TemporaryDirectory() as temporary:
            scanned = self._archive(members, Path(temporary))
            resolved = resolve_archive_texture_member(
                scanned, reference, "vehicles/car/main.materials.json"
            )
            return resolved, sorted(scanned.unresolved_texture_references)

    def test_a_bare_stem_finds_the_png_beside_it(self) -> None:
        resolved, unresolved = self._resolve(
            ["vehicles/car/symbols_001_diff.png"], "/vehicles/car/symbols_001_diff"
        )
        self.assertEqual(resolved, "vehicles/car/symbols_001_diff.png")
        self.assertEqual(unresolved, [])

    def test_a_cooked_dds_still_wins_over_its_source(self) -> None:
        # Unchanged precedence: .dds has always been tried first.
        resolved, _ = self._resolve(
            ["vehicles/car/symbols.png", "vehicles/car/symbols.dds"],
            "/vehicles/car/symbols",
        )
        self.assertEqual(resolved, "vehicles/car/symbols.dds")

    def test_an_explicit_extension_is_honoured_before_any_expansion(self) -> None:
        # The reference itself is candidate one, so naming .png gets the .png
        # even though .dds leads the expanded alternatives.
        resolved, _ = self._resolve(
            ["vehicles/car/paint.dds", "vehicles/car/paint.png"],
            "/vehicles/car/paint.png",
        )
        self.assertEqual(resolved, "vehicles/car/paint.png")

    def test_an_explicit_extension_still_falls_back_to_the_cooked_file(self) -> None:
        # The png-to-dds alias, unchanged: new candidates are only ever
        # appended behind the ones that already resolved.
        resolved, _ = self._resolve(
            ["vehicles/car/paint.dds"], "/vehicles/car/paint.png"
        )
        self.assertEqual(resolved, "vehicles/car/paint.dds")

    def test_bmp_is_accepted(self) -> None:
        resolved, _ = self._resolve(
            ["vehicles/car/decal.bmp"], "/vehicles/car/decal"
        )
        self.assertEqual(resolved, "vehicles/car/decal.bmp")

    def test_a_bare_stem_does_not_guess_texture_cooker_names(self) -> None:
        # `.color.png` / `.normal.png` / `.data.png` name a cooker source beside
        # its cooked .dds, always on a path that already carries an extension
        # (editor/materialEditor.lua pairs them that way). The same file raises
        # "Mapped texture is missing file extension" for a bare stem, so BeamNG
        # treats that as a defect it tolerates -- not a stem to try cooker names
        # against. Guessing them would invent a rule the engine does not have
        # and triple the candidates, each one a full archive scan on a miss.
        resolved, _ = self._resolve(
            ["vehicles/car/badge.color.png"], "/vehicles/car/badge"
        )
        self.assertIsNone(resolved)

    def test_a_non_image_suffix_is_treated_as_part_of_the_stem(self) -> None:
        resolved, _ = self._resolve(
            ["vehicles/car/atlas.v2.png"], "/vehicles/car/atlas.v2"
        )
        self.assertEqual(resolved, "vehicles/car/atlas.v2.png")

    def test_a_reference_with_no_file_is_recorded_not_swallowed(self) -> None:
        resolved, unresolved = self._resolve(
            ["vehicles/car/other.png"], "/vehicles/car/missing"
        )
        self.assertIsNone(resolved)
        self.assertEqual(unresolved, ["/vehicles/car/missing"])

    def test_a_runtime_alias_is_not_a_failure(self) -> None:
        # `@name` is painted by the game at runtime and ships no file.
        resolved, unresolved = self._resolve(
            ["vehicles/car/other.png"], "@car_screen_canvas"
        )
        self.assertIsNone(resolved)
        self.assertEqual(unresolved, [])



if __name__ == "__main__":
    unittest.main()
