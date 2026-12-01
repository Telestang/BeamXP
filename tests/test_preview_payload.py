from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from beamxp import hand_drive_core as core


def obj(object_id: str, x: float) -> core.DaeObject:
    return core.DaeObject(
        id=object_id,
        name=object_id,
        dae_path="vehicle.dae",
        x=x,
        y=0.0,
        z=0.8,
        geometry_ids=(),
    )


def part(part_id: str, slot_type: str, mesh: str, x: float) -> str:
    """A part whose single flexbody row places its mesh at x."""
    return (
        f'"{part_id}": {{\n'
        f'"slotType": "{slot_type}",\n'
        '"flexbodies": [\n'
        '    ["mesh", "[group]:"],\n'
        f'    ["{mesh}", [], [], {{"pos":{{"x":{x}, "y":0, "z":0}}}}],\n'
        "],\n"
        "}"
    )


CAR = (
    '"car": {\n'
    '"slotType": "main",\n'
    '"slots": [\n'
    '    ["type", "default", "description"],\n'
    '    ["panel_L", "panel_L", "panel_L"],\n'
    '    ["panel_R", "panel_R", "panel_R"]\n'
    "]\n"
    "}"
)

PARTS = {
    "car": (CAR, "car.jbeam"),
    "panel_L": (part("panel_L", "panel_L", "mesh_L", 0.7), "doors.jbeam"),
    "panel_R": (part("panel_R", "panel_R", "mesh_R", -0.7), "doors.jbeam"),
}


def context(root: Path) -> core.VehicleContext:
    # The payload copies each referenced DAE out of the source zip at the end,
    # so the zip has to exist -- its contents never reach these assertions.
    source_zip = root / "test.zip"
    if not source_zip.exists():
        with zipfile.ZipFile(source_zip, "w") as archive:
            archive.writestr("vehicle.dae", "<COLLADA/>")
    ctx = core.VehicleContext(
        source_zip=source_zip,
        vehicle_id="acme",
        vehicle_path="vehicles/acme",
        dae_paths=[],
        variants={"trim": core.VariantInfo("trim", "trim.pc", None, "trim")},
        objects={"mesh_L": obj("mesh_L", 0.7), "mesh_R": obj("mesh_R", -0.7)},
        preview_by_id={},
        jbeam_texts={},
        node_positions={},
        project_dir=root,
        part_body_index=PARTS,
    )
    ctx.pc_cache["trim.pc"] = {
        "mainPartName": "car",
        "parts": {"panel_L": "panel_L", "panel_R": "panel_R"},
    }
    return ctx


def conversion_with(modes: dict[str, dict[str, object]]) -> dict[str, object]:
    ctx_conversion = {
        # Stated rather than detected: hand detection reads geometry this
        # synthetic vehicle does not have, and an unknown hand means no
        # conversion at all.
        "variants": {"trim": {"sourceHandOverride": core.HAND_LHD}},
        "parts": {mesh: dict(settings) for mesh, settings in modes.items()},
    }
    core.set_variant_build_mode(ctx_conversion["variants"]["trim"], core.BUILD_CONVERTED)
    return ctx_conversion


def instances_by_mesh(payload: dict[str, object], view: str = "converted") -> dict[str, dict[str, object]]:
    """Each mesh's instance as one preview view draws it.

    2026-10-25: a row whose converted geometry is another mesh is two
    instances, a converted-only one and a stock-only one with its own mesh.
    """
    other = "stock" if view == "converted" else "converted"
    return {str(inst["mesh"]): inst for inst in payload["instances"] if inst.get("view") != other}


def test_authored_dashboard_and_generated_dashboard_keep_their_own_geometry(tmp_path):
    ctx = context(tmp_path)
    parts = {
        "car": {"slotType": "main", "slots": [["type", "default", "description"],
                                               ["dashboard", "dash_lhd", ""], ["switch", "switch", ""]]},
        "legends": {"slotType": "legends", "flexbodies": [["mesh", "[group]:"], ["decal", []]]},
        "switch": {"slotType": "switch", "flexbodies": [["mesh", "[group]:"], ["buttons", []]]},
    }
    for hand, x in (("lhd", 0.4), ("rhd", -0.4)):
        parts[f"dash_{hand}"] = {
            "slotType": "dashboard",
            "slots": [["type", "default", "description"], ["legends", "legends", "", {"nodeMove": {"x": x}}]],
            "flexbodies": [["mesh", "[group]:"], [f"panel_{hand}", []]],
        }
    ctx.objects = {mesh: obj(mesh, 0.) for mesh in ("panel_lhd", "panel_rhd", "decal", "buttons")}
    ctx.pc_cache["trim.pc"] = {"mainPartName": "car", "parts": {}}
    recipe = conversion_with({mesh: {"mode": core.MODE_MIRROR, "textureCorrection": True} for mesh in ctx.objects})
    for has_rhd in (True, False):
        ctx.part_body_index = {name: (json.dumps({name: body}), "car.jbeam") for name, body in parts.items()
                               if has_rhd or name != "dash_rhd"}
        ctx.selected_parts_cache.clear()
        payload = core.full_vehicle_preview_payload(ctx, recipe, "trim", tmp_path, source_only=True)
        stock, converted = instances_by_mesh(payload, "stock"), instances_by_mesh(payload)
        assert set(stock) == {"panel_lhd", "decal", "buttons"}
        assert converted["buttons"]["matrix"][0] == -1
        decals = [i for i in payload["instances"] if i["mesh"] == "decal"]
        if has_rhd:
            assert set(converted) == {"panel_rhd", "decal", "buttons"}
            assert converted["panel_rhd"]["row_mesh"] == "panel_lhd"
            assert sorted(i["view"] for i in decals) == ["converted", "stock"]
            assert converted["decal"]["matrix"][3] == -0.4
            assert stock["decal"]["stock_matrix"][3] == 0.4
            for mesh in ("decal", "panel_rhd"):
                assert converted[mesh]["mode"] == "equivalent"
                assert converted[mesh]["matrix"][0] == 1
        else:
            assert set(converted) == set(stock)
            assert len(decals) == 1
            for mesh in converted:
                assert converted[mesh]["mode"] == core.MODE_MIRROR
                assert converted[mesh]["matrix"][0] == -1


class SwapMeshPreviewTests(unittest.TestCase):
    """Swap Mesh renders the twin's geometry reflected onto this side.

    The build mirrors the row's own pos/rot and hands the flexbody a
    world-mirrored copy of the twin's mesh, so the preview has to reflect too.
    Handing over the geometry alone is invisible: an L/R pair are already each
    other's reflection, so trading meshes across the two rows leaves the
    rendered picture byte-for-byte identical to the unconverted one -- which is
    exactly what a user sees as "it highlights the pair but nothing swaps".
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def _payload(self, conversion: dict[str, object]) -> dict[str, object]:
        return core.full_vehicle_preview_payload(
            context(self.root), conversion, "trim", self.root / "run"
        )

    def test_a_swapped_flexbody_takes_the_twins_geometry(self) -> None:
        payload = self._payload(conversion_with({
            "mesh_L": {"mode": core.MODE_MIRROR_STRUCTURAL, "mirrorSource": "mesh_R"},
            "mesh_R": {"mode": core.MODE_MIRROR_STRUCTURAL, "mirrorSource": "mesh_L"},
        }))
        instances = instances_by_mesh(payload)
        self.assertEqual(instances["mesh_L"]["node"], "mesh_R")
        self.assertEqual(instances["mesh_R"]["node"], "mesh_L")
        # Original layout shows the stock tree: each row's own mesh.
        stock = instances_by_mesh(payload, "stock")
        self.assertEqual(stock["mesh_L"]["node"], "mesh_L")
        self.assertEqual(stock["mesh_R"]["node"], "mesh_R")

    def test_a_swapped_flexbody_is_reflected_not_left_where_it_stood(self) -> None:
        payload = self._payload(conversion_with({
            "mesh_L": {"mode": core.MODE_MIRROR_STRUCTURAL, "mirrorSource": "mesh_R"},
            "mesh_R": {"mode": core.MODE_MIRROR_STRUCTURAL, "mirrorSource": "mesh_L"},
        }))
        for mesh, stock_x in (("mesh_L", 0.7), ("mesh_R", -0.7)):
            inst = instances_by_mesh(payload)[mesh]
            self.assertEqual(inst["stock_matrix"][3], stock_x, mesh)
            # The row's own placement, reflected: the twin's mesh arrives on
            # the far side and this is what carries it back across.
            self.assertEqual(inst["matrix"][3], -stock_x, mesh)
            self.assertEqual(inst["matrix"][0], -1.0, mesh)

    def test_a_swap_with_no_source_still_reflects_like_a_plain_mirror(self) -> None:
        # The build downgrades a sourceless Swap Mesh to Mirror
        # (fallback_structural_part_modes), so the preview must not leave it
        # standing still just because no twin resolved.
        payload = self._payload(conversion_with({
            "mesh_L": {"mode": core.MODE_MIRROR_STRUCTURAL, "mirrorSource": None},
        }))
        inst = instances_by_mesh(payload)["mesh_L"]
        self.assertEqual(inst["node"], "mesh_L")
        self.assertEqual(inst["matrix"][3], -0.7)

    def test_a_relocated_part_draws_its_own_art_reflected_in_place_of_the_slot(self) -> None:
        # 2026-10-25: the Percheron 8x8's Equivalent Parts plan relocates its
        # left basic mirror to the right slot, with both mirrors on Swap Mesh.
        # The build fits only the relocated clone there, its own meshes
        # reflected (_relocation_clone_body); the preview drew the twin's art
        # back on the left and kept the right slot's original part as well.
        plan = {"selections": [], "clears": [], "sourceParts": ["panel_L", "panel_R"],
                "relocations": [{"sourceSlotId": "panel_L", "sourceSlotPath": "/panel_L/",
                                 "slotId": "panel_R", "slotPath": "/panel_R/", "partId": "panel_L"}]}
        swapped = conversion_with({
            "mesh_L": {"mode": core.MODE_MIRROR_STRUCTURAL, "mirrorSource": "mesh_R"},
            "mesh_R": {"mode": core.MODE_MIRROR_STRUCTURAL, "mirrorSource": "mesh_L"},
        })
        namespace = core.full_vehicle_preview_payload.__globals__
        with mock.patch.dict(namespace, {"slot_pair_plans_for_variants": lambda *_args: {"trim": plan}}):
            payload = self._payload(swapped)
        relocated = [inst for inst in payload["instances"] if inst.get("relocated")]
        self.assertEqual([(inst["mesh"], inst["node"], inst["mode"]) for inst in relocated],
                         [("mesh_L", "mesh_L", core.MODE_MIRROR_STRUCTURAL)])
        self.assertEqual(relocated[0]["row_mesh"], "mesh_R")
        # Its own identity: the source slot may hold another part's mesh_L.
        self.assertNotIn(relocated[0]["instance_ref"],
                         [inst["instance_ref"] for inst in payload["instances"] if not inst.get("relocated")])
        self.assertEqual(relocated[0]["matrix"][3], -0.7)
        # The slot's stock part is not built; Original layout still shows it.
        self.assertEqual([(inst["node"], inst.get("view")) for inst in payload["instances"] if inst["part"] == "panel_R"],
                         [("mesh_R", "stock")])

    def test_experimental_structure_setting_does_not_change_preview(self) -> None:
        conversion = conversion_with({
            "mesh_L": {"mode": core.MODE_MIRROR_STRUCTURAL, "mirrorSource": "mesh_R"},
            "mesh_R": {"mode": core.MODE_MIRROR_STRUCTURAL, "mirrorSource": "mesh_L"},
        })
        conversion["fixJbeamStructures"] = False
        original = self._payload(conversion)
        conversion["fixJbeamStructures"] = True
        self.assertEqual(self._payload(conversion), original)

    def test_a_placed_parts_unlisted_mesh_answers_to_the_row_it_draws(self) -> None:
        # 2026-10-25: the Percheron 8x8's Equivalent Parts left black mirror
        # carries a wide mirror the trim's left part lacks, so the parts table
        # has no row for it and the table filter hid it in the converted view.
        plan = {"selections": [{"sourceSlotId": "panel_R", "sourceSlotPath": "/panel_R/", "slotId": "panel_L",
                                "slotPath": "/panel_L/", "partId": "panel_L_wide"}],
                "relocations": [], "clears": [], "sourceParts": ["panel_L"]}
        parts = {**PARTS, "panel_L_wide": (part("panel_L_wide", "panel_L", "wide_L", 0.7), "doors.jbeam")}
        conversion = conversion_with({
            "wide_L": {"mode": core.MODE_MIRROR_STRUCTURAL, "mirrorSource": "mesh_R"},
        })
        ctx = context(self.root)
        ctx.part_body_index = parts
        ctx.objects["wide_L"] = obj("wide_L", 0.7)
        namespace = core.full_vehicle_preview_payload.__globals__
        with mock.patch.dict(namespace, {"slot_pair_plans_for_variants": lambda *_args: {"trim": plan}}):
            payload = core.full_vehicle_preview_payload(ctx, conversion, "trim", self.root / "run")
        [placed] = [inst for inst in payload["instances"] if inst["mesh"] == "wide_L"]
        self.assertEqual((placed["view"], placed["node"], placed["row_mesh"]), ("converted", "mesh_R", "mesh_R"))
        self.assertEqual(set(instances_by_mesh(payload, "stock")), {"mesh_L", "mesh_R"})
        self.assertEqual(set(instances_by_mesh(payload)), {"wide_L", "mesh_R"})

    def test_an_untouched_mesh_keeps_its_placement(self) -> None:
        payload = self._payload(conversion_with({}))
        for mesh, stock_x in (("mesh_L", 0.7), ("mesh_R", -0.7)):
            inst = instances_by_mesh(payload)[mesh]
            self.assertEqual(inst["mode"], core.MODE_SKIP, mesh)
            self.assertEqual(inst["matrix"], inst["stock_matrix"], mesh)
            self.assertEqual(inst["matrix"][3], stock_x, mesh)


if __name__ == "__main__":
    unittest.main()
