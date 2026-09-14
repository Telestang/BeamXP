"""2026-09-12: Cabin symmetry and propagation follow surfaces and declaring assemblies."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import ConvexHull

from beamxp.hand_drive_ui.recommendation_evidence import VehicleEvidence
from beamxp.hand_drive_ui.recommendation_geometry import (
    projected_symmetry,
    surface_symmetric,
)
from beamxp.hand_drive_ui.recommendation_refinements import (
    refine_shapes,
    shifter_centred_on_base,
    skip_trim_with_selector,
)
from tests.cabin_fixtures import cabin_parts, mesh_context, part_body
from tests.test_recommendations import all_rows, named_cabin


def box_surface():
    vertices = np.array([[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)])
    return vertices[ConvexHull(vertices).simplices]


def row(mesh, mode="mirror"):
    return {"kind": "single", "object_id": mesh, "mode": mode, "reason": "test"}


class SurfaceTests(unittest.TestCase):
    def test_surface_symmetry_accepts_different_diagonals_and_rejects_internal_brace(self):
        triangles = box_surface()
        self.assertTrue(surface_symmetric(triangles))
        # 2026-09-12: The brace's endpoints already exist on the shell; its
        # interior, invisible to the convex hull, has no reflected counterpart.
        brace = np.array([[[-1, 0, -1], [1, 0, 1], [1, .05, 1]]])
        braced = np.concatenate((triangles, brace))
        self.assertAlmostEqual(projected_symmetry(braced.reshape(-1, 3)), 1)
        self.assertFalse(surface_symmetric(braced))
        self.assertIsNone(surface_symmetric([]))

    def test_local_axis_differs_from_vehicle_centreline(self):
        triangles = box_surface() * .02 + [.4, 0, 0]
        self.assertTrue(surface_symmetric(triangles, .4))
        self.assertFalse(surface_symmetric(triangles, 0))

    def test_cage_console_and_asymmetric_knob_decisions(self):
        centers = {"veh_rollcage": (0, 0, 0), "veh_console": (0, 0, 0),
                   "veh_shifter_knob_M": (.4, 0, 0), "veh_steering_column": (.4, 0, 0)}
        context = mesh_context(centers)
        asymmetric = np.concatenate((box_surface(), [[[.2, 0, 0], [.4, 0, 0], [.2, .2, 0]]]))
        geometry = {mesh: {"triangles": box_surface()} for mesh in centers}
        geometry["veh_rollcage"]["triangles"] = asymmetric
        for mesh in ("veh_shifter_knob_M", "veh_steering_column"):
            geometry[mesh]["triangles"] = asymmetric * .02 + [.4, 0, 0]
        geometry["veh_shifter_knob_M"]["triangles"] = np.concatenate((
            geometry["veh_shifter_knob_M"]["triangles"], [[[.48, 0, 0], [.42, .02, 0], [.42, 0, .02]]]))
        rows = [row(mesh, "translate" if "column" in mesh or "knob" in mesh else "mirror") for mesh in centers]
        with patch("beamxp.hand_drive_ui.recommendation_refinements.geometry_for_ids", return_value=geometry):
            refine_shapes(context, rows, 0, {mesh: mesh for mesh in centers})
        self.assertEqual([r["mode"] for r in rows], ["mirror", "skip", "mirror", "mirror"])
        self.assertIn("gear pattern", rows[2]["marks"])
        self.assertNotIn("trigger_mode", rows[1])

    def test_knob_hulls_ignore_internal_detail_and_use_base_position(self):
        for x, base_x, expected in ((0., 0., "skip"), (.06, 0., "skip"), (0., .4, "translate"), (.4, .4, "translate")):
            with self.subTest(x=x, base_x=base_x):
                mesh = "veh_shifter_knob_M"
                centers = {mesh: (x, 0, 0), "veh_shiftgate": (base_x, 0, 0)}
                context = mesh_context(centers)
                evidence = VehicleEvidence(part_ids={mesh: frozenset({"shifter"})},
                                           meshes_by_part={"shifter": frozenset(centers)})
                triangles = np.concatenate((box_surface(), [[[.2, 0, 0], [.4, 0, 0], [.2, .2, 0]]])) * .02 + [x, 0, 0]
                self.assertFalse(surface_symmetric(triangles, x))
                rows = [row(mesh, "translate")]
                with patch("beamxp.hand_drive_ui.recommendation_refinements.geometry_for_ids",
                           return_value={mesh: {"triangles": triangles}}):
                    refine_shapes(context, rows, 0, {m: m for m in centers}, evidence)
                self.assertEqual(rows[0]["mode"], expected)
                self.assertTrue(rows[0]["strict_shape"])

    def test_missing_or_conflicting_bases_do_not_infer_centre_from_knob(self):
        centers = {"shifter_knob_M": (0, 0, 0), "shifter_base_a": (0, 0, 0), "shifter_base_b": (.4, 0, 0)}
        context = mesh_context(centers)
        evidence = VehicleEvidence(part_ids={"shifter_knob_M": frozenset({"shifter"})},
                                   meshes_by_part={"shifter": frozenset(centers)})
        self.assertIsNone(shifter_centred_on_base(context, evidence, "shifter_knob_M", centers, 0))
        self.assertIsNone(shifter_centred_on_base(context, evidence, "shifter_knob_M", {"shifter_knob_M"}, 0))

    def test_symmetric_local_column_keeps_move_and_unknown_cage_is_not_guessed(self):
        context = mesh_context({"veh_column": (.4, 0, 0), "veh_rollcage": (0, 0, 0)})
        rows = [row("veh_column", "translate"), row("veh_rollcage")]
        geometry = {"veh_column": {"triangles": box_surface() * .02 + [.4, 0, 0]}}
        with patch("beamxp.hand_drive_ui.recommendation_refinements.geometry_for_ids", return_value=geometry):
            refine_shapes(context, rows, 0, {m: m for m in context.objects})
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["mode"], "translate")

    def test_centred_housing_is_not_overruled_by_offset_or_variant_dependent_stand(self):
        centers = {"grp_shifter_knob_a": (0, 0, 0), "grp_shifter_m_housing": (0, 0, 0),
                   "grp_stand_plate": (-.038, 0, 0)}
        context = mesh_context(centers)
        evidence = VehicleEvidence(part_ids={"grp_shifter_knob_a": frozenset({"shifter"})},
                                   meshes_by_part={"shifter": frozenset(centers)})
        for dependent in (set(), {"grp_stand_plate"}):
            context.variant_dependent_meshes = dependent
            self.assertTrue(shifter_centred_on_base(context, evidence, "grp_shifter_knob_a", centers, 0))
        self.assertIsNone(shifter_centred_on_base(context, evidence, "grp_shifter_knob_a",
                                                {"grp_shifter_knob_a", "grp_stand_plate"}, 0))


class AssemblyTests(unittest.TestCase):
    def test_skipped_knob_controls_trim_but_not_animated_rod_or_mounting_stand(self):
        meshes = {"grp_shifter_knob_b", "grp_shifter_sq_rod", "grp_stand_plate", "grp_shifter_sq_housing", "shifter_stand_base"}
        context = mesh_context({mesh: (0, 0, 0) for mesh in meshes})
        evidence = VehicleEvidence(meshes_by_part={"sequential": frozenset(meshes)},
                                   part_ids={mesh: frozenset({"sequential"}) for mesh in meshes},
                                   prop_funcs={"grp_shifter_sq_rod": frozenset({"sequentialLeverY"})})
        rows = [row("grp_shifter_knob_b", "skip"), row("grp_shifter_sq_rod"), row("grp_stand_plate"),
                row("grp_shifter_sq_housing"), row("shifter_stand_base")]
        skip_trim_with_selector(context, evidence, rows)
        self.assertEqual([r["mode"] for r in rows], ["skip", "mirror", "mirror", "skip", "mirror"])

    def test_symmetric_nitrous_bottle_keeps_mirror_and_texture_fix(self):
        for mesh in ("n2o_bottle_10lb", "veh_nitrous_bottle"):
            with self.subTest(mesh=mesh):
                centers = named_cabin()
                centers[mesh] = (0, 0, .8)
                parts = cabin_parts()
                parts["bottle"] = part_body("veh_nitrous", flexbodies=(mesh,))
                triangles = box_surface() * .02 + [0, 0, .8]
                geometry = {mesh: {"triangles": triangles, "points": triangles.reshape(-1, 3)}}
                with patch("beamxp.hand_drive_ui.recommendation_engine.geometry_for_ids", return_value=geometry):
                    rows = all_rows(centers, parts)
                bottle = next(r for r in rows if r["object_id"] == mesh and r["kind"] == "single")
                self.assertEqual(bottle["mode"], "mirror")
                self.assertTrue(any(r["object_id"] == mesh and r["kind"] == "texture" for r in rows))

    def test_trim_follows_skipped_selector_but_shared_trim_requires_all_assemblies(self):
        centers = {m: (0, 0, 0) for m in ("shifter_knob_M", "shifter_knob_A", "shifter_boot_M", "shifter_base", "clutch")}
        context = mesh_context(centers)
        evidence = VehicleEvidence(
            meshes_by_part={"manual": frozenset({"shifter_knob_M", "shifter_boot_M", "shifter_base", "clutch"}),
                            "auto": frozenset({"shifter_knob_A", "shifter_base"})},
            part_ids={"shifter_boot_M": frozenset({"manual"}), "clutch": frozenset({"manual"}),
                      "shifter_base": frozenset({"manual", "auto"})})
        rows = [row("shifter_knob_M", "skip"), row("shifter_knob_A"), row("shifter_boot_M"),
                row("shifter_base"), row("clutch", "translate")]
        skip_trim_with_selector(context, evidence, rows)
        self.assertEqual([r["mode"] for r in rows], ["skip", "mirror", "skip", "mirror", "translate"])
        rows[1]["mode"] = "skip"
        skip_trim_with_selector(context, evidence, rows)
        self.assertEqual(rows[3]["mode"], "skip")

    def test_accessories_and_shift_lights_are_recommended_without_widening_to_body(self):
        centers = named_cabin()
        accessories = ("veh_taxistatus", "veh_display_frame_a", "veh_windshield_bar", "n2o_bottle_10lb",
                       "veh_interior_accessories_police", "veh_interior_police_radio", "veh_rangeselector", "shiftlight_light")
        centers.update({mesh: (.3, 0, .8) for mesh in accessories})
        centers["veh_body"] = (0, 0, .8)
        parts = cabin_parts()
        parts["body"] = part_body("veh_body", flexbodies=accessories + ("veh_body",))
        parts["lamp"] = part_body("veh_shiftlight", props=(("rpm", "shiftlight_light"),))
        rows = all_rows(centers, parts)
        modes = {r["object_id"]: r["mode"] for r in rows if r["kind"] == "single"}
        for mesh in accessories:
            self.assertEqual(modes[mesh], "mirror")
        self.assertNotIn("veh_body", modes)
        textures = {r["object_id"] for r in rows if r["kind"] == "texture"}
        self.assertTrue({"veh_taxistatus", "n2o_bottle_10lb", "veh_interior_police_radio"} <= textures)
