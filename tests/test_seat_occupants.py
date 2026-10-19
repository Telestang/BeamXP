"""BeamNG 0.40 seat occupants: placement, the driver's seat, and their rows.

2026-10-19. Every seat slot fills a shared vehicles/common/passengers/
occupant_generic part, placed by the slot's nodeMove/nodeRotate1, named per
seat by ``$seatID``, and made the driver's by ``$isDriver``. The engine
references below are lua/common/jbeam/utils.lua (setQuatFromEuler,
updateNodeTransformCache, getFlexbodyPosRotAfterNodeRotateOffsetMove) and
lua/common/mathlib.lua (LuaVec3:setRotate), transcribed literally.
"""

import math
import random
import unittest

from beamxp.core import sjson
from beamxp.hand_drive_core import (
    flexbody_row_matrix,
    flexbody_row_source_matrix,
    node_groups_for_selection,
    node_rotate_matrix3,
    part_has_handed_driver_slot,
    pos_after_node_transforms,
    resolve_selected_parts,
    rewrite_driver_seat_slots,
)


def lua_quat(x, y, z):
    x, y, z = x * 0.5, y * 0.5, z * 0.5
    sx, cx, sy, cy, sz, cz = math.sin(x), math.cos(x), math.sin(y), math.cos(y), math.sin(z), math.cos(z)
    return (cz * sx * cy - sz * cx * sy, cz * cx * sy + sz * sx * cy,
            sz * cx * cy + cz * sx * sy, cz * cx * cy - sz * sx * sy)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def lua_set_rotate(q, v):
    t = tuple(2 * c for c in cross(q[:3], v))
    u = cross(q[:3], t)
    return tuple(v[i] - t[i] * q[3] + u[i] for i in range(3))


def lua_quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def lua_quat_to_euler(q):
    x, y, z, w = q
    xx, yy, zz, ww = x * x, y * y, z * z, w * w
    cxsy, cxcy = 2 * (w * y - x * z), ww - xx - yy + zz
    cx = math.sqrt(cxsy * cxsy + cxcy * cxcy)
    return (math.atan2(2 * (y * z + w * x), cx), math.atan2(cxsy, cxcy),
            math.atan2(2 * (w * z - x * y), ww - xx + yy - zz))


def node_quat(op):
    return lua_quat(*(math.radians(-a) for a in op))


def apply3(matrix, v):
    return tuple(sum(matrix[i][j] * v[j] for j in range(3)) for i in range(3))


def euler_json(angles):
    x, y, z = angles
    return f'{{"x":{x!r},"y":{y!r},"z":{z!r}}}'


def flexbody_row(pos, rot):
    return f'["m", ["g"], [], {{"pos":{pos}, "rot":{euler_json(rot)}, "scale":{{"x":1,"y":1,"z":1}}}}]'


ARDENTE_FL_OCCUPANT = (
    '{"coreSlot":true, "nodeMove":{"x":0.368,"y":-0.035,"z":0.48}, '
    '"nodeRotate1":{"x":-21, "y":0, "z":0}, "variables":{"$seatID":"FL"}}'
)


class NodeRotateTest(unittest.TestCase):
    def test_matches_the_engine_quaternion_on_every_axis(self):
        rng = random.Random(40)
        for _ in range(500):
            op = tuple(rng.uniform(-180, 180) for _ in range(3))
            v = tuple(rng.uniform(-1, 1) for _ in range(3))
            want = lua_set_rotate(node_quat(op), v)
            got = apply3(node_rotate_matrix3(dict(zip("xyz", op))), v)
            for a, b in zip(want, got):
                self.assertAlmostEqual(a, b, places=12)

    def test_a_reclined_occupant_leans_back_with_its_seat(self):
        # ocpFL1 is the hips, ocpFL3 the top of the torso; -y is forward.
        hips = pos_after_node_transforms('["h", 0, -0.14, 0]', (0.0, -0.14, 0.0), [ARDENTE_FL_OCCUPANT])
        top = pos_after_node_transforms('["t", 0, -0.12, 0.46]', (0.0, -0.12, 0.46), [ARDENTE_FL_OCCUPANT])
        for a, b in zip(hips, (0.368, -0.1657, 0.5298)):
            self.assertAlmostEqual(a, b, places=3)
        for a, b in zip(top, (0.368, 0.0178, 0.9525)):
            self.assertAlmostEqual(a, b, places=3)
        self.assertGreater(top[1], hips[1])


class FlexbodyUnderRotatedSlotTest(unittest.TestCase):
    def test_slot_rotation_turns_the_mesh_before_its_own_rot(self):
        rng = random.Random(7)
        for _ in range(50):
            node = tuple(rng.uniform(-50, 50) for _ in range(3))
            rot = tuple(rng.uniform(-50, 50) for _ in range(3))
            final = tuple(-math.degrees(e) for e in lua_quat_to_euler(
                lua_quat_mul(node_quat(node), node_quat(rot))))
            row = flexbody_row('{"x":0.1,"y":0.2,"z":0.3}', rot)
            option = f'{{"nodeRotate":{euler_json(node)}}}'
            got = flexbody_row_source_matrix(row, [option])
            want = flexbody_row_matrix(flexbody_row('{"x":0,"y":0,"z":0}', final))
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(got[i][j], want[i][j], places=9)
            pivot = lua_set_rotate(node_quat(node), (0.1, 0.2, 0.3))
            for i in range(3):
                self.assertAlmostEqual(got[i][3], pivot[i], places=9)


SEAT_SLOTS = '''[
    ["name", "allowTypes", "denyTypes", "default", "description"],
    ["ardente_seat_FR", ["ardente_seat_FR"], [], "ardente_seat_FR", "Passenger Seat"],
    ["ardente_seat_FL", ["ardente_seat_FL"], [], "ardente_seat_FL", "Driver Seat", {"variables":{"$isDriver":"LHD"}}],
    ["ardente_seats_R", ["ardente_seats_R"], [], "ardente_seats_R", "Rear Seats"],
]'''


class DriverSeatTest(unittest.TestCase):
    def rows(self, text):
        return {row[0]: row for row in sjson.decode(text)[1:]}

    def test_the_driver_moves_to_the_twin_slot_with_its_label(self):
        rows = self.rows(rewrite_driver_seat_slots(SEAT_SLOTS, "RHD"))
        self.assertEqual(rows["ardente_seat_FR"][4], "Driver Seat")
        self.assertEqual(rows["ardente_seat_FR"][5]["variables"], {"$isDriver": "RHD"})
        self.assertEqual(rows["ardente_seat_FL"][4], "Passenger Seat")
        self.assertNotIn("$isDriver", rows["ardente_seat_FL"][5]["variables"])
        self.assertEqual(len(rows["ardente_seats_R"]), 5)

    def test_rewriting_twice_changes_nothing_more(self):
        once = rewrite_driver_seat_slots(SEAT_SLOTS, "RHD")
        self.assertEqual(rewrite_driver_seat_slots(once, "RHD"), once)
        self.assertEqual(rewrite_driver_seat_slots(SEAT_SLOTS, "LHD"), SEAT_SLOTS)

    def test_existing_variables_and_options_are_kept(self):
        text = '''[
            ["name", "allowTypes", "denyTypes", "default", "description"],
            ["x_seat_FL", ["a"], [], "a", "Driver", {"coreSlot":true, "variables":{"$seatID":"FL", "$isDriver":"LHD"}}],
            ["x_seat_FR", ["a"], [], "a", "Passenger", {"coreSlot":true, "variables":{"$seatID":"FR"}}],
        ]'''
        rows = self.rows(rewrite_driver_seat_slots(text, "RHD"))
        self.assertEqual(rows["x_seat_FL"][5], {"coreSlot": True, "variables": {"$seatID": "FL"}})
        self.assertEqual(rows["x_seat_FR"][5],
                         {"coreSlot": True, "variables": {"$isDriver": "RHD", "$seatID": "FR"}})

    def test_a_slot_with_no_twin_keeps_its_seat_and_takes_the_hand(self):
        text = '''[
            ["name", "allowTypes", "denyTypes", "default", "description"],
            ["seat_C", ["a"], [], "a", "Seat", {"variables":{"$isDriver":"LHD"}}],
        ]'''
        self.assertEqual(self.rows(rewrite_driver_seat_slots(text, "RHD"))["seat_C"][5],
                         {"variables": {"$isDriver": "RHD"}})

    def test_an_occupant_slot_inside_a_seat_is_not_a_mount_slot(self):
        seat = '''{"p":{"slotType":"bluebuck_seat_FL", "slots2":[
            ["name", "allowTypes", "denyTypes", "default", "description"],
            ["seat_occupant_FL", ["seat_occupant"], [], "occupant_generic", "Occupant", {"variables":{"$isDriver":"LHD"}}],
        ]}}'''
        mount = '{"p":{"slotType":"dash", "slots2":' + SEAT_SLOTS + '}}'
        self.assertFalse(part_has_handed_driver_slot(seat))
        self.assertTrue(part_has_handed_driver_slot(mount))


OCCUPANT_TREE = {
    "vehicles/x/main.jbeam": '''{
"x_main": {"slotType":"main", "slots2":[
    ["name", "allowTypes", "denyTypes", "default", "description"],
    ["seat_occupant_FL", ["seat_occupant"], [], "occ", "Occupant", {"variables":{"$seatID":"FL"}}],
    ["seat_occupant_FR", ["seat_occupant"], [], "occ", "Occupant", {"variables":{"$seatID":"FR"}}],
]},
"occ": {"slotType":"seat_occupant",
    "nodes":[["id", "posX", "posY", "posZ"],
        {"group":["$='passenger_'..$seatID..'_torso'"]},
        ["$='ocp'..$seatID..'1'", 0, 0, 0],
    ],
},
}''',
}


class OccupantGroupsTest(unittest.TestCase):
    def test_expression_group_names_resolve_per_seat(self):
        selected = resolve_selected_parts({"mainPartName": "x_main", "parts": {}}, OCCUPANT_TREE, vehicle_id="x")
        texts = OCCUPANT_TREE["vehicles/x/main.jbeam"]

        def part_array(part_id, section):
            from beamxp import transform_helpers
            body = sjson.decode(texts).get(part_id)
            if body is None or section not in body:
                return None
            start = texts.index(f'"{part_id}"')
            return transform_helpers.extract_named_array(texts[start:], section)

        groups = node_groups_for_selection(selected, part_array)
        self.assertIn("passenger_FL_torso", groups)
        self.assertIn("passenger_FR_torso", groups)



RETIRED_CAMERA = """
    //"camerasInternal":[
    //    ["type", "x", "y", "z", "fov", "id1:", "id2:", "id3:", "id4:", "id5:", "id6:"],
    //    ["driver", 0.355, 0.133, 1.096, 55, "f1ll","f2r","f3ll","f4ll","f4r",[], {"isInside":true}],
    //],
"""


class CommentedSectionTest(unittest.TestCase):
    """0.40's ardente_dash keeps its retired driver camera commented out."""

    def test_a_commented_out_section_is_not_rewritten(self):
        from beamxp.transform_helpers import replace_array_region

        text = '{"p":{\n //"cams":[\n //  ["a", 1],\n //],\n "cams":[["b", 2]]}}'
        out = replace_array_region(text, "cams", lambda array: array.replace('"b"', '"c"'))
        self.assertIn('//  ["a", 1]', out)
        self.assertIn('[["c", 2]]', out)

    def test_the_dash_clones_with_the_driver_on_the_right(self):
        from beamxp.hand_drive_core import clone_part_for_target

        dash = (
            '{"dash": {"slotType":"ardente_dash", "slots2":' + SEAT_SLOTS + ','
            + RETIRED_CAMERA
            + '"flexbodies":[["mesh", "[group]:", "nonFlexMaterials"]]}}'
        )
        out = clone_part_for_target(dash, "dash", "RHD", None, {}, {}, {}, {}, {}, {})
        self.assertIn('"Driver Seat", {"variables":{"$isDriver":"RHD"}}', out)
        self.assertIn('//"camerasInternal":[', out)


CAMERA_MIRROR = {"ocpFL4l": "ocpFL4r", "ocpFL4r": "ocpFL4l", "f1ll": "f1rr", "f1rr": "f1ll"}


class OccupantCameraTest(unittest.TestCase):
    """The occupant's own camera sits on its centreline: nothing to move."""

    MIRROR = CAMERA_MIRROR

    def part(self, row):
        header = '["type", "x", "y", "z", "fov", "id1:", "id2:"]'
        return '{"p":{"camerasInternal":[\n    ' + header + ',\n    ' + row + ',\n]}}'

    def test_a_centred_camera_on_a_symmetric_set_does_not_force_a_clone(self):
        from beamxp.hand_drive_core import part_has_transformable_internal_camera

        row = '["occupant.FL", 0, -0.09, 0.65, 55, "ocpFL4l", "ocpFL4r", {"idRef:":"ocpFLbref"}]'
        self.assertFalse(part_has_transformable_internal_camera(self.part(row), self.MIRROR))

    def test_a_driver_camera_off_the_centreline_still_does(self):
        from beamxp.hand_drive_core import part_has_transformable_internal_camera

        row = '["driver", 0.355, 0.133, 1.096, 55, "f1ll", "ocpFL4l", {"isInside":true}]'
        self.assertTrue(part_has_transformable_internal_camera(self.part(row), self.MIRROR))



BENCH = """[
    ["name", "allowTypes", "denyTypes", "default", "description"],
    ["seat_occupant_FL", ["seat_occupant"], [], "occupant_generic", "Front Left Seat Occupant", {"coreSlot":true, "variables":{"$seatID":"FL", "$isDriver":"LHD"}}],
    ["seat_occupant_FM", ["seat_occupant"], [], "occupant_generic", "Front Middle Seat Occupant", {"variables":{"$seatID":"FM"}}],
    ["seat_occupant_FR", ["seat_occupant"], [], "occupant_generic", "Front Right Seat Occupant", {"coreSlot":true, "variables":{"$seatID":"FR"}}],
]"""


class OtherDriverDeclarationsTest(unittest.TestCase):
    """2026-10-19: the two other ways stock names the driver's seat."""

    def rows(self, text):
        return {row[0]: row for row in sjson.decode(text)[1:]}

    def test_a_bench_hands_the_driver_to_its_other_occupant(self):
        # burnside_seats_F / md_series_seat_F: both occupants in one part.
        rows = self.rows(rewrite_driver_seat_slots(BENCH, "RHD"))
        self.assertNotIn("$isDriver", rows["seat_occupant_FL"][5]["variables"])
        self.assertEqual(rows["seat_occupant_FR"][5]["variables"]["$isDriver"], "RHD")
        self.assertNotIn("$isDriver", rows["seat_occupant_FM"][5]["variables"])
        # Occupant slots are labelled by seat, never by role.
        self.assertEqual(rows["seat_occupant_FL"][4], "Front Left Seat Occupant")
        self.assertEqual(rows["seat_occupant_FR"][4], "Front Right Seat Occupant")
        self.assertTrue(part_has_handed_driver_slot('{"p":{"slots2":' + BENCH + '}}'))

    def test_seats_labelled_by_side_keep_their_labels(self):
        # bx_dashboard_lhd and 30 other stock pairs.
        text = """[
            ["name", "allowTypes", "denyTypes", "default", "description"],
            ["bx_seat_FL", ["bx_seat_FL"], [], "bx_seat_FL", "Front Left Seat", {"variables":{"$isDriver":"LHD"}}],
            ["bx_seat_FR", ["bx_seat_FR"], [], "bx_seat_FR", "Front Right Seat"],
        ]"""
        rows = self.rows(rewrite_driver_seat_slots(text, "RHD"))
        self.assertEqual(rows["bx_seat_FL"][4], "Front Left Seat")
        self.assertEqual(rows["bx_seat_FR"][4], "Front Right Seat")
        self.assertEqual(rows["bx_seat_FR"][5]["variables"], {"$isDriver": "RHD"})

    def test_a_per_side_variable_is_renamed_to_the_other_side(self):
        # miramar_interior_lhd hands {"$isDriver_FL":"LHD"} to its front seats.
        text = """[
            ["name", "allowTypes", "denyTypes", "default", "description"],
            ["miramar_seats_F", ["miramar_seats_F"], [], "miramar_seats_F_bucket", "Front Seats Type", {"variables":{"$isDriver_FL":"LHD"}}],
        ]"""
        rows = self.rows(rewrite_driver_seat_slots(text, "RHD"))
        self.assertEqual(rows["miramar_seats_F"][5]["variables"], {"$isDriver_FR": "RHD"})
        once = rewrite_driver_seat_slots(text, "RHD")
        self.assertEqual(rewrite_driver_seat_slots(once, "RHD"), once)

    def test_the_seats_reading_it_by_expression_are_left_alone(self):
        text = """[
            ["name", "allowTypes", "denyTypes", "default", "description"],
            ["seat_occupant_FL", ["seat_occupant"], [], "occupant_generic", "FL", {"variables":{"$isDriver":"$= $isDriver_FL or nil"}}],
            ["seat_occupant_FR", ["seat_occupant"], [], "occupant_generic", "FR", {"variables":{"$isDriver":"$= $isDriver_FR or nil"}}],
        ]"""
        self.assertEqual(rewrite_driver_seat_slots(text, "RHD"), text)


class OccupantTriggerViewTest(unittest.TestCase):
    """Each seat's enter-seat box, as the preview and the Triggers table read it."""

    OCCUPANT = """{"occupant_generic":{"slotType":"seat_occupant", "triggers2":[
        ["id", "idRef:", "idX:", "idY:", "type", "size", "baseRotation", "rotation", "translation", "baseTranslation"],
        ["$='enterSeat_'..$seatID", "$='ocp'..$seatID..'ref'", "$='ocp'..$seatID..'refL'", "$='ocp'..$seatID..'2l'", "box", {"x":0.30, "y":0.45, "z":0.25}, {"x":55, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"baseTranslationGlobal":{"x":-0.15, "y":-0.15, "z":0.45}}],
    ]}}"""

    def test_names_and_anchor_resolve_for_the_seat(self):
        from beamxp.hand_drive_core import trigger_sections_as_instance

        view = trigger_sections_as_instance(self.OCCUPANT, {"$seatID": "FL"}, [ARDENTE_FL_OCCUPANT])
        row = sjson.decode(view)["occupant_generic"]["triggers2"][1]
        self.assertEqual(row[:4], ["enterSeat_FL", "ocpFLref", "ocpFLrefL", "ocpFL2l"])
        anchor = row[-1]["baseTranslationGlobal"]
        want = pos_after_node_transforms(
            '["t", 0, 0, 0]', (-0.15, -0.15, 0.45), [ARDENTE_FL_OCCUPANT])
        for axis, value in zip("xyz", want):
            self.assertAlmostEqual(anchor[axis], value, places=6)

    def test_a_part_with_nothing_per_instance_reads_unchanged(self):
        from beamxp.hand_drive_core import trigger_sections_as_instance

        plain = """{"dash":{"triggers2":[
            ["id", "idRef:", "idX:", "idY:", "type", "size", "baseRotation", "rotation", "translation", "baseTranslation"],
            ["hazard", "dsh2l", "dsh2r", "dshl", "box", {"x":0.03, "y":0.025, "z":0.015}, {"x":45, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0.34, "y":-0.04, "z":-0.09}, {"color":[1, 0.5, 0, 1]}],
        ]}}"""
        self.assertEqual(trigger_sections_as_instance(plain, {}, ['{"nodeOffset":{"x":0.1,"y":0,"z":0}}']), plain)


if __name__ == "__main__":
    unittest.main()
