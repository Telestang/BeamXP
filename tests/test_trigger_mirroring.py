"""Mirroring of interaction trigger boxes ("triggers2" sections).

The reference cases are taken from stock jbeam: etk800 ships a hand-authored
door_FR_int/door_FL_int pair, so mirroring one must reproduce the other.
"""

import json
import math
import unittest

from beamxp import transform_helpers
from beamxp.core import sjson
from beamxp.core.constants import HAND_LHD, HAND_RHD, MODE_MIRROR, MODE_SKIP, MODE_TRANSLATE
from beamxp.hand_drive_parts.configuration import (
    clear_trigger_mode,
    set_trigger_mode,
    set_trigger_offset,
    trigger_mode_map,
    trigger_offset_map,
)
from beamxp.hand_drive_parts.generation import converted_trigger_corners
# Wires the implementation slices together: authored_trigger_positions and
# trigger_modes_for_part call across slice boundaries, so reaching for them on
# the module directly finds the names still unbound.
from beamxp.hand_drive_core import authored_trigger_positions, trigger_modes_for_part
from beamxp.hand_drive_parts.rewriting import (
    TRIGGER_BOX_TRIANGLES,
    _mirror_euler,
    _row_element_spans,
    _row_string_value,
    _trigger_row_shape,
    _trigger_row_size,
    _trigger_row_vector,
    trigger_box_axes,
    trigger_box_centre,
    trigger_box_corners,
    trigger_shape_mesh,
    build_node_mirror_map,
    generate_trigger_frame_twins,
    hydro_driven_nodes,
    note_trigger_frames_in_part,
    part_has_relocatable_trigger,
    mirror_trigger_offset,
    rewrite_triggers,
    trigger_column_names,
    trigger_frame,
    trigger_placement_frame,
    local_to_world,
    triggers_needing_manual_review,
)

HEADER = (
    '        ["id", "idRef:", "idX:", "idY:", "type", "size", "baseRotation",'
    ' "rotation", "translation", "baseTranslation"],'
)

# etk800_doors_F.jbeam door node cage, right side; the left side is its mirror.
ETK_DOOR_NODES_R = {
    "d4r": (-0.91, -0.76, 0.60),
    "d6r": (-0.91, 0.27, 0.62),
    "d7r": (-0.85, -0.73, 0.86),
    "d8r": (-0.85, -0.28, 0.88),
    "d9r": (-0.85, 0.30, 0.90),
}
ETK_DOOR_NODES = dict(ETK_DOOR_NODES_R)
ETK_DOOR_NODES.update(
    {f"{node_id[:-1]}l": (-x, y, z) for node_id, (x, y, z) in ETK_DOOR_NODES_R.items()}
)

# ardente_interior.jbeam: dash and floor cage, plus the driver-side stalk.
ARDENTE_NODES = {
    "dshl": (0.355, -0.6203, 0.9431),
    "dshr": (-0.355, -0.6203, 0.9431),
    "dsh2l": (0.355, -0.5735, 0.7659),
    "dsh2r": (-0.355, -0.5735, 0.7659),
    "int_strw": (0.355, -0.4397, 0.8037),
    "int_stalk": (0.5656, -0.455, 0.8367),
    "f2l": (0.16, -0.2936, 0.233),
    "f2r": (-0.16, -0.2936, 0.233),
    "f3l": (0.16, 0.3295, 0.233),
    "f3r": (-0.16, 0.3295, 0.233),
}


def section(*rows: str) -> str:
    return "[\n" + HEADER + "\n" + "\n".join(rows) + "\n    "


# A trigger inherits the verdict of the geometry it is mounted on, so every
# case has to say what the config did. Owners are (prop rest pivots, anchor
# node -> transform); the default here puts every node on mirrored geometry.
def mirror(text: str, nodes: dict, owners: tuple | None = None) -> str:
    if owners is None:
        owners = ([], {node: ("mirror", 0.0) for node in nodes}, [])
    return rewrite_triggers(text, nodes, build_node_mirror_map(nodes), owners)


class TriggerFrameTest(unittest.TestCase):
    def test_frame_flips_only_in_z_under_reflection(self):
        source = trigger_frame(*(ETK_DOOR_NODES[n] for n in ("d7r", "d8r", "d4r")))
        target = trigger_frame(*(ETK_DOOR_NODES[n] for n in ("d7l", "d8l", "d4l")))
        for axis in (1, 2):  # x and y axes mirror straight across
            for component, (source_c, target_c) in enumerate(
                zip(source[axis], target[axis])
            ):
                expected = -source_c if component == 0 else source_c
                self.assertAlmostEqual(target_c, expected, places=9)
        # the z axis picks up the extra sign that makes the frame left-handed
        for component, (source_c, target_c) in enumerate(zip(source[3], target[3])):
            expected = source_c if component == 0 else -source_c
            self.assertAlmostEqual(target_c, expected, places=9)

    def test_offset_round_trips_to_the_vanilla_left_hand_value(self):
        source = trigger_frame(*(ETK_DOOR_NODES[n] for n in ("d7r", "d8r", "d4r")))
        target = trigger_frame(*(ETK_DOOR_NODES[n] for n in ("d7l", "d8l", "d4l")))
        result = mirror_trigger_offset((0.45, -0.02, 0.085), source, target)
        for value, expected in zip(result, (0.45, -0.02, -0.085)):
            self.assertAlmostEqual(value, expected, places=9)


class TriggerRewriteTest(unittest.TestCase):
    def test_reproduces_the_stock_etk800_door_pair(self):
        text = section(
            '        ["door_FR_int", "d7r","d8r","d4r", "box", {"x":0.15, "y":0.05, "z":0.06},'
            ' {"x":-12, "y":0, "z":-0.2}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.45, "y":-0.02, "z":0.085}],'
        )
        out = mirror(text, ETK_DOOR_NODES)
        self.assertIn('"d7l","d8l","d4l"', out)
        # baseRotation .x and .z negate; baseTranslation.z negates. etk800
        # authors -0.2 on both hands where the reflection is +0.2, which is
        # 0.4 degrees on a door handle -- see TriggerRotationGroundTruthTest.
        self.assertIn('{"x":12, "y":0, "z":0.2}', out)
        self.assertIn('{"x":0.45, "y":-0.02, "z":-0.085}', out)
        # box extents behave like a signed local corner, so y changes sign
        self.assertIn('{"x":0.15, "y":-0.05, "z":0.06}', out)

    def test_header_row_is_not_treated_as_a_trigger(self):
        text = section(
            '        ["hazard", "dsh2l","dsh2r","dshl", "box", {"x":0.03, "y":0.025, "z":0.015},'
            ' {"x":45, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.34, "y":-0.04, "z":-0.09}],'
        )
        out = mirror(text, ARDENTE_NODES)
        self.assertIn(HEADER, out)
        self.assertEqual(trigger_column_names(out)[1], "idRef")

    def test_console_buttons_swap_their_reversed_ref_triples(self):
        text = section(
            '        ["sw_ignition", "f2l","f2r","f3l", "sphere", 0.015,'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.125, "y":0.052, "z":0.34}],',
            '        ["toggleESCMode", "f2r","f2l","f3r", "box", {"x":0.025, "y":0.025, "z":0.025},'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.109, "y":0.084, "z":-0.33}],'
        )
        out = mirror(text, ARDENTE_NODES)
        self.assertIn('"f2r","f2l","f3r", "sphere"', out)
        self.assertIn('"f2l","f2r","f3l", "box"', out)
        # a sphere's radius is a scalar, not a vector, and must survive intact
        self.assertIn('"sphere", 0.015,', out)

    def test_mirrored_box_lands_on_the_mirrored_world_point(self):
        text = section(
            '        ["tailgate_int", "dsh2l","dsh2r","dshl", "box", {"x":0.025, "y":0.025, "z":0.025},'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":-0.32, "y":0.01, "z":-0.04}],'
        )
        source_frame = trigger_frame(*(ARDENTE_NODES[n] for n in ("dsh2l", "dsh2r", "dshl")))
        before = [
            source_frame[0][i]
            + sum((-0.32, 0.01, -0.04)[a] * source_frame[a + 1][i] for a in range(3))
            for i in range(3)
        ]
        out = mirror(text, ARDENTE_NODES)
        columns = trigger_column_names(out)
        self.assertEqual(columns[-1], "baseTranslation")
        row = [line for line in out.splitlines() if "tailgate_int" in line][0]
        values = tuple(
            float(part) for part in row.rsplit("{", 1)[1].rstrip("}],").replace('"', "").split(",")
            for part in [part.split(":")[1]]
        )
        target_frame = trigger_frame(*(ARDENTE_NODES[n] for n in ("dsh2r", "dsh2l", "dshr")))
        after = [
            target_frame[0][i] + sum(values[a] * target_frame[a + 1][i] for a in range(3))
            for i in range(3)
        ]
        self.assertAlmostEqual(after[0], -before[0], places=6)
        self.assertAlmostEqual(after[1], before[1], places=6)
        self.assertAlmostEqual(after[2], before[2], places=6)

    def test_twinned_pairs_are_left_alone(self):
        text = section(
            '        ["sunvisor_L_open", "rf1","rf1l","rf2", "box", {"x":0.09, "y":0.04, "z":0.04},'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.36, "y":-0.08, "z":0.02}],',
            '        ["sunvisor_R_open", "rf1","rf1r","rf2", "box", {"x":0.09, "y":0.04, "z":0.04},'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.36, "y":-0.08, "z":-0.06}],'
        )
        nodes = {
            "rf1": (0.0, 0.1, 1.3),
            "rf1l": (0.35, 0.1, 1.3),
            "rf1r": (-0.35, 0.1, 1.3),
            "rf2": (0.0, 0.5, 1.3),
        }
        self.assertEqual(mirror(text, nodes), text)

    def test_unmirrorable_ref_nodes_keep_the_anchor_and_move_the_box(self):
        """A steering stalk exists on one side only, so there is nothing to
        repoint at. BeamXP relocates a mirrored prop on such nodes with
        baseTranslationGlobal and leaves its ref nodes alone; the trigger has to
        follow suit or it parts company with the geometry it labels."""
        text = section(
            '        ["headlights", "int_strw","int_stalk","dshr", "sphere", 0.025,'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.2, "y":0, "z":0}],'
        )
        out = mirror(text, ARDENTE_NODES)
        self.assertIn('"int_strw","int_stalk","dshr"', out)
        # all-zero rotations need no approximation, so nothing is flagged
        self.assertNotIn("//BeamXP:", out)

        # Read back the way the engine reads: offsets run along the raw frame,
        # and this triple is one of the skewed ones where that matters.
        frame = trigger_placement_frame(
            *(ARDENTE_NODES[n] for n in ("int_strw", "int_stalk", "dshr"))
        )
        before = [
            frame[0][i] + sum((0.2, 0.0, 0.0)[a] * frame[a + 1][i] for a in range(3))
            for i in range(3)
        ]
        row = [line for line in out.splitlines() if "headlights" in line][0]
        values = [
            float(part.split(":")[1])
            for part in row.rsplit("{", 1)[1].rstrip("}],").replace('"', "").split(",")
        ]
        after = [
            frame[0][i] + sum(values[a] * frame[a + 1][i] for a in range(3)) for i in range(3)
        ]
        self.assertAlmostEqual(after[0], -before[0], places=6)
        self.assertAlmostEqual(after[1], before[1], places=6)
        self.assertAlmostEqual(after[2], before[2], places=6)

    def test_translation_column_is_reflected_as_a_free_vector(self):
        """baseTranslation positions the box so it carries the frame origin;
        translation stacks on top of it. Reflecting the origin twice only shows
        up once the anchor cannot be repointed, so pin it on the stalk case."""
        text = section(
            '        ["headlights", "int_strw","int_stalk","dshr", "sphere", 0.025,'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.2, "y":0, "z":0}],'
        )
        out = mirror(text, ARDENTE_NODES)
        row = [line for line in out.splitlines() if "headlights" in line][0]
        # rotation, rotation, translation all stay zero; only baseTranslation moves
        self.assertEqual(row.count('{"x":0, "y":0, "z":0}'), 3)

    def test_rotation_is_kept_when_the_frame_does_not_reflect(self):
        """The stalk cage exists on one side only, so its frame is unchanged and
        the box keeps pointing the way it was authored. That is what the part
        does: BeamXP copies a mirrored prop's rotation across untouched and moves
        it with baseTranslationGlobal, because the mirroring is in the DAE."""
        text = section(
            '        ["headlights", "int_strw","int_stalk","dshr", "box", {"x":0.03, "y":0.03, "z":0.03},'
            ' {"x":30, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.2, "y":0, "z":0}],'
        )
        out = mirror(text, ARDENTE_NODES)
        self.assertIn('{"x":30, "y":0, "z":0}', out)
        self.assertNotIn("//BeamXP:", out)

    def test_nothing_needs_manual_review_on_a_resolvable_part(self):
        body = '{"triggers2":' + section(
            '        ["headlights", "int_strw","int_stalk","dshr", "box", {"x":0.03, "y":0.03, "z":0.03},'
            ' {"x":30, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.2, "y":0, "z":0}],'
        ) + "]}"
        findings = triggers_needing_manual_review(
            body, ARDENTE_NODES, build_node_mirror_map(ARDENTE_NODES)
        )
        self.assertEqual(findings, [])

    def test_trigger_on_a_translated_mesh_slides_instead_of_mirroring(self):
        """The Ardente's indicator stalk is mode translate: it slides across by
        the steering offset without being reflected. Mirroring its headlight
        trigger instead of sliding it lands the box 12.7 cm out."""
        text = section(
            '        ["headlights", "int_strw","int_stalk","dshr", "sphere", 0.025,'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.2, "y":0, "z":0}],'
        )
        # ardente_signalstalk sits at x=+0.4186 and moves by the steering offset
        owners = ([((0.4186, -0.4588, 0.7969), "translate", -0.71, None)], {}, [])
        frame = trigger_placement_frame(
            *(ARDENTE_NODES[n] for n in ("int_strw", "int_stalk", "dshr"))
        )
        before = local_to_world(frame, (0.2, 0.0, 0.0))

        out = mirror(text, ARDENTE_NODES, owners)
        # the anchor and the rotations are untouched by a pure slide
        self.assertIn('"int_strw","int_stalk","dshr"', out)
        row = [line for line in out.splitlines() if "headlights" in line][0]
        values = tuple(
            float(part.split(":")[1])
            for part in row.rsplit("{", 1)[1].rstrip("}],").replace('"', "").split(",")
        )
        after = local_to_world(frame, values)
        self.assertAlmostEqual(after[0], before[0] - 0.71, places=6)
        self.assertAlmostEqual(after[1], before[1], places=6)
        self.assertAlmostEqual(after[2], before[2], places=6)

    def test_trigger_on_a_skipped_mesh_stays_put(self):
        text = section(
            '        ["headlights", "int_strw","int_stalk","dshr", "sphere", 0.025,'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.2, "y":0, "z":0}],'
        )
        owners = ([((0.4186, -0.4588, 0.7969), "skip", 0.0, None)], {}, [])
        out = mirror(text, ARDENTE_NODES, owners)
        self.assertEqual(out, text)

    def test_nearest_mesh_wins_the_association(self):
        """Steering wheel, wiper stalk and indicator stalk all sit within 15 cm
        of the headlight trigger; only the indicator stalk should claim it."""
        text = section(
            '        ["headlights", "int_strw","int_stalk","dshr", "sphere", 0.025,'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.2, "y":0, "z":0}],'
        )
        owners = (
            [
                ((0.4186, -0.4588, 0.7969), "translate", -0.71, None),
                ((0.2960, -0.4588, 0.7969), "skip", 0.0, None),
                ((0.3550, -0.4397, 0.8037), "mirror", 0.0, None),
            ],
            {},
            [],
        )
        out = mirror(text, ARDENTE_NODES, owners)
        self.assertNotEqual(out, text)  # not the skipped wiper stalk
        self.assertIn('"int_strw","int_stalk","dshr"', out)  # not the mirrored wheel
        row = [line for line in out.splitlines() if "headlights" in line][0]
        frame = trigger_placement_frame(
            *(ARDENTE_NODES[n] for n in ("int_strw", "int_stalk", "dshr"))
        )
        values = tuple(
            float(part.split(":")[1])
            for part in row.rsplit("{", 1)[1].rstrip("}],").replace('"', "").split(",")
        )
        self.assertAlmostEqual(
            local_to_world(frame, values)[0],
            local_to_world(frame, (0.2, 0.0, 0.0))[0] - 0.71,
            places=6,
        )

    def test_a_mesh_with_no_verdict_leaves_the_trigger_alone(self):
        """There is no default transform. If the config says nothing about the
        geometry, the box stays exactly where it was authored."""
        text = section(
            '        ["hazard", "dsh2l","dsh2r","dshl", "box", {"x":0.03, "y":0.025, "z":0.015},'
            ' {"x":45, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.34, "y":-0.04, "z":-0.09}],'
        )
        self.assertEqual(mirror(text, ARDENTE_NODES, ([], {}, [])), text)

    def test_the_authored_lateral_name_beats_the_geometric_map(self):
        """bx's dashboard is asymmetric by design: its own RHD interior repoints
        dsh1l -> dsh1r even though that is 7.8 cm off the reflected position.
        Position alone cannot tell that apart from a mistake, so the name wins.
        """
        nodes = {
            "dsh1l": (0.1966, -0.4621, 0.9513),
            "dsh1r": (-0.1966, -0.4486, 0.8736),
            "dsh2l": (0.1966, -0.3745, 0.6901),
            "dsh2r": (-0.1966, -0.3745, 0.6901),
            "dsh2ll": (0.6483, -0.3745, 0.6901),
            "dsh2rr": (-0.6483, -0.3745, 0.6901),
        }
        text = section(
            '        ["hazard", "dsh2l","dsh2ll","dsh1l", "box", {"x":-0.03, "y":-0.03, "z":0.03},'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":-0.005, "y":0.08, "z":0}],'
        )
        out = mirror(text, nodes)
        self.assertIn('"dsh2r","dsh2rr","dsh1r"', out)

    def test_a_column_node_is_not_mirrored_onto_a_dashboard_node(self):
        """The geometric map scores int_strw against dsh2r at 0.172, inside its
        0.18 threshold, and hands back a dashboard node 13 cm from where the
        steering column's counterpart would be. Eight stock vehicles hit this.
        """
        self.assertEqual(
            build_node_mirror_map(ARDENTE_NODES).get("int_strw"), "dsh2r"
        )
        text = section(
            '        ["sw_ignition", "int_strw","dshl","dshr", "sphere", 0.02,'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.1, "y":0, "z":0}],'
        )
        out = mirror(text, ARDENTE_NODES)
        self.assertNotIn("dsh2r", out)
        self.assertIn('"int_strw","dshl","dshr"', out)  # kept, box slid instead
        frame = trigger_placement_frame(*(ARDENTE_NODES[n] for n in ("int_strw", "dshl", "dshr")))
        row = [line for line in out.splitlines() if "sw_ignition" in line][0]
        values = tuple(
            float(part.split(":")[1])
            for part in row.rsplit("{", 1)[1].rstrip("}],").replace('"', "").split(",")
        )
        before = local_to_world(frame, (0.1, 0.0, 0.0))
        after = local_to_world(frame, values)
        self.assertAlmostEqual(after[0], -before[0], places=6)
        self.assertAlmostEqual(after[1], before[1], places=6)
        self.assertAlmostEqual(after[2], before[2], places=6)

    def test_two_refs_collapsing_onto_one_node_is_refused(self):
        """The sunburst2 spare holder maps sph2l and sph1l to the same node.
        A frame with two coincident refs has no orientation at all."""
        nodes = {
            "sph1l": (0.30, 0.90, 0.80),
            "sph2l": (0.30, 1.10, 0.80),
            "rb2r": (-0.32, 1.00, 0.80),
            "bbr2ll": (0.60, 1.00, 0.80),
            "bbr2rr": (-0.60, 1.00, 0.80),
        }
        mapped = build_node_mirror_map(nodes)
        self.assertEqual(mapped.get("sph1l"), mapped.get("sph2l"))
        text = section(
            '        ["spareHolder", "sph2l","bbr2rr","sph1l", "box", {"x":0.05, "y":0.05, "z":0.05},'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.05, "y":0, "z":0}],'
        )
        out = mirror(text, nodes)
        self.assertIn('"sph2l","bbr2rr","sph1l"', out)

    def test_rotation_x_and_z_negate_when_the_frame_reflects(self):
        """.x and .z are the two angles whose axes involve the frame's z, which
        is the axis a reflected ref triple flips. .y is kept."""
        text = section(
            '        ["door_R_int", "d7r","d8r","d4r", "box", {"x":0.19, "y":0.03, "z":0.06},'
            ' {"x":-13, "y":1, "z":1}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.51, "y":0.062, "z":0.085}],'
        )
        out = mirror(text, ETK_DOOR_NODES)
        self.assertIn('{"x":13, "y":1, "z":-1}', out)


# ardente_interior.jbeam, trimmed to the rows the stalk frame is built from.
# The turn signal stalk hangs off int_strw and a torsionHydro swings int_stalk
# from the "turnsignal" input; the headlight trigger rides 0.2 m along that
# axis, which is what makes it follow the stalk.
ARDENTE_STALK_PART = """"ardente_dash": {
    "slotType": "ardente_dash",
    "triggers2":[
      ["id", "idRef:", "idX:", "idY:", "type", "size", "baseRotation", "rotation", "translation", "baseTranslation"],
      ["hazard", "dsh2l","dsh2r","dshl","box",{"x":0.030, "y":0.025, "z":0.015},{"x":45,"y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x": 0.340, "y":-0.040, "z":-0.090}],
      ["headlights", "int_strw","int_stalk","dshr","sphere", 0.025, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x": 0.200, "y": 0.000, "z": 0.000}],
    ],
    "nodes": [
         ["id", "posX", "posY", "posZ"],
         {"group":["ardente_dash"]},
         {"nodeWeight":15},
         ["dshr", -0.355, -0.6203, 0.9431],
         ["dshl", 0.355, -0.6203, 0.9431],
         ["dsh2r", -0.355, -0.5735, 0.7659],
         ["dsh2l", 0.355, -0.5735, 0.7659],
         {"group":""},
         {"nodeWeight":1},
         ["int_strw", 0.355, -0.4397, 0.8037],
         {"nodeWeight":0.2},
         ["int_stalk", 0.5656, -0.455, 0.8367],
    ],
    "torsionbars":[
       ["id1:", "id2:", "id3:", "id4:"],
        {"spring":20000, "damp":10, "deform":18000, "strength":28000},
        ["int_strw", "dsh2l", "dsh2r", "f5l"],
    ],
    "torsionHydros": [
        ["id1:","id2:","id3:","id4:"],
        {"spring":100, "damp":1, "deform":"FLT_MAX", "strength":1000},
        ["int_stalk","int_strw","dsh2l","dsh2r",  {"inputSource":"turnsignal","factor":-0.12}],
    ],
    "beams":[
          ["id1:", "id2:"],
          {"beamSpring":7001000,"beamDamp":150},
          ["dsh2r",    "int_strw"],
          ["dsh2l",    "int_strw"],
          {"beamSpring":160100,"beamDamp":142.73},
          ["int_stalk","dsh2l"],
          ["int_stalk","int_strw"],
    ],
}"""

STALK_NODES = dict(ARDENTE_NODES)
STALK_NODES["f5l"] = (0.33, -0.9, 0.30)
STALK_NODES["f5r"] = (-0.33, -0.9, 0.30)

# ardente_signalstalk sits at x=+0.4186; the config slides it across by the
# steering offset rather than reflecting it.
STALK_OWNERS = ([((0.4186, -0.4588, 0.7969), "translate", -0.71, None)], {}, [])


# The other MODEL's dash. vivace.zip carries the Vivace and the Ardente as
# separate part trees in one vehicle folder, and each dash names its nodes the
# same way at its own coordinates -- so the shared map only ever holds the
# geometry of whichever model was built.
VIVACE_STALK_PART = (
    ARDENTE_STALK_PART.replace('"ardente_dash"', '"vivace_dash"')
    .replace("[\"dshr\", -0.355, -0.6203, 0.9431]", "[\"dshr\", -0.368, -0.7, 0.99]")
    .replace("[\"dshl\", 0.355, -0.6203, 0.9431]", "[\"dshl\", 0.368, -0.7, 0.99]")
    .replace("[\"dsh2r\", -0.355, -0.5735, 0.7659]", "[\"dsh2r\", -0.368, -0.646, 0.78]")
    .replace("[\"dsh2l\", 0.355, -0.5735, 0.7659]", "[\"dsh2l\", 0.368, -0.646, 0.78]")
    .replace("[\"int_strw\", 0.355, -0.4397, 0.8037]", "[\"int_strw\", 0.368, -0.452, 0.851]")
    .replace("[\"int_stalk\", 0.5656, -0.455, 0.8367]", "[\"int_stalk\", 0.576, -0.485, 0.901]")
)


def build_twins(part=ARDENTE_STALK_PART, nodes=STALK_NODES, owners=STALK_OWNERS):
    return generate_trigger_frame_twins(
        part, nodes, build_node_mirror_map(nodes), owners, HAND_RHD
    )


def box_world(nodes, ref_ids, offset):
    return local_to_world(trigger_frame(*(nodes[node] for node in ref_ids)), offset)


def box_swing(nodes, ref_ids, offset, pivot, stalk, angle=0.12):
    """How far and which way the box moves when the stalk swings.

    The torsionHydro turns the stalk node about its column, so yawing that node
    about the column is a fair stand-in for what the input does at runtime.
    """
    origin = nodes[pivot]
    arm = [nodes[stalk][i] - origin[i] for i in range(3)]
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    swung = dict(nodes)
    swung[stalk] = (
        origin[0] + arm[0] * cos_a - arm[1] * sin_a,
        origin[1] + arm[0] * sin_a + arm[1] * cos_a,
        origin[2] + arm[2],
    )
    at_rest = box_world(nodes, ref_ids, offset)
    return tuple(box_world(swung, ref_ids, offset)[i] - at_rest[i] for i in range(3))


class TriggerFrameTwinTest(unittest.TestCase):
    """Triggers whose ref frame is animated need the frame itself moved.

    The box offset is a constant, so the only thing that can move a trigger at
    runtime is its ref nodes moving. Rewriting only the offset therefore keeps
    the authored pivot and stretches the arc; the frame has to be rebuilt on
    the converted side for the box to track the stalk it labels.
    """

    def test_the_driven_node_is_read_from_the_hydro_section(self):
        self.assertEqual(hydro_driven_nodes(ARDENTE_STALK_PART), {"int_stalk"})

    def test_physically_converted_actuator_does_not_generate_a_second_mechanism(self):
        result = generate_trigger_frame_twins(
            ARDENTE_STALK_PART, STALK_NODES, build_node_mirror_map(STALK_NODES),
            STALK_OWNERS, HAND_RHD, physical_nodes={"int_strw", "int_stalk"},
        )
        self.assertEqual(result, (ARDENTE_STALK_PART, {}, {}, []))

    def test_only_the_animated_frame_gets_twins(self):
        _body, twins, positions, notes = build_twins()
        self.assertEqual(set(twins), {"int_strw", "int_stalk"})  # not dsh2l/dshl
        self.assertEqual(notes, [])
        # placed by the same transform the box itself is moved with
        self.assertAlmostEqual(positions[twins["int_strw"]][0], -0.355, places=6)
        self.assertAlmostEqual(positions[twins["int_stalk"]][0], 0.5656 - 0.71, places=6)
        for node in ("int_strw", "int_stalk"):
            for axis in (1, 2):
                self.assertAlmostEqual(
                    positions[twins[node]][axis], STALK_NODES[node][axis], places=6
                )

    def test_the_trigger_is_repointed_and_keeps_its_authored_offset(self):
        body, twins, positions, _notes = build_twins()
        nodes = {**STALK_NODES, **positions}
        out = rewrite_triggers(
            transform_helpers.extract_named_array(body, "triggers2"),
            nodes,
            build_node_mirror_map(STALK_NODES),
            STALK_OWNERS,
            twins,
        )
        row = [line for line in out.splitlines() if "headlights" in line][0]
        self.assertIn(f'"{twins["int_strw"]}","{twins["int_stalk"]}","dshr"', row)
        # the offset is the authored one again, the way vanilla bx keeps 0.2 m
        # on both hands rather than growing a half-metre lever
        self.assertIn('{"x": 0.2, "y": 0, "z": 0}', row)

    def test_the_box_lands_where_the_old_slide_put_it(self):
        """The frame moves under the same transform, so the rest position is
        unchanged -- only the arc it sweeps is different."""
        body, twins, positions, _notes = build_twins()
        nodes = {**STALK_NODES, **positions}
        before = box_world(STALK_NODES, ("int_strw", "int_stalk", "dshr"), (0.2, 0, 0))
        after = box_world(
            nodes, (twins["int_strw"], twins["int_stalk"], "dshr"), (0.2, 0, 0)
        )
        self.assertAlmostEqual(after[0], before[0] - 0.71, places=6)
        self.assertAlmostEqual(after[1], before[1], places=6)
        self.assertAlmostEqual(after[2], before[2], places=6)

    def test_the_arc_matches_the_authored_one_instead_of_stretching(self):
        body, twins, positions, _notes = build_twins()
        nodes = {**STALK_NODES, **positions}
        authored = box_swing(
            STALK_NODES, ("int_strw", "int_stalk", "dshr"), (0.2, 0, 0),
            "int_strw", "int_stalk",
        )
        # the offset the shipped vivace conversion carries: authored frame kept,
        # box slid across, which is a 0.51 m lever on the wrong side's column
        stretched = box_swing(
            STALK_NODES, ("int_strw", "int_stalk", "dshr"),
            (-0.499641, 0.114806, 0.037709),
            "int_strw", "int_stalk",
        )
        rebuilt = box_swing(
            nodes, (twins["int_strw"], twins["int_stalk"], "dshr"), (0.2, 0, 0),
            twins["int_strw"], twins["int_stalk"],
        )
        # a slide leaves free vectors alone, so a correct frame reproduces the
        # authored displacement exactly
        for value, expected in zip(rebuilt, authored):
            self.assertAlmostEqual(value, expected, places=9)
        # keeping the authored frame swings the box backwards -- the offset now
        # points behind the pivot -- and 1.6x further: 37 mm against 23.7 mm
        self.assertLess(sum(stretched[i] * authored[i] for i in range(3)), 0)
        self.assertGreater(
            math.dist(stretched, (0, 0, 0)), math.dist(authored, (0, 0, 0)) * 1.5
        )

    @staticmethod
    def _lever_arm(driven, pivot, anchor):
        """How far the driven node sits from the hinge it turns about.

        bdebugImpl.lua's drawTorsionBar labels node2 -> node3 "axis" and draws
        the triangles as (id1,id2,id3) and (id4,id2,id3), so this distance is
        what decides how far id1 travels for a given input.
        """
        axis = [anchor[i] - pivot[i] for i in range(3)]
        length = math.sqrt(sum(c * c for c in axis))
        unit = [c / length for c in axis]
        arm = [driven[i] - pivot[i] for i in range(3)]
        along = sum(arm[i] * unit[i] for i in range(3))
        return math.sqrt(max(0.0, sum(c * c for c in arm) - along * along))

    def test_the_twin_hinge_keeps_the_authored_lever_arm(self):
        """The frame has to swing as far as the authored one, not just start level.

        A slid frame that keeps its authored anchor pivots about an axis that
        now runs the width of the car: on the Ardente the lever collapsed from
        214 mm to 50 mm, so the headlights trigger followed the indicator stalk
        at a quarter of the travel. The resting position was right the whole
        time, which is why placement tests never saw it.
        """
        body, twins, positions, _notes = build_twins()
        nodes = dict(STALK_NODES)
        nodes.update(positions)
        rows = [
            row
            for row in sjson.decode("{" + body + "}")["ardente_dash"]["torsionHydros"]
            if isinstance(row, list) and not str(row[0]).endswith(":")
        ]
        by_driven = {row[0]: row for row in rows}
        authored = by_driven["int_stalk"]
        twin = by_driven[twins["int_stalk"]]

        arms = [
            self._lever_arm(nodes[row[0]], nodes[row[1]], nodes[row[2]])
            for row in (authored, twin)
        ]
        self.assertAlmostEqual(arms[1], arms[0], places=9)
        self.assertGreater(arms[0], 0.2)        # a real stalk arc, not a nub
        # and the far arm still exists: id3 == id4 is the degenerate torsionbar
        # the game refuses to build at all
        self.assertNotEqual(twin[2], twin[3])
        self.assertEqual({twin[2], twin[3]}, {"dsh2l", "dsh2r"})

    def test_a_twin_is_built_from_its_own_part_not_the_fitted_one(self):
        """The frame invents a position, so it must read the right geometry.

        Two models can share one vehicle folder, and both name their nodes the
        same way -- int_strw belongs to the Vivace and to the Ardente, 50 mm
        apart. The shared map is keyed on name alone, so it holds whichever
        model was built, and reading it put the Vivace dash's generated node on
        the Ardente's geometry.
        """
        # the shared map holds the ARDENTE values, as building it leaves them
        _body, twins, positions, _notes = build_twins(part=VIVACE_STALK_PART)
        self.assertTrue(twins, "the vivace dash generated no frame at all")

        authored = {"int_strw": (0.368, -0.452, 0.851),
                    "int_stalk": (0.576, -0.485, 0.901)}
        for source, twin in twins.items():
            got = positions[twin]
            want = authored[source]
            # a slide moves x only, so y and z are the authored ones untouched
            self.assertAlmostEqual(got[1], want[1], places=9, msg=f"{twin} y")
            self.assertAlmostEqual(got[2], want[2], places=9, msg=f"{twin} z")
            self.assertAlmostEqual(got[0], want[0] - 0.71, places=9, msg=f"{twin} x")
            self.assertNotAlmostEqual(
                got[1], STALK_NODES[source][1], places=4,
                msg=f"{twin} landed on the fitted part's geometry",
            )

    def test_the_twins_get_the_rows_that_hold_and_drive_them(self):
        body, twins, _positions, _notes = build_twins()
        strw, stalk = twins["int_strw"], twins["int_stalk"]
        nodes = transform_helpers.extract_named_array(body, "nodes")
        beams = transform_helpers.extract_named_array(body, "beams")
        hydros = transform_helpers.extract_named_array(body, "torsionHydros")
        bars = transform_helpers.extract_named_array(body, "torsionbars")
        # declared right after their source rows, so the 0.2 kg weight and the
        # empty node group carry over rather than being invented
        self.assertLess(nodes.index('["int_stalk"'), nodes.index(f'["{stalk}"'))
        self.assertLess(nodes.index(f'["{strw}"'), nodes.index('["int_stalk"'))
        # Every anchor comes from the other half of the cage, because the slide
        # carried the frame there. The authored dsh2l beam becomes a dsh2r one.
        for pair in (
            f'["dsh2l",    "{strw}"]',
            f'["dsh2r",    "{strw}"]',
            f'["{stalk}","dsh2r"]',
            f'["{stalk}","{strw}"]',
        ):
            self.assertIn(pair, beams)
        self.assertIn(f'["{strw}", "dsh2r", "dsh2l", "f5r"]', bars)
        # the driver is copied with its input and factor untouched -- only the
        # nodes move sides, so the stalk keeps its rotation sense
        self.assertIn(
            f'["{stalk}","{strw}","dsh2r","dsh2l",'
            '  {"inputSource":"turnsignal","factor":-0.12}]',
            hydros,
        )
        # the twin rows go in as rows, not as text that happens to look like one
        part = sjson.decode("{" + body + "}")["ardente_dash"]
        self.assertIn([strw, -0.355, -0.4397, 0.8037], part["nodes"])
        self.assertIn([stalk, -0.1444, -0.455, 0.8367], part["nodes"])
        self.assertIn([stalk, strw], part["beams"])
        self.assertEqual(
            part["torsionHydros"][-1],
            [stalk, strw, "dsh2r", "dsh2l", {"inputSource": "turnsignal", "factor": -0.12}],
        )

    def test_a_frame_with_no_beams_to_copy_is_left_alone(self):
        part = ARDENTE_STALK_PART.replace('["dsh2r",    "int_strw"],', "").replace(
            '["dsh2l",    "int_strw"],', ""
        ).replace('["int_stalk","int_strw"],', "")
        body, twins, positions, notes = build_twins(part=part)
        self.assertEqual(body, part)
        self.assertEqual(twins, {})
        self.assertEqual(positions, {})
        self.assertEqual([reason for _id, reason in notes], ["ref node int_strw has no beams to copy"])

    def test_a_reflected_frame_repoints_its_anchors_at_the_mirrored_cage(self):
        """bx's authored RHD interior hangs its mirrored column off the
        right-hand dash nodes, so a reflecting verdict has to do the same."""
        owners = ([((0.4186, -0.4588, 0.7969), "mirror", 0.0, None)], {}, [])
        body, twins, positions, notes = build_twins(owners=owners)
        self.assertEqual(notes, [])
        self.assertAlmostEqual(positions[twins["int_stalk"]][0], -0.5656, places=6)
        beams = transform_helpers.extract_named_array(body, "beams")
        self.assertIn(f'["dsh2l",    "{twins["int_strw"]}"]', beams)
        self.assertIn(f'["{twins["int_stalk"]}","dsh2r"]', beams)
        bars = transform_helpers.extract_named_array(body, "torsionbars")
        self.assertIn(f'["{twins["int_strw"]}", "dsh2r", "dsh2l", "f5r"]', bars)

    def test_a_reflected_frame_with_no_mirrored_anchor_generates_nothing(self):
        """No guess is available for where an unmirrorable anchor should go, so
        the trigger keeps today's behaviour and says why."""
        nodes = {node: pos for node, pos in STALK_NODES.items() if node != "f5r"}
        owners = ([((0.4186, -0.4588, 0.7969), "mirror", 0.0, None)], {}, [])
        body, twins, _positions, notes = build_twins(nodes=nodes, owners=owners)
        self.assertEqual(body, ARDENTE_STALK_PART)
        self.assertEqual(twins, {})
        self.assertEqual(
            [reason for _id, reason in notes],
            ["a torsionbars row on the frame cannot be repointed"],
        )
        annotated = note_trigger_frames_in_part(body, notes)
        self.assertIn(
            "//BeamXP: trigger frame int_stalk/int_strw -- "
            "a torsionbars row on the frame cannot be repointed",
            annotated,
        )
        # the note goes in as a comment, so the part still parses
        self.assertEqual(
            sjson.decode("{" + annotated + "}")["ardente_dash"]["triggers2"],
            sjson.decode("{" + body + "}")["ardente_dash"]["triggers2"],
        )

    def test_a_still_frame_is_never_rebuilt(self):
        """Only the animated frame is worth two nodes and a hydro; a trigger on
        a static cage is already placed correctly by moving its offset."""
        part = ARDENTE_STALK_PART.replace(
            '["int_stalk","int_strw","dsh2l","dsh2r",  {"inputSource":"turnsignal","factor":-0.12}],',
            "",
        )
        body, twins, _positions, notes = build_twins(part=part)
        self.assertEqual((body, twins, notes), (part, {}, []))

    def test_twins_are_shared_by_every_trigger_on_the_same_frame(self):
        part = ARDENTE_STALK_PART.replace(
            '["headlights", "int_strw","int_stalk","dshr","sphere", 0.025,',
            '["foglights", "int_strw","int_stalk","dshr","sphere", 0.025,'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x": 0.180, "y": 0.000, "z": 0.000}],\n'
            '      ["headlights", "int_strw","int_stalk","dshr","sphere", 0.025,',
        )
        body, twins, positions, _notes = build_twins(part=part)
        self.assertEqual(len(positions), 2)
        nodes = transform_helpers.extract_named_array(body, "nodes")
        self.assertEqual(nodes.count(f'["{twins["int_stalk"]}"'), 1)

    def test_an_animated_frame_with_no_prop_on_it_is_slid_not_generated(self):
        """Generating nodes writes physics, so it takes the prop-pivot signal
        rather than the ladder's coarser rungs. A box the flexbody-containment
        rung claimed is not evidence enough to bolt a stalk into the cage."""
        owners = ([], {}, [((-1.0, -1.0, 0.0), (1.0, 1.0, 1.5), "mirror", 0.0)])
        body, twins, positions, notes = build_twins(owners=owners)
        self.assertEqual((body, twins, positions), (ARDENTE_STALK_PART, {}, {}))
        self.assertEqual(
            [reason for _id, reason in notes],
            [
                "its frame is animated but no prop claims the box, "
                "so the box was slid rather than given a frame"
            ],
        )

    def test_generated_names_do_not_collide_with_existing_nodes(self):
        nodes = dict(STALK_NODES)
        nodes["int_stalk_xp_rhd"] = (0.0, 0.0, 0.0)
        _body, twins, positions, _notes = build_twins(nodes=nodes)
        self.assertEqual(twins["int_stalk"], "int_stalk_xp_rhd_2")
        self.assertIn("int_stalk_xp_rhd_2", positions)


# bx_body_hatch.jbeam footwell cage. bx ships hood_int on both hands, so its
# pair is the only stock evidence for mirroring a box with a real rotation on
# it -- every other authored pair is either all-zero or under half a degree.
BX_FOOTWELL = {
    "f5l": (0.31, -0.82, 0.52),
    "f5ll": (0.76, -0.7543, 0.5),
    "f6ll": (0.73, -0.72, 0.83),
    "f5r": (-0.31, -0.82, 0.52),
    "f5rr": (-0.76, -0.7543, 0.5),
    "f6rr": (-0.73, -0.72, 0.83),
}


def _rotate(vector, axis, angle):
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    cross = (
        axis[1] * vector[2] - axis[2] * vector[1],
        axis[2] * vector[0] - axis[0] * vector[2],
        axis[0] * vector[1] - axis[1] * vector[0],
    )
    scale = sum(axis[i] * vector[i] for i in range(3)) * (1 - cos_a)
    return tuple(vector[i] * cos_a + cross[i] * sin_a + axis[i] * scale for i in range(3))


def box_axes(refs, base_rotation, nodes):
    """The box's world axes, per triggerLabelPlacement.applyTriggerRotationsInPlace.

    Rotates the ref frame about its own evolving axes: z by the .y column, then
    y by -.z, then x by -.x. The lua file states this matches the C++.
    """
    p_ref, p_x, p_y = (nodes[node] for node in refs)
    _origin, x_axis, y_axis, z_axis = trigger_frame(p_ref, p_x, p_y)
    arm = [p_y[i] - p_ref[i] for i in range(3)]
    length = math.sqrt(sum(c * c for c in arm))
    rotated_up = tuple(c / length for c in arm)
    rot_x, rot_y, rot_z = (math.radians(v) for v in base_rotation)
    auto_yaw = math.atan2(
        sum(rotated_up[i] * x_axis[i] for i in range(3)),
        sum(rotated_up[i] * y_axis[i] for i in range(3)),
    )
    for pick, angle in (("z", auto_yaw + rot_y), ("y", -rot_z), ("x", -rot_x)):
        axis = {"x": x_axis, "y": y_axis, "z": z_axis}[pick]
        x_axis, y_axis, z_axis = (_rotate(v, axis, angle) for v in (x_axis, y_axis, z_axis))
    return (x_axis, y_axis, z_axis)


class TriggerRotationGroundTruthTest(unittest.TestCase):
    """The rotation columns against the stock pairs that actually constrain them."""

    def assert_same_box(self, left, right, places=6):
        # a box is symmetric under negating an axis, so compare axis lines
        for a, b in zip(left, right):
            self.assertAlmostEqual(abs(sum(a[i] * b[i] for i in range(3))), 1.0, places=places)

    def test_bx_hood_int_mirrors_onto_the_authored_right_hand_box(self):
        lhd = box_axes(("f5ll", "f5l", "f6ll"), (45, 0, -15), BX_FOOTWELL)
        reflected = tuple((-v[0], v[1], v[2]) for v in lhd)
        authored = box_axes(("f5rr", "f5r", "f6rr"), (45, 0, -165), BX_FOOTWELL)
        self.assert_same_box(reflected, authored)  # vanilla agrees with itself

        ours = box_axes(("f5rr", "f5r", "f6rr"), _mirror_euler((45, 0, -15)), BX_FOOTWELL)
        self.assert_same_box(reflected, ours)

    def test_keeping_z_would_put_the_bx_box_thirty_degrees_out(self):
        lhd = box_axes(("f5ll", "f5l", "f6ll"), (45, 0, -15), BX_FOOTWELL)
        reflected = tuple((-v[0], v[1], v[2]) for v in lhd)
        kept_z = box_axes(("f5rr", "f5r", "f6rr"), (-45, 0, -15), BX_FOOTWELL)
        error = math.degrees(
            math.acos(min(1.0, abs(sum(reflected[0][i] * kept_z[0][i] for i in range(3)))))
        )
        self.assertAlmostEqual(error, 30.0, places=2)

    def test_covet_hood_int_reproduces_the_authored_pair_exactly(self):
        # covet authors 25 -> -25 with z zero, so the numbers match literally
        self.assertEqual(_mirror_euler((25.0, 0.0, 0.0)), (-25.0, 0.0, -0.0))

    def test_the_rule_is_its_own_inverse(self):
        for triple in ((45.0, 0.0, -15.0), (-13.0, 1.0, 1.0), (25.0, 0.0, 0.0)):
            self.assertEqual(_mirror_euler(_mirror_euler(triple)), triple)


class RelocatableTriggerTest(unittest.TestCase):
    """Whether a part needs cloning for a trigger it holds.

    ardente_hood declares both hood triggers: the Hood Toggle box on the hood
    panel, and the Hood Release lever in the driver's footwell. The part's own
    geometry is the bonnet, a metre away and never converted, so the release
    can only be attributed to geometry in another part.
    """

    PART = """"ardente_hood": {
    "slotType": "ardente_hood",
    "flexbodies": [
        ["mesh", "[group]:"],
        ["ardente_hood", ["ardente_hood"]],
    ],
    "triggers2":[
      ["id", "idRef:", "idX:", "idY:", "type", "size", "baseRotation", "rotation", "translation", "baseTranslation"],
      ["hood", "h5","h5r","h4", "box", {"x":0.08, "y":0.08, "z":0.08}, {"x":-10, "y":-11, "z":2}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":-0.04, "y":-0.03, "z":-0.05}],
      ["hood_int", "f5ll","f5l","f6ll", "box", {"x":0.04, "y":0.08, "z":0.08}, {"x":-14, "y":-6, "z":-9}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0.13, "y":0.0, "z":-0.15}],
    ],
}"""
    NODES = {
        "f5l": (0.316, -0.943, 0.599), "f5ll": (0.8592, -0.883, 0.5209),
        "f6ll": (0.7539, -0.8056, 0.8997), "f5r": (-0.316, -0.943, 0.599),
        "f5rr": (-0.8592, -0.883, 0.5209), "f6rr": (-0.7539, -0.8056, 0.8997),
        "h4": (0.0, -1.9, 0.75), "h5": (0.35, -2.2, 0.66), "h5r": (-0.35, -2.2, 0.66),
    }

    def test_a_part_whose_own_geometry_never_moves_can_still_need_cloning(self):
        # the footwell node is claimed by an interior panel the config mirrors
        owners = ([], {"f5ll": ("mirror", 0.0)}, [])
        self.assertTrue(part_has_relocatable_trigger(self.PART, self.NODES, owners))

    def test_no_owner_means_no_clone(self):
        self.assertFalse(part_has_relocatable_trigger(self.PART, self.NODES, ([], {}, [])))
        self.assertFalse(part_has_relocatable_trigger(self.PART, self.NODES, None))

    def test_a_skipped_owner_does_not_justify_a_clone(self):
        owners = ([], {"f5ll": ("skip", 0.0)}, [])
        self.assertFalse(part_has_relocatable_trigger(self.PART, self.NODES, owners))

    def test_the_two_hood_boxes_take_opposite_fates_from_one_part(self):
        owners = ([], {"f5ll": ("mirror", 0.0)}, [])
        out = rewrite_triggers(
            transform_helpers.extract_named_array(self.PART, "triggers2"),
            self.NODES,
            build_node_mirror_map(self.NODES),
            owners,
        )
        release = [line for line in out.splitlines() if "hood_int" in line][0]
        toggle = [line for line in out.splitlines() if '"hood",' in line][0]
        # the release follows the panel: refs repointed, .x/.z negated, z offset flips
        self.assertIn('"f5rr","f5r","f6rr"', release)
        self.assertIn('{"x":14, "y":-6, "z":9}', release)
        self.assertIn('{"x":0.13, "y":0, "z":0.15}', release)
        # the toggle sits on the bonnet, which nothing moved
        self.assertIn('"h5","h5r","h4"', toggle)
        self.assertIn('{"x":-10, "y":-11, "z":2}', toggle)
        self.assertIn('{"x":-0.04, "y":-0.03, "z":-0.05}', toggle)


class MeshVerdictToTriggerActionTest(unittest.TestCase):
    """Which conversion verdicts a trigger is allowed to inherit as a move."""

    def test_only_the_three_moving_verdicts_move_a_box(self):
        from beamxp.core.constants import (
            MODE_MIRROR,
            MODE_MIRROR_POSITION,
            MODE_MIRROR_STRUCTURAL,
            MODE_REPLACE_SOURCE,
            MODE_SKIP,
            MODE_TRANSLATE,
        )
        from beamxp.hand_drive_parts.generation import _MESH_ACTION_FOR_MODE

        moving = {MODE_TRANSLATE, MODE_MIRROR, MODE_MIRROR_POSITION}
        for mode, action in _MESH_ACTION_FOR_MODE.items():
            with self.subTest(mode=mode):
                self.assertEqual(action != "skip", mode in moving)
        # Swap Mesh and Replace Source reskin an object where it stands, so a
        # box labelling one must not travel with the mesh that replaced it
        self.assertEqual(_MESH_ACTION_FOR_MODE[MODE_MIRROR_STRUCTURAL], "skip")
        self.assertEqual(_MESH_ACTION_FOR_MODE[MODE_REPLACE_SOURCE], "skip")
        self.assertEqual(_MESH_ACTION_FOR_MODE[MODE_SKIP], "skip")

    def test_a_swapped_mesh_pins_its_box_instead_of_mirroring_it(self):
        """A door card is slot-locked, so it is reskinned rather than moved.
        Its window switch has to stay on the door it is actually fitted to."""
        text = section(
            '        ["window_L", "dsh2l","dsh2r","dshl", "box", {"x":0.03, "y":0.03, "z":0.03},'
            ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
            ' {"x":0.3, "y":0, "z":0}],'
        )
        swapped = ([((0.35, -0.57, 0.77), "skip", 0.0, None)], {}, [])
        self.assertEqual(mirror(text, ARDENTE_NODES, swapped), text)


class ExplicitFollowTests(unittest.TestCase):
    """The Triggers table answers a row outright; the ladder does not vote.

    The scintilla hood release is why this exists: it is declared in the hood
    part, sits in the driver's footwell, and no rung of the attribution ladder
    claims it -- so it stayed on the left through a conversion.
    """

    ROW = (
        '        ["hood_int", "dsh2l","dsh2r","dshl", "box", {"x":0.04, "y":0.04, "z":0.04},'
        ' {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0},'
        ' {"x":0.3, "y":0, "z":0}],'
    )

    @staticmethod
    def _rewrite(follows, owners=None):
        text = section(ExplicitFollowTests.ROW)
        if owners is None:
            owners = ([], {}, [])  # nothing attributable: the ladder finds nothing
        return text, rewrite_triggers(
            text,
            ARDENTE_NODES,
            build_node_mirror_map(ARDENTE_NODES),
            owners,
            None,
            follows,
        )

    def test_following_a_mirrored_mesh_moves_a_box_the_ladder_missed(self) -> None:
        text, out = self._rewrite({"hood_int": ("mirror", 0.0, None)})
        self.assertNotEqual(out, text)
        self.assertIn('"dsh2r","dsh2l","dshr"', out)

    def test_pinning_beats_an_attribution_that_would_have_moved_it(self) -> None:
        # The ladder would mirror this box; the user said leave it.
        owners = ([], {node: ("mirror", 0.0) for node in ARDENTE_NODES}, [])
        text, out = self._rewrite({"hood_int": None}, owners)
        self.assertIn("hood_int -- pinned in place by the Triggers table", out)
        self.assertIn(ExplicitFollowTests.ROW.strip(), out)

    def test_an_unanswered_trigger_still_uses_the_ladder(self) -> None:
        owners = ([], {node: ("mirror", 0.0) for node in ARDENTE_NODES}, [])
        text, out = self._rewrite({"other_trigger": None}, owners)
        self.assertNotEqual(out, text)
        self.assertNotIn("pinned in place", out)


class TriggerBoxGeometryTests(unittest.TestCase):
    """The eight corners the preview draws for a trigger box."""

    FRAME = trigger_frame(*(ETK_DOOR_NODES[n] for n in ("d7r", "d8r", "d4r")))

    def test_corners_are_centred_on_the_box(self) -> None:
        axes = trigger_box_axes(self.FRAME)
        corners = trigger_box_corners((1.0, 2.0, 3.0), axes, {"x": 0.2, "y": 0.1, "z": 0.4})
        self.assertEqual(len(corners), 8)
        for index in range(3):
            mean = sum(corner[index] for corner in corners) / 8.0
            self.assertAlmostEqual(mean, (1.0, 2.0, 3.0)[index], places=9)

    def test_a_size_vector_is_full_extents_with_y_and_z_swapped(self) -> None:
        # size.y is the extent along the frame's z and size.z along its y --
        # the engine's own doing, measured with scripts/dump_triggers.lua.
        axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        corners = trigger_box_corners((0.0, 0.0, 0.0), axes, {"x": 0.2, "y": 0.4, "z": 0.6})
        spans = [
            max(c[i] for c in corners) - min(c[i] for c in corners) for i in range(3)
        ]
        for span, expected in zip(spans, (0.2, 0.6, 0.4)):
            self.assertAlmostEqual(span, expected, places=9)

    def test_a_sphere_radius_draws_the_cube_that_bounds_it(self) -> None:
        axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        corners = trigger_box_corners((0.0, 0.0, 0.0), axes, 0.02)
        for index in range(3):
            span = max(c[index] for c in corners) - min(c[index] for c in corners)
            self.assertAlmostEqual(span, 0.04, places=9)

    def test_zero_rotation_leaves_the_axes_on_the_node_frame(self) -> None:
        axes = trigger_box_axes(self.FRAME)
        for axis, expected in zip(axes, self.FRAME[1:]):
            for value, want in zip(axis, expected):
                self.assertAlmostEqual(value, want, places=12)

    def test_the_euler_columns_turn_the_box_without_moving_it(self) -> None:
        turned = trigger_box_axes(self.FRAME, (-12.0, 0.0, -0.2))
        self.assertNotAlmostEqual(turned[1][2], self.FRAME[2][2], places=6)
        # still an orthonormal frame: a rotation, not a shear
        for axis in turned:
            self.assertAlmostEqual(sum(value * value for value in axis), 1.0, places=9)
        for first in range(3):
            for second in range(first + 1, 3):
                dot = sum(turned[first][i] * turned[second][i] for i in range(3))
                self.assertAlmostEqual(dot, 0.0, places=9)

    def test_every_corner_is_used_by_the_triangle_list(self) -> None:
        used = {index for triangle in TRIGGER_BOX_TRIANGLES for index in triangle}
        self.assertEqual(used, set(range(8)))
        self.assertEqual(len(TRIGGER_BOX_TRIANGLES), 12)


class BoxCornerAnchorTests(unittest.TestCase):
    """baseTranslation places a CORNER of a box, not its middle.

    The documentation says so -- "the center of rotation being the corner of
    the box that defines position" -- and the Ardente proves it twice over.
    Both cases below are its real authored numbers.
    """

    # ardente_sunvisors: the pair is identical except for bt.z, which differs
    # by exactly the box's z size. That is the compensation an author needs
    # when the mirrored frame flips z and the box still grows the same way --
    # and it only balances if the offset is read as a corner.
    SUNVISOR_NODES = {
        "rf1": (0.0, -0.2, 1.30),
        "rf1l": (0.36, -0.22, 1.28),
        "rf1r": (-0.36, -0.22, 1.28),
        "rf2": (0.0, 0.42, 1.33),
    }
    SUNVISOR_SIZE = {"x": 0.09, "y": 0.04, "z": 0.04}

    def _sunvisor_centre(self, side: str, base_z: float):
        frame = trigger_frame(
            *(self.SUNVISOR_NODES[n] for n in ("rf1", f"rf1{side}", "rf2"))
        )
        axes = trigger_box_axes(frame)
        anchor = local_to_world(frame, (0.25, 0.05, base_z))
        return trigger_box_centre(anchor, axes, self.SUNVISOR_SIZE)

    def test_the_mirrored_sunvisor_pair_comes_out_symmetric(self) -> None:
        left = self._sunvisor_centre("l", 0.0)
        right = self._sunvisor_centre("r", -0.04)
        self.assertAlmostEqual(left[0], -right[0], places=6)
        self.assertAlmostEqual(left[1], right[1], places=6)
        self.assertAlmostEqual(left[2], right[2], places=6)

    def test_reading_the_offset_as_a_centre_breaks_that_symmetry(self) -> None:
        # What the preview used to draw: the pair 40 mm apart in z.
        def as_centre(side: str, base_z: float):
            frame = trigger_frame(
                *(self.SUNVISOR_NODES[n] for n in ("rf1", f"rf1{side}", "rf2"))
            )
            return local_to_world(frame, (0.25, 0.05, base_z))

        left, right = as_centre("l", 0.0), as_centre("r", -0.04)
        self.assertGreater(abs(left[2] - right[2]), 0.03)

    def test_a_sphere_sits_on_its_anchor_rather_than_hanging_off_it(self) -> None:
        # A sphere has no corner, and its size is a radius, so the anchor is
        # the middle. These were the ones that already looked right.
        vertices, _faces = trigger_shape_mesh(
            (0.4, -0.5, 0.9), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 0.02, "sphere"
        )
        centre = [sum(v[i] for v in vertices) / len(vertices) for i in range(3)]
        for value, expected in zip(centre, (0.4, -0.5, 0.9)):
            self.assertAlmostEqual(value, expected, places=6)

    def test_the_box_spans_its_size_from_the_anchor(self) -> None:
        axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        vertices, _faces = trigger_shape_mesh(
            (0.0, 0.0, 0.0), axes, {"x": 0.2, "y": 0.4, "z": 0.6}, "box"
        )
        low = [min(v[i] for v in vertices) for i in range(3)]
        high = [max(v[i] for v in vertices) for i in range(3)]
        for value in low:
            self.assertAlmostEqual(value, 0.0, places=9)
        # y/z swapped, as the engine reads them
        for value, expected in zip(high, (0.2, 0.6, 0.4)):
            self.assertAlmostEqual(value, expected, places=9)


class ConvertedBoxPlacementTests(unittest.TestCase):
    """Where the preview draws a box once its transform is applied."""

    CORNERS = [(0.7, -0.5, 0.9), (0.8, -0.4, 1.0)]

    def test_mirror_reflects_across_the_centreline(self) -> None:
        moved = converted_trigger_corners(self.CORNERS, "mirror", 0.0)
        self.assertEqual(moved, [(-0.7, -0.5, 0.9), (-0.8, -0.4, 1.0)])

    def test_a_mirror_delta_nudges_the_reflection_rather_than_replacing_it(self) -> None:
        # A box given a Move X reflects first and then slides; the reflection
        # is still the thing being corrected.
        moved = converted_trigger_corners(self.CORNERS, "mirror", -0.05)
        for (x, y, z), (sx, sy, sz) in zip(moved, self.CORNERS):
            self.assertAlmostEqual(x, -sx - 0.05, places=9)
            self.assertAlmostEqual(y, sy, places=9)
            self.assertAlmostEqual(z, sz, places=9)

    def test_move_slides_along_x_by_the_conversion_delta(self) -> None:
        moved = converted_trigger_corners(self.CORNERS, "translate", -0.71)
        for (x, y, z), (sx, sy, sz) in zip(moved, self.CORNERS):
            self.assertAlmostEqual(x, sx - 0.71, places=9)
            self.assertAlmostEqual(y, sy, places=9)
            self.assertAlmostEqual(z, sz, places=9)

    def test_skip_and_an_unresolved_box_stay_where_they_were(self) -> None:
        for action in ("skip", "", "something_unexpected"):
            self.assertEqual(
                converted_trigger_corners(self.CORNERS, action, -0.71),
                list(self.CORNERS),
                action,
            )

    def test_mirroring_twice_returns_the_box_to_its_start(self) -> None:
        there = converted_trigger_corners(self.CORNERS, "mirror", 0.0)
        back = converted_trigger_corners(there, "mirror", 0.0)
        self.assertEqual(back, list(self.CORNERS))


class TriggerModeRecordTests(unittest.TestCase):
    """Records are keyed by the box's authored position, not by its part.

    That is what makes them trim-proof: the same switch authored at the same
    place by a road dash and a race dash is one answer, and two boxes that
    merely share a name stay separate.
    """

    AT = (0.691, -0.756, 0.513)

    def test_setting_and_clearing_one_box(self) -> None:
        conversion: dict = {}
        self.assertEqual(trigger_mode_map(conversion), {})
        set_trigger_mode(conversion, "hood_int", self.AT, MODE_MIRROR)
        self.assertEqual(trigger_mode_map(conversion), {("hood_int", self.AT): MODE_MIRROR})
        clear_trigger_mode(conversion, "hood_int", self.AT)
        self.assertEqual(trigger_mode_map(conversion), {})

    def test_two_declarations_at_one_position_share_an_answer(self) -> None:
        # ardente_dash and ardente_dash_race both author this box here.
        conversion: dict = {}
        set_trigger_mode(conversion, "headlights", self.AT, MODE_TRANSLATE)
        set_trigger_mode(conversion, "headlights", list(self.AT), MODE_TRANSLATE)
        self.assertEqual(len(conversion["triggers"]), 1)

    def test_the_same_id_at_two_positions_is_two_rows(self) -> None:
        conversion: dict = {}
        other = (0.012, -0.429, 0.788)
        set_trigger_mode(conversion, "headlights", self.AT, MODE_MIRROR)
        set_trigger_mode(conversion, "headlights", other, MODE_SKIP)
        self.assertEqual(
            trigger_mode_map(conversion),
            {("headlights", self.AT): MODE_MIRROR, ("headlights", other): MODE_SKIP},
        )

    def test_positions_match_to_the_millimetre(self) -> None:
        conversion: dict = {}
        set_trigger_mode(conversion, "hood_int", self.AT, MODE_MIRROR)
        # the same box, re-derived with floating-point noise
        noisy = (0.6910004, -0.7559996, 0.5130002)
        set_trigger_mode(conversion, "hood_int", noisy, MODE_SKIP)
        self.assertEqual(len(conversion["triggers"]), 1)
        self.assertEqual(trigger_mode_map(conversion)[("hood_int", self.AT)], MODE_SKIP)

    def test_records_survive_a_save_and_reload(self) -> None:
        conversion: dict = {}
        set_trigger_mode(conversion, "hood_int", self.AT, MODE_MIRROR)
        reloaded = json.loads(json.dumps(conversion))
        self.assertEqual(trigger_mode_map(reloaded), {("hood_int", self.AT): MODE_MIRROR})

    def test_malformed_records_are_dropped_rather_than_crashing(self) -> None:
        conversion = {
            "triggers": [
                {"id": "", "at": [0, 0, 0], "mode": MODE_MIRROR},
                {"id": "t", "at": [0, 0], "mode": MODE_MIRROR},
                {"id": "t", "at": [0, 0, 0], "mode": "nonsense"},
                "not a record",
            ]
        }
        self.assertEqual(trigger_mode_map(conversion), {})


class TriggerOffsetRecordTests(unittest.TestCase):
    """A box's Move X rides on the same position-keyed record as its mode."""

    AT = (0.691, -0.756, 0.513)

    def moved(self) -> dict:
        conversion: dict = {}
        set_trigger_mode(conversion, "hood_int", self.AT, MODE_TRANSLATE)
        return conversion

    def test_an_offset_needs_a_box_to_attach_to(self) -> None:
        conversion: dict = {}
        set_trigger_offset(conversion, "hood_int", self.AT, 0.42)
        self.assertEqual(trigger_offset_map(conversion), {})

    def test_setting_and_clearing_one_offset(self) -> None:
        conversion = self.moved()
        set_trigger_offset(conversion, "hood_int", self.AT, -0.42)
        self.assertEqual(trigger_offset_map(conversion), {("hood_int", self.AT): -0.42})
        set_trigger_offset(conversion, "hood_int", self.AT, None)
        self.assertEqual(trigger_offset_map(conversion), {})
        # clearing the distance must not disturb the transform
        self.assertEqual(trigger_mode_map(conversion), {("hood_int", self.AT): MODE_TRANSLATE})

    def test_an_offset_survives_a_save_and_reload(self) -> None:
        conversion = self.moved()
        set_trigger_offset(conversion, "hood_int", self.AT, -0.42)
        reloaded = json.loads(json.dumps(conversion))
        self.assertEqual(trigger_offset_map(reloaded), {("hood_int", self.AT): -0.42})

    def test_a_mirror_keeps_its_offset(self) -> None:
        # Mirror spends the column on a nudge over the reflection, so unlike
        # Skip it has something to do with the number.
        conversion = {"triggers": [{"id": "t", "at": [0, 0, 0], "mode": MODE_MIRROR, "offset": 0.4}]}
        self.assertEqual(trigger_offset_map(conversion), {("t", (0.0, 0.0, 0.0)): 0.4})

    def test_a_skipped_row_parks_its_offset_rather_than_losing_it(self) -> None:
        # Skip is routinely a "what does it look like without this" toggle, so
        # the number has to be there when the row comes back. Nothing reads it
        # meanwhile -- the resolver only asks on the Move and Mirror branches.
        conversion = {"triggers": [{"id": "t", "at": [0, 0, 0], "mode": MODE_SKIP, "offset": 0.4}]}
        self.assertEqual(trigger_offset_map(conversion), {("t", (0.0, 0.0, 0.0)): 0.4})

    def test_a_round_trip_through_skip_keeps_the_offset(self) -> None:
        conversion = self.moved()
        set_trigger_offset(conversion, "hood_int", self.AT, -0.42)
        for mode in (MODE_SKIP, MODE_MIRROR, MODE_TRANSLATE):
            set_trigger_mode(conversion, "hood_int", self.AT, mode)
            self.assertEqual(
                trigger_offset_map(conversion), {("hood_int", self.AT): -0.42}, mode
            )

    def test_junk_and_zero_offsets_read_as_no_override(self) -> None:
        for value in ("", None, "half a metre", 0, 0.0, float("nan"), float("inf")):
            conversion = self.moved()
            set_trigger_offset(conversion, "hood_int", self.AT, value)
            self.assertEqual(trigger_offset_map(conversion), {}, repr(value))


class TriggerOffsetDeltaTests(unittest.TestCase):
    """What the build actually slides a box by, once a Move X is set.

    The sign is read against the trim's target hand, so the same saved number
    converts correctly whichever way round the config runs.
    """

    PART = """"ardente_hood": {
    "slotType": "ardente_hood",
    "triggers2":[
      ["id", "idRef:", "idX:", "idY:", "type", "size", "baseRotation", "rotation", "translation", "baseTranslation"],
      ["hood_int", "f5ll","f5l","f6ll", "box", {"x":0.04, "y":0.08, "z":0.08}, {"x":-14, "y":-6, "z":-9}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":0.13, "y":0.0, "z":-0.15}],
    ],
}"""
    NODES = {
        "f5l": (0.316, -0.943, 0.599),
        "f5ll": (0.8592, -0.883, 0.5209),
        "f6ll": (0.7539, -0.8056, 0.8997),
    }

    def conversion(self, offset: object = None) -> dict:
        at = authored_trigger_positions(self.PART, self.NODES)["hood_int"]
        conversion: dict = {"delta": {"manual": True, "magnitude": 0.7}}
        set_trigger_mode(conversion, "hood_int", at, MODE_TRANSLATE)
        if offset is not None:
            set_trigger_offset(conversion, "hood_int", at, offset)
        return conversion

    def delta(self, conversion: dict, target_hand: str) -> float:
        follows = trigger_modes_for_part(
            conversion, None, self.PART, self.NODES, target_hand
        )
        action, delta, _matrix = follows["hood_int"]
        self.assertEqual(action, "translate")
        return delta

    def test_without_an_override_the_box_travels_the_shared_delta(self) -> None:
        conversion = self.conversion()
        self.assertAlmostEqual(self.delta(conversion, HAND_RHD), -0.7, places=9)
        self.assertAlmostEqual(self.delta(conversion, HAND_LHD), 0.7, places=9)

    def test_a_positive_override_replaces_the_distance_not_the_direction(self) -> None:
        conversion = self.conversion(0.25)
        self.assertAlmostEqual(self.delta(conversion, HAND_RHD), -0.25, places=9)
        self.assertAlmostEqual(self.delta(conversion, HAND_LHD), 0.25, places=9)

    def test_a_negative_override_sends_the_box_the_other_way(self) -> None:
        conversion = self.conversion(-0.25)
        self.assertAlmostEqual(self.delta(conversion, HAND_RHD), 0.25, places=9)
        self.assertAlmostEqual(self.delta(conversion, HAND_LHD), -0.25, places=9)


class _StubContext:
    """Just the vehicle-wide node map trigger identity is resolved against."""

    def __init__(self, node_positions: dict) -> None:
        self.node_positions = dict(node_positions)


class SavedAnswerSurvivesTrimNodeMovesTest(unittest.TestCase):
    """One answer, every trim -- even the trims that move the ref nodes.

    The Triggers table is keyed on authored position, and it reads that position
    off the vehicle-wide node map because that is the only frame every trim
    shares. A trim that repositions a ref node moves the authored point with it:
    the scintilla's spider roof drops f6l by 2 cm, walking the hood release's
    anchor from (0.685, -0.764, 0.510) to (0.691, -0.756, 0.513) -- past the
    millimetre the key rounds to, so the build stopped recognising its own saved
    answer in fourteen of the sixteen trims and quietly handed the box back to a
    ladder that has no owner for it.
    """

    PART = """"scintilla_hood": {
    "slotType": "scintilla_hood",
    "triggers2":[
      ["id", "idRef:", "idX:", "idY:", "type", "size", "baseRotation", "rotation", "translation", "baseTranslation"],
      ["hood_int", "f6ll","f6l","f5ll", "box", {"x":0.08, "y":0.08, "z":0.08}, {"x":-35, "y":20, "z":-40}, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, {"x":-0.05, "y":0.22, "z":0.2}],
    ],
}"""
    # Vehicle-wide, as loaded from the jbeam.
    NODES = {
        "f6ll": (0.695, -0.847, 0.8),
        "f6l": (0.285, -1.238, 0.8),
        "f5ll": (0.874, -0.915, 0.49),
    }
    # The spider trims resolve f6l 2 cm lower.
    TRIM_NODES = {**NODES, "f6l": (0.285, -1.238, 0.78)}

    def follows(self, trim_nodes: dict) -> dict:
        conversion: dict = {"delta": {"manual": True, "magnitude": 0.7}}
        at = authored_trigger_positions(self.PART, self.NODES)["hood_int"]
        set_trigger_mode(conversion, "hood_int", at, MODE_MIRROR)
        return trigger_modes_for_part(
            conversion, _StubContext(self.NODES), self.PART, trim_nodes, HAND_RHD
        )

    def test_the_trim_that_moved_the_node_still_matches_the_answer(self) -> None:
        anchors = {
            name: authored_trigger_positions(self.PART, nodes)["hood_int"]
            for name, nodes in (("vehicle", self.NODES), ("trim", self.TRIM_NODES))
        }
        # The premise: the two anchors really are further apart than the key's
        # rounding, so matching on the trim's own number cannot work.
        self.assertNotEqual(
            [round(value, 3) for value in anchors["vehicle"]],
            [round(value, 3) for value in anchors["trim"]],
        )
        self.assertEqual(self.follows(self.TRIM_NODES)["hood_int"][0], "mirror")

    def test_the_trims_that_leave_the_nodes_alone_are_unaffected(self) -> None:
        self.assertEqual(self.follows(self.NODES)["hood_int"][0], "mirror")

    def test_a_ref_node_only_the_trim_knows_still_resolves(self) -> None:
        # The vehicle-wide map is authoritative where it has an answer, not a
        # gate on being asked: a node it never loaded still comes from the trim.
        vehicle_nodes = {key: value for key, value in self.NODES.items() if key != "f5ll"}
        conversion: dict = {"delta": {"manual": True, "magnitude": 0.7}}
        at = authored_trigger_positions(self.PART, self.NODES)["hood_int"]
        set_trigger_mode(conversion, "hood_int", at, MODE_MIRROR)
        follows = trigger_modes_for_part(
            conversion, _StubContext(vehicle_nodes), self.PART, self.NODES, HAND_RHD
        )
        self.assertEqual(follows["hood_int"][0], "mirror")


class AnsweredTriggerJustifiesACloneTest(unittest.TestCase):
    """The clone decision has to hear the Triggers table too.

    A part is cloned when it holds something handed, and for the scintilla hood
    the only handed thing is the release box -- the bonnet itself never moves.
    Deciding that on the attribution ladder alone meant the answer could not
    reach the output in exactly the case the table exists for: a box with no
    owner, which is why the user had to answer it in the first place.
    """

    PART = RelocatableTriggerTest.PART
    NODES = RelocatableTriggerTest.NODES

    def test_an_answered_mirror_needs_the_clone_the_ladder_never_asked_for(self):
        follows = {"hood_int": ("mirror", 0.0, None)}
        self.assertTrue(
            part_has_relocatable_trigger(self.PART, self.NODES, ([], {}, []), follows)
        )
        # No ladder at all is the real scintilla case: six of sixteen boxes.
        self.assertTrue(part_has_relocatable_trigger(self.PART, self.NODES, None, follows))

    def test_an_answered_skip_is_not_overruled_into_a_clone(self):
        owners = ([], {"f5ll": ("mirror", 0.0)}, [])
        self.assertFalse(
            part_has_relocatable_trigger(
                self.PART, self.NODES, owners, {"hood_int": None}
            )
        )

    def test_an_unanswered_box_still_takes_the_ladder(self):
        owners = ([], {"f5ll": ("mirror", 0.0)}, [])
        # Answering the bonnet toggle says nothing about the release beside it.
        self.assertTrue(
            part_has_relocatable_trigger(self.PART, self.NODES, owners, {"hood": None})
        )


class EngineGroundTruthTests(unittest.TestCase):
    """Placements measured from the running game, not inferred from jbeam.

    Captured with scripts/dump_triggers.lua on a vanilla Ardente: each case is
    the trigger's own ref-node frame, its authored row, and the centre the
    ENGINE reported through VehicleTrigger:getCenter(). Everything is
    expressed in that frame, so the vehicle's position and heading drop out.

    The etk800 rows are the ones that pin the rotation convention: it ships
    boxes rotated about z alone, which no other dump had, and those are what
    show the y and z euler columns driving each other's frame axis. The
    Ardente rows are then an independent check on a different vehicle --
    hood_int in particular is rotated about all three axes at once.

    Tolerance is the fixture's own 5-decimal rounding (0.01 mm per axis), not
    slack in the maths: against the unrounded dumps every one of these is
    exact to the printed precision.
    """

    # (name, ref, xNode, yNode, size, baseTranslation, baseRotation deg,
    #  and the centre the ENGINE reported) -- all vehicle-relative.
    CASES = [
        # etk800. Named for what each one contributes -- the dump reports only
        # a numeric id, and guessing a part name from a ref node would be a
        # guess written down as fact.
        ("etk800 #0 no rotation",
         (1.17958, 0.52300, 0.67628), (1.17960, -0.05676, 0.65026), (1.23980, 0.49589, 0.39605),
         {"x": 0.2, "y": 0.05, "z": 0.05}, {"x": 0.08, "y": 0.07, "z": -0.029},
         (0.0, 0.0, 0.0), (1.20342, 0.33765, 0.57651)),
        ("etk800 #1 x, and a negative size.y",
         (1.17973, -0.50649, 0.62563), (1.17960, -0.05676, 0.65026), (1.23983, -0.53383, 0.36536),
         {"x": 0.15, "y": -0.05, "z": 0.06}, {"x": 0.45, "y": -0.02, "z": -0.085},
         (12.0, 0.0, -0.2), (1.06763, 0.02234, 0.62401)),
        ("etk800 #10 y and z together",
         (0.32971, -1.88634, 0.58658), (-0.04025, -1.83626, 0.58135), (0.32967, -1.60715, 0.67390),
         {"x": 0.08, "y": 0.04, "z": 0.08}, {"x": -0.04, "y": -0.04, "z": -0.04},
         (0.0, -4.0, 4.0), (0.33406, -1.88404, 0.56944)),
        ("etk800 #17 z alone",
         (0.32978, 2.52605, 0.50678), (0.02975, 2.51605, 0.50646), (0.32933, 2.45773, 0.82612),
         {"x": 0.1, "y": 0.08, "z": 0.08}, {"x": -0.05, "y": 0.22, "z": 0.0},
         (0.0, 0.0, -3.0), (0.32891, 2.43512, 0.75323)),
        ("etk800 #18 z alone, different extents",
         (0.32978, 2.52605, 0.50678), (0.02975, 2.51605, 0.50646), (0.32933, 2.45773, 0.82612),
         {"x": 0.12, "y": 0.06, "z": 0.06}, {"x": -0.06, "y": 0.0, "z": 0.06},
         (0.0, 0.0, -3.0), (0.33131, 2.43487, 0.51797)),
        # Ardente
        ("hazard",
         (0.51473, -0.28077, 0.53278), (-0.19528, -0.28079, 0.53236), (0.51463, -0.32782, 0.70990),
         {"x": 0.03, "y": 0.025, "z": 0.015}, {"x": 0.34, "y": -0.04, "z": -0.09},
         (45.0, 0.0, 0.0), (0.15972, -0.19057, 0.52978)),
        ("headlights",
         (0.51469, -0.14702, 0.57077), (0.72542, -0.16214, 0.60306), (-0.19538, -0.32784, 0.70948),
         0.025, {"x": 0.2, "y": 0, "z": 0},
         (0.0, 0.0, 0.0), (0.71189, -0.16117, 0.60100)),
        ("hood_int",
         (1.01904, -0.58992, 0.28770), (0.47583, -0.65000, 0.36528), (0.91354, -0.51309, 0.66654),
         {"x": 0.04, "y": 0.08, "z": 0.08}, {"x": 0.13, "y": 0, "z": -0.15},
         (-14.0, -6.0, -9.0), (0.84951, -0.49958, 0.31072)),
        ("sw_ignition",
         (0.32005, 0.00001, 0.00018), (0.00000, 0.00000, -0.00000), (0.32000, 0.62315, 0.00154),
         0.015, {"x": 0.125, "y": 0.052, "z": 0.34},
         (0.0, 0.0, 0.0), (0.19485, 0.05127, 0.34023)),
        ("tailgate_int",
         (0.51473, -0.28077, 0.53278), (-0.19528, -0.28079, 0.53236), (0.51463, -0.32782, 0.70990),
         {"x": 0.025, "y": 0.025, "z": 0.025}, {"x": -0.32, "y": 0.01, "z": -0.04},
         (0.0, 0.0, 0.0), (0.82221, -0.25995, 0.56177)),
        ("toggleESCMode",
         (0.00000, 0.00000, -0.00000), (0.32005, 0.00001, 0.00018), (-0.00000, 0.62314, 0.00136),
         {"x": 0.025, "y": 0.025, "z": 0.025}, {"x": 0.109, "y": 0.084, "z": -0.33},
         (0.0, 0.0, 0.0), (0.12132, 0.09581, 0.31778)),
    ]

    def test_the_preview_places_boxes_where_the_engine_does(self) -> None:
        for name, ref, xn, yn, size, bt, rot, engine in self.CASES:
            with self.subTest(name):
                # Position measures along the raw ref vectors, orientation uses
                # the squared-up frame -- the same split the app applies.
                anchor = local_to_world(
                    trigger_placement_frame(ref, xn, yn), (bt["x"], bt["y"], bt["z"])
                )
                if isinstance(size, (int, float)):
                    centre = anchor            # a sphere is centred on its offset
                else:
                    axes = trigger_box_axes(trigger_frame(ref, xn, yn), rot)
                    centre = trigger_box_centre(anchor, axes, size)
                error = math.dist(centre, engine)
                self.assertLess(
                    error, 0.00005, f"{name}: {error * 1000:.3f} mm from the engine"
                )


# hopper_interior.jbeam and hopper_seat_F*.jbeam: the dash and column cage, the
# seat pair the transfer-case box hangs off, and the handbrake node that has no
# counterpart on the other side. int_strw_xp_rhd is the twin BeamXP generates
# for the relocated steering column.
HOPPER_NODES = {
    "dsh": (0.0, -0.105, 1.029),
    "dshl": (0.395, -0.105, 1.029),
    "dshr": (-0.395, -0.105, 1.029),
    "int_strw": (0.395, 0.012, 1.081),
    "int_strw_xp_rhd": (-0.395, 0.012, 1.081),
    "sf1l": (0.13, 0.05, 0.78),
    "sf1r": (-0.13, 0.05, 0.78),
    "int_pbrk": (-0.1, 0.25, 0.72),
}


def engine_shape(row_text: str, nodes: dict) -> list:
    """The box BeamNG will draw for one written row, as its corner set.

    Offsets along the raw ref vectors, orientation on the squared-up frame --
    the split EngineGroundTruthTests pins against the running game.
    """
    columns = trigger_column_names(section(row_text))
    index_of = {name: idx for idx, name in enumerate(columns) if name}
    row = row_text.strip().rstrip(",")
    spans = _row_element_spans(row)
    refs = [
        _row_string_value(row[spans[index_of[c]][0] : spans[index_of[c]][1]])
        for c in ("idRef", "idX", "idY")
    ]
    points = [nodes[node_id] for node_id in refs]
    square = trigger_frame(*points)
    place = trigger_placement_frame(*points) or square
    anchor = local_to_world(
        place, _trigger_row_vector(row, spans, index_of, "baseTranslation")
    )
    extra = _trigger_row_vector(row, spans, index_of, "translation")
    anchor = tuple(
        anchor[i] + sum(extra[a] * place[a + 1][i] for a in range(3)) for i in range(3)
    )
    axes = trigger_box_axes(
        square,
        _trigger_row_vector(row, spans, index_of, "baseRotation"),
        _trigger_row_vector(row, spans, index_of, "rotation"),
    )
    corners, _faces = trigger_shape_mesh(
        anchor,
        axes,
        _trigger_row_size(row, spans, index_of),
        _trigger_row_shape(row, spans, index_of),
    )
    return list(corners)


def shape_distance(want: list, got: list) -> float:
    """How far apart two corner sets are; a reflection reorders them."""
    def one_way(a, b):
        return max(min(math.dist(p, q) for q in b) for p in a)

    return max(one_way(want, got), one_way(got, want))


class HopperMisplacedBoxTests(unittest.TestCase):
    """Two boxes the hopper put metres of interior away from their controls.

    Both were visible in the game and invisible in the app: the preview draws
    the reflection or the slide of the authored corners directly, so it was
    right both times and only the written row disagreed.
    """

    def test_a_skewed_target_triple_still_lands_on_the_moved_control(self) -> None:
        """The ignition switch is set to Move, so only its idY picks up the
        relocated column's twin and idRef/idX stay on the left of the dash.
        That leaves a triple spanning the whole car, whose raw y runs almost
        along x -- and squaring it up before measuring put the switch 97 mm
        away, down on the dash fascia instead of on the column."""
        authored = (
            '        ["sw_ignition", "dshl","dsh", "int_strw", "sphere", 0.025,'
            ' {"x":25,"y":0,"z":0}, {"x":0,"y":0,"z":0}, {"x":0,"y":0,"z":0},'
            ' {"x":0.07,"y":0.075,"z":-0.03}],'
        )
        out = rewrite_triggers(
            section(authored),
            HOPPER_NODES,
            build_node_mirror_map(HOPPER_NODES),
            None,
            {"int_strw": "int_strw_xp_rhd"},
            {"sw_ignition": ("translate", -0.79, None)},
        )
        row = [line for line in out.splitlines() if "sw_ignition" in line][0]
        self.assertIn("int_strw_xp_rhd", row)  # it did follow the column
        before = engine_shape(authored, HOPPER_NODES)
        want = [(x - 0.79, y, z) for x, y, z in before]
        self.assertLess(shape_distance(want, engine_shape(row, HOPPER_NODES)), 1e-6)

    def test_an_unrepointed_mirror_flips_the_extent_the_frame_kept(self) -> None:
        """The transfer-case box hangs off the seat pair and the handbrake node,
        and the handbrake has no counterpart, so nothing repoints and the frame
        does not flip. Negating the frame-z extent anyway -- right only when the
        triple was repointed -- grew the box the wrong way from a correctly
        mirrored corner, landing it 150 mm off, over the shifter and 14 cm high.
        """
        authored = (
            '        ["transfercaseToggle","sf1r","sf1l","int_pbrk","box",'
            '{"x":0.05,"y":0.14,"z":0.16},{"x":15,"y":0,"z":0},'
            '{"x":0,"y":0,"z":0},{"x":0,"y":0,"z":0},'
            '{"x":0.205,"y":0.01,"z":-0.07}],'
        )
        out = rewrite_triggers(
            section(authored),
            HOPPER_NODES,
            build_node_mirror_map(HOPPER_NODES),
            None,
            None,
            {"transfercaseToggle": ("mirror", 0.0, None)},
        )
        row = [line for line in out.splitlines() if "transfercaseToggle" in line][0]
        self.assertIn('"sf1r","sf1l","int_pbrk"', row)  # nothing to repoint at
        # The frame's x axis is the one the reflection turned around, and after
        # the size column's own y/z swap that is size.x.
        self.assertIn('{"x":-0.05,"y":0.14,"z":0.16}', row)
        before = engine_shape(authored, HOPPER_NODES)
        want = [(-x, y, z) for x, y, z in before]
        # Only the written row's own six-decimal rounding is left.
        self.assertLess(shape_distance(want, engine_shape(row, HOPPER_NODES)), 1e-6)



_ROOF_NODES = {
    "rf1": (0.0, -0.35, 1.3), "rf1l": (0.6, -0.35, 1.28),
    "rf1r": (-0.6, -0.35, 1.28), "rf2": (0.0, 0.3, 1.35),
}


class GlobalAnchorTriggerTest(unittest.TestCase):
    """2026-10-19: BeamNG 0.40 rows that state their anchor in vehicle space."""

    SECTION = (
        '[["id", "idRef:", "idX:", "idY:", "type", "size", "baseRotation", "rotation", '
        '"translation", "baseTranslation"], ["sunvisor_L", "rf1", "rf1l", "rf2", "box", '
        '{"x":0.401, "y":0.04, "z":0.04}, {"x":0, "y":0, "z":-1}, {"x":0, "y":0, "z":0}, '
        '{"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, '
        '{"mesh":"ardente_sunvisor_L", "baseTranslationGlobal":{"x":0.118, "y":-0.328, "z":1.266}}]]'
    )

    def test_the_global_anchor_places_the_box_not_the_ref_node(self):
        positions = authored_trigger_positions('{"p":{"triggers2":' + self.SECTION + "}}", _ROOF_NODES)
        self.assertEqual(positions["sunvisor_L"], (0.118, -0.328, 1.266))

    def test_mirroring_reflects_the_global_anchor_and_keeps_the_options(self):
        out = rewrite_triggers(
            self.SECTION, _ROOF_NODES, {"rf1l": "rf1r", "rf1r": "rf1l"},
            follows={"sunvisor_L": ("mirror", 0.0, None)},
        )
        row = sjson.decode(out)[1]
        self.assertEqual(row[-1]["mesh"], "ardente_sunvisor_L")
        anchor = row[-1]["baseTranslationGlobal"]
        self.assertAlmostEqual(anchor["x"], -0.118)
        self.assertAlmostEqual(anchor["y"], -0.328)
        self.assertAlmostEqual(anchor["z"], 1.266)


    def test_highlight_meshes_follow_the_cloned_part(self):
        from beamxp.hand_drive_core import rewrite_trigger_meshes

        section = (
            '[["id", "idRef:"], ["a", "n1", {"mesh":"ardente_sunvisor_L", "color":[1, 0.5, 0, 1]}], '
            '["b", "n2", {"mesh":["kept", "ardente_hazard"]}]]'
        )
        rows = sjson.decode(rewrite_trigger_meshes(section, {
            "ardente_sunvisor_L": "ardente_sunvisor_L_xp_rhd",
            "ardente_hazard": "ardente_hazard_xp_rhd",
        }))
        self.assertEqual(rows[1][2], {"mesh": "ardente_sunvisor_L_xp_rhd", "color": [1, 0.5, 0, 1]})
        self.assertEqual(rows[2][2]["mesh"], ["kept", "ardente_hazard_xp_rhd"])

    def test_a_mesh_with_several_copies_highlights_them_all(self):
        from beamxp.hand_drive_core import rewrite_trigger_meshes

        section = (
            '[["id", "idRef:"], ["a", "n1", {"mesh":"lever"}], '
            '["b", "n2", {"mesh":["kept", "lever"]}]]'
        )
        rows = sjson.decode(rewrite_trigger_meshes(section, {"lever": ["lever_0", "lever_1"]}))
        self.assertEqual(rows[1][2]["mesh"], ["lever_0", "lever_1"])
        self.assertEqual(rows[2][2]["mesh"], ["kept", "lever_0", "lever_1"])

    def test_highlight_names_the_baked_copy_the_part_draws(self):
        # 2026-10-24: The Percheron mixer platform comes from vehicles/common,
        # so its flexbodies draw per-row baked copies; the triggers named the
        # plain _xp_rhd copy instead and lit up nothing.
        from pathlib import Path
        from types import SimpleNamespace

        from beamxp.core.models import SharedBakeContext
        from beamxp.hand_drive_core import clone_part_for_target

        part = (
            '"mixer_platform": {\n'
            '"slotType": "mixer_platform",\n'
            '"flexbodies": [\n'
            '    ["mesh", "[group]:", "nonFlexMaterials"],\n'
            '    ["mixer_start", ["mixer_platform"]],\n'
            '],\n'
            '"triggers2": [\n'
            '    ["id", "label", "idRef:", "idX:", "idY:", "type", "size", "baseRotation", "rotation", "translation", "baseTranslation"],\n'
            '    ["mixer_start", "", "p1", "p2", "p3", "sphere", 0.02, {"x":0, "y":0, "z":0}, {"x":0, "y":0, "z":0}, '
            '{"x":0, "y":0, "z":0}, {"x":0.2, "y":0.1, "z":0.1}, {"mesh":"mixer_start"}],\n'
            '],\n'
            '}'
        )
        context = SimpleNamespace(
            source_zip=Path("percheron.zip"),
            objects={"mixer_start": SimpleNamespace(
                dae_path="vehicles/common/mixer/mixer.dae", dae_source_zip=None
            )},
        )
        bake = SharedBakeContext(
            context=context, config_name="mixer_A", target_hand=HAND_RHD,
            source_part_id="mixer_platform", object_modes={"mixer_start": MODE_MIRROR},
            structural_sources={}, translate_magnitudes={}, baked_specs=[],
        )
        out = clone_part_for_target(
            part, "mixer_platform", HAND_RHD, None,
            {"mixer_start": "mixer_start_xp_rhd"}, {}, {}, {}, {}, {}, shared_bake=bake,
        )
        [spec] = bake.baked_specs
        self.assertIn(f'["{spec.output_mesh}", ["mixer_platform"]]', out)
        self.assertIn(f'{{"mesh":"{spec.output_mesh}"}}', out)
        self.assertNotIn('"mixer_start_xp_rhd"', out)


if __name__ == "__main__":
    unittest.main()
