from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
    IslandCandidate,
    SourceFaceRef,
    _candidate_union_boundary,
    _classify_region,
    _find_eager_child_adoptions,
    _IslandGeometry,
    _resolve_late_host_adoptions,
    _resolve_touching_symmetric_unions,
    _surface_points_and_samples,
    analyse_symmetry_sweep,
    build_topology,
    measure_perimeter_symmetry,
    measure_region_depth_ratio,
    measure_region_self_reflection,
    pseudo_aspect_ratio_from_area_perimeter,
)


class RigidCopyClearanceTests(unittest.TestCase):
    """2026-10-22: the Percheron fascia is authored 0.147 mm off the cab panel;
    its rigid copy reached 0.157 mm inside it and lost a letter in game."""

    SLOPE = 0.002  # the strip tilts 0.2 mm end to end, so it is only nearly symmetric

    def _strip(self):
        def y(x):
            return 0.001 + self.SLOPE * x

        vertices = np.array(
            [[-0.05, y(-0.05), 0.0], [0.05, y(0.05), 0.0], [0.05, y(0.05), 0.02], [-0.05, y(-0.05), 0.02]],
            dtype=float,
        )
        triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        return build_topology(
            vertices, triangles, [SourceFaceRef(0, "strip", 0, 0), SourceFaceRef(0, "strip", 0, 1)]
        )

    def _host(self, gap):
        def y(x):
            return 0.001 + self.SLOPE * x - gap

        corners = [[-0.1, y(-0.1), -0.01], [0.1, y(0.1), -0.01], [0.1, y(0.1), 0.03], [-0.1, y(-0.1), 0.03]]
        a, b, c, d = (np.array(corner) for corner in corners)
        return np.array([[a, b, c], [a, c, d]])

    def _measurement(self):
        from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
            SymmetryMeasurement,
        )

        return SymmetryMeasurement(
            centroid=(0.0, 0.001, 0.01), plane_normal=(1.0, 0.0, 0.0),
            post_reflection_variance=0.0, rms_error=0.0, max_error=0.0,
            initial_plane_normal=(1.0, 0.0, 0.0), initial_post_reflection_variance=0.0,
            initial_rms_error=0.0, initial_max_error=0.0, mirror_plane_y_tilt_degrees=0.0,
            rigid_y_rotation_correction_degrees=0.0, tilt_search_applied=False,
            whole_loop_sample_count=0, sibling_pair_count=0, mirror_crossings=0, passed=True,
        )

    def test_the_copy_loses_the_clearance_the_strip_was_authored_with(self) -> None:
        from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
            measure_rigid_copy_clearance,
        )

        original, copy = measure_rigid_copy_clearance(
            self._strip(), (0, 1), (0.0, 0.001, 0.01), (1.0, 0.0, 0.0), self._host(0.0001)
        )
        self.assertAlmostEqual(original, 0.0001, places=6)
        self.assertAlmostEqual(copy, 0.0001 - 2 * self.SLOPE * 0.05, places=6)

    def test_a_copy_losing_more_than_the_tolerance_goes_back_on_the_carrier(self) -> None:
        from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
            _measurement_survives_self_reflection,
        )

        topology, host = self._strip(), self._host(0.0001)
        kept = _measurement_survives_self_reflection(
            topology, (0, 1), self._measurement(), 0.0005, lambda: host, math.inf
        )
        self.assertIsNotNone(kept, "without the gate the strip is symmetric enough")
        self.assertIsNone(
            _measurement_survives_self_reflection(
                topology, (0, 1), self._measurement(), 0.0005, lambda: host, 0.00005
            )
        )
        self.assertIsNotNone(
            _measurement_survives_self_reflection(
                topology, (0, 1), self._measurement(), 0.0005, lambda: host, 0.0003
            )
        )

    def test_the_sampling_grid_scales_with_the_region(self) -> None:
        from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
            _dense_surface_samples,
        )

        triangle = np.array([[[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.0, 0.4, 0.0]]])
        coarse = _dense_surface_samples(triangle, 0.4 / 40)
        fine = _dense_surface_samples(triangle * 0.1, 0.04 / 40)
        self.assertEqual(len(coarse), len(fine))
        # divided along the hypotenuse, the longest edge: ceil(0.0566 / 0.001) steps
        steps = 57
        self.assertEqual(len(fine), (steps + 1) * (steps + 2) // 2)
        along_edge = np.linalg.norm(np.diff(fine[: steps + 1], axis=0), axis=1)
        self.assertLessEqual(float(along_edge.max()), 0.001)

    def test_nothing_nearby_leaves_the_candidate_alone(self) -> None:
        from mesh_segmentation_transform.beamxp_transform_sym_mesh_POC import (
            _measurement_survives_self_reflection,
        )

        far = self._host(0.05)
        kept = _measurement_survives_self_reflection(
            self._strip(), (0, 1), self._measurement(), 0.0005, lambda: far, 0.0
        )
        self.assertIsNotNone(kept)
        self.assertEqual(kept.rigid_copy_clearance, math.inf)

    def test_spatial_batches_match_exhaustive_signed_triangle_distances(self):
        from mesh_segmentation_transform import (
            beamxp_transform_sym_mesh_POC as geometry,
        )
        rng = np.random.default_rng(81)
        points = rng.uniform(-.06, .06, (700, 3))
        surfaces = rng.uniform(-.07, .07, (90, 3, 3))
        reflected = points.copy()
        reflected[:, 0] *= -1
        normals = np.cross(surfaces[:, 1] - surfaces[:, 0], surfaces[:, 2] - surfaces[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        def exhaustive(cloud):
            nearest = np.zeros(len(cloud), dtype=int)
            distance = geometry._nearest_triangle_distances(cloud, surfaces, nearest=nearest)
            side = np.einsum('ij,ij->i', cloud - surfaces[nearest, 0], normals[nearest])
            return np.where(distance <= .005, np.where(side < 0, -distance, distance), np.nan)
        original, copy = exhaustive(points), exhaustive(reflected)
        orientation = -1 if np.nanmedian(original) < 0 else 1
        expected = np.nanmin(original * orientation), np.nanmin(copy * orientation)
        with patch.object(geometry, '_dense_surface_samples', return_value=points):
            actual = geometry.measure_rigid_copy_clearance(
                self._strip(), (0, 1), (0, 0, 0), (1, 0, 0), surfaces)
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)


def _open_square_topology():
    vertices = np.array(
        [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    triangles = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
        ],
        dtype=np.int64,
    )
    source_faces = [
        SourceFaceRef(0, "test", 0, 0),
        SourceFaceRef(0, "test", 0, 1),
    ]
    return build_topology(vertices, triangles, source_faces)


def _curved_host_with_child_topology():
    host_bulge = 0.023
    child_offset = host_bulge + 0.010
    vertices = np.array(
        [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
            [0.0, host_bulge, 0.0],
            [-0.010, child_offset, -0.010],
            [0.010, child_offset, -0.010],
            [0.010, child_offset, 0.010],
            [-0.010, child_offset, 0.010],
        ],
        dtype=float,
    )
    triangles = np.array(
        [
            [0, 1, 4],
            [1, 2, 4],
            [2, 3, 4],
            [3, 0, 4],
            [5, 6, 7],
            [5, 7, 8],
        ],
        dtype=np.int64,
    )
    source_faces = [
        SourceFaceRef(0, "test", 0, triangle_index)
        for triangle_index in range(len(triangles))
    ]
    return build_topology(vertices, triangles, source_faces)


def _flat_panel_with_proud_child_topology():
    vertices = np.array(
        [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
            [-0.050, 0.030, -0.050],
            [0.050, 0.030, -0.050],
            [0.050, 0.030, 0.050],
            [-0.050, 0.030, 0.050],
        ],
        dtype=float,
    )
    triangles = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
        ],
        dtype=np.int64,
    )
    source_faces = [
        SourceFaceRef(0, "test", 0, triangle_index)
        for triangle_index in range(len(triangles))
    ]
    return build_topology(vertices, triangles, source_faces)


def _panel_with_capped_knob_topology():
    """A flat fascia with a separate knob standing on it: a cap and a wall.

    The cap is flat and its perimeter is a square, so it passes the depth and
    symmetry filters on its own; the wall behind it does not.  That is the shape
    the Hopper's radio volume knob has, and the shape that used to ship in two
    halves on opposite sides of the car.
    """
    vertices = np.array(
        [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
            [-0.050, 0.0, -0.050],
            [0.050, 0.0, -0.050],
            [0.050, 0.0, 0.050],
            [-0.050, 0.0, 0.050],
            [-0.050, 0.030, -0.050],
            [0.050, 0.030, -0.050],
            [0.050, 0.030, 0.050],
            [-0.050, 0.030, 0.050],
        ],
        dtype=float,
    )
    triangles = [[0, 1, 2], [0, 2, 3], [8, 9, 10], [8, 10, 11]]
    for first, second in ((4, 5), (5, 6), (6, 7), (7, 4)):
        triangles.append([first, second, second + 4])
        triangles.append([first, second + 4, first + 4])
    triangles = np.array(triangles, dtype=np.int64)
    source_faces = [
        SourceFaceRef(0, "test", 0, triangle_index)
        for triangle_index in range(len(triangles))
    ]
    return build_topology(vertices, triangles, source_faces)



def _plate_with_offset_interior_topology(interior_x: float, lift: float = 0.0):
    """A square plate whose outline is symmetric but whose surface need not be.

    The four boundary edges are a square, symmetric about x = 0 to machine
    precision, so ``measure_perimeter_symmetry`` accepts the plane wherever the
    fan's interior vertex sits.  ``lift`` raises that vertex out of the plate:
    at ``interior_x = 0`` the bump is centred and the surface is still
    symmetric, and moving it off centre is what breaks the symmetry the rigid
    transform depends on.

    Sliding the vertex along x alone does *not*, which is the point -- a flat
    plate reflects onto itself whatever its triangulation, and reading that as
    asymmetry is the tessellation artefact a vertex-to-vertex measure falls for.
    """
    vertices = np.array(
        [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [1.0, 0.0, 1.0],
            [-1.0, 0.0, 1.0],
            [interior_x, lift, 0.0],
        ],
        dtype=float,
    )
    triangles = np.array(
        [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        dtype=np.int64,
    )
    source_faces = [
        SourceFaceRef(0, "test", 0, triangle_index)
        for triangle_index in range(len(triangles))
    ]
    return build_topology(vertices, triangles, source_faces)


def _touching_symmetric_regions_topology():
    vertices = np.array(
        [
            [-2.0, 0.0, -1.0],
            [0.0, 0.0, -1.0],
            [2.0, 0.0, -1.0],
            [-2.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    triangles = np.array(
        [
            [0, 1, 4],
            [0, 4, 3],
            [1, 2, 5],
            [1, 5, 4],
        ],
        dtype=np.int64,
    )
    source_faces = [
        SourceFaceRef(0, "test", 0, triangle_index)
        for triangle_index in range(len(triangles))
    ]
    return build_topology(vertices, triangles, source_faces)


def _stalk_topology(length: float):
    """A square-section tube standing off a collar, like a wiper stalk.

    The collar is the only boundary loop, so the perimeter is symmetric about
    every plane through its centre no matter how long the tube behind it is.
    """
    half = 0.01
    vertices = [
        [-half, 0.0, -half],
        [half, 0.0, -half],
        [half, 0.0, half],
        [-half, 0.0, half],
        [-half, length, -half],
        [half, length, -half],
        [half, length, half],
        [-half, length, half],
    ]
    triangles = []
    for first, second in ((0, 1), (1, 2), (2, 3), (3, 0)):
        triangles.append([first, second, second + 4])
        triangles.append([first, second + 4, first + 4])
    triangles.append([4, 5, 6])
    triangles.append([4, 6, 7])
    source_faces = [
        SourceFaceRef(0, "test", 0, triangle_index)
        for triangle_index in range(len(triangles))
    ]
    return build_topology(
        np.array(vertices, dtype=float),
        np.array(triangles, dtype=np.int64),
        source_faces,
    )


def _candidate_for_faces(topology, key: tuple[int, int], faces: tuple[int, ...]) -> IslandCandidate:
    boundary = _candidate_union_boundary(topology, faces)
    measurement = measure_perimeter_symmetry(
        topology.vertices,
        boundary.loops,
        sample_spacing=0.25,
        rms_tolerance=1e-9,
        direct_rms_tolerance=1e-9,
    )
    area = float(topology.face_areas[list(faces)].sum())
    return IslandCandidate(
        key=key,
        island_index=1,
        accepted_level=1,
        accepted_angle=90.0,
        faces=faces,
        area=area,
        pseudo_aspect_ratio=pseudo_aspect_ratio_from_area_perimeter(
            area,
            boundary.perimeter,
        ),
        depth_ratio=measure_region_depth_ratio(topology, faces, boundary.loops),
        boundary_edges=boundary.edges,
        boundary_loops=boundary.loops,
        perimeter=boundary.perimeter,
        measurement=measurement,
        host_faces=faces,
    )


class SymMeshSegmentationEdgeTests(unittest.TestCase):
    def test_pseudo_aspect_ratio_matches_rectangle_aspect(self) -> None:
        scale = 0.37
        aspect = 5.0
        area = aspect * scale * scale
        perimeter = 2.0 * (aspect + 1.0) * scale

        self.assertAlmostEqual(
            pseudo_aspect_ratio_from_area_perimeter(area, perimeter),
            aspect,
        )

    def test_pseudo_aspect_ratio_clamps_compact_shapes_to_one(self) -> None:
        self.assertEqual(pseudo_aspect_ratio_from_area_perimeter(math.pi, 2.0 * math.pi), 1.0)

    def test_symmetry_that_cannot_reach_direct_fit_is_rejected(self) -> None:
        vertices = np.array(
            [
                [-1.0, 0.0, -1.0],
                [1.0015, 0.0, -1.0],
                [1.0, 0.0, 1.0],
                [-1.0, 0.0, 1.0],
            ],
            dtype=float,
        )

        measurement = measure_perimeter_symmetry(
            vertices,
            ((0, 1, 2, 3),),
            sample_spacing=0.05,
            rms_tolerance=0.001,
            direct_rms_tolerance=0.0005,
        )

        self.assertFalse(measurement.passed)
        self.assertTrue(measurement.tilt_search_applied)
        self.assertLessEqual(measurement.initial_rms_error, 0.001)
        self.assertGreater(measurement.rms_error, 0.0005)

    def test_self_reflection_measures_the_surface_not_the_vertices(self) -> None:
        faces = (0, 1, 2, 3)
        plane = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)

        # A flat plate maps onto itself however it is triangulated, so an
        # off-centre fan vertex is not asymmetry. Measuring vertex to nearest
        # vertex would call this 0.6 and reject the region for nothing.
        skewed_mesh = _plate_with_offset_interior_topology(0.3)
        rms, maximum = measure_region_self_reflection(skewed_mesh, faces, *plane)
        self.assertAlmostEqual(rms, 0.0)
        self.assertAlmostEqual(maximum, 0.0)

        # A bump on the mirror line is still symmetric; the same bump moved off
        # it is not, and that is a difference in the surface.
        centred = _plate_with_offset_interior_topology(0.0, lift=0.1)
        self.assertAlmostEqual(measure_region_self_reflection(centred, faces, *plane)[0], 0.0)

        offset = _plate_with_offset_interior_topology(0.3, lift=0.1)
        offset_rms, offset_max = measure_region_self_reflection(offset, faces, *plane)
        self.assertGreater(offset_rms, 0.0005)
        self.assertGreater(offset_max, offset_rms)

    def test_symmetric_outline_over_asymmetric_surface_stays_on_the_carrier(self) -> None:
        # etk800's light-switch fascia in synthetic form: the perimeter fits its
        # plane, so the region used to be accepted and its rigid G*L pulled it
        # out of the mirrored carrier's recess, carrying the adopted dial with
        # it. The plane has to map the surface onto itself, not just the outline.
        topology = _plate_with_offset_interior_topology(0.3, lift=0.1)

        with patch(
            "mesh_segmentation_transform.beamxp_transform_sym_mesh_POC.topology_for_part",
            return_value=topology,
        ):
            result = analyse_symmetry_sweep(
                SimpleNamespace(),
                SimpleNamespace(key="test"),
                crease_max=90.0,
                crease_min=15.0,
                threshold_steps=2,
                min_region_faces=1,
                max_pseudo_aspect_ratio=10.0,
                max_depth_ratio=0.35,
                symmetry_tolerance_metres=0.001,
                direct_symmetry_tolerance_metres=0.0005,
                sample_spacing_metres=0.05,
            )

        self.assertEqual(result.candidates, [])
        self.assertEqual(result.remaining_faces, (0, 1, 2, 3))

    def test_the_same_plate_is_accepted_once_its_surface_is_symmetric(self) -> None:
        topology = _plate_with_offset_interior_topology(0.0, lift=0.1)

        with patch(
            "mesh_segmentation_transform.beamxp_transform_sym_mesh_POC.topology_for_part",
            return_value=topology,
        ):
            result = analyse_symmetry_sweep(
                SimpleNamespace(),
                SimpleNamespace(key="test"),
                crease_max=90.0,
                crease_min=15.0,
                threshold_steps=2,
                min_region_faces=1,
                max_pseudo_aspect_ratio=10.0,
                max_depth_ratio=0.35,
                symmetry_tolerance_metres=0.001,
                direct_symmetry_tolerance_metres=0.0005,
                sample_spacing_metres=0.05,
            )

        self.assertEqual(len(result.candidates), 1)
        candidate = result.candidates[0]
        self.assertEqual(candidate.faces, (0, 1, 2, 3))
        self.assertLessEqual(candidate.measurement.self_reflection_rms_error, 0.0005)

    def test_failed_corrected_fit_remains_on_mirrored_carrier(self) -> None:
        topology = _open_square_topology()
        topology.vertices[1, 0] += 0.0015

        with patch(
            "mesh_segmentation_transform.beamxp_transform_sym_mesh_POC.topology_for_part",
            return_value=topology,
        ):
            result = analyse_symmetry_sweep(
                SimpleNamespace(),
                SimpleNamespace(key="test"),
                crease_max=90.0,
                crease_min=15.0,
                threshold_steps=2,
                min_region_faces=1,
                max_pseudo_aspect_ratio=10.0,
                max_depth_ratio=0.35,
                symmetry_tolerance_metres=0.001,
                direct_symmetry_tolerance_metres=0.0005,
                sample_spacing_metres=0.05,
            )

        self.assertEqual(result.candidates, [])
        self.assertEqual(result.remaining_faces, (0, 1))

    def test_symmetry_above_outer_threshold_is_rejected_without_tilt_search(self) -> None:
        vertices = np.array(
            [
                [-1.0, 0.0, -1.0],
                [1.0025, 0.0, -1.0],
                [1.0, 0.0, 1.0],
                [-1.0, 0.0, 1.0],
            ],
            dtype=float,
        )

        measurement = measure_perimeter_symmetry(
            vertices,
            ((0, 1, 2, 3),),
            sample_spacing=0.05,
            rms_tolerance=0.001,
            direct_rms_tolerance=0.0005,
        )

        self.assertFalse(measurement.passed)
        self.assertFalse(measurement.tilt_search_applied)
        self.assertGreater(measurement.initial_rms_error, 0.001)

    def test_main_region_with_closed_mesh_edges_is_symmetry_candidate(self) -> None:
        topology = _open_square_topology()
        edge_lookup = {
            edge: (faces, topology.edge_angles.get(edge))
            for edge, faces in topology.edge_faces.items()
        }

        region = _classify_region(
            topology,
            island_index=1,
            is_main=True,
            faces=(0, 1),
            active={0, 1},
            threshold=30.0,
            fallback_carrier_faces=set(),
            max_pseudo_aspect_ratio=10.0,
            max_depth_ratio=0.35,
            edge_lookup=edge_lookup,
        )

        self.assertTrue(region.eligible)
        self.assertEqual(region.role, "candidate")
        self.assertEqual(region.boundary.mesh_edges, 4)
        self.assertTrue(region.boundary.closed)
        self.assertAlmostEqual(region.pseudo_aspect_ratio, 1.0)

        measurement = measure_perimeter_symmetry(
            topology.vertices,
            region.boundary.loops,
            sample_spacing=0.25,
            rms_tolerance=1e-9,
            direct_rms_tolerance=1e-9,
        )

        self.assertTrue(measurement.passed)
        self.assertAlmostEqual(measurement.rms_error, 0.0)

    def test_explicit_main_carrier_fallback_still_rejects_region(self) -> None:
        topology = _open_square_topology()
        edge_lookup = {
            edge: (faces, topology.edge_angles.get(edge))
            for edge, faces in topology.edge_faces.items()
        }

        region = _classify_region(
            topology,
            island_index=1,
            is_main=True,
            faces=(0, 1),
            active={0, 1},
            threshold=30.0,
            fallback_carrier_faces={0, 1},
            max_pseudo_aspect_ratio=10.0,
            max_depth_ratio=0.35,
            edge_lookup=edge_lookup,
        )

        self.assertFalse(region.eligible)
        self.assertEqual(region.role, "main carrier")

    def test_flat_panel_is_shallow_against_its_own_perimeter(self) -> None:
        topology = _open_square_topology()

        ratio = measure_region_depth_ratio(topology, (0, 1), ((0, 1, 2, 3),))

        self.assertAlmostEqual(ratio, 0.0)

    def test_stalk_perimeter_is_symmetric_but_the_region_is_deep(self) -> None:
        topology = _stalk_topology(length=0.12)
        faces = tuple(range(len(topology.triangles)))
        boundary = _candidate_union_boundary(topology, faces)

        measurement = measure_perimeter_symmetry(
            topology.vertices,
            boundary.loops,
            sample_spacing=0.002,
            rms_tolerance=0.001,
            direct_rms_tolerance=0.0005,
        )
        ratio = measure_region_depth_ratio(topology, faces, boundary.loops)

        self.assertTrue(measurement.passed)
        self.assertGreater(ratio, 0.35)

    def test_deep_region_is_rejected_before_symmetry_testing(self) -> None:
        topology = _stalk_topology(length=0.12)
        faces = tuple(range(len(topology.triangles)))
        edge_lookup = {
            edge: (adjacent, topology.edge_angles.get(edge))
            for edge, adjacent in topology.edge_faces.items()
        }

        region = _classify_region(
            topology,
            island_index=2,
            is_main=False,
            faces=faces,
            active=set(faces),
            threshold=120.0,
            fallback_carrier_faces=set(),
            max_pseudo_aspect_ratio=10.0,
            max_depth_ratio=0.35,
            edge_lookup=edge_lookup,
        )

        self.assertFalse(region.eligible)
        self.assertEqual(region.role, "deep/rejected")

    def test_shallow_facia_still_reaches_symmetry_testing(self) -> None:
        # The same collar, 6 mm proud instead of 120 mm: a switch pack, not a stalk.
        topology = _stalk_topology(length=0.006)
        faces = tuple(range(len(topology.triangles)))
        edge_lookup = {
            edge: (adjacent, topology.edge_angles.get(edge))
            for edge, adjacent in topology.edge_faces.items()
        }

        region = _classify_region(
            topology,
            island_index=2,
            is_main=False,
            faces=faces,
            active=set(faces),
            threshold=120.0,
            fallback_carrier_faces=set(),
            max_pseudo_aspect_ratio=10.0,
            max_depth_ratio=0.35,
            edge_lookup=edge_lookup,
        )

        self.assertTrue(region.eligible)
        self.assertEqual(region.role, "candidate")

    def test_curved_host_can_adopt_close_projected_child(self) -> None:
        topology = _curved_host_with_child_topology()
        islands = ((0, 1, 2, 3), (4, 5))
        island_geometry = []
        for faces in islands:
            points, samples = _surface_points_and_samples(topology, faces)
            island_geometry.append(
                _IslandGeometry(
                    area=float(topology.face_areas[list(faces)].sum()),
                    points=points,
                    samples=samples,
                )
            )

        adoptions = _find_eager_child_adoptions(
            topology,
            host_faces=islands[0],
            host_boundary_loops=_candidate_union_boundary(topology, islands[0]).loops,
            host_area=island_geometry[0].area,
            host_island_index=1,
            islands=islands,
            island_geometry=tuple(island_geometry),
            active_by_island=[set(islands[0]), set(islands[1])],
            island_candidate_counts=[0, 0],
        )

        self.assertEqual(len(adoptions), 1)
        self.assertEqual(adoptions[0].island_index, 2)
        self.assertGreaterEqual(adoptions[0].extruded_perimeter_sample_ratio, 0.05)
        self.assertLessEqual(adoptions[0].median_surface_gap, 0.015)
        self.assertLessEqual(adoptions[0].p90_surface_gap, 0.025)

    def test_a_child_off_the_host_s_mirror_line_is_still_adopted(self) -> None:
        # The host's plane is x = 0 and the child straddles nothing: reflected
        # about it the child lands 100 mm away, on the other side of the host.
        # That is the transform doing its job -- the host's own recess moves
        # with it, so the child stays seated -- and refusing the adoption for it
        # left etk800's dial with no host and a transform of its own.
        topology = _flat_panel_with_proud_child_topology()
        topology.vertices[4:8, 0] += 0.050
        islands = ((0, 1), (2, 3))
        island_geometry = []
        for faces in islands:
            points, samples = _surface_points_and_samples(topology, faces)
            island_geometry.append(
                _IslandGeometry(
                    area=float(topology.face_areas[list(faces)].sum()),
                    points=points,
                    samples=samples,
                )
            )
        host = _candidate_for_faces(topology, (1, 1), islands[0])
        self.assertAlmostEqual(abs(host.measurement.plane_normal[0]), 1.0)
        child_rms, _child_max = measure_region_self_reflection(
            topology, islands[1], host.measurement.centroid, host.measurement.plane_normal,
        )
        self.assertGreater(child_rms, 0.0005)

        adoptions = _find_eager_child_adoptions(
            topology,
            host_faces=islands[0],
            host_boundary_loops=_candidate_union_boundary(topology, islands[0]).loops,
            host_area=island_geometry[0].area,
            host_island_index=1,
            islands=islands,
            island_geometry=tuple(island_geometry),
            active_by_island=[set(islands[0]), set(islands[1])],
            island_candidate_counts=[0, 0],
        )

        self.assertEqual(len(adoptions), 1)
        self.assertEqual(adoptions[0].island_index, 2)

    def test_proud_child_inside_extruded_parent_perimeter_is_adopted(self) -> None:
        topology = _flat_panel_with_proud_child_topology()
        islands = ((0, 1), (2, 3))
        island_geometry = []
        for faces in islands:
            points, samples = _surface_points_and_samples(topology, faces)
            island_geometry.append(
                _IslandGeometry(
                    area=float(topology.face_areas[list(faces)].sum()),
                    points=points,
                    samples=samples,
                )
            )

        adoptions = _find_eager_child_adoptions(
            topology,
            host_faces=islands[0],
            host_boundary_loops=_candidate_union_boundary(topology, islands[0]).loops,
            host_area=island_geometry[0].area,
            host_island_index=1,
            islands=islands,
            island_geometry=tuple(island_geometry),
            active_by_island=[set(islands[0]), set(islands[1])],
            island_candidate_counts=[0, 0],
        )

        self.assertEqual(len(adoptions), 1)
        self.assertEqual(adoptions[0].island_index, 2)
        self.assertGreaterEqual(adoptions[0].extruded_perimeter_sample_ratio, 0.05)
        self.assertGreater(adoptions[0].median_surface_gap, 0.015)

    def test_late_adoption_carries_the_child_s_whole_island(self) -> None:
        # The knob's cap is accepted on its own; the wall behind it never is.
        # Adopting the cap alone hands it the fascia's transform while the wall
        # keeps the carrier's, which is how the two ended up on opposite sides
        # of the car.
        topology = _panel_with_capped_knob_topology()
        cap = _candidate_for_faces(topology, (2, 1), (2, 3))
        cap.island_index = 2
        cap.accepted_level = 1
        panel = _candidate_for_faces(topology, (1, 1), (0, 1))
        panel.accepted_level = 2

        survivors, absorbed = _resolve_late_host_adoptions(
            topology,
            [cap, panel],
            {(2, 1): 1, (1, 1): 2},
            ((0, 1), (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)),
        )

        self.assertEqual(absorbed, {(2, 1): (1, 1)})
        self.assertEqual([candidate.key for candidate in survivors], [(1, 1)])
        host = survivors[0]
        wall = tuple(range(4, 12))
        self.assertTrue(set(wall).issubset(host.faces))
        self.assertEqual(host.adoptions[0].adoption_mode, "late_candidate")
        self.assertEqual(host.adoptions[0].faces, tuple(range(2, 12)))

    def test_late_adoption_is_refused_when_the_island_cannot_follow(self) -> None:
        # Another candidate owns part of the knob, so no single transform can
        # keep it whole. Refuse rather than tear it: the cap's own transform
        # still leaves it where the mirrored carrier leaves its island-mates.
        topology = _panel_with_capped_knob_topology()
        cap = _candidate_for_faces(topology, (2, 1), (2, 3))
        cap.island_index = 2
        cap.accepted_level = 1
        rival = _candidate_for_faces(topology, (2, 2), (4, 5))
        rival.island_index = 2
        rival.accepted_level = 1
        panel = _candidate_for_faces(topology, (1, 1), (0, 1))
        panel.accepted_level = 2

        survivors, absorbed = _resolve_late_host_adoptions(
            topology,
            [cap, rival, panel],
            {(2, 1): 1, (2, 2): 2, (1, 1): 3},
            ((0, 1), (2, 3, 4, 5, 6, 7, 8, 9, 10, 11)),
        )

        self.assertEqual(absorbed, {})
        self.assertEqual(
            sorted(candidate.key for candidate in survivors),
            [(1, 1), (2, 1), (2, 2)],
        )

    def test_touching_symmetric_candidates_merge_on_union_perimeter(self) -> None:
        topology = _touching_symmetric_regions_topology()
        left = _candidate_for_faces(topology, (1, 1), (0, 1))
        right = _candidate_for_faces(topology, (1, 2), (2, 3))

        merged, absorbed = _resolve_touching_symmetric_unions(
            topology,
            [left, right],
            {(1, 1): 1, (1, 2): 2},
            sample_spacing=0.25,
            rms_tolerance=1e-9,
            direct_rms_tolerance=1e-9,
            max_depth_ratio=0.35,
        )

        self.assertEqual(len(merged), 1)
        parent = merged[0]
        self.assertEqual(parent.host_faces, (0, 1, 2, 3))
        self.assertEqual(parent.faces, (0, 1, 2, 3))
        self.assertTrue(parent.measurement.passed)
        self.assertNotIn((1, 4), parent.boundary_edges)
        self.assertEqual(absorbed, {(1, 2): (1, 1)})
        self.assertEqual(len(parent.adoptions), 1)
        self.assertEqual(parent.adoptions[0].adoption_mode, "touching_union")

if __name__ == "__main__":
    unittest.main()
