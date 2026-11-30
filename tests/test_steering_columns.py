"""2026-11-02: Steering guidance must not turn every deep island into a host."""

from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import Mock
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from beamxp.core.work_cache import WorkCache
from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as g
from mesh_segmentation_transform import correction_work_cache as caching
from mesh_segmentation_transform import glyph_evidence_cache
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
from mesh_segmentation_transform.steering_columns import (
    augment_sweep,
    column_candidates,
    scene_surroundings,
)


def cylinder(offset=0.):
    vertices = []
    for y in (-.25, -.14, -.03):
        for angle in np.arange(24) * 2 * np.pi / 24:
            vertices.append((.4 + offset + .06 * np.cos(angle), y, 1. + .06 * np.sin(angle)))
    triangles = []
    for j in range(2):
        for i in range(24):
            a, b = 24 * j + i, 24 * j + (i + 1) % 24
            triangles.extend(((a, b, b + 24), (a, b + 24, a + 24)))
    return np.array(vertices), np.array(triangles)


def topology(ambiguous=False):
    vertices, triangles = cylinder()
    if ambiguous:
        other, faces = cylinder(.01)
        triangles = np.concatenate((triangles, faces + len(vertices)))
        vertices = np.concatenate((vertices, other))
    return g.build_topology(vertices, triangles, [g.SourceFaceRef(0, 'column', 0, i) for i in range(len(triangles))])


REFERENCE = ((.4, 0., 1.), (0., 1., 0.), .2)


def test_deep_column_uses_wheel_plane_and_preserves_surface_symmetry():
    top = topology()
    candidates = column_candidates(top, g.geometric_face_islands(top), [REFERENCE], .0005)
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.qualification == 'steering_reference'
    assert candidate.measurement.self_reflection_rms_error < 1e-10
    transform, rotation, _, _ = g._candidate_rigid_transform(candidate.measurement, 1.)
    np.testing.assert_allclose(rotation, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(transform[:3, 3], [-.8, 0., 0.], atol=1e-10)


def test_missing_misaligned_and_ambiguous_references_do_not_guess():
    top = topology()
    islands = g.geometric_face_islands(top)
    assert not column_candidates(top, islands, [], .0005)
    assert not column_candidates(top, islands, [((0., 0., 1.), (0., 1., 0.), .2)], .0005)
    assert not column_candidates(top, islands, [(REFERENCE[0], (1., 0., 0.), .2)], .0005)
    # 2026-11-02: A nearby binnacle above the axis is not the column.
    above = replace(top, vertices=top.vertices + [0., 0., .08])
    assert not column_candidates(above, islands, [REFERENCE], .0005)
    top = topology(ambiguous=True)
    assert not column_candidates(top, g.geometric_face_islands(top), [REFERENCE], .0005)


def test_column_and_stitches_follow_exact_wheel_move_not_fitted_axis():
    top = topology()
    ref = ((.4005, 0., 1.), (0., 1., 0.), .2)
    candidate = column_candidates(top, g.geometric_face_islands(top), [ref], .0005)[0]
    assert abs(candidate.measurement.centroid[0] - .4) < 1e-10
    expected = np.eye(4)
    expected[0, 3] = -.801
    np.testing.assert_allclose(g._candidate_transform_metres(candidate), expected, atol=1e-10)
    np.testing.assert_allclose(g._candidate_rigid_transform(candidate.measurement, .01)[0][:3, 3],
                               [-80.1, 0., 0.], atol=1e-10)


def test_guidance_still_requires_host_surface_and_clearance(monkeypatch):
    top = topology()
    islands = g.geometric_face_islands(top)
    with monkeypatch.context() as patch:
        patch.setattr(g, 'measure_region_self_reflection', lambda *_: (.01, .02))
        assert not column_candidates(top, islands, [REFERENCE], .0005)
    monkeypatch.setattr(g, 'measure_rigid_copy_clearance', lambda *_: (0., -.001))
    assert not column_candidates(top, islands, [REFERENCE], .0005, lambda: np.empty((0, 3, 3)), .0001)


def test_reference_and_active_geometry_have_independent_cache_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(caching, 'work_cache', lambda _: WorkCache(tmp_path))
    loaded = SimpleNamespace(tree=ET.ElementTree(ET.fromstring('<COLLADA/>')), unit_scale=1.)
    part = g.DaePart('dash', 'dash', 'dash', 'dash', np.eye(4), ())
    base = rhd.DEFAULT_RHD_CONFIG
    config = replace(base, steering_columns=(('dash', *REFERENCE, ('dash', 'wheel')),))
    keys = [caching.sweep_record(loaded, part, c)[1] for c in (
        base, config, replace(config, steering_columns=(('dash', *REFERENCE, ('dash', 'wheel', 'trim')),)))]
    assert len(set(keys)) == 3
    compute = Mock(return_value={'base': True})
    augment = Mock(return_value={'guided': True})
    monkeypatch.setattr(rhd, 'analyse_symmetry_sweep', compute)
    monkeypatch.setattr('mesh_segmentation_transform.steering_columns.augment_sweep', augment)
    assert rhd.sweep_part(loaded, part, base) == {'base': True}
    assert rhd.sweep_part(loaded, part, config) == {'guided': True}
    assert rhd.sweep_part(loaded, part, config) == {'guided': True}
    assert rhd.sweep_part(loaded, part, base) == {'base': True}
    assert compute.call_count == augment.call_count == 1


def test_moved_prop_clearance_uses_its_engine_pose_and_target_transform(monkeypatch):
    part = g.DaePart('dash', 'dash', 'dash', 'dash', np.eye(4), ())
    prop = replace(part, key='control', node_id='control', node_name='control')
    tri = np.array([[[.5, 0., 1.], [.51, 0., 1.], [.5, .01, 1.]]])
    monkeypatch.setattr(g, '_world_triangles', lambda *_: tri)
    loaded = SimpleNamespace(parts=[part, prop], unit_scale=1.)
    world = np.eye(4)
    world[1, 3] = .02
    ref = (*REFERENCE, (('control', 'prop', tuple(world.flat), 1., -.8),))
    before, after = scene_surroundings(loaded, part, [ref])
    np.testing.assert_allclose(before, tri + [0., .02, 0.])
    expected = before.copy()
    expected[:, :, 0] = .8 - expected[:, :, 0]
    np.testing.assert_allclose(after, expected[:, [0, 2, 1]])


@pytest.mark.parametrize('unit_scale', [1., .01])
def test_swap_clearance_uses_twin_geometry_and_its_local_origin(monkeypatch, unit_scale):
    part = g.DaePart('dash', 'dash', 'dash', 'dash', np.eye(4), ())
    control = replace(part, key='control', node_id='control', node_name='control')
    matrix = np.eye(4)
    matrix[:3, 3] = np.array([-.4, .1, 0.]) / unit_scale
    twin = replace(part, key='twin', node_id='twin', node_name='twin', matrix=matrix)
    tri = np.array([[[.4, 0., 1.], [.41, 0., 1.], [.4, .01, 1.]]])
    other = tri + [-.8, .02, .03]
    monkeypatch.setattr(g, '_world_triangles', lambda _l, p: other if p.key == 'twin' else tri)
    loaded = SimpleNamespace(parts=[part, control, twin], unit_scale=unit_scale)
    world = np.eye(4)
    world[1, 3] = .2
    mirror = np.diag([-1., 1., 1., 1.])
    ref = (*REFERENCE, (('control', 'flex_local', tuple(world.flat),
                        'twin', 'flex_local', tuple((mirror @ world).flat)),))
    before, after = scene_surroundings(loaded, part, [ref])
    np.testing.assert_allclose(before, tri + [0., .2, 0.])
    np.testing.assert_allclose(after, other + [.4, .1, 0.])
    np.testing.assert_array_equal(g._world_triangles(loaded, twin), other)


def test_nearby_missing_swap_geometry_still_blocks_column(monkeypatch):
    part = g.DaePart('dash', 'dash', 'dash', 'dash', np.eye(4), ())
    control = replace(part, key='control', node_id='control', node_name='control')
    tri = np.array([[[.4, 0., 1.], [.41, 0., 1.], [.4, .01, 1.]]])
    monkeypatch.setattr(g, '_world_triangles', lambda *_: tri)
    loaded = SimpleNamespace(parts=[part, control], unit_scale=1.)
    flat = tuple(np.eye(4).flat)
    ref = (*REFERENCE, (('control', 'flex_local', flat, 'missing', 'flex_local', flat),))
    assert scene_surroundings(loaded, part, [ref]) == (None, None)


def test_whole_child_reparenting_preserves_existing_fascia_host(monkeypatch):
    top = topology()
    column = column_candidates(top, g.geometric_face_islands(top), [REFERENCE], .0005)[0]
    child = g.ChildAdoption(2, (1,), .01, .1, 1., 1., 0., 0.)
    fascia = replace(column, candidate_id=1, faces=(0, 1), host_faces=(0,),
                     adoptions=(child,), qualification='perimeter')
    column = replace(column, faces=(1, 2), host_faces=(2,), adoptions=(child,))

    @dataclass
    class Result:
        candidates: list
        topology: object
        part: object = None
        island_faces: tuple = ()
        remaining_faces: tuple = (2,)
        levels: tuple = ()
        adopted_child_count: int = 1
        adopted_triangle_count: int = 1

    result = Result([fascia], top)
    monkeypatch.setattr('mesh_segmentation_transform.steering_columns.scene_surroundings',
                        lambda *_: (np.empty((0, 3, 3)), np.empty((0, 3, 3))))
    monkeypatch.setattr('mesh_segmentation_transform.steering_columns.column_candidates', lambda *_: [column])
    updated = augment_sweep(None, result, [], rhd.DEFAULT_RHD_CONFIG)
    assert updated.candidates[0].faces == (0,)
    assert updated.candidates[0].measurement is fascia.measurement
    assert updated.candidates[0].adoptions == ()
    assert updated.candidates[1].faces == (1, 2)
    assert result.candidates[0].faces == (0, 1)
    # 2026-11-02: Reparenting a child does not authorize cutting another host.
    column = replace(column, faces=(0, 2))
    assert augment_sweep(None, result, [], rhd.DEFAULT_RHD_CONFIG) is result


def test_old_capture_and_steering_references_preserve_pixel_recipe_identity(monkeypatch):
    config = replace(rhd.DEFAULT_RHD_CONFIG, bc7_profile='fast', write_preview_png=False)
    old_state = [getattr(config, name) for name in config.__dataclass_fields__ if name != 'steering_columns']
    restored = rhd.RhdTextureConfig.__new__(rhd.RhdTextureConfig)
    restored.__setstate__(old_state)
    assert restored == config
    context = {'loaded': SimpleNamespace(tree=ET.ElementTree(ET.fromstring('<COLLADA/>')), unit_scale=1.),
               'config': config, 'mser_config': rhd.DEFAULT_CONFIG,
               'relief_mser_config': rhd.DEFAULT_RELIEF_DETECTION_CONFIG}
    current = glyph_evidence_cache.EvidenceRecipe(context).base
    fields = glyph_evidence_cache.fields
    with monkeypatch.context() as patch:
        patch.setattr(glyph_evidence_cache, 'fields',
                      lambda obj: [f for f in fields(obj) if f.name != 'steering_columns'])
        assert glyph_evidence_cache.EvidenceRecipe(context).base == current
    guided = replace(config, steering_columns=(('dash', *REFERENCE, ()),))
    # 2026-11-08: Clearance affects the upstream sweep; final domains are
    # independently hashed by EvidenceRecipe.key before any pixel reuse.
    assert glyph_evidence_cache.EvidenceRecipe({**context, 'config': guided}).base == current
