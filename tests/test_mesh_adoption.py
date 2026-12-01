"""2026-11-18: Separate controls inherit supported facade surgery in preview and export."""

import json
import math
from dataclasses import dataclass, replace
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.mesh_adoption import (
    patch_prop_rows,
    preview_prop_matrix,
    unmirror_prop_geometry,
)
from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as g
from mesh_segmentation_transform import mesh_adoption, surgery_glyphs
from mesh_segmentation_transform import mirror_texture_for_rhd as rhd


@dataclass
class Sweep:
    part: object
    topology: object
    candidates: list
    remaining_faces: tuple = ()
    mesh_adoption: dict | None = None


def plane(name, centre=(.5, 0., 1.), width=.2, height=.2, host=False):
    vertices = np.array([[-width/2, 0, -height/2], [width/2, 0, -height/2],
                         [width/2, 0, height/2], [-width/2, 0, height/2]]) + centre
    faces = np.array([[0, 2, 1], [0, 3, 2]])
    topology = g.build_topology(vertices, faces, [g.SourceFaceRef(0, name, 0, i) for i in range(2)])
    part = g.DaePart(name, name, name, name, np.eye(4), ())
    candidates = []
    if host:
        measurement = SimpleNamespace(centroid=centre, plane_normal=(1., 0., 0.))
        candidates = [g.AcceptedCandidate((1, 1), 7, 1, 1, 90., (0, 1), width*height, 1., 0.,
                       ((0, 1), (1, 2), (2, 3), (3, 0)), ((0, 1, 2, 3),), 2*(width+height),
                       measurement, (0, 1))]
    return Sweep(part, topology, candidates, () if host else (0, 1))


def assembly():
    return {'host': plane('host', host=True), 'control': plane('control', (.55, .02, 1.), .02, .03)}


def gate(sweeps, glyph, monkeypatch, *, forced=(), props=()):
    part = sweeps[glyph].part if glyph else sweeps['control'].part
    task = SimpleNamespace(member='atlas', material='material', material_layer_scope=('', ''),
                           part_scope=(part,), symbols={'material'})
    uv = {(0, 0, i): np.array([[0, 1], [1, 1], [0, 0.]]) for i in range(2)}
    monkeypatch.setattr(rhd, 'uv_triangles_by_source', lambda *_: uv)
    evidence = {surgery_glyphs.evidence_key('atlas', 'material', ('', '')):
                rhd.SharedLayerRegionEvidence((32, 32), ((2, 2, 3, 3),), (None,), (None,))} if glyph else {}
    surgery_glyphs.gate_surgery_candidates(SimpleNamespace(unit_scale=1.), [task], evidence, sweeps,
        replace(rhd.DEFAULT_RHD_CONFIG, adoptable_prop_meshes=tuple(props)), lambda _: None, forced=forced)


@pytest.mark.parametrize('glyph', ['host', 'control'])
def test_either_assembly_member_can_supply_glyph_without_self_reflecting_child(monkeypatch, glyph):
    sweeps = assembly()
    original = sweeps['control']
    gate(sweeps, glyph, monkeypatch, forced={'control'}, props={'control'})
    assert sweeps['control'].mesh_adoption['host'] == 'host'
    assert sweeps['host'].candidates[0].candidate_id == 7
    assert sweeps['control'].candidates[0].faces == (0, 1)
    assert sweeps['control'].remaining_faces == ()
    assert original.candidates == [] and original.mesh_adoption is None


def test_without_glyph_adoption_does_not_qualify_surgery(monkeypatch):
    sweeps = assembly()
    gate(sweeps, None, monkeypatch)
    assert all(s.mesh_adoption is None and not s.candidates for s in sweeps.values())


@pytest.mark.parametrize('child', [plane('control', (.75, .02, 1.), .02, .03),
                                  plane('control', (.55, .2, 1.), .02, .03),
                                  plane('control', (.55, -.02, 1.), .02, .03),
                                  plane('control', (.55, 0., 1.), .02, .03),
                                  plane('control', (.5, .02, 1.), .2, .2)])
def test_unrelated_distant_coplanar_and_alternate_panels_do_not_adopt(child):
    sweeps = assembly()
    sweeps['control'] = child
    assert not mesh_adoption.propose(sweeps)


def test_force_mirrored_structural_meshes_cannot_host_or_be_carried():
    sweeps = assembly()
    assert not mesh_adoption.propose(sweeps, {'host'})
    assert not mesh_adoption.propose(sweeps, {'control'})
    assert mesh_adoption.propose(sweeps, {'control'}, {'control'})


def test_ambiguous_overlapping_facades_do_not_guess():
    sweeps = assembly()
    sweeps['other'] = plane('other', (.51, 0., 1.), host=True)
    assert 'control' not in mesh_adoption.propose(sweeps)


@pytest.mark.parametrize('host_parts, other_parts, child_slot, other_slot, expected', [
    (('trim_a', 'trim_b'), ('trim_c',), 'dash', 'dash', 'host'),
    (('trim_a',), ('trim_b',), 'dash', 'dash', None),
    (('trim_a', 'trim_b'), ('trim_b', 'trim_c'), 'dash', 'dash', None),
    (('trim_a', 'trim_b'), (), 'dash', 'dash', None),
    (('trim_a', 'trim_b'), ('trim_c',), 'dash', 'mounting_bracket', None),
    (('trim_a', 'trim_b'), ('trim_c',), '', 'dash', None),
    (('trim_a', 'trim_b'), ('trim_c',), 'dash', '', None),
])
def test_overlapping_trims_only_exclude_known_alternates(host_parts, other_parts, child_slot, other_slot, expected):
    sweeps = assembly()
    sweeps['other'] = plane('other', (.51, 0., 1.), host=True)
    owners = (('control', ('trim_a', 'trim_b')), ('host', host_parts), ('other', other_parts))
    slots = (('control', child_slot), ('host', child_slot), ('other', other_slot))
    proposed = mesh_adoption.propose(sweeps, mesh_part_owners=owners, mesh_owner_slots=slots)
    assert (proposed['control'][0] if 'control' in proposed else None) == expected


def test_refused_adoption_keeps_original_candidate_qualification(monkeypatch):
    sweeps = assembly()
    original = plane('control', (.55, .02, 1.), .02, .03, host=True)
    sweeps['control'] = original
    proposals = mesh_adoption.propose(sweeps)
    saved = mesh_adoption.stage(sweeps, proposals)
    accepted = {'control': {7}}
    mesh_adoption.qualify(accepted, sweeps, proposals, saved, 1.)
    assert sweeps['control'] is original
    assert accepted == {'control': {7}}


@pytest.mark.parametrize('unit_scale', [1., .01])
def test_prop_pivot_and_orientation_match_rigid_host_including_nudges(tmp_path, unit_scale):
    sweeps = assembly()
    authored = np.eye(4)
    authored[:3, :3] = core.brg_rotation_matrix3(map(math.radians, (16., -9., 24.)))
    authored[:3, 3] = (.55, .02, 1.)
    raw = authored.copy()
    raw[:3, 3] /= unit_scale
    sweeps['control'].part = replace(sweeps['control'].part, matrix=raw)
    proposals = mesh_adoption.propose(sweeps)
    saved = mesh_adoption.stage(sweeps, proposals)
    mesh_adoption.qualify({'host': {7}}, sweeps, proposals, saved, unit_scale)
    adoption = sweeps['control'].mesh_adoption
    reflection = np.diag([-1., 1., 1., 1.])
    nudge = np.eye(4)
    nudge[:3, 3] = (.04, -.02, .03)
    mirrored = nudge @ reflection @ authored @ reflection
    angles = core.euler_yzx_from_matrix3(mirrored[:3, :3].T.tolist())
    position = dict(zip('xyz', mirrored[:3, 3]))
    options = {'baseTranslationGlobal': position, 'baseRotationGlobal': dict(zip('xyz', angles))}
    row = ['hydraulic', 'control_rhd', 'a', 'b', 'c', {'x':0,'y':0,'z':0}, {'x':20,'y':0,'z':0},
           {'x':0,'y':0,'z':0}, -1, 1, 0, 1, options]
    header = ['func','mesh','idRef:','idX:','idY:','baseRotation','rotation','translation','min','max','offset','multiplier']
    path = tmp_path / 'vehicle.jbeam'
    # 2026-11-18: All parts and disabled optional rows need the same correction.
    text = json.dumps({'part1': {'props': [header, row]}, 'part2': {'props': [header, row]}})
    path.write_text(text)
    assert patch_prop_rows(core, tmp_path, {'control_rhd': adoption}) == {'control_rhd'}
    patched = json.loads(path.read_text())
    expected = nudge @ np.asarray(adoption['transform']) @ authored
    for part in patched.values():
        after = part['props'][1]
        assert after[:-1] == row[:-1]
        opts = after[-1]
        np.testing.assert_allclose(list(opts['baseTranslationGlobal'].values()), expected[:3, 3], atol=1e-6)
        np.testing.assert_allclose(core.brg_rotation_matrix3(map(math.radians, opts['baseRotationGlobal'].values())),
                                   expected[:3, :3], atol=1e-6)
    pivot = np.eye(4)
    pivot[:3, 3] = authored[:3, 3]
    preview = preview_prop_matrix(nudge @ reflection @ authored @ np.linalg.inv(pivot), authored, adoption)
    np.testing.assert_allclose(preview @ pivot, expected, atol=1e-12)


def test_prop_unmirror_clones_shared_geometry_and_keeps_uvs(tmp_path):
    root = ET.fromstring('''<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema">
    <library_geometries><geometry id="g"><mesh>
    <source id="v"><float_array id="va" count="9">-1 0 0 -2 0 0 -1 1 0</float_array>
    <technique_common><accessor source="#va" count="3" stride="3"><param name="X"/><param name="Y"/><param name="Z"/></accessor></technique_common></source>
    <source id="uv"><float_array id="uva" count="6">0 0 1 0 0 1</float_array>
    <technique_common><accessor source="#uva" count="3" stride="2"><param name="S"/><param name="T"/></accessor></technique_common></source>
    <vertices id="verts"><input semantic="POSITION" source="#v"/></vertices>
    <triangles count="1"><input semantic="VERTEX" source="#verts" offset="0"/><p>2 1 0</p></triangles>
    </mesh></geometry></library_geometries><library_visual_scenes><visual_scene id="Scene">
    <node id="adopted"><instance_geometry url="#g"/></node><node id="ordinary"><instance_geometry url="#g"/></node>
    </visual_scene></library_visual_scenes></COLLADA>''')
    tree = ET.ElementTree(root)
    unmirror_prop_geometry(core, tree, {'adopted'})
    original, carried = root.findall('.//c:geometry', core.NS)
    assert original.find('.//c:float_array', core.NS).text == '-1 0 0 -2 0 0 -1 1 0'
    np.testing.assert_allclose(core.transform_helpers.geometry_position_points(carried), [[1,0,0],[2,0,0],[1,1,0]])
    assert carried.find('.//c:triangles/c:p', core.NS).text == '0 1 2'
    assert carried.findall('.//c:float_array', core.NS)[1].text == '0 0 1 0 0 1'
    ids = [e.get('id') for e in root.iter() if e.get('id')]
    assert len(ids) == len(set(ids))


def test_optional_prop_is_integrated_even_when_absent_from_active_roles(tmp_path):
    root = tmp_path / 'output'
    vehicle = root / 'vehicles/car'
    vehicle.mkdir(parents=True)
    name = 'control_xp_rhd__trim__panel'
    dae = f'''<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema">
    <library_geometries><geometry id="g"><mesh><source id="v">
    <float_array id="va" count="9">-1 0 0 -2 0 0 -1 1 0</float_array>
    <technique_common><accessor source="#va" count="3" stride="3">
    <param name="X"/><param name="Y"/><param name="Z"/></accessor></technique_common></source>
    <vertices id="verts"><input semantic="POSITION" source="#v"/></vertices>
    <triangles count="1"><input semantic="VERTEX" source="#verts" offset="0"/><p>2 1 0</p></triangles>
    </mesh></geometry></library_geometries><library_visual_scenes><visual_scene id="Scene">
    <node id="{name}"><instance_geometry url="#g"/></node></visual_scene></library_visual_scenes></COLLADA>'''
    target = vehicle / 'car_handdrive.dae'
    target.write_text(dae)
    jbeam = vehicle / 'parts.jbeam'
    jbeam.write_text(json.dumps({'optional': {'slotType': 'option', 'props': [
        ['func','mesh','idRef:','idX:','idY:'],
        ['pump', name, 'a','b','c', {'disable': '$=not $enabled',
         'baseTranslationGlobal': {'x':-.55,'y':.02,'z':1}, 'baseRotationGlobal': {'x':0,'y':0,'z':0}}]]}}))
    job = tmp_path / 'correction'
    job.mkdir()
    (job / 'control.dae').write_text(dae)
    (job / 'rhd_materials.json').write_text('{"materials":[]}')
    local = np.eye(4)
    local[0, 3] = .1
    detail = job / 'report.json'
    detail.write_text(json.dumps({'dae_exports':[{'source_part': {'key':'control'},
        'dae_path':str(job / 'control.dae'), 'generated_flexbody_rows':[{'node_id':'rigid_control'}],
        'mesh_adoption': {'host':'panel','prop_local_transform':local.tolist()}}]}))
    result = core.integrate_texture_correction_artifacts(SimpleNamespace(vehicle_path='vehicles/car',jbeam_texts={}),
        root, vehicle, {'jobs':[{'dae':'vehicles/car/car.dae', 'outputDirectory':str(job), 'reportPath':str(detail)}]},
        {core.HAND_RHD}, texture_correction_targets={'control':{'control'}}, prop_meshes=set(), flexbody_meshes=set(),
        baked_mesh_copies={('control',core.HAND_RHD):[name]})
    assert result['adoptedProps'] == [name]
    assert result['daePatches'][0]['propTargetMeshes'] == ['control']
    assert not result['daePatches'][0]['groupedNodes']
    row = json.loads(jbeam.read_text())['optional']['props'][1]
    assert row[5]['disable'] == '$=not $enabled'
    assert row[5]['baseTranslationGlobal']['x'] == -.45
    tree = ET.parse(target)
    node = tree.find(f'.//c:node[@id="{name}"]/c:instance_geometry', core.NS)
    assert node.get('url') != '#g'
