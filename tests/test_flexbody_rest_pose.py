"""Vehicle-space flexbody placement measured with BeamNG's getInitVertexPos."""

import json
import zipfile
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from test_dae_implicit_identity import mesh_document

from beamxp import hand_drive_core as core
from beamxp.core.dae import ensure_dae_node_matrix


def probe():
    # 2026-11-30: This is the authored node from a 30-row Sandero native
    # probe: translation, a 90-degree Z rotation and nonuniform local scale.
    matrix = np.array([[0, -3, 0, .37], [2, 0, 0, -.28], [0, 0, 1, .14], [0, 0, 0, 1.]])
    text = " ".join(str(x) for x in matrix.flat)
    root = ET.fromstring(f'<COLLADA xmlns="{core.NS["c"]}"><library_visual_scenes><visual_scene>'
                         f'<node id="test"><matrix>{text}</matrix><instance_geometry url="#g"/></node>'
                         '</visual_scene></library_visual_scenes></COLLADA>')
    return matrix, core.dae_objects_from_tree(ET.ElementTree(root), "test.dae")["test"]


@pytest.mark.parametrize(("fields", "expected"), [
    ({}, (.02, .12, .1)),
    ({"pos": {"x": 0, "y": 0, "z": 0}}, (.400003, .350050, -.04)),
    ({"pos": {"x": .15, "y": -.21, "z": .11}}, (.550003, .140050, .07)),
    ({"rot": {"x": 0, "y": 0, "z": 30}}, (.171388, .503154, -.04)),
    ({"scale": {"x": 1.3, "y": .7, "z": .9}}, (.520004, .245035, -.036)),
    ({"scale": {"x": 1.3, "y": .7, "z": .9}, "rot": {"x": 0, "y": 0, "z": 30},
      "pos": {"x": .15, "y": -.21, "z": .11}}, (.477819, .262208, .074)),
])
def test_shape_rest_vertex_matches_native(fields, expected):
    matrix, obj = probe()
    row = json.dumps(["test", ["body"], [], fields])
    placement = core.flexbody_row_source_matrix(row, source_object=obj)
    point = placement @ matrix @ np.array([.01, .04, .1, 1.])
    # 2026-11-30: Torque quantizes its default rotation to a 16-bit quaternion.
    np.testing.assert_allclose(point[:3], expected, atol=7e-5, rtol=0)


def test_explicit_identity_in_slot_or_section_initializes_only_its_mounting():
    _, obj = probe()
    header = ["mesh", "[group]:", "nonFlexMaterials"]
    bare = ["test", ["body"]]
    zero = {"pos": {"x": 0, "y": 0, "z": 0}}
    _, before, after = core.iter_resolved_rows(json.dumps([header, bare, zero, bare]))
    explicit = core.flexbody_row_source_matrix(after, source_object=obj)
    inherited = core.flexbody_row_source_matrix(before, [json.dumps(zero)], source_object=obj)
    local = core.flexbody_row_source_matrix(before, source_object=obj)
    np.testing.assert_allclose(inherited, explicit)
    assert not np.allclose(local, explicit)


def test_fitted_section_pose_follows_slot_merge_order_across_parts():
    header = ["mesh", "[group]:", "nonFlexMaterials"]
    slot_header = ["name", "allowTypes", "denyTypes", "default", "description"]
    def slot(name, part, **options):
        return [name, [part], [], part, name, options]

    vehicle = {
        "car": {"slotType": "main", "slots2": [slot_header, slot("early", "accessory"),
                slot("frame", "frame", variables={"$height": 3}),
                slot("limited", "accessory", rot=False),
                slot("late", "accessory", variables={"$height": 9}), slot("clear", "clear"),
                slot("last", "accessory")]},
        "frame": {"slotType": "frame", "slots2": [slot_header, slot("child", "accessory")],
                  "flexbodies": [header, {"pos": {"x": 0, "y": 0, "z": "$height"}, "rot": {}}]},
        "accessory": {"slotType": "accessory", "flexbodies": [header,
                      ["test", ["body"]], ["test", ["body"], [], {"pos": {"x": 100}}]]},
        "clear": {"slotType": "clear", "flexbodies": [header, {"pos": ""}]},
    }
    sources = {"car.jbeam": json.dumps(vehicle)}
    def parts(choices):
        tree = core.resolve_selected_parts({"parts": choices}, sources, vehicle_id="car")
        return {instance["slot_id"]: instance for instance in core.selected_part_instances(tree)}

    ids = parts({})
    def fields(instance, section="flexbodies"):
        parsed = {}
        for text in core.part_instance_options(instance, section):
            parsed.update(json.loads(text))
        return {key: value for key, value in parsed.items() if key in ("pos", "rot")}

    assert fields(ids["early"]) == {}
    pos = {"x": 0, "y": 0, "z": 3}
    assert fields(ids["child"]) == {"pos": pos, "rot": {}}
    assert fields(ids["limited"]) == {"pos": pos, "rot": False}
    assert fields(ids["late"]) == {"pos": pos}
    assert fields(ids["late"], "props") == {}
    assert fields(ids["last"]) == {}
    assert fields(parts({"frame": ""})["late"]) == {}


@pytest.mark.parametrize('key', ['pos', 'rot', 'scale'])
def test_false_initializes_identity_and_null_preserves_inherited_pose(key):
    _, obj = probe()
    header = ['mesh', '[group]:']
    bare = ['test', ['body']]
    field = {key: {'x': .2, 'y': .4, 'z': .6}}
    inline_false = [*bare, {key: False}]
    inline_null = [*bare, {key: None}]
    _, bare_row, null_without_default, inherited, ignores_null, uses_false = core.iter_resolved_rows(
        json.dumps([header, bare, inline_null, field, bare, inline_null, inline_false]))
    def pose(row, slots=()):
        return core.flexbody_row_source_matrix(row, slots, source_object=obj)

    initialized = pose(json.dumps([*bare, {'pos': {}}]))
    assert not np.allclose(initialized, pose(bare_row))
    assert not np.allclose(initialized, pose(inherited))
    np.testing.assert_allclose(pose(uses_false), initialized)
    np.testing.assert_allclose(pose(ignores_null), pose(inherited))
    np.testing.assert_allclose(pose(null_without_default), pose(bare_row))
    np.testing.assert_allclose(pose(json.dumps(inline_null), [json.dumps(field)]), pose(inherited))
    np.testing.assert_allclose(pose(json.dumps(inline_false), [json.dumps(field)]), initialized)


def test_in_place_vertices_report_the_visible_flexbody_position(tmp_path):
    tree = ET.ElementTree(ET.fromstring(mesh_document()))
    obj = core.dae_objects_from_tree(tree, "part.dae")["accessory"]
    preview = core.preview_data_from_tree(tree)["accessory"]
    ctx = core.VehicleContext(tmp_path / "test.zip", "test", "vehicles/test", [], {}, {"accessory": obj},
                              {}, {}, {}, tmp_path, mesh_pivots={"accessory": (0., 0., 0.)},
                              mesh_authored_centers={"accessory": preview["center"]},
                              jbeam_positioned_flexbodies={"accessory"})
    anchor = core.flexbody_mesh_reference_point(ctx, "accessory", obj)
    row = '["accessory",["body"],[],{"pos":{"x":0,"y":0.325,"z":0}}]'
    placed = core.transform_helpers.transform_point(core.flexbody_row_source_matrix(row, source_object=obj), anchor)
    np.testing.assert_allclose(placed, [15., 5.325, 0.])
    assert ctx.mesh_pivots["accessory"] == (0., 0., 0.)


@pytest.mark.parametrize("mode", [core.MODE_TRANSLATE, core.MODE_MIRROR])
@pytest.mark.parametrize("nested", [False, True])
def test_generated_bare_and_initialized_instances_of_one_mesh(tmp_path, mode, nested):
    source = ET.ElementTree(ET.fromstring(mesh_document()))
    matrix, _ = probe()
    node = core.find_dae_node(source.getroot(), "accessory")
    ensure_dae_node_matrix(node).text = " ".join(str(x) for x in matrix.flat)
    if nested:
        parent = core.find_dae_node(source.getroot(), "group")
        ET.SubElement(parent, f"{{{core.NS['c']}}}matrix").text = "0 -.4 0 .2 -1.5 0 0 .3 0 0 1.8 .55 0 0 0 1"
    archive_path = tmp_path / "car.zip"
    member = "vehicles/car/car.dae"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(member, ET.tostring(source.getroot()))
    objects = core.dae_objects_from_tree(source, member, dae_source_zip=archive_path)
    context = core.VehicleContext(archive_path, "car", "vehicles/car", [member], {}, objects,
                                  {}, {}, {}, tmp_path, jbeam_positioned_flexbodies={"accessory"})
    modes = {"accessory": mode}
    delta = .75 if mode == core.MODE_TRANSLATE else 0.
    bake = core.SharedBakeContext(context, "base", core.HAND_RHD, "panel", modes, {}, {"accessory": delta}, [])
    part = [["mesh", "[group]:", "nonFlexMaterials"], ["accessory", ["body"]], ["accessory", ["body"], [],
            {"pos": {"x": 2.4, "y": .12, "z": .61}, "rot": {"x": 0, "y": 0, "z": 30}}]]
    rewritten = core.rewrite_flexbody_meshes_with_transforms(
        json.dumps(part), {"accessory": "accessory_xp_rhd"}, {"accessory": (mode, -delta)}, (), bake)
    output = tmp_path / "out"
    vehicle = output / context.vehicle_path
    vehicle.mkdir(parents=True)
    path, = core.generate_daes(context, output, vehicle, modes, {}, {core.HAND_RHD}, bake.translate_magnitudes,
                               set(), {"accessory"}, {"accessory"}, bake.baked_specs)

    def placed(tree, rows):
        geometry = core.preview_data_from_tree(tree)
        objects = core.dae_objects_from_tree(tree, "car.dae")
        for row in rows[1:]:
            mesh = row[0]
            frame = np.asarray(core.flexbody_row_source_matrix(json.dumps(row), source_object=objects[mesh]))
            yield np.asarray(geometry[mesh]["sample_points"]) @ frame[:3, :3].T + frame[:3, 3]

    for stock, converted in zip(placed(source, part), placed(ET.parse(path), json.loads(rewritten)), strict=True):
        expected = stock * [-1., 1., 1.] if mode == core.MODE_MIRROR else stock + [-delta, 0., 0.]
        np.testing.assert_allclose(converted, expected, atol=1e-6)
