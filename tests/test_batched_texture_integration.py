"""2026-11-09: Ordered DAE integration with one destination read/write."""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

import pytest

from beamxp import hand_drive_core as core
from beamxp.hand_drive_parts import build_pipeline as build


def dae(nodes, offset=0):
    geometries, instances = [], []
    for name in nodes:
        geometries.append(f'''
        <geometry id="{name}_geom"><mesh>
          <source id="{name}_pos"><float_array id="{name}_array" count="9">{offset} 0 0 1 0 0 0 1 0</float_array>
            <technique_common><accessor source="#{name}_array" count="3" stride="3">
              <param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
            </accessor></technique_common></source>
          <vertices id="{name}_vertices"><input semantic="POSITION" source="#{name}_pos"/></vertices>
          <triangles material="mat-material" count="1"><input semantic="VERTEX" source="#{name}_vertices" offset="0"/>
            <p>0 1 2</p></triangles>
        </mesh></geometry>''')
        instances.append(f'''<node id="{name}" name="{name}"><instance_geometry url="#{name}_geom">
          <bind_material><technique_common><instance_material symbol="mat-material" target="#mat-material"/>
          </technique_common></bind_material></instance_geometry></node>''')
    return f'''<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema">
      <library_materials><material id="mat-material" name="mat"/></library_materials>
      <library_geometries>{''.join(geometries)}</library_geometries>
      <library_visual_scenes><visual_scene id="Scene">{''.join(instances)}</visual_scene></library_visual_scenes>
    </COLLADA>'''


@pytest.fixture
def integration(tmp_path):
    context = SimpleNamespace(vehicle_path="vehicles/car", jbeam_texts={})
    output = tmp_path / "out"
    vehicle = output / context.vehicle_path
    vehicle.mkdir(parents=True)
    originals = {vehicle / "car_handdrive.dae": dae(["a_xp_rhd", "b_xp_rhd"]),
                 vehicle / "other_handdrive.dae": dae(["c_xp_rhd"])}
    for path, contents in originals.items():
        path.write_text(contents)
    jobs = []
    for index, (member, parts) in enumerate([
        ("car", [("a", "carrier"), ("b", "carrier")]),
        ("car", [("a", "carrier")]),
        ("other", [("c", "carrier")]),
        ("car", [("empty", "absent"), ("missing_prop", "carrier")]),
    ]):
        directory = tmp_path / f"job{index}"
        directory.mkdir()
        source = directory / "corrected.dae"
        source.write_text(dae(["carrier"], offset=index))
        (directory / "rhd_materials.json").write_text(json.dumps({
            "materials": [{"aliases": ["mat"], "maps": {}}]}))
        report = directory / "report.json"
        report.write_text(json.dumps({"dae_exports": [
            {"source_part": {"key": mesh}, "generated_flexbody_rows": [{"node_id": node}],
             "dae_path": str(source)} for mesh, node in parts]}))
        jobs.append({"dae": f"vehicles/car/{member}.dae", "outputDirectory": str(directory),
                     "reportPath": str(report)})

    def run():
        return build.integrate_texture_correction_artifacts(
            context, output, vehicle, {"jobs": jobs}, {core.HAND_RHD}, prop_meshes={"b", "missing_prop"})

    return SimpleNamespace(run=run, originals=originals, vehicle=vehicle, jobs=jobs)


def test_batch_matches_serialized_edits_across_meshes_jobs_and_destinations(integration):
    case = integration

    def serialized_boundary(function):
        def call(*args, target_tree, **kwargs):
            result = function(*args, **kwargs)
            target_tree._setroot(ET.parse(args[0]).getroot())
            return result
        return call

    with (patch.object(build, "_group_texture_correction_dae", serialized_boundary(build._group_texture_correction_dae)),
          patch.object(build, "_retarget_texture_correction_generated_nodes",
                       serialized_boundary(build._retarget_texture_correction_generated_nodes))):
        expected_report = case.run()
    expected = {path: path.read_bytes() for path in case.originals}
    for path, contents in case.originals.items():
        path.write_text(contents)
    (case.vehicle / "beamxp_texture_correction.materials.json").unlink()

    with (patch.object(ET, "parse", wraps=ET.parse) as parse,
          patch.object(build, "write_xml_tree", wraps=build.write_xml_tree) as write):
        actual_report = case.run()
    assert actual_report == expected_report
    assert {path: path.read_bytes() for path in case.originals} == expected
    assert Counter(Path(call.args[0]) for call in parse.call_args_list if Path(call.args[0]) in case.originals) == {
        path: 1 for path in case.originals}
    assert Counter(call.args[1] for call in write.call_args_list) == {path: 1 for path in case.originals}
    assert [row["sourceMesh"] for row in actual_report["daePatches"]] == ["a", "b", "a", "c", "empty", "missing_prop"]


@pytest.mark.parametrize("group", [True, False])
def test_unmatched_edit_leaves_shared_tree_and_disk_unchanged(tmp_path, group):
    target, source = tmp_path / "target.dae", tmp_path / "source.dae"
    target.write_text(dae(["original"]))
    source.write_text(dae(["carrier"]))
    tree = ET.parse(target)
    before = ET.tostring(tree.getroot())
    disk = target.read_bytes()
    if group:
        assert build._group_texture_correction_dae(
            target, source, {"absent"}, {"mat": "unexpected"}, ["original"], target_tree=tree) == ([], {})
    else:
        assert build._retarget_texture_correction_generated_nodes(
            target, source, {"absent"}, {"mat": "unexpected"}, target_tree=tree) == []
    assert ET.tostring(tree.getroot()) == before
    assert target.read_bytes() == disk


def test_failed_later_job_does_not_publish_partial_destination_edits(integration):
    case = integration
    Path(case.jobs[1]["outputDirectory"], "corrected.dae").write_text("<broken")
    before = {path: path.read_bytes() for path in case.originals}
    with pytest.raises(ET.ParseError):
        case.run()
    assert {path: path.read_bytes() for path in case.originals} == before


def test_empty_mesh_and_material_scopes_do_not_open_destinations(integration):
    case = integration
    for path in case.originals:
        path.write_text("not read for an empty operation")
    for job in case.jobs:
        Path(job["outputDirectory"], "rhd_materials.json").unlink()
        report = Path(job["reportPath"])
        contents = json.loads(report.read_text())
        for row in contents["dae_exports"]:
            row["generated_flexbody_rows"] = []
        report.write_text(json.dumps(contents))
    with patch.object(build, "write_xml_tree", side_effect=AssertionError("wrote an untouched DAE")):
        report = case.run()
    assert not report["groupedMeshes"]
    assert all(path.read_text() == "not read for an empty operation" for path in case.originals)
