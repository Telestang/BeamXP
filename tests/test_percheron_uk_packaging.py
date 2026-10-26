import json
import xml.etree.ElementTree as ET
import zipfile
from io import BytesIO

import numpy as np

from beamxp import hand_drive_core as core
from scripts.finish_percheron_uk import NS, VEH, namespace_xl, parts, replace_tokens
from scripts.repair_percheron_uk_visuals import (
    append_translated_primitives,
    repair_gauge_support,
)


def test_imported_faces_share_one_vertex_table_and_preserve_mesh_order():
    def mesh(prefix, points):
        return ET.fromstring(f'''<mesh xmlns="{NS['c']}">
          <source id="{prefix}positions"><float_array id="{prefix}array" count="12">{points}</float_array>
            <technique_common><accessor source="#{prefix}array" count="4" stride="3"/></technique_common></source>
          <source id="{prefix}uv"><float_array id="{prefix}uv-array" count="6">0 0 1 0 1 1</float_array>
            <technique_common><accessor source="#{prefix}uv-array" count="3" stride="2"/></technique_common></source>
          <vertices id="{prefix}vertices"><input semantic="POSITION" source="#{prefix}positions"/></vertices>
          <triangles material="paint" count="1"><input semantic="VERTEX" source="#{prefix}vertices" offset="0"/>
            <input semantic="TEXCOORD" source="#{prefix}uv" offset="1" set="0"/><p>2 0 0 1 1 2</p></triangles>
          <extra/>
        </mesh>''')
    target = mesh('target_', '0 0 0 1 0 0 1 1 0 0 1 0')
    source = mesh('source_', '2 0 0 3 0 0 3 1 0 999 999 999')
    old_triangle = ET.tostring(target.find('c:triangles', NS))
    append_translated_primitives(target, source, source.findall('c:triangles', NS), (-4, 0, 0), 'added_', {'paint': 'corrected'})
    assert len(target.findall('c:vertices', NS)) == 1
    tags = [e.tag.split('}')[-1] for e in target]
    assert tags == ['source', 'source', 'source', 'vertices', 'triangles', 'triangles', 'extra']
    assert ET.tostring(target.find('c:triangles', NS)) == old_triangle
    array = target.find('c:source/c:float_array', NS)
    points = np.fromstring(array.text, sep=' ').reshape(-1, 3)
    assert int(array.get('count')) == 21 and len(points) == 7
    assert np.array_equal(points[4:], [[-2, 0, 0], [-1, 0, 0], [-1, 1, 0]])
    added = target.findall('c:triangles', NS)[1]
    assert added.find("c:input[@semantic='VERTEX']", NS).get('source') == '#target_vertices'
    assert added.find('c:p', NS).text == '6 0 4 1 5 2'
    assert added.find("c:input[@semantic='TEXCOORD']", NS).get('source') == '#added_source_uv'


def test_material_namespace_preserves_engine_allocated_texture_tags():
    text = '{"name":"licenseplate-bhdc-rear-wide", "baseColorMap":"@licenseplate-bhdc-rear-wide", "roughnessMap":"@licenseplate-bhdc-rear-wide-specular"}'
    changed = json.loads(replace_tokens(text, {"licenseplate-bhdc-rear-wide": "percheron_uk_licenseplate-bhdc-rear-wide"}))
    assert changed["name"] == "percheron_uk_licenseplate-bhdc-rear-wide"
    assert changed["baseColorMap"] == "@licenseplate-bhdc-rear-wide"
    assert changed["roughnessMap"] == "@licenseplate-bhdc-rear-wide-specular"


def test_gauge_faces_keep_the_authored_support_without_changing_needle_calibration():
    source = {"percheron_gauges": {"flexbodies": [
        ["mesh", "[group]:"], ["percheron_gauges_cluster", ["percheron_dashboard"]],
        ["percheron_gauges_screen", ["percheron_dashboard"]],
    ]}}
    raw = BytesIO()
    with zipfile.ZipFile(raw, 'w') as archive:
        archive.writestr(VEH + 'jbeams/body/percheron_interior.jbeam', json.dumps(source))
    documents = {}
    needle_rows = [["func", "mesh"], ["wheelspeed", "needle", {"multiplier": 2.236936}]]
    for suffix in ('', '__xl410'):
        documents['percheron_gauges_xp_rhd' + suffix] = {
            "analogOdometer": {}, "props": needle_rows,
            "flexbodies": [["mesh", "[group]:"],
                ["percheron_gauges_cluster_xp_rhd" + suffix, ["percheron_column"]],
                ["percheron_gauges_screen_xp_rhd" + suffix, ["percheron_column"], {"deformGroup": "display_break"}]],
        }
    payload = {'gauges.jbeam': json.dumps(documents).encode()}
    with zipfile.ZipFile(raw) as archive:
        repair_gauge_support(payload, archive)
    for document in parts(payload['gauges.jbeam']).values():
        assert document['props'] == needle_rows
        assert all(row[1] == ['percheron_dashboard'] for row in document['flexbodies'][1:])
        assert document['flexbodies'][2][-1] == {"deformGroup": "display_break"}


def test_xl410_skin_material_namespace_preserves_texture_filenames():
    base = "interior_beamxp_tc"
    skin = base + ".skin_interior.custom"
    texture = VEH + skin + "_colour.dds"
    payload = {VEH + "corrected.materials.json": json.dumps({
        base: {"name": base, "mapTo": base, "Stages": []},
        skin: {"name": skin, "mapTo": skin, "Stages": [{"baseColorMap": "/" + texture}]},
    }).encode(), texture: b"dds"}
    result, _ = namespace_xl(payload)
    materials = json.loads(result[VEH + "xl410_assets/corrected.materials.json"])
    name = base + "__xl410.skin_interior.custom"
    assert materials[name]["mapTo"] == name
    path = materials[name]["Stages"][0]["baseColorMap"].lstrip("/")
    assert result[path] == b"dds"
    assert path.endswith(skin + "_colour.dds")


def test_xl410_random_choice_keeps_both_outcomes_in_its_own_namespace():
    expression = "$=(round(random()) == 0 and 'panel' or 'box')..'_xp_rhd'"
    payload = {
        VEH + "meshes.dae": (f'<COLLADA xmlns="{NS["c"]}"><library_visual_scenes><visual_scene>'
            '<node name="panel_xp_rhd"/><node name="box_xp_rhd"/>'
            '</visual_scene></library_visual_scenes></COLLADA>').encode(),
        VEH + "jbeam/generated.jbeam": json.dumps({"dash_xp_rhd": {
            "slotType": "dash", "flexbodies": [["mesh", "[group]:"], [expression, ["dash"]]],
        }}).encode(),
    }
    result, _ = namespace_xl(payload)
    document = parts(result[VEH + "xl410_assets/jbeam/generated.jbeam"])
    rewritten = document["dash_xp_rhd__xl410"]["flexbodies"][1][0]
    assert "random()" in rewritten
    assert set(core.expression_alternatives(rewritten, {})) == {"panel_xp_rhd__xl410", "box_xp_rhd__xl410"}
