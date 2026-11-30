"""2026-11-04: Explicit prop origins repair Percheron-style world-authored art."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp import prop_origin_repair as repair
from beamxp import transform_helpers

NS = transform_helpers.NS
PIVOT = (.3088, -2.4812, 2.1203)
MESH = "percheron_shifter_splitter_switch"


def context(parts):
    return SimpleNamespace(
        part_body_index={name: (json.dumps(name) + ":" + json.dumps(body), name + ".jbeam")
                         for name, body in parts.items()},
        objects={MESH: object()},
    )


def prop(pivot=PIVOT):
    return {"props": [["func", "mesh", "baseTranslationGlobal"],
                      ["splitter_state", MESH, dict(zip("xyz", pivot))]]}


def test_inventory_checks_all_declarations_including_inactive_rows_and_vector_cells():
    stock = prop()
    stock["props"].extend([{"disable": True}, ["other", MESH, dict(zip("xyz", PIVOT))]])
    ctx = context({"shifter": stock, "unused_shifter": prop()})
    assert repair.declared_pivot(core, ctx, MESH, "manual") == PIVOT
    assert repair.declared_pivot(core, ctx, MESH, "automatic") == PIVOT
    stock["props"][-1][-1]["x"] = .5
    ctx.part_body_index = context({"shifter": stock}).part_body_index
    assert repair.declared_pivot(core, ctx, MESH) is None


def test_modifier_pivot_and_inline_override_follow_table_schema():
    props = [["func", "mesh"], {"baseTranslationGlobal": dict(zip("xyz", PIVOT))},
             ["splitter_state", MESH, {"disable": True}]]
    ctx = context({"shifter": {"props": props}})
    assert repair.declared_pivot(core, ctx, MESH) == PIVOT
    props[-1][-1]["baseTranslationGlobal"] = {"x": .8, "y": 0, "z": 0}
    ctx.part_body_index = context({"shifter": {"props": props}}).part_body_index
    assert repair.declared_pivot(core, ctx, MESH) == (.8, 0, 0)


def test_authored_vector_header_cell_overrides_inline_option():
    part = prop()
    part["props"][-1].append({"baseTranslationGlobal": {"x": 4, "y": 5, "z": 6}})
    assert repair.declared_pivot(core, context({"shifter": part}), MESH) == PIVOT


def test_unrelated_invalid_syntax_does_not_break_origin_column():
    ctx = context({"shifter": prop()})
    body, filename = ctx.part_body_index["shifter"]
    body = body[:-1] + ', "nodes": [["a", .3, 0, 0]]}'
    ctx.part_body_index["shifter"] = (body, filename)
    ctx.part_body_index["unrelated"] = ('"unrelated":{"props":[["func","mesh"],["x","absent", .3]]}', "unrelated.jbeam")
    assert repair.declared_pivot(core, ctx, MESH) == PIVOT


def test_invalid_visual_array_disables_only_mentions_and_reports_source():
    ctx = context({"shifter": prop()})
    ctx.part_body_index["broken"] = (
        f'"broken":{{"props":[["func","mesh"],["x","{MESH}", .3]]}}', "broken.jbeam",
    )
    assert repair.declared_pivot(core, ctx, MESH) is None
    with pytest.raises(ValueError, match=r"Cannot read props in broken \(broken.jbeam\)"):
        repair.repairs(core, ctx, {"parts": {MESH: {"propOriginRepair": True}}})


@pytest.mark.parametrize("other", [
    {"props": [["func", "mesh"], ["splitter_state", MESH]]},
    prop(("$location", -2.4812, 2.1203)),
    prop((float("inf"), -2.4812, 2.1203)),
    prop((True, -2.4812, 2.1203)),
    prop((.2, -2.4812, 2.1203)),
    {"flexbodies": [["mesh", "[group]:"], [MESH, ["shifter"]]]},
])
def test_ambiguous_variable_or_mixed_mesh_is_ineligible(other):
    ctx = context({"shifter": prop(), "other": other})
    assert repair.declared_pivot(core, ctx, MESH) is None
    with pytest.raises(ValueError, match="prop-only mesh"):
        repair.repairs(core, ctx, {"parts": {MESH: {"propOriginRepair": True}}})


@pytest.mark.parametrize("mode", [core.MODE_SKIP, core.MODE_TRANSLATE, core.MODE_MIRROR])
def test_explicit_enable_accepts_supported_transform_modes(mode):
    ctx = context({"shifter": prop()})
    conversion = {"parts": {MESH: {"propOriginRepair": True, "mode": mode}}}
    assert repair.enabled(conversion, MESH)
    assert repair.repairs(core, ctx, conversion) == {MESH: PIVOT}
    conversion["parts"][MESH]["propOriginRepair"] = "true"
    assert not repair.enabled(conversion, MESH)
    assert repair.repairs(core, ctx, conversion) == {}


@pytest.mark.parametrize("mode", [core.MODE_MIRROR_STRUCTURAL, core.MODE_REPLACE_SOURCE])
def test_imported_config_cannot_repair_swap_or_replace_sources(mode):
    ctx = context({"shifter": prop()})
    conversion = {"parts": {MESH: {"propOriginRepair": True, "mode": mode}}}
    with pytest.raises(ValueError, match="Skip, Move or Mirror"):
        repair.repairs(core, ctx, conversion)
    conversion["parts"][MESH]["mode"] = core.MODE_SKIP
    conversion["parts"]["other"] = {"mode": mode, "mirrorSource": MESH}
    with pytest.raises(ValueError, match="cannot supply"):
        repair.repairs(core, ctx, conversion)


def dae(matrix=None, unit=1):
    matrix = np.eye(4) if matrix is None else np.asarray(matrix)
    return ET.fromstring(f'''<COLLADA xmlns="{NS['c']}">
      <asset><unit meter="{unit}"/></asset><library_geometries>
        <geometry id="art"><mesh>
          <source id="positions"><float_array id="points" count="9">.3 -2.48 2.12 .31 -2.48 2.12 .3 -2.47 2.13</float_array>
            <technique_common><accessor source="#points" count="3" stride="3">
              <param name="X"/><param name="Y"/><param name="Z"/>
            </accessor></technique_common></source>
          <source id="normals"><float_array id="normal_points" count="3">0 0 1</float_array></source>
          <vertices id="vertices"><input semantic="POSITION" source="#positions"/></vertices>
          <triangles count="1"><input semantic="VERTEX" source="#vertices" offset="0"/><p>0 1 2</p></triangles>
        </mesh></geometry></library_geometries>
      <library_visual_scenes><visual_scene id="scene">
        <node id="{MESH}"><matrix>{' '.join(str(x) for x in matrix.ravel())}</matrix><instance_geometry url="#art"/></node>
        <node id="other"><matrix>1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1</matrix><instance_geometry url="#art"/></node>
      </visual_scene></library_visual_scenes></COLLADA>''')


def node_art(root, node_id=MESH):
    node = root.find(f".//c:node[@id='{node_id}']", NS)
    matrix = np.asarray(transform_helpers.parse_matrix(node.find("c:matrix", NS).text))
    geometry_id = node.find("c:instance_geometry", NS).get("url")[1:]
    geometry = root.find(f"c:library_geometries/c:geometry[@id='{geometry_id}']", NS)
    source_id = geometry.find("c:mesh/c:vertices/c:input", NS).get("source")[1:]
    positions = geometry.find(f"c:mesh/c:source[@id='{source_id}']/c:float_array", NS)
    points = np.asarray([float(x) for x in positions.text.split()]).reshape(-1, 3)
    return matrix, points, geometry


@pytest.mark.parametrize("unit", [1, .01])
@pytest.mark.parametrize("rotated", [False, True])
def test_normalization_preserves_world_surface_and_uses_engine_derotated_shift(unit, rotated):
    matrix = np.eye(4)
    if rotated:
        matrix[:3, :3] = [[0, -3, 0], [2, 0, 0], [0, 0, .5]]
        matrix[:3, 3] = [.5, 1, 2]
    root = dae(matrix, unit)
    original = ET.tostring(root.find("c:library_geometries/c:geometry", NS))
    before, points, _ = node_art(root)
    old_world = (before[:3, :3] @ points.T).T + before[:3, 3]
    shift = repair.normalize_tree(root, MESH, PIVOT)
    after, repaired, _ = node_art(root)
    new_world = (after[:3, :3] @ repaired.T).T + after[:3, 3]
    assert after[:3, 3] * unit == pytest.approx(PIVOT)
    assert new_world == pytest.approx(old_world)
    scales = np.linalg.norm(before[:3, :3], axis=0)
    assert (repaired - points) * scales * unit == pytest.approx(np.tile(shift, (3, 1)))
    assert ET.tostring(root.find("c:library_geometries/c:geometry", NS)) == original
    assert node_art(root, "other")[1] == pytest.approx(points)
    ids = [item.get("id") for item in root.iter() if item.get("id")]
    assert len(ids) == len(set(ids))
    for item in root.find("c:library_geometries", NS).iter():
        for value in item.attrib.values():
            if value.startswith("#"):
                assert value[1:] in ids


@pytest.mark.parametrize("bad", ["nested", "child", "singular", "empty_matrix", "transform", "missing_geometry"])
def test_unsupported_source_fails_without_mutating_tree(bad):
    root = dae()
    node = root.find(f".//c:node[@id='{MESH}']", NS)
    tag = "{" + NS["c"] + "}"
    if bad == "nested":
        scene = root.find(".//c:visual_scene", NS)
        scene.remove(node)
        ET.SubElement(scene, tag + "node", {"id": "parent"}).append(node)
    elif bad == "child":
        ET.SubElement(node, tag + "node", {"id": "child"})
    elif bad == "singular":
        node.find("c:matrix", NS).text = "0 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"
    elif bad == "empty_matrix":
        node.find("c:matrix", NS).text = None
    elif bad == "transform":
        ET.SubElement(node, tag + "translate").text = "1 0 0"
    else:
        node.find("c:instance_geometry", NS).set("url", "#missing")
    original = ET.tostring(root)
    with pytest.raises(ValueError, match="Cannot place"):
        repair.normalize_tree(root, MESH, PIVOT)
    assert ET.tostring(root) == original


def test_preview_cache_is_source_specific_and_never_changes_parsed_source(tmp_path):
    archive = tmp_path / "percheron.zip"
    archive.write_bytes(b"source identity")
    tree = ET.ElementTree(dae())
    original = ET.tostring(tree.getroot())
    calls = []

    def parse(path, entry):
        calls.append((path, entry))
        return tree

    ctx = SimpleNamespace(source_zip=archive, objects={MESH: SimpleNamespace(
        id=MESH, dae_path="vehicles/percheron/percheron.dae", dae_source_zip=None,
    )})
    parser = SimpleNamespace(parse_dae=parse)
    first = repair.preview_shifts(parser, ctx, {MESH: PIVOT})
    assert first[MESH] == pytest.approx(-np.asarray(PIVOT))
    first[MESH] = (99, 99, 99)
    assert repair.preview_shifts(parser, ctx, {MESH: PIVOT})[MESH] == pytest.approx(-np.asarray(PIVOT))
    assert len(calls) == 1
    changed = (.4, -2.4812, 2.1203)
    assert repair.preview_shifts(parser, ctx, {MESH: changed})[MESH] == pytest.approx(-np.asarray(changed))
    assert len(calls) == 2
    archive.write_bytes(b"new source identity")
    repair.preview_shifts(parser, ctx, {MESH: changed})
    assert len(calls) == 3
    assert ET.tostring(tree.getroot()) == original
    assert repair.preview_shifts(parser, ctx, {}) == {}


def test_aliases_cannot_apply_different_repairs_to_one_node(tmp_path):
    archive = tmp_path / "percheron.zip"
    archive.write_bytes(b"source identity")
    obj = SimpleNamespace(id=MESH, dae_path="percheron.dae", dae_source_zip=None)
    ctx = SimpleNamespace(source_zip=archive, objects={MESH: obj, "alias": copy.copy(obj)})
    parser = SimpleNamespace(parse_dae=lambda *_: ET.ElementTree(dae()))
    with pytest.raises(ValueError, match="conflicting pivots"):
        repair.preview_shifts(parser, ctx, {MESH: PIVOT, "alias": (.5, 0, 0)})


def automatic_context(tmp_path, monkeypatch):
    ctx = context({"shifter": prop()})
    ctx.source_zip = tmp_path / "percheron.zip"
    ctx.source_zip.write_bytes(b"source identity")
    ctx.objects[MESH] = SimpleNamespace(id=MESH, dae_source_zip=None, dae_path="percheron.dae")
    root = dae()
    monkeypatch.setitem(repair._KNOWN_SOURCE_REPAIRS, MESH, {
        "pivot": PIVOT, "fingerprint": repair._source_fingerprint(root, MESH, PIVOT),
    })
    calls = []

    def parse(path, entry):
        calls.append((path, entry))
        return ET.ElementTree(root)

    return ctx, root, SimpleNamespace(parse_dae=parse), calls


@pytest.mark.parametrize("setting", [None, False, True])
def test_verified_source_fix_is_automatic_without_changing_manual_setting(tmp_path, monkeypatch, setting):
    ctx, root, parser, calls = automatic_context(tmp_path, monkeypatch)
    conversion = {"parts": {MESH: {"mode": core.MODE_SKIP}}}
    if setting is not None:
        conversion["parts"][MESH]["propOriginRepair"] = setting
    original_conversion = copy.deepcopy(conversion)
    original_xml = ET.tostring(root)
    assert repair.automatic_repairs(parser, ctx) == {MESH: PIVOT}
    assert repair.repairs(parser, ctx, conversion) == {MESH: PIVOT}
    assert len(calls) == 1
    assert conversion == original_conversion
    assert ET.tostring(root) == original_xml


@pytest.mark.parametrize("changed", ["positions", "topology", "normals", "node", "unit", "invalid_unit", "pivot"])
def test_modified_source_version_does_not_get_known_asset_fix(tmp_path, monkeypatch, changed):
    ctx, root, parser, _calls = automatic_context(tmp_path, monkeypatch)
    if changed == "positions":
        root.find(".//c:float_array[@id='points']", NS).text = ".301 -2.48 2.12 .31 -2.48 2.12 .3 -2.47 2.13"
    elif changed == "topology":
        root.find(".//c:p", NS).text = "0 2 1"
    elif changed == "normals":
        root.find(".//c:float_array[@id='normal_points']", NS).text = "0 1 0"
    elif changed == "node":
        root.find(f".//c:node[@id='{MESH}']/c:matrix", NS).text = "1 0 0 .3088 0 1 0 -2.4812 0 0 1 2.1203 0 0 0 1"
    elif changed == "unit":
        root.find("c:asset/c:unit", NS).set("meter", "0.01")
    elif changed == "invalid_unit":
        root.find("c:asset/c:unit", NS).set("meter", "nan")
    else:
        ctx.part_body_index = context({"shifter": prop((.31, -2.4812, 2.1203))}).part_body_index
    assert repair.automatic_repairs(parser, ctx) == {}
    assert repair.repairs(parser, ctx, {"parts": {MESH: {"propOriginRepair": False}}}) == {}


def test_source_identity_invalidates_automatic_cache(tmp_path, monkeypatch):
    ctx, root, parser, calls = automatic_context(tmp_path, monkeypatch)
    assert repair.automatic_repairs(parser, ctx) == {MESH: PIVOT}
    root.find(".//c:p", NS).text = "0 2 1"
    ctx.source_zip.write_bytes(b"a newer source archive")
    assert repair.automatic_repairs(parser, ctx) == {}
    assert len(calls) == 2


def test_unrelated_node_does_not_parse_source_for_automatic_fix(tmp_path, monkeypatch):
    ctx, _root, parser, calls = automatic_context(tmp_path, monkeypatch)
    ctx.objects[MESH].id = "unrelated_control"
    assert repair.automatic_repairs(parser, ctx) == {}
    assert calls == []
    minimal = SimpleNamespace(objects={"control": SimpleNamespace(id="unrelated_control")})
    assert repair.automatic_repairs(parser, minimal) == {}


def test_automatic_fix_keeps_unsupported_mode_validation(tmp_path, monkeypatch):
    ctx, _root, parser, _calls = automatic_context(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="Skip, Move or Mirror"):
        repair.repairs(parser, ctx, {"parts": {MESH: {"mode": core.MODE_MIRROR_STRUCTURAL}}})


def test_stock_percheron_origin_matches_verified_source_revision():
    archive = Path("G:/SteamLibrary/steamapps/common/BeamNG.drive/content/vehicles/percheron.zip")
    if not archive.is_file():
        pytest.skip("Percheron source archive is not installed")
    root = core.parse_dae(archive, "vehicles/percheron/percheron.dae").getroot()
    fingerprint = repair._source_fingerprint(root, MESH, PIVOT)
    broken = repair._KNOWN_SOURCE_REPAIRS[MESH]["fingerprint"]
    # 2026-11-10: BeamNG 0.40.5 centres the switch vertices and places its DAE
    # node at the prop pivot. Keep the old repair fingerprint exclusive to the
    # broken source; future unverified revisions still fail this integration check.
    fixed = "817cee6e6661f8c346eaa68bf478f3908c280ce2931c206ca199360dd27f90fb"
    assert fingerprint in {broken, fixed}, "Percheron source changed; verify its prop origin before accepting it"
    ctx = context({"shifter": prop()})
    ctx.source_zip = archive
    ctx.objects[MESH] = SimpleNamespace(id=MESH, dae_path="vehicles/percheron/percheron.dae", dae_source_zip=None)
    assert repair.automatic_repairs(core, ctx) == ({MESH: PIVOT} if fingerprint == broken else {})
    if fingerprint == broken:
        repaired_root = copy.deepcopy(root)
        repair.normalize_tree(repaired_root, MESH, PIVOT)
        assert repair._source_fingerprint(repaired_root, MESH, PIVOT) != broken
    else:
        matrix, points, _geometry = node_art(root)
        np.testing.assert_allclose(matrix[:3, 3], PIVOT, atol=5e-5)
        assert np.max(np.abs(points)) < .02
