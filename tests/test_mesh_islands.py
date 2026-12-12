import json
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from test_dae_implicit_identity import mesh_document
from test_dae_implicit_identity import optional_context as _optional_context

from beamxp import hand_drive_core as core
from beamxp.hand_drive_ui import island_rows
from beamxp.hand_drive_ui.part_editing import PartEditingMixin
from beamxp.hand_drive_ui.parts_workflow import PartsWorkflowMixin
from beamxp.hand_drive_ui.recommendations_ui import RecommendationsUIMixin
from beamxp.instance_transforms import instance_alias, project, transform_key
from beamxp.island_transforms import (
    _expand_array,
    child_transform,
    normalized_settings,
    without_island_view_flags,
)
from beamxp.mesh_islands import _build, _components, island_source, mesh_name
from beamxp.mesh_preview import geometry_from_root
from beamxp.prepared_build import _build_keys
from beamxp.preview_texture_inputs import fitted_texture_fixes

optional_context = _optional_context


class IslandEditor(PartEditingMixin, PartsWorkflowMixin, RecommendationsUIMixin):
    structural_prompt_part_id = None

    def __init__(self, context):
        self.context = context
        self.conversion = core.base_conversion_config(context)


def test_entering_island_mode_resets_each_time_and_reloading_preserves_edits(optional_context):
    app = IslandEditor(optional_context)
    mesh, key = "accessory", "a" * 20
    row = f"{mesh}|island|{key}"
    app._island_rows = {row: (mesh, key, "", "")}
    parent = app._part_settings(mesh)
    parent.update(mode=core.MODE_MIRROR, translateOffset=-.1, translateOffsetY=.2, translateOffsetZ=-.3,
                  islands={key: {"mode": core.MODE_SKIP, "translateOffsetZ": 99, "viewerSolo": True}})
    app._apply_part_modes([mesh], core.MODE_EDIT_ISLANDS)
    inherited = {"mode": core.MODE_MIRROR, "translateOffset": -.1, "translateOffsetY": .2, "translateOffsetZ": -.3}
    assert child_transform(parent, key) == child_transform(parent, "another") == inherited
    assert app._get_part_setting(row, "mode", None) == core.MODE_MIRROR
    assert app._get_part_setting(row, "viewerSolo", False)
    displayed = []
    island_rows.append_children(app, displayed, {"row_id": mesh, "mesh_id": mesh, "side_ref": mesh},
                                parent, [SimpleNamespace(key=key)], True, False)
    iid, label, cells = displayed[0]
    assert (iid, label, cells[3]) == (row, "Island 1", "Mirror")
    assert cells[-3:] == ("-0.100000", "0.200000", "-0.300000")
    app._apply_part_modes([row], core.MODE_TRANSLATE)
    app._part_settings(row)["translateOffsetY"] = None
    app._apply_part_modes([mesh], core.MODE_EDIT_ISLANDS)
    core.save_conversion(optional_context, app.conversion)
    app.conversion, _ = core.load_or_create_conversion(optional_context)
    parent = app._part_settings(mesh)
    assert child_transform(parent, key) == {**inherited, "mode": core.MODE_TRANSLATE, "translateOffsetY": None}
    assert child_transform(parent, "another") == inherited
    for mode in (core.MODE_TRANSLATE, core.MODE_SKIP, core.MODE_MIRROR):
        app._apply_part_modes([mesh], mode)
        parent.update(translateOffset=None, translateOffsetY=1, translateOffsetZ=None)
        app._apply_part_modes([mesh], core.MODE_EDIT_ISLANDS)
        assert child_transform(parent, key) == child_transform(parent, "another") == {"mode": mode, "translateOffsetY": 1}


def test_entering_island_mode_captures_fitted_row_before_editing_base(optional_context):
    app = IslandEditor(optional_context)
    mesh, key = "accessory", "a" * 20
    target = transform_key(mesh, "option", "/optional/", "flexbodies", 1)
    base = app._part_settings(mesh)
    base.update(mode=core.MODE_MIRROR, translateOffsetZ=.03, islands={key: {"mode": core.MODE_SKIP}})
    app._part_settings(target).update(mode=core.MODE_TRANSLATE, translateOffset=.4)
    app._apply_part_modes([mesh, target], core.MODE_EDIT_ISLANDS)
    app._part_settings(mesh)["islands"][key] = {"mode": core.MODE_MIRROR_POSITION}
    core.save_conversion(optional_context, app.conversion)
    app.conversion, _ = core.load_or_create_conversion(optional_context)
    scoped = without_island_view_flags(app.conversion["instanceTransforms"][target])
    assert scoped["islands"] == {}
    assert child_transform(app._part_settings(target), key) == {
        "mode": core.MODE_TRANSLATE, "translateOffset": .4, "translateOffsetZ": .03}
    assert child_transform(app._part_settings(mesh), key) == {"mode": core.MODE_MIRROR_POSITION, "translateOffsetZ": .03}


def test_import_of_old_island_edits_restores_their_original_default(optional_context):
    app = IslandEditor(optional_context)
    mesh, key = "accessory", "a" * 20
    app._part_settings(mesh)["mode"] = core.MODE_MIRROR
    app._apply_part_modes([mesh], core.MODE_EDIT_ISLANDS)
    old_parts = {mesh: {"mode": core.MODE_EDIT_ISLANDS, "islands": {key: {"mode": core.MODE_TRANSLATE}}}}
    imported, _ = core.import_matching_conversion(optional_context, app.conversion, {"parts": old_parts})
    assert child_transform(imported["parts"][mesh], key) == {"mode": core.MODE_TRANSLATE}
    assert child_transform(imported["parts"][mesh], "another") == {"mode": core.MODE_SKIP}


def test_island_texture_fix_click_shortcut_and_saved_overrides(optional_context):
    app = IslandEditor(optional_context)
    mesh = "accessory"
    islands = [SimpleNamespace(key=str(i) * 20) for i in (1, 2)]
    base = app._part_settings(mesh)
    base.update(mode=core.MODE_MIRROR, textureCorrection=True)
    app._apply_part_modes([mesh], core.MODE_EDIT_ISLANDS)
    app._island_rows = {}
    table_row = {"row_id": mesh, "mesh_id": mesh, "side_ref": mesh}
    rows = []
    island_rows.append_children(app, rows, table_row, base, islands, True, False)
    first, second = [r[0] for r in rows]
    assert [r[2][4] for r in rows] == ["Y", "Y"]
    app._refresh_part_transform_cells = Mock()
    app._update_detail = Mock()
    app.status_var = Mock()
    app.part_tree = Mock()
    app.part_tree.item.return_value = "Island 1"
    app._part_display_name = str
    app._toggle_texture_correction(mesh, first)
    app._apply_part_modes([first], core.MODE_TRANSLATE)
    app._selected_part_shortcut_rows = lambda _: [(first, mesh), (second, mesh)]
    app._toggle_selected_texture_correction_shortcut(None)
    rows = []
    island_rows.append_children(app, rows, table_row, base, islands, True, False)
    assert [r[2][4] for r in rows] == ["N/A", "N"]
    app._toggle_texture_correction(mesh, second)
    core.save_conversion(optional_context, app.conversion)
    saved, _ = core.load_or_create_conversion(optional_context)
    names = [mesh_name(mesh, i.key) for i in islands]
    targets = {name: (mesh, i.key) for name, i in zip(names, islands, strict=True)}
    payload = {"island_targets": targets, "instances": [
        {"mesh": name, "mode": core.MODE_MIRROR} for name in names]}
    assert fitted_texture_fixes(core, saved, payload) == {names[1]}
    assert saved["parts"][mesh]["islands"][islands[0].key]["textureCorrection"] is False
    # 2026-12-11: An existing saved Edit Islands group may only carry its
    # Texture Fix flag on the parent, as on the Wentward wheel cover.
    del saved["parts"][mesh]["islandDefault"]["textureCorrection"]
    assert fitted_texture_fixes(core, saved, payload) == {names[1]}


def test_geometric_edges_cross_seams_but_single_points_do_not_join():
    faces = np.array([
        [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        [[1, 1, 0], [0, 1, 0], [1, 0, 0]],
        [[1, 1, 0], [2, 2, 0], [1, 2, 0]],
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    ])
    groups = _components(faces, lambda: None)
    assert {frozenset(group) for group in groups} == {frozenset({0, 1, 3}), frozenset({2})}


def test_split_preserves_material_seams_corner_uvs_and_stable_keys():
    stock = ET.fromstring(mesh_document(unit=.01))
    tag = "{" + core.NS["c"] + "}"
    geo = stock.find(".//{*}mesh")
    positions = geo.find(".//{*}float_array")
    positions.text += " 20 0 0 20 10 0 10 10 0 40 0 0 50 0 0 40 10 0"
    positions.set("count", "27")
    geo.find(".//{*}accessor").set("count", "9")
    primitive = geo.find("{*}triangles")
    geo.remove(primitive)
    for material, corners in (("left", "0 2 1 1 2 0"), ("right", "3 0 4 2 5 1"), ("left", "6 0 7 2 8 1")):
        primitive = ET.SubElement(geo, tag + "triangles", count="1", material=material)
        ET.SubElement(primitive, tag + "input", semantic="VERTEX", source="#v", offset="0")
        ET.SubElement(primitive, tag + "input", semantic="TEXCOORD", source="#positions", offset="1", set="1")
        ET.SubElement(primitive, tag + "p").text = corners
    instance = stock.find(".//{*}node[@name='accessory']/{*}instance_geometry")
    bindings = ET.SubElement(ET.SubElement(instance, tag + "bind_material"), tag + "technique_common")
    for symbol in ("left", "right"):
        ET.SubElement(bindings, tag + "instance_material", symbol=symbol, target="#" + symbol)

    def attributes(root, names):
        parsed = geometry_from_root(root)
        result = []
        for name in names:
            for (matrix, gid), materials in zip(parsed.nodes[name], parsed.node_bindings[name], strict=True):
                verts, tris = parsed.geoms[gid]
                world = verts @ matrix[:3, :3].T + matrix[:3, 3]
                for start, end, symbol in parsed.symbols[gid]:
                    for tri in tris[start:end]:
                        result.append((materials[symbol][0], tuple(world[tri].flat), tuple(parsed.uvs[gid][1][tri].flat)))
        return sorted(result)

    obj = SimpleNamespace(name="accessory", id="node-accessory", dae_path="accessory.dae")
    tree = ET.ElementTree(stock)
    split, items = _build(tree, obj, lambda: None)
    assert len(items) == 2
    assert attributes(stock, ["accessory"]) == attributes(split, [item[1] for item in items])
    for element in reversed(geo.findall("{*}triangles")):
        geo.remove(element)
        geo.append(element)
    _, reordered = _build(tree, obj, lambda: None)
    assert [item[0] for item in reordered] == [item[0] for item in items]


def test_scoped_edit_expands_only_the_chosen_authored_row(optional_context):
    ctx = optional_context
    mesh = "accessory"
    ctx.part_body_index["option"] = (('"option":{"slotType":"optional","flexbodies":'
        '[["mesh","[group]:"],["accessory",["a"]],["accessory",["b"]]]}'), "option.jbeam")
    ctx.part_body_index["car"] = (('"car":{"slotType":"main","slots":'
        '[["type","default","description"],["optional","option","Mount"]]}'), "car.jbeam")
    source = ctx.objects[mesh].dae_source_zip
    before = source.read_bytes()
    archive, member, (island,) = island_source(ctx, mesh)
    assert island_source(ctx, mesh)[0:2] == (archive, member)
    with zipfile.ZipFile(archive) as split:
        tree = ET.fromstring(split.read(member))
        assert tree.find(".//{*}node[@id='" + island.node + "']").get("name") == mesh_name(mesh, island.key)
    target = transform_key(mesh, "option", "/optional/", "flexbodies", 2)
    setting = {"mode": core.MODE_EDIT_ISLANDS, "translateOffset": 9,
               "islands": {island.key: {"mode": core.MODE_MIRROR, "translateOffsetY": .1, "textureCorrection": True}}}
    recipe = {"parts": {mesh: {"mode": core.MODE_SKIP}}, "instanceTransforms": {target: setting}}
    projected, effective = project(core, ctx, recipe)
    child = mesh_name(instance_alias(target), island.key)
    triangles = core.full_surface_triangles_for_ids(projected, (child,))[child]
    assert triangles.shape == (1, 3, 3)
    assert effective["parts"][child] == {"mode": core.MODE_MIRROR, "translateOffsetY": .1, "textureCorrection": True}
    payload = {"instances": [{"kind": "flex", "mesh": child, "mode": core.MODE_MIRROR}],
               "island_targets": {child: (target, island.key)}}
    assert fitted_texture_fixes(core, recipe, payload) == {child}
    assert core.active_texture_correction_mesh_ids(effective) == {child}
    first_revision, topology = _build_keys(projected, effective)
    setting["islands"][island.key]["textureCorrection"] = False
    again, unchecked = project(core, ctx, recipe)
    next_revision, next_topology = _build_keys(again, unchecked)
    assert again is projected and next_revision != first_revision and next_topology == topology
    assert not core.active_texture_correction_mesh_ids(unchecked)
    fitted = core.selected_parts_for_config(projected, "base")
    owner = fitted["selected_by_path"]["/optional/"]
    rows = core.iter_resolved_rows(core.transform_helpers.extract_named_array(projected.part_body_index[owner][0], "flexbodies"))
    assert [core.flexbody_row_mesh(row) for row in rows[1:]] == [mesh, child]
    assert json.loads(rows[2])[1] == ["b"]
    assert source.read_bytes() == before


def test_conditional_prop_retains_alternative_and_animation_columns():
    expression = "$=$sport and 'dial' or 'blank'"
    array = json.dumps([["func", "mesh", "idRef:"], {"disable": "$=$off"}, ["dial", expression, "ref", {"multiplier": 3}]])
    expanded, indices = _expand_array(core, array, {"dial": ["one", "two"]}, {expression: ["dial"]})
    for sport, off, expected in [(True, False, ["one", "two"]), (False, False, ["blank"]), (True, True, [])]:
        rows = [json.loads(row) for row in core.iter_resolved_rows(expanded, {"$sport": sport, "$off": off})[1:]]
        assert [row[1] for row in rows] == expected
        assert all(row[0] == "dial" and row[2] == "ref" and row[3]["multiplier"] == 3 for row in rows)
    assert indices == {0: 0, 1: 1, 2: 1, 3: 1}


def test_random_choices_cannot_roll_independently_for_each_island():
    expression = "$=random() > 0.5 and 'dial' or 'blank'"
    array = json.dumps([["mesh", "[group]:"], [expression, []]])
    with pytest.raises(ValueError, match="at random"):
        _expand_array(core, array, {"dial": ["one", "two"]}, {expression: ["dial"]})


@pytest.mark.parametrize("mode", [core.MODE_EDIT_ISLANDS, core.MODE_SKIP])
def test_child_settings_survive_save_and_reload_while_parent_changes(optional_context, mode):
    ctx = optional_context
    key = island_source(ctx, "accessory")[2][0].key
    recipe = core.base_conversion_config(ctx)
    settings = recipe["parts"]["accessory"]
    settings.update(mode=mode, translateOffset=.75, islands={key: {"mode": core.MODE_TRANSLATE, "translateOffsetZ": .03}})
    core.save_conversion(ctx, recipe)
    saved, _ = core.load_or_create_conversion(ctx)
    assert saved["parts"]["accessory"]["islands"] == settings["islands"]
    assert child_transform(settings, "unconfigured") == {"mode": core.MODE_SKIP}
    assert normalized_settings({"islands": {key: {"translateOffset": float("nan")}}})["islands"] == {}
