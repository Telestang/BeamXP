"""2026-11-26: Mounted copies of the same DAE have independent saved transforms."""

import json

import pytest
from test_dae_implicit_identity import optional_context as _optional_context

from beamxp import hand_drive_core as core
from beamxp.build_preparation import prepare_build_inputs
from beamxp.instance_transforms import project, transform_key

optional_context = _optional_context


@pytest.mark.parametrize(("base_mode", "row_mode"), [
    (core.MODE_SKIP, core.MODE_TRANSLATE),
    (core.MODE_TRANSLATE, core.MODE_SKIP),
])
def test_shared_owner_in_two_paths_and_repeated_rows(optional_context, tmp_path, base_mode, row_mode):
    ctx = optional_context
    ctx.part_body_index.update({
        "car": (('"car":{"slotType":"main","slots":[["type","default","description"],'
                '["left","left","L"],["right","right","R"]]}'), "car.jbeam"),
        **{side: ((f'"{side}":{{"slotType":"{side}","slots":[["type","default","description"],'
                  '["optional","option","Mount"]]}'), "car.jbeam") for side in ("left", "right")},
        "option": (('"option":{"slotType":"optional","flexbodies":[["mesh","[group]:"],'
                   '["accessory",[],{"pos":{"x":1}}],["accessory",[],{"pos":{"x":2}}]]}'), "car.jbeam"),
    })
    key = transform_key("accessory", "option", "/right/optional/", "flexbodies", 2)
    original = {"variants":{"base":{"build":core.BUILD_CONVERTED,"sourceHandOverride":core.HAND_LHD}},
                "parts":{"accessory":{"mode":base_mode, "translateOffset": 0.25}},
                "instanceTransforms":{key:{"mode":row_mode,"translateOffset":0.5}}}
    projected, _ = project(core, ctx, original)
    fitted = core.selected_parts_for_config(projected, "base")
    assert fitted["selected_by_path"]["/left/optional/"] == "option"
    assert fitted["selected_by_path"]["/right/optional/"] != "option"
    selections = core.selected_mesh_transform_instances_for_config(ctx, "base")
    assert len({i.instance_id for i in selections if i.mesh_id == "accessory"}) == 4
    inputs = prepare_build_inputs(core, ctx, original)
    output = tmp_path / "out"
    output.mkdir()
    core.write_generated_jbeam_and_configs(ctx, output, original, inputs.object_modes,
        inputs.structural_sources, inputs.node_mirror_map, inputs.variant_targets, inputs.translate_magnitudes,
        inputs.translated_prop_meshes, inputs.translated_flexbody_meshes, inputs.mirrored_prop_meshes,
        inputs.mirror_position_prop_meshes, inputs.mirror_position_flexbody_meshes, inputs.structural_prop_meshes, [])
    texts = {p.name: p.read_text() for p in output.rglob("*.jbeam")}
    idx = {**ctx.part_body_index, **core.build_part_body_index(texts)}
    pc = json.loads((output / "base_rhd.pc").read_text())
    built = core.resolve_selected_parts(pc, texts, vehicle_id="car", part_body_index=idx)
    assert not built["missing_parts"]
    mounts = {path.split("/")[1].removesuffix("_xp_rhd"): idx[part][0]
              for path,part in built["selected_by_path"].items() if path.count("/") == 3}
    for side in ("left", "right"):
        rows = core.iter_resolved_rows(core.transform_helpers.extract_named_array(mounts[side], "flexbodies"))
        assert (core.flexbody_row_mesh(rows[1]) == "accessory") == (base_mode == core.MODE_SKIP)
        expected_mode = row_mode if side == "right" else base_mode
        assert (core.flexbody_row_mesh(rows[2]) == "accessory") == (expected_mode == core.MODE_SKIP)


def test_handed_label_only_changes_picker_name():
    part = ('"hood":{"slotType":"hood","controller":[["fileName"],'
            '["advancedCouplerControl",{"name":"hoodLatchCoupler"}]],'
            '"hoodLatchCoupler":{"couplerNodes":[]},'
            '"information":{"name":"Hood"}}')
    body = core.clone_part_for_target(part, "hood", core.HAND_RHD, None, {}, {}, {}, {}, {}, {})
    document = json.loads("{" + body + "}")["hood_xp_rhd"]
    assert document["controller"][1][1]["name"] in document
    assert document["information"]["name"] == "Hood RHD"
