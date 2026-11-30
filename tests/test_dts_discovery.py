import io
import zipfile
from itertools import permutations
from types import SimpleNamespace
from unittest.mock import Mock
from xml.etree import ElementTree as ET

from test_shape_recovery import compiled_shape

from beamxp import hand_drive_core as core
from beamxp.core import cached_collada, shape_source
from beamxp.core.files import (
    collada_members,
    shape_member_key,
    vehicle_catalog_entries_in_zip,
    vehicle_shape_members,
)
from mesh_segmentation_transform import beamxp_transform_sym_mesh_POC as assets


def test_only_cdae_shares_the_authored_shape_key():
    stem = "vehicles/car/dash.v2"
    shapes = [stem + suffix for suffix in (".DaE", ".DTS", ".CACHED.DtS", ".dts.dae")]
    expected = {member.lower(): member for member in shapes}
    for order in permutations([*shapes, stem + ".cDaE"]):
        assert collada_members([*order, stem + ".dts.json"]) == expected
    assert shape_member_key("Vehicles\\Car\\dash.v2.cDaE") == stem + ".dae"


def test_same_stem_sources_retain_independent_meshes_in_previews_and_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(shape_source, "CACHE_DIR", tmp_path / "cache")
    mod, dependency = tmp_path / "mod.zip", tmp_path / "dependency.zip"
    stem = "vehicles/car/meshes/panel.v2"
    local, cached, mounted, authored = [stem + ext for ext in (".DTS", ".cached.DTS", ".dae", ".dts.dae")]
    members = {local: "mod_switch", cached: "mod_trim", authored: "mod_dial", mounted: "shared_panel"}

    def xml_shape(name):
        xml = io.BytesIO()
        cached_collada.write_collada(compiled_shape(name=name), xml)
        return xml.getvalue()

    with zipfile.ZipFile(mod, "w") as archive:
        archive.writestr("vehicles/car/base.pc", "{}")
        archive.writestr(local, compiled_shape(name=members[local]))
        archive.writestr(cached, compiled_shape(name=members[cached]))
        archive.writestr(authored, xml_shape(members[authored]))
        assert set(vehicle_shape_members(archive, "car")) == {local, cached, authored}
    with zipfile.ZipFile(dependency, "w") as archive:
        archive.writestr(mounted, xml_shape(members[mounted]))
        archive.writestr(stem + ".cdae", compiled_shape(name="cached_panel"))
        archive.writestr(local, compiled_shape(name="shadowed"))
    assert [entry.vehicle_id for entry in vehicle_catalog_entries_in_zip(mod)] == ["car"]
    scanned = assets.scan_vehicle_archive(mod, tmp_path / "assets", [dependency])
    assert set(scanned.dae_members) == set(members)
    assert scanned.member_source_zips[local] == mod
    objects = {}
    for member, node in members.items():
        source_zip = scanned.member_source_zips[member]
        objects[node] = core.list_dae_objects_for_file(source_zip, member)[node]
        assert (objects[node].dae_source_zip, objects[node].dae_path) == (source_zip, member)
    context = SimpleNamespace(vehicle_path="vehicles/car", objects=objects, source_zip=mod, _display_texture_flip_scope={})
    extracted = {name: assets.extract_archive_member(scanned, name) for name in members}
    preview = {name: core.extract_preview_dae(scanned.member_source_zips[name], name, tmp_path / "preview")
               for name in members}
    for paths in (extracted, preview):
        assert len(set(paths.values())) == len(members)
        for member, path in paths.items():
            assert path.suffix == ".dae"
            assert ET.parse(path).find(f'.//{{*}}node[@name="{members[member]}"]') is not None
    for parent in ("vehicles/car", "vehicles/common"):
        paths = {core.generated_dae_output_path(tmp_path, tmp_path, context, name.replace("vehicles/car", parent))
                 for name in members}
        assert len(paths) == len(members) and all(path.suffix == ".dae" for path in paths)
    corrected = {core.build_pipeline._texture_correction_output_stem(mod, name) for name in members}
    assert len(corrected) == len(members)
    output_root = tmp_path / "export"
    vehicle = output_root / context.vehicle_path
    outputs = core.generate_daes(context, output_root, vehicle, dict.fromkeys(objects, core.MODE_MIRROR),
                                 {}, {core.HAND_RHD}, {}, set(), set(), set(), [])
    assert len(set(outputs)) == len(members)
    for member, node in members.items():
        target = core.generated_dae_output_path(output_root, vehicle, context, member)
        mirror = core.generated_mesh_name(node, core.HAND_RHD)
        assert ET.parse(target).find(f'.//{{*}}node[@name="{mirror}"]') is not None


def test_variant_labels_share_one_archive_and_preserve_missing_info_fallback(tmp_path, monkeypatch):
    from beamxp.hand_drive_parts import vehicle_context

    path = tmp_path / "variants.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("vehicles/car/body.dts", compiled_shape())
        for name in ("base", "missing", "other", "malformed"):
            archive.writestr(f"vehicles/car/{name}.pc", "{}")
        archive.writestr("vehicles/car/info_base.json", '{"Configuration": "Base model"}')
        archive.writestr("vehicles/car/base.json", '{"Name": "Unused alternative"}')
        archive.writestr("vehicles/car/other.json", '{"Name": "Alternative name"}')
        archive.writestr("vehicles/car/info_malformed.json", "{")

    monkeypatch.setattr(shape_source, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(vehicle_context, "load_resolver_inputs", lambda *_a, **_kw: ({}, {}, {}))
    monkeypatch.setattr(vehicle_context, "representative_mesh_positions", lambda *_a, **_kw: ({}, set()))
    monkeypatch.setattr(vehicle_context, "save_vehicle_context_cache", lambda context: None)
    load_labels = Mock(wraps=vehicle_context.display_name_for)
    monkeypatch.setattr(vehicle_context, "display_name_for", load_labels)

    stages = []
    context = core.load_vehicle_context(path, "CAR", use_cache=False, on_progress=stages.append)
    assert any("mesh 1 of 1" in stage and "body.dts" in stage for stage in stages)
    assert {name: variant.display_name for name, variant in context.variants.items()} == {
        "base": "Base model", "missing": "missing", "other": "Alternative name", "malformed": "malformed",
    }
    assert context.variants["missing"].info_path is None
    assert len({call.kwargs["archive"] for call in load_labels.call_args_list}) == 1
