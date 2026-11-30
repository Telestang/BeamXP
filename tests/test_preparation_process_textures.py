"""2026-11-08: Cold live texture preparation cannot create daemon grandchildren."""

from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from beamxp.preparation_process import ProcessPreparation


def cold_texture_preparation(context, conversion, cancelled, progress):
    from beamxp import hand_drive_core as core
    from beamxp.conversion_preparation import prepare_conversion
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd
    from mesh_segmentation_transform import surgery_glyphs as surgery

    parts = [SimpleNamespace(key=name, node_id=name, node_name=name) for name in ("first", "second")]
    loaded = SimpleNamespace(parts=parts, path=context.project_dir / "source.dae")
    bindings = {part.key: [(part, SimpleNamespace(
        dae_material=part.key, materials_member="materials", material_key=part.key, stage_key="baseColorMap",
    ))] for part in parts}
    inputs = SimpleNamespace(variant_targets={"trim": core.HAND_RHD}, generated_variant_targets={"trim": core.HAND_RHD},
                             texture_correction_source_ids={part.key for part in parts}, shared_atlas_dependency_targets={},
                             force_mirrored_dependency_ids=set(), whole_mesh_mirror_ids=set())
    source = context.project_dir / "source.png"
    Image.new("RGBA", (4, 4)).save(source)
    group_order, configured_workers = [], []

    def jobs(_loaded, entries):
        part, binding = entries[0]
        return [SimpleNamespace(material=binding.dae_material, materials_member="materials",
                                material_key=binding.material_key, part=part, symbols={part.key})]

    def detect(tasks, *_args, **_kwargs):
        group_order.extend(task.member for task in tasks)
        return [(surgery.evidence_key(task.member, task.material, task.material_layer_scope), task.member)
                for task in tasks]

    def export(archive, loaded, _parts, directory, config, *_args, **_kwargs):
        configured_workers.append(config.texture_job_workers)
        if "force_workers" in conversion:
            config = replace(config, texture_job_workers=conversion["force_workers"])
        detection = {"archive": archive, "loaded": loaded, "config": config,
                     "mser_config": None, "relief_mser_config": None}
        with (
            patch.object(rhd, "correction_jobs_for_texture", side_effect=jobs),
            patch.object(rhd, "extract_archive_member", return_value=source),
            patch.object(rhd, "build_domain_masks", side_effect=lambda *_args: object()),
            patch.object(surgery, "cache_for_context", return_value=(None, None)),
            patch.object(surgery, "_detect_group", side_effect=detect),
            patch.object(surgery, "texture_executor", side_effect=(
                (lambda factory, temporary_directory=None, **options: factory(**options)) if conversion.get("bypass_parent_pool")
                else surgery.texture_executor)),
        ):
            # 2026-11-08: Exercise the real uncached multi-group dispatcher,
            # including real ProcessPoolExecutor if serial confinement regresses.
            evidence = surgery.prepare_surgery_glyphs(bindings, detection, directory, {}, lambda _: None,
                                                       progress=_kwargs.get("progress"), qualify_surgery=False)
        return SimpleNamespace(report_path=None, dae_paths=(), textures=list(evidence.values()), seconds=0.)

    with (
        patch("beamxp.build_preparation.prepare_build_inputs", return_value=inputs),
        patch("beamxp.prepared_generation.load_generation", return_value=None),
        patch("beamxp.prepared_generation.prepare_generation", return_value={"key": "generated"}),
        patch("beamxp.steering_columns.references_for_configs", return_value=()),
        patch.object(core, "display_texture_flip_scope", return_value={}),
        patch.object(core, "texture_correction_asset_archives", return_value=[]),
        patch.dict(core.export_texture_correction_artifacts.__globals__, {
            "texture_correction_workspace_root": lambda *_args: context.project_dir / "workspace"}),
        patch("mesh_segmentation_transform.beamxp_transform_sym_mesh_POC.scan_vehicle_archive", return_value=object()),
        patch("mesh_segmentation_transform.beamxp_transform_sym_mesh_POC.extract_archive_member", return_value=source),
        patch("mesh_segmentation_transform.beamxp_transform_sym_mesh_POC.load_dae", return_value=loaded),
        patch.object(rhd, "texture_bindings_for_parts", return_value=bindings),
        patch("mesh_segmentation_transform.prepared_correction.export_prepared_parts", side_effect=export),
    ):
        result = prepare_conversion(context, {**conversion, "fixJbeamStructures": False}, cancelled, progress)
    return {**result, "groups": group_order, "workers": configured_workers}


def texture_context(tmp_path):
    return SimpleNamespace(project_dir=tmp_path, source_zip=Path("unused.zip"), objects={
        name: SimpleNamespace(dae_path="source.dae", dae_source_zip=None) for name in ("first", "second")})


def test_daemon_preparation_completes_two_cold_groups_without_spawning_grandchildren(tmp_path):
    worker = ProcessPreparation(cold_texture_preparation)
    events = []
    try:
        result = worker(texture_context(tmp_path), {"force_workers": 1}, Event(), events.append)
        assert len(result.pop("buildPreparation")["key"]) == 64
        assert result == {"configs": 1, "textureJobs": 1, "textureFailures": 0,
                          "groups": ["first", "second"], "workers": [0]}
        detection = [event for event in events if isinstance(event, dict)
                     and event.get("phase") == "detect_surgery_glyphs"]
        assert [event["current"] for event in detection] == [0, 1, 2, 2]
        assert all(event["total"] == 2 for event in detection)
        assert detection[1]["message"] == "Checked glyphs for 1/2 material groups"
    finally:
        worker.close()


def test_regression_probe_reaches_real_daemon_pool_restriction(tmp_path):
    worker = ProcessPreparation(cold_texture_preparation)
    try:
        with pytest.raises(RuntimeError, match="daemonic processes are not allowed to have children"):
            worker(texture_context(tmp_path), {"force_workers": 2, "bypass_parent_pool": True},
                   Event(), lambda _: None)
    finally:
        worker.close()


def test_standalone_preparation_retains_automatic_worker_selection(tmp_path):
    result = cold_texture_preparation(texture_context(tmp_path), {"force_workers": 1}, Event(), lambda _: None)
    assert result["workers"] == [0]
    assert result["groups"] == ["first", "second"]
