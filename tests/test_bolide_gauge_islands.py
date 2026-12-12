import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from beamxp import hand_drive_core as core
from beamxp import jbeam_preview
from beamxp.island_transforms import reset_island_transforms
from beamxp.jbeam_structures import SHARED_BINDING_REASON
from beamxp.mesh_islands import island_source, mesh_name
from beamxp.mesh_preview import build_scene


def gauge_scene(payload, names):
    rows = [row for row in payload["instances"] if row["mesh"] in names]
    files = sorted({row["dae"] for row in rows})
    return build_scene({
        "dae_files": [payload["dae_files"][i] for i in files],
        "instances": [dict(row, dae=files.index(row["dae"])) for row in rows],
    })


def vertices(scene, name, layout):
    return np.concatenate([getattr(scene, layout)[start:end] for _, _, start, end in scene.groups[name]])


def assert_same_surface_points(actual, expected):
    assert len(actual) == len(expected)
    for source, target in ((actual, expected), (expected, actual)):
        np.testing.assert_allclose(cKDTree(source).query(target)[0], 0, atol=2e-6)


@pytest.mark.skipif(not (os.getenv("BEAMXP_TEST_BOLIDE_ARCHIVE") and os.getenv("BEAMXP_SCRATCH_DIR")),
                    reason="requires the stock Bolide and scripts/run_in_scratch.py")
@pytest.mark.parametrize("fix_structures", [False, True])
def test_split_gauges_in_preview_and_packaged_conversion(fix_structures):
    ctx = core.load_vehicle_context(Path(os.environ["BEAMXP_TEST_BOLIDE_ARCHIVE"]), "bolide")
    scratch = Path(os.environ["BEAMXP_SCRATCH_DIR"])
    ctx.project_dir = Path(tempfile.mkdtemp(prefix="bi", dir=scratch))
    preview_dir = ctx.project_dir / "preview"
    preview_dir.mkdir()
    recipe = core.base_conversion_config(ctx)
    model, mesh = "350", "bolide_gauges"
    for name, variant in recipe["variants"].items():
        core.set_variant_build_mode(variant, core.BUILD_CONVERTED if name == model else core.BUILD_OFF)
    recipe["variants"][model]["sourceHandOverride"] = core.HAND_LHD
    recipe["fixJbeamStructures"] = fix_structures
    recipe["delta"].update(manual=True, magnitude=.756)

    def preview(names, *, first_paint=False):
        payload = core.full_vehicle_preview_payload(ctx, recipe, model, preview_dir,
                                                    provisional={} if first_paint else None,
                                                    include_steering_columns=False)
        return gauge_scene(payload, names)

    original = preview({mesh}, first_paint=True)
    islands = island_source(ctx, mesh)[2]
    assert len(islands) == 6
    cluster = {island.key for island in islands if island.center[0] > .2}
    assert len(cluster) == 4
    names = [mesh_name(mesh, island.key) for island in islands]
    settings = recipe["parts"][mesh]
    settings.update(mode=core.MODE_MIRROR, translateOffset=.12, translateOffsetY=.03, translateOffsetZ=-.02)
    whole = preview({mesh}, first_paint=True)
    settings.update(reset_island_transforms(settings), mode=core.MODE_EDIT_ISLANDS)
    split = preview(names, first_paint=True)
    assert_same_surface_points(np.concatenate([vertices(split, name, "verts_converted") for name in names]),
                               vertices(whole, mesh, "verts_converted"))

    settings.update(mode=core.MODE_TRANSLATE, translateOffset=None, translateOffsetY=None, translateOffsetZ=None)
    settings.update(reset_island_transforms(settings), mode=core.MODE_EDIT_ISLANDS)
    settings["islands"].update({island.key: {"mode": core.MODE_SKIP} for island in islands if island.key not in cluster})
    converted = preview(names)
    points = [vertices(converted, name, "verts_stock") for name in names]
    assert_same_surface_points(np.concatenate(points), vertices(original, mesh, "verts_stock"))
    expected = {}
    for island, name, stock in zip(islands, names, points, strict=True):
        expected[name] = stock + [-.756 if island.key in cluster else 0, 0, 0]
        np.testing.assert_allclose(vertices(converted, name, "verts_converted"), expected[name], atol=2e-6)

    result = core.build_batch(ctx, recipe, write_zip=True, save_project_config=False)
    if fix_structures:
        structure = jbeam_preview.prepare(core, ctx, recipe, model)
        assert structure.source == structure.accepted
        assert all(structure.bindings[name] == structure.bindings[names[0]] for name in names)
        assert structure.bindings[names[0]]
        assert structure.inspected_meshes & set(names) == {mesh_name(mesh, key) for key in cluster}
        path, = result.unpacked_dir.rglob("structure_fixes.report.json")
        report = json.loads(path.read_text(encoding="utf-8"))["configs"][model]
        assert not report.get("graphErrors")
        assert report["movedNodes"] == []
        inboard = min((i for i in islands if i.key in cluster), key=lambda i: i.center[0])
        for island, name in zip(islands, names, strict=True):
            decisions = [d for d in report["candidates"] if name in d["meshes"]]
            if island == inboard:
                decision, = decisions
                assert decision["status"] == "existing"
                assert set(decision["sourceGroups"]) == set(decision["targetGroups"]) == {"bolide_dash", "bolide_chassis"}
            else:
                outcomes = {(d["status"], d["reason"]) for d in decisions}
                assert outcomes == ({("visual-only", SHARED_BINDING_REASON)} if island.key in cluster else set())
    config, = result.generated_configs
    mounted = ctx.project_dir / "mount"
    with zipfile.ZipFile(result.package_zip) as archive:
        assert archive.testzip() is None
        assert all((mounted / p).resolve().is_relative_to(mounted) for p in archive.namelist())
        archive.extractall(mounted)
    payload = core.output_vehicle_preview_payload(ctx, recipe, config, mounted, list(mounted.rglob("*.dae")), preview_dir)
    exported = {row["mesh"] for row in payload["instances"]}
    assert mesh not in exported
    built_names = [next(name for name in exported if name.startswith(child)) for child in names]
    scene = gauge_scene(payload, built_names)
    assert len(scene.triangles) == len(converted.triangles) == len(original.triangles) == 200
    for child, built in zip(names, built_names, strict=True):
        assert_same_surface_points(vertices(scene, built, "verts_converted"), expected[child])
