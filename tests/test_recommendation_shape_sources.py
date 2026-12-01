"""2026-12-01: Check recommendation evidence against recovered, editable COLLADA."""
import io
from concurrent.futures import CancelledError
from dataclasses import replace
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pytest

from beamxp.core import cached_collada, cached_dts, shape_source
from beamxp.hand_drive_ui import recommendation_archives as archives
from beamxp.hand_drive_ui import recommendation_geometry as geometry
from tests.cabin_fixtures import mesh_context
from tests.test_cached_dts import static_dts
from tests.test_shape_recovery import compiled_shape


def source_context(tmp_path, filename, member, mesh_names):
    context = mesh_context({mesh: (2, 3, 4) for mesh in mesh_names})
    context.source_zip = tmp_path / filename
    context.objects = {mesh: replace(obj, dae_path=member) for mesh, obj in context.objects.items()}
    return context


@pytest.mark.parametrize(("member", "mesh", "data", "codec"), [
    ("car.cached.dts", "display", static_dts, cached_dts),
    ("car.cdae", "dashboard", compiled_shape, cached_collada),
    ("car.dae", "dashboard", compiled_shape, cached_collada),
])
def test_active_shape_and_appearance_agree_with_editable_dae(tmp_path, monkeypatch, member, mesh, data, codec):
    monkeypatch.setattr(shape_source, "CACHE_DIR", tmp_path / "recovered")
    compiled = data()
    reference = source_context(tmp_path, "authored.zip", "shape.dae", [mesh])
    output = io.BytesIO()
    codec.write_collada(compiled, output)
    with ZipFile(reference.source_zip, "w") as archive:
        archive.writestr("shape.dae", output.getvalue())
    expected = geometry.geometry_for_ids(reference, [mesh], appearance=True)[mesh]
    assert len(expected["triangles"]) == 1
    ctx = source_context(tmp_path, "source.zip", member, [mesh])
    with ZipFile(ctx.source_zip, "w") as archive:
        if member.endswith(".dae"):
            archive.writestr(member, "<malformed &")
            archive.writestr("car.cdae", compiled)
        else:
            archive.writestr(member, compiled)
    actual = geometry.geometry_for_ids(ctx, [mesh])[mesh]
    triangles = actual["triangles"]
    assert geometry.geometry_for_ids(ctx, [mesh], appearance=True)[mesh] is actual
    assert actual["triangles"] is triangles
    for field in ("points", "triangles"):
        np.testing.assert_array_equal(actual[field], expected[field])
    (xyz, uv, material), = actual["appearance"]
    (ref_xyz, ref_uv, ref_material), = expected["appearance"]
    np.testing.assert_array_equal(xyz, ref_xyz)
    np.testing.assert_array_equal(uv, ref_uv)
    assert material == ref_material


def test_stable_misses_and_placed_evidence_expire_when_source_or_fit_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(shape_source, "CACHE_DIR", tmp_path / "recovered")
    ctx = source_context(tmp_path, "source.zip", "part.cdae", ["old", "replacement"])
    def write(name):
        with ZipFile(ctx.source_zip, "w") as archive:
            archive.writestr("part.cdae", compiled_shape(name=name))
    write("old")
    decode = Mock(wraps=geometry._placed_item)
    monkeypatch.setattr(geometry, "_placed_item", decode)
    evidence = geometry.geometry_for_ids(ctx, ctx.objects)
    assert set(evidence) == {"old"}
    assert decode.call_count == 2
    ctx._recommendation_dae_inputs.clear()
    assert geometry.geometry_for_ids(ctx, ["replacement"], appearance=True) == {}
    assert decode.call_count == 2
    write("replacement")
    evidence = geometry.geometry_for_ids(ctx, ctx.objects)
    assert set(evidence) == {"replacement"}
    assert decode.call_count == 4
    original = evidence["replacement"]["points"].copy()
    ctx.preview_by_id["replacement"]["center"] = (-2, 3, 4)
    placed = geometry.geometry_for_ids(ctx, ["replacement"])["replacement"]["points"]
    np.testing.assert_array_equal(placed, original + [-4, 0, 0])


def test_cancelled_shape_read_retries(tmp_path, monkeypatch):
    ctx = source_context(tmp_path, "source.zip", "mesh.dts", ["display"])
    with ZipFile(ctx.source_zip, "w") as archive:
        archive.writestr("mesh.dts", static_dts())
    monkeypatch.setattr(shape_source, "CACHE_DIR", tmp_path / "recovered")
    with monkeypatch.context() as active:
        active.setattr(shape_source, "_copy", Mock(side_effect=CancelledError))
        with pytest.raises(CancelledError):
            geometry.geometry_for_ids(ctx, ["display"])
    assert set(geometry.geometry_for_ids(ctx, ["display"])) == {"display"}


@pytest.mark.parametrize(("error", "retry"), [
    (PermissionError("archive busy"), True),
    (shape_source.ShapeImporterUnavailable("importer unavailable"), True),
    (ValueError("unsupported shape"), False),
])
def test_only_transient_shape_read_failure_prevents_reuse(tmp_path, monkeypatch, error, retry):
    ctx = source_context(tmp_path, "source.zip", "mesh.dts", ["display"])
    with ZipFile(ctx.source_zip, "w") as archive:
        archive.writestr("mesh.dts", static_dts())
    monkeypatch.setattr(shape_source, "CACHE_DIR", tmp_path / "recovered")
    with monkeypatch.context() as patch:
        patch.setattr(shape_source, "parse_member", Mock(side_effect=error))
        with archives.track_shape_reads() as failures:
            assert geometry.geometry_for_ids(ctx, ["display"]) == {}
    assert bool(failures) is retry
    assert bool(geometry.geometry_for_ids(ctx, ["display"])) is retry
