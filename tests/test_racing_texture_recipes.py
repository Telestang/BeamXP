import hashlib
import os
import zipfile
import zlib
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from beamxp.core.archive_extraction import extract_member
from beamxp.core.racing_texture_sources import DIRECTORY, stock_name
from beamxp.corrected_preview import archive_identity
from mesh_segmentation_transform import racing_texture_recipes as r
from mesh_segmentation_transform.racing_texture_export import (
    cookbooks,
    mirror_whole,
    partition,
    protect_faces,
)


def _pin_inputs(root, name, monkeypatch):
    for dependency in r.recipe_inputs(name):
        path = root / dependency
        path.write_bytes(dependency.encode())
        monkeypatch.setitem(r.STOCK_SHA256, dependency, hashlib.sha256(path.read_bytes()).hexdigest())


def test_exact_bytes_and_mask_sources_control_routing(tmp_path, monkeypatch):
    name = r.INTERIOR + r.COLOUR
    _pin_inputs(tmp_path, name, monkeypatch)
    member = DIRECTORY + name.upper()
    entries = [(object(), SimpleNamespace(dae_material="shared material"))]
    bindings = {member: entries}
    def book():
        return r.RacingRecipes(lambda k: tmp_path / Path(k).name, lambda _: None)

    assert partition(bindings, lambda _: book()) == ({}, bindings)
    assert stock_name("vehicles/mod/" + name) == name
    assert not book().matches("unknown.dds")
    # 2026-11-24: Carbon lettering takes its mask from the Alcantara metallic map.
    helper = tmp_path / r.INTERIOR_REFS[1]
    helper.write_bytes(b"x" * helper.stat().st_size)
    assert partition(bindings, lambda _: book()) == (bindings, {})
    with pytest.raises(ValueError, match="inputs do not match"):
        book().render(name)
    helper.unlink()
    assert partition(bindings, lambda _: book()) == (bindings, {})


def test_unreviewed_skin_keeps_its_geometry_on_ordinary_path(tmp_path, monkeypatch):
    name = r.INTERIOR + r.COLOUR
    _pin_inputs(tmp_path, name, monkeypatch)
    shared = SimpleNamespace(dae_material="dashboard")
    ordinary, reviewed = partition(
        {DIRECTORY + name: [(1, shared), (2, SimpleNamespace(dae_material="buttons"))],
         "vehicles/mod/skin.dds": [(1, shared)]},
        lambda _: r.RacingRecipes(lambda k: tmp_path / Path(k).name, lambda _: None))
    assert set(ordinary) == {DIRECTORY + name, "vehicles/mod/skin.dds"}
    assert [p for p, _ in reviewed[DIRECTORY + name]] == [2]


def test_relocated_copy_checks_the_materials_actual_dds(tmp_path, monkeypatch):
    name = r.INTERIOR + r.COLOUR
    _pin_inputs(tmp_path, name, monkeypatch)
    member = "vehicles/mod/" + name
    override = tmp_path/"override.dds"
    paths = {DIRECTORY+n: tmp_path/n for n in r.recipe_inputs(name)}
    paths[member] = override
    path = tmp_path/"fixture.zip"
    with zipfile.ZipFile(path, "w"):
        pass
    archive = SimpleNamespace(member_by_lower={key: key for key in paths}, path=path, member_source_zips={})
    bindings = {member: [(1, SimpleNamespace(dae_material="mod buttons"))]}
    for contents, matches in (((tmp_path/name).read_bytes(), True), (b"modified", False)):
        override.write_bytes(contents)
        books = cookbooks(archive, lambda a, k: paths[k], lambda _: None)
        ordinary, reviewed = partition(bindings, books)
        assert bool(reviewed) is matches
        assert bool(ordinary) is not matches


def test_reflection_keeps_alpha_and_moves_only_selected_texels(tmp_path, monkeypatch):
    name = r.GAUGE_REF
    _pin_inputs(tmp_path, name, monkeypatch)
    source = np.arange(4*5*4, dtype=np.uint8).reshape(4, 5, 4)
    Image.fromarray(source).save(tmp_path/name, format="PNG")
    monkeypatch.setitem(r.STOCK_SHA256, name, hashlib.sha256((tmp_path/name).read_bytes()).hexdigest())
    book = r.RacingRecipes(lambda k: tmp_path / Path(k).name, lambda _: None)
    mask = np.array([[True, False, True], [False, True, False]])
    book.templates[True] = (r.Reflection("mark", (1, 0, 4, 2), 1, mask, (r.COLOUR,)),)
    pixels, changed = book.render(name)
    expected = source.copy()
    expected[0, [1, 3]] = source[0, [3, 1]]
    np.testing.assert_array_equal(pixels, expected)
    np.testing.assert_array_equal(changed, (expected != source).any(axis=2))
    assert not book.regions(r.GAUGES + "_nm.normal.dds")
    (tmp_path/name).write_bytes(b"updated after preflight")
    with pytest.raises(ValueError, match="changed during preparation"):
        book.render(name)


def test_crc_collision_cannot_reuse_racing_preview_or_extracted_dds(tmp_path):
    member = DIRECTORY + r.GAUGE_REF
    archive, workspace = tmp_path/"common.zip", tmp_path/"source"
    target = workspace/member
    previous = None
    timestamp = 1_700_000_000_000_000_000
    assert zlib.crc32(b"plumless") == zlib.crc32(b"buckeroo")
    for payload in (b"plumless", b"buckeroo"):
        with zipfile.ZipFile(archive, "w") as source:
            source.writestr(member, payload)
        os.utime(archive, ns=(timestamp, timestamp))
        key = archive_identity(archive)
        assert key != previous
        assert extract_member(archive, member, target, workspace).read_bytes() == payload
        previous = key


def test_mixed_mesh_keeps_surgery_only_on_unrelated_faces():
    from test_texture_preview_export import _screens_fixture

    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    loaded, fixture = _screens_fixture()
    whole = mirror_whole(loaded, fixture.part, rhd.DEFAULT_RHD_CONFIG)
    assert whole.remaining_faces == (0, 1) and not whole.candidates
    candidates = [SimpleNamespace(faces=faces) for faces in [(0,), (0, 1), (1,)]]
    sweeps = {fixture.part.key: replace(whole, candidates=candidates)}
    protect_faces(loaded, sweeps, {fixture.part.key: {"ardente_gauges_screen-material"}})
    assert sweeps[fixture.part.key].candidates == [candidates[-1]]
