"""2026-11-22: Private app fonts remain available without entering mod exports."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from beamxp.plates import bundled_fonts, generator
from beamxp.plates.editor import PlateEditorDialog


def install_fixture(tmp_path, monkeypatch):
    font = tmp_path / 'application' / bundled_fonts.FONT_DESTINATION / bundled_fonts.UK_FONT_FILE
    font.parent.mkdir(parents=True)
    font.write_bytes(b'fixture')
    monkeypatch.setattr(bundled_fonts, 'UK_FONT_PATH', font)
    monkeypatch.setattr(bundled_fonts, 'UK_FONT_SHA256', hashlib.sha256(b'fixture').hexdigest())
    monkeypatch.setenv('BEAMXP_DATA_DIR', str(tmp_path / 'data'))
    return font


def test_bundled_font_resolves_by_library_name_on_fresh_install(tmp_path, monkeypatch):
    assert bundled_fonts.UK_FONT_PATH == Path(bundled_fonts.__file__).with_name('fonts') / bundled_fonts.UK_FONT_FILE
    font = install_fixture(tmp_path, monkeypatch)
    cfg = {'source': 'library', 'name': font.name, 'path': 'old/machine/font/path'}
    assert generator.user_font_files() == [font]
    assert generator.resolve_font_path(cfg) == font
    assert bundled_fonts.bundled_font_datas() == [(str(font), bundled_fonts.FONT_DESTINATION)]
    assert not (generator.user_fonts_dir() / font.name).exists()


def test_existing_user_font_takes_precedence_without_being_overwritten(tmp_path, monkeypatch):
    packaged = install_fixture(tmp_path, monkeypatch)
    user = generator.ensure_user_fonts_dir() / packaged.name
    user.write_bytes(b'user supplied font')
    assert generator.user_font_files() == [user]
    assert generator.resolve_font_path({'source': 'library', 'name': user.name}) == user
    assert user.read_bytes() == b'user supplied font'


def test_public_checkout_renders_existing_design_and_restores_user_font(tmp_path, monkeypatch):
    font = install_fixture(tmp_path, monkeypatch)
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
    old_font = tmp_path / 'BeamXP/private_fonts' / font.name
    old_font.parent.mkdir(parents=True)
    font.rename(old_font)
    monkeypatch.setenv('BEAMXP_PRIVATE_FONTS_DIR', str(old_font.parent))
    assert bundled_fonts.bundled_font_datas() == []
    assert generator.user_font_files() == []
    cfg = generator.default_plate_config()
    binding = {'source': 'library', 'name': font.name, 'path': str(old_font)}
    cfg['font'] = binding.copy()
    default = generator.resolve_font_path({'source': 'default'})
    assert generator.resolve_font_path(binding) == default
    assert not generator.validate_plate_config(cfg)
    assert generator.render_plate_preview(cfg, 'UK26 ABC').getbbox()
    assert cfg['font'] == binding
    user = generator.ensure_user_fonts_dir() / font.name
    user.write_bytes(default.read_bytes())
    assert generator.resolve_font_path(binding) == user


def test_user_library_and_custom_fonts_work_alongside_included_font(tmp_path, monkeypatch):
    bundled = install_fixture(tmp_path, monkeypatch)
    imported = generator.ensure_user_fonts_dir() / 'Personal.otf'
    imported.touch()
    external = tmp_path / 'Outside.ttf'
    external.touch()
    assert set(generator.user_font_files()) == {bundled, imported}
    assert generator.resolve_font_path({'source': 'library', 'name': imported.name}) == imported
    assert generator.resolve_font_path({'source': 'custom', 'path': str(external)}) == external


def test_packaging_rejects_unreviewed_app_asset(tmp_path, monkeypatch):
    font = install_fixture(tmp_path, monkeypatch)
    font.write_bytes(b'different font')
    assert bundled_fonts.bundled_font_files() == []
    with pytest.raises(ValueError, match='approved font'):
        bundled_fonts.bundled_font_datas()


def test_editor_identifies_included_font_and_retains_saved_selection(tmp_path, monkeypatch):
    font = install_fixture(tmp_path, monkeypatch)
    app = SimpleNamespace()
    PlateEditorDialog._refresh_font_library_paths(app)
    assert app.font_library_paths == {'UK Number Plate (included)': font}
    assert PlateEditorDialog._font_source_label(app, {'source': 'library', 'name': font.name}) == 'UK Number Plate (included)'


def test_editor_shows_fallback_without_overwriting_selection(tmp_path, monkeypatch):
    font = install_fixture(tmp_path, monkeypatch)
    app = object.__new__(PlateEditorDialog)
    saved = {'source': 'library', 'name': font.name, 'path': 'old/install/font.ttf'}
    app.cfg = {'font': saved.copy()}
    app.font_combo, app.font_source_var, app.font_path_var = Mock(), Mock(), Mock()
    font.unlink()
    app._refresh_font_combo()
    app.font_path_var.set.assert_called_with('UK Number Plate unavailable. Using the default system font.')
    assert app.cfg['font'] == saved and not app.font_library_paths
    font.write_bytes(b'fixture')
    app._refresh_font_combo()
    app.font_source_var.set.assert_called_with('UK Number Plate (included)')
    app.font_path_var.set.assert_called_with(str(font))


def test_unknown_or_traversing_font_name_cannot_escape_library(tmp_path, monkeypatch):
    install_fixture(tmp_path, monkeypatch)
    for name in ('../UKNumberPlate.ttf', 'absent.ttf'):
        with pytest.raises(generator.PlateError):
            generator.resolve_font_path({'source': 'library', 'name': name})
