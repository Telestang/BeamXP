from pathlib import Path
from types import SimpleNamespace

from mesh_segmentation_transform import mirror_texture_for_rhd as rhd


def test_scalar_atlas_dependency_gets_its_own_colour_without_overwriting_corrections(monkeypatch):
    bindings = [SimpleNamespace(dae_material='mirror-material', material_key='mirror', texture_member='mirror.dds'),
                SimpleNamespace(dae_material='panel-material', material_key='panel', texture_member='panel.dds')]
    monkeypatch.setattr(rhd, 'archive_texture_bindings_for_part', lambda *_: bindings)
    extracted = []
    def extract(_, member):
        extracted.append(member)
        return Path(member)
    monkeypatch.setattr(rhd, 'extract_archive_member', extract)
    corrected = {'panel-material': Path('corrected.png'), 'panel': Path('corrected.png')}
    result = rhd._part_preview_base_colours(None, None, None, corrected)
    assert result == {**corrected, 'mirror-material': Path('mirror.dds'), 'mirror': Path('mirror.dds')}
    assert extracted == ['mirror.dds']
    assert len(corrected) == 2


def test_an_original_material_alias_cannot_shadow_its_corrected_alias(monkeypatch):
    binding = SimpleNamespace(dae_material='Panel-material', material_key='other_key', texture_member='original.dds')
    monkeypatch.setattr(rhd, 'archive_texture_bindings_for_part', lambda *_: [binding])
    def forbidden(*_):
        raise AssertionError('Already corrected colour was extracted again')
    monkeypatch.setattr(rhd, 'extract_archive_member', forbidden)
    result = rhd._part_preview_base_colours(None, None, None, {'panel': Path('corrected.png')})
    assert set(result.values()) == {Path('corrected.png')}
