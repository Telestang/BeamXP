from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from beamxp.hand_drive_ui.texture_preparation import TexturePreparationMixin
from beamxp.preview_racing import RacingPreview
from beamxp.preview_surfaces import Surface
from beamxp.texture_preparation import TextureSource
from mesh_segmentation_transform import racing_texture_export as racing
from mesh_segmentation_transform.racing_texture_recipes import GAUGE_REF


def raw_scene():
    source = TextureSource('car.zip', 'car.dae', ('buttons', 'blank', 'mixed'), ('buttons',))
    surfaces = tuple(Surface('car.zip', 'car.dae', node, symbol, material, i, i+1, node)
                     for i, (node, symbol, material) in enumerate([
                         ('buttons', 's', 'atlas'), ('blank', 's', 'atlas'),
                         ('mixed', 's', 'atlas'), ('mixed', 'other', 'custom')]))
    return NS(surfaces=surfaces, alias_to_mesh={}, preview_snapshot='rally', texture_uv_scope={},
              texture_payload={}, texture_sources=(source,), source_material_identity='source',
              source_material_pending=frozenset(['blank', 'buttons', 'mixed']))


@pytest.mark.parametrize('cached', [True, False])
def test_only_wholly_reviewed_meshes_reach_renderer_early(monkeypatch, cached):
    import beamxp.preview_racing as preview

    scene = raw_scene()
    published = []
    session = RacingPreview(scene, (), {}, Mock(), lambda: None, published.append)
    session.cache.contains.return_value = cached
    session.metadata = Mock()
    source, = scene.texture_sources
    buttons, blank, mixed = (NS(key=node, node_name=node, node_id=node+'-id') for node in source.nodes)
    atlas = NS(dae_material='atlas', materials_member='materials.json', material_key='atlas')
    other = NS(dae_material='custom', materials_member='materials.json', material_key='custom')
    member = 'vehicles/car/' + GAUGE_REF
    bindings = {member: [(buttons, atlas), (blank, atlas), (mixed, atlas)], 'custom.dds': [(mixed, other)]}
    book = Mock()
    book.matches.return_value = True
    book.render.return_value = object(), object()
    monkeypatch.setattr(racing, 'cookbooks', lambda *_: lambda _: book)
    monkeypatch.setattr(racing, 'mesh_domains', lambda *_, **kwargs: (
        {'buttons': {'s'}, 'blank': {'s'}}, {('buttons', ('s',), True): True, ('blank', ('s',), True): False}))
    monkeypatch.setattr(racing, 'output_bindings', lambda *args: {member: [(buttons, atlas)]})
    originals = [{'nodes': (p.key, p.node_id), 'material': 'atlas', 'source_zip': 'car.zip', 'dae_member': 'car.dae',
                  'key': 'stock', 'recipe': {'maps': {'ref': {'member': member}}}} for p in (buttons, blank, mixed)]
    def compose(materials, bundles, cache):
        assert [m['nodes'][0] for m in materials] == ['buttons', 'blank']
        assert bundles[0]['maps'][0]['parts'] == ('buttons',)
        return [{**materials[0], 'key': 'corrected', 'uncorrected_key': 'stock'}]
    monkeypatch.setattr(preview, 'corrected_materials', compose)
    _, done = session.prepare(None, None, bindings, source, originals=originals)
    assert done == {'buttons', 'blank'}
    assert published[0]['racing_meshes'] == {'buttons', 'blank'}
    assert [m['key'] for m in published[0]['render_materials']] == ['corrected', 'stock', 'stock']
    assert book.render.call_count == (0 if cached else 1)
    book.matches.return_value = False
    assert session.prepare(None, None, bindings, source, originals=originals) == ((), set())
    assert len(published) == 1


def active_view():
    app = TexturePreparationMixin()
    scene = raw_scene()
    app.context = object()
    app.worker_running = False
    app.viewer = Mock(scene=scene)
    app._preview_update_key = id(app.context), 'rally'
    key = id(app.context), scene.texture_sources, id(scene), 2
    app._texture_preparation_key = key
    originals = ({'key': 'stock'}, {'key': 'body'})
    correction = {'key': 'fixed', 'uncorrected_key': 'stock'}
    early = {'racing_meshes': {'buttons', 'blank'}, 'pending': True, 'snapshot': 'rally',
             'texture_sources': scene.texture_sources, 'source_material_identity': 'source',
             'render_materials': (correction, originals[0])}
    return app, key, early, originals


def test_panel_stays_bound_across_source_and_layout_handoffs():
    app, key, early, originals = active_view()
    older = (*key[:2], 1, 1)
    app._handle_texture_preparation_done((older, early, None))
    app.viewer.set_texture_materials.assert_called_with(early['render_materials'], pending=True)
    assert app._preview_pending_meshes == {'mixed'}
    source_result = {'source_material_identity': 'source', 'render_materials': originals,
                     'source_material_pending': {'buttons', 'mixed'}}
    app._handle_texture_preparation_done((key, source_result, None))
    app.viewer.set_texture_materials.assert_called_with((early['render_materials'][0], *originals), pending=True)
    assert app._preview_pending_meshes == {'mixed'}
    layout = raw_scene()
    app._show_texture_transition(layout)
    assert layout.pending_texture_meshes == {'mixed'}
    assert app._preview_source_materials == ('source', originals)
    assert getattr(app, 'texture_preparation_result', None) is None


def test_selective_edit_retains_unrelated_resident_materials():
    app, key, early, originals = active_view()
    app.viewer.scene.pending_texture_meshes = {'buttons'}
    app.viewer._texture_materials = originals
    app._handle_texture_preparation_done((key, early, None))
    assert app._preview_pending_meshes == set()
    app.viewer.set_texture_materials.assert_called_once_with((*early['render_materials'], *originals), pending=True)


@pytest.mark.parametrize('stale', ['config', 'correction_selection', 'source', 'completed', 'foreground', 'corrected_geometry'])
def test_late_racing_materials_cannot_replace_current_view(stale):
    app, key, early, _ = active_view()
    scene = app.viewer.scene
    if stale == 'config':
        app._preview_update_key = id(app.context), 'other'
    elif stale == 'correction_selection':
        scene.texture_sources = ()
    elif stale == 'source':
        scene.source_material_identity = 'other'
    elif stale == 'completed':
        app.texture_preparation_result = {'pending': False}
    elif stale == 'foreground':
        app.worker_running = True
    else:
        del scene.source_material_pending
    app._handle_texture_preparation_done((key, early, None))
    app.viewer.set_texture_materials.assert_not_called()
