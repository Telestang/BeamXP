"""2026-11-01: Cache identity preserves edits but ignores global XML prefixes."""

import copy
import hashlib
import xml.etree.ElementTree as ET

import pytest

from beamxp.core.xml_cache import COLLADA_NAMESPACE, xml_cache_digest


def document():
    return ET.fromstring(f'''<COLLADA xmlns="{COLLADA_NAMESPACE}" version="1.4.1">
      <geometry id="café"><float_array>0 1.23456789012345 2</float_array></geometry>
      <instance_material symbol="lamp" target="#lamp-off" />
    </COLLADA>''')


def test_standard_collada_retains_app_cache_bytes_without_using_registry(monkeypatch):
    monkeypatch.setattr(ET, '_namespace_map', dict(ET._namespace_map))
    ET.register_namespace('', COLLADA_NAMESPACE)
    root = document()
    original = ET.tostring(root)
    expected = hashlib.sha256(original).hexdigest()
    ET.register_namespace('alternate', COLLADA_NAMESPACE)
    before = ET.tostring(root)
    registry = dict(ET._namespace_map)
    assert xml_cache_digest(root) == expected
    assert ET.tostring(root) == before
    assert ET._namespace_map == registry

    class ForbiddenRegistry(dict):
        def get(self, *args):
            raise AssertionError('Cache hash consulted global namespace registry')

    monkeypatch.setattr(ET, '_namespace_map', ForbiddenRegistry())
    assert xml_cache_digest(root) == expected


def test_unqualified_tree_retains_previous_key():
    root = ET.fromstring('<COLLADA version="1.4.1"><geometry id="one" /></COLLADA>')
    assert xml_cache_digest(root) == hashlib.sha256(ET.tostring(root)).hexdigest()


@pytest.mark.parametrize('edit', ['position', 'binding', 'namespace', 'attribute_namespace',
                                 'tail', 'hierarchy', 'surrounding_geometry'])
def test_real_tree_edits_invalidate(edit):
    root = document()
    expected = xml_cache_digest(root)
    changed = copy.deepcopy(root)
    if edit == 'position':
        changed[0][0].text = '0 1.23456789012346 2'
    elif edit == 'binding':
        changed[1].set('target', '#lamp-on')
    elif edit == 'namespace':
        changed[0].tag = 'geometry'
    elif edit == 'attribute_namespace':
        changed[0].set('{urn:extension}id', changed[0].attrib.pop('id'))
    elif edit == 'tail':
        changed[0].tail = 'changed'
    elif edit == 'hierarchy':
        child = changed[0][0]
        changed[0].remove(child)
        changed.append(child)
    else:
        ET.SubElement(changed, f'{{{COLLADA_NAMESPACE}}}geometry', id='surroundings')
    assert xml_cache_digest(changed) != expected


def test_mixed_namespaces_comments_and_qnames_ignore_prefixes(monkeypatch):
    monkeypatch.setattr(ET, '_namespace_map', dict(ET._namespace_map))
    root = document()
    extension = ET.SubElement(root, '{urn:extension}data', {'{urn:extension}type': ET.QName('urn:type', 'surface')})
    extension.append(ET.Comment('evidence'))
    extension.append(ET.ProcessingInstruction('test', 'value'))
    ET.SubElement(extension, 'unqualified')
    expected = xml_cache_digest(root)
    ET.register_namespace('custom', COLLADA_NAMESPACE)
    ET.register_namespace('ext', 'urn:extension')
    ET.register_namespace('t', 'urn:type')
    assert xml_cache_digest(root) == expected
    extension.set('{urn:extension}type', '{urn:type}surface')
    assert xml_cache_digest(root) != expected
    extension.set('{urn:extension}type', ET.QName('urn:other', 'surface'))
    assert xml_cache_digest(root) != expected


def test_xmlns_attribute_does_not_hide_an_expanded_name_change():
    root = ET.Element('COLLADA', xmlns=COLLADA_NAMESPACE)
    qualified = ET.Element(f'{{{COLLADA_NAMESPACE}}}COLLADA')
    assert xml_cache_digest(root) != xml_cache_digest(qualified)


def test_evidence_recipe_retains_legacy_app_identity_across_import_orders(monkeypatch):
    from types import SimpleNamespace

    from mesh_segmentation_transform import glyph_evidence_cache as caching
    from mesh_segmentation_transform import mirror_texture_for_rhd as rhd

    monkeypatch.setattr(ET, '_namespace_map', dict(ET._namespace_map))
    ET.register_namespace('', COLLADA_NAMESPACE)
    loaded = SimpleNamespace(tree=ET.ElementTree(document()), unit_scale=1.)
    context = {'loaded': loaded, 'config': rhd.DEFAULT_RHD_CONFIG,
               'mser_config': rhd.DEFAULT_CONFIG, 'relief_mser_config': rhd.DEFAULT_RELIEF_DETECTION_CONFIG}
    with monkeypatch.context() as legacy:
        legacy.setattr(caching, 'xml_cache_digest', lambda root: hashlib.sha256(ET.tostring(root)).hexdigest())
        before = caching.EvidenceRecipe(context).base
    ET.register_namespace('after', COLLADA_NAMESPACE)
    assert caching.EvidenceRecipe(context).base == before
    loaded.tree.getroot()[0][0].text = '0 2 3'
    assert caching.EvidenceRecipe(context).base != before
