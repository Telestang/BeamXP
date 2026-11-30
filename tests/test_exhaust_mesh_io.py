"""2026-11-09: Exhaust DAEs include native-importable material effect bindings."""
from xml.etree import ElementTree as ET

import numpy as np
from test_exhaust_geometry import tube

from beamxp.exhaust.mesh_io import load, write_dae
from beamxp.exhaust.splice import combine


def test_material_slots_resolve_to_valid_effects_and_preserve_mesh_attributes(tmp_path):
    first, second = tube(0, 1), tube(1, 2)
    first.materials[:] = 'pipe'
    second.materials = np.full(len(second.corners), 'other_material')
    original = combine(first, second)
    path = tmp_path / 'exhaust.dae'
    write_dae(path, original, 'exhaust')
    ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
    root = ET.parse(path).getroot()
    ids = {e.get('id'): e for e in root.iter() if e.get('id')}
    materials = root.findall('c:library_materials/c:material', ns)
    assert {m.get('name') for m in materials} == {'pipe', 'other_material'}
    for binding in root.findall('.//c:instance_material', ns):
        material = ids[binding.get('target')[1:]]
        effect_ref = material.find('c:instance_effect', ns)
        assert effect_ref is not None
        effect = ids[effect_ref.get('url')[1:]]
        assert effect.tag == '{' + ns['c'] + '}effect'
        color = effect.find('c:profile_COMMON/c:technique/c:lambert/c:diffuse/c:color', ns)
        assert color is not None and len(color.text.split()) == 4
    restored = load(path, 'exhaust')
    for material in set(original.materials):
        np.testing.assert_allclose(restored.corners[restored.materials == material],
                                   original.corners[original.materials == material], atol=1e-7)
