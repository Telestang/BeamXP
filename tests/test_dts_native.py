import io
import os
import zipfile
from xml.etree import ElementTree as ET

import pytest

from beamxp.core import cached_dts, shape_source
from beamxp.mesh_preview import geometry_from_root


@pytest.mark.skipif(not (os.getenv('BEAMXP_TEST_DACIA_ARCHIVE') and os.getenv('BEAMXP_SCRATCH_DIR')),
                    reason='requires the Dacia mod, BeamNG and scripts/run_in_scratch.py')
def test_dacia_plate_holders_match_native_dts_compiler(tmp_path):
    from tests.test_shape_recovery import assert_same_triangle_corners

    member = 'vehicles/sandero/dae/plate_holders.dts'
    target = tmp_path / 'native.dae'
    direct = io.BytesIO()
    with zipfile.ZipFile(os.environ['BEAMXP_TEST_DACIA_ARCHIVE']) as archive:
        cached_dts.write_collada(archive.read(member), direct)
        shape_source._import_dts(archive, member, tmp_path, target, lambda: None)
    native = geometry_from_root(ET.parse(target).getroot())
    assert len(native.nodes) == 6 and 'daciapack_plate_holder_mercosur' in native.nodes
    assert_same_triangle_corners(native, geometry_from_root(ET.fromstring(direct.getvalue())))

    with zipfile.ZipFile(io.BytesIO(), 'w') as broken:
        broken.writestr(member, b'invalid shape')
        with pytest.raises(ValueError, match='BeamNG could not import the source mesh'):
            shape_source._import_dts(broken, member, tmp_path, tmp_path / 'invalid.dae', lambda: None)
    assert not (tmp_path / 'invalid.dae').exists()
    assert not list(tmp_path.glob('beamxp-transient-*'))
