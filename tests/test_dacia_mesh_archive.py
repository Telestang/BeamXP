import os
import zipfile
from pathlib import Path

import pytest

from beamxp import hand_drive_core as core
from beamxp.core import shape_source
from beamxp.mesh_preview import build_scene, parse_dae_geometry


@pytest.mark.skipif(not (os.getenv('BEAMXP_TEST_DACIA_ARCHIVE') and os.getenv('BEAMXP_SCRATCH_DIR')),
                    reason='requires the Dacia M0 pack and scripts/run_in_scratch.py')
def test_dacia_default_trim_previews_and_exports_dashboard(tmp_path):
    archive = Path(os.environ['BEAMXP_TEST_DACIA_ARCHIVE'])
    trim = '0.9L Laureate (EU) [Sandero]'
    dash = 'sandero_dash'
    ctx = core.load_vehicle_context(archive, 'sandero')
    assert ctx.project_dir.is_relative_to(Path(os.environ['BEAMXP_SCRATCH_DIR']))
    assert ctx.objects[dash].dae_path == 'vehicles/sandero/dae/sandero.dts'
    assert ctx.objects['sandero_dash_rhd'].dae_path == 'vehicles/sandero/dae/sandero_rhd.dts'
    sources = {obj.dae_path for obj in ctx.objects.values()}
    assert 'vehicles/sandero/dae/plate_holders.dts' in sources
    assert 'vehicles/common/daciapack_wheels/daciawheels.dts' in sources
    assert len(ctx.variants) >= 1300
    config = core.base_conversion_config(ctx)
    core.set_variant_build_mode(config['variants'][trim], core.BUILD_CONVERTED)
    config['variants'][trim]['sourceHandOverride'] = core.HAND_LHD
    config['parts'][dash]['mode'] = core.MODE_MIRROR
    config['fixJbeamStructures'] = False
    for selected in (trim, '1.6L Zen (BR) [Renault Logan] 2021'):
        payload = core.full_vehicle_preview_payload(ctx, config, selected, tmp_path, source_only=True)
        scene = build_scene(payload, cache_dir=tmp_path / 'preview-cache')
        assert dash in scene.groups and scene.triangle_count > 10000
        del scene
    result = core.build_batch(ctx, config, write_zip=False, install=False, save_project_config=False)
    assert len(result.generated_configs) == 1
    output, = result.generated_daes
    assert output.suffix == '.dae'
    transformed = parse_dae_geometry(output)
    node, = [name for name in transformed.nodes if dash in name and transformed.nodes[name]]
    package = tmp_path / 'generated.zip'
    with zipfile.ZipFile(package, 'w') as z:
        z.write(output, 'dashboard.dae')
    verified = tmp_path / 'reimported.dae'
    with zipfile.ZipFile(package) as z:
        shape_source._import_source(z, 'dashboard.dae', tmp_path, verified, lambda: None)
    game = parse_dae_geometry(verified)
    assert (len(game.geoms[game.nodes[node][0][1]][1])
            == len(transformed.geoms[transformed.nodes[node][0][1]][1]) > 0)
    assert core.load_vehicle_context(archive, 'sandero').loaded_from_cache
