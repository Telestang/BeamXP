import os
from pathlib import Path

import numpy as np
import pytest

from beamxp import hand_drive_core as core
from beamxp.mesh_preview import build_scene


@pytest.mark.skipif(not (os.getenv('BEAMXP_TEST_PICKUP_ARCHIVE') and os.getenv('BEAMXP_SCRATCH_DIR')),
                    reason='requires the stock D-Series and scripts/run_in_scratch.py')
def test_fitted_d35_gooseneck_matches_native_rest_geometry(tmp_path):
    ctx = core.load_vehicle_context(Path(os.environ['BEAMXP_TEST_PICKUP_ARCHIVE']), 'pickup')
    assert ctx.project_dir.is_relative_to(Path(os.environ['BEAMXP_SCRATCH_DIR']))
    config = core.base_conversion_config(ctx)
    payload = core.full_vehicle_preview_payload(ctx, config, 'd35_longbed_dually_A', tmp_path, source_only=True)
    instance, = [i for i in payload['instances'] if i['mesh'] == 'gooseneck_trailer_hitch']
    assert instance['part'] == 'pickup_gooseneck_ball_long'
    source = payload['dae_files'][instance['dae']]
    assert source['dae_path'] == 'vehicles/common/pickup/pickup_gooseneck.dae'
    scene = build_scene({'dae_files': [source], 'instances': [dict(instance, dae=0)]})

    # 2026-11-30: getInitVertexPos on the factory D35 long-bed dually,
    # including the selected hitch row's 0.325 m Y offset.
    expected = [[-.60346234, 1.71823096, .53803235], [.60346222, 1.95915389, .83577049]]
    np.testing.assert_allclose([scene.verts_stock.min(0), scene.verts_stock.max(0)], expected, atol=.00001)
