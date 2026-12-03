import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from beamxp import hand_drive_core as core
from beamxp.mesh_preview import build_scene

TRIM = 'l310_6x4_flatbed_M'
PIPE = 'percheron_downpipe'
# 2026-12-03: The game's compiled shape and the source DAE differ by up to
# 0.26 mm at the bounds of the L310's factory front brake calipers.
NATIVE_TOLERANCE = .0003

# 2026-12-03: Vehicle-space bounds from BeamNG 0.40.6 getInitVertexPos on
# the stock L310. The frame's flexbodies table supplies pos/rot to later parts.
STOCK_BOUNDS = {
    'percheron_bumper_L': [[.569999, -3.457412, .815295], [1.197935, -3.106553, 1.397591]],
    'percheron_bumper_R': [[-1.198081, -3.457413, .815394], [-.570068, -3.106552, 1.397761]],
    'percheron_cab_cornerpanel_R': [[-1.211889, -3.394090, 1.357724], [-.971941, -3.085900, 2.082068]],
    'percheron_cab_step_R': [[-1.235151, -3.086790, .817550], [-.548881, -1.963320, 1.541839]],
    'percheron_discbrake_caliper_FL': [[.841363, -2.118202, .405758], [1.141183, -1.748320, .770388]],
    'percheron_innerfender_R': [[-1.112151, -2.661910, .743515], [-.632011, -1.731091, 1.513557]],
    'percheron_mirror_bar_R': [[-1.397259, -2.959050, 2.039701], [-1.197443, -2.900353, 2.932467]],
    PIPE: [[-.416129, -2.484791, .431478], [.660949, -.925665, 1.402587]],
}


def selected_scene(payload, instances):
    used = sorted({row['dae'] for row in instances})
    return build_scene({
        'dae_files': [payload['dae_files'][index] for index in used],
        'instances': [dict(row, dae=used.index(row['dae'])) for row in instances],
    })


@pytest.mark.skipif(not (os.getenv('BEAMXP_TEST_PERCHERON_ARCHIVE') and os.getenv('BEAMXP_SCRATCH_DIR')),
                    reason='requires the stock Percheron and scripts/run_in_scratch.py')
def test_flatbed_stock_placement_and_generated_pipe(tmp_path):
    ctx = core.load_vehicle_context(Path(os.environ['BEAMXP_TEST_PERCHERON_ARCHIVE']), 'percheron')
    assert ctx.project_dir.is_relative_to(Path(os.environ['BEAMXP_SCRATCH_DIR']))
    conversion = core.base_conversion_config(ctx)
    core.set_variant_build_mode(conversion['variants'][TRIM], core.BUILD_CONVERTED)
    conversion['parts']['percheron_exhaust_box']['mode'] = core.MODE_MIRROR
    conversion['exhaustReroute'] = {'enabled': True, 'mesh': PIPE}
    preview = core.full_vehicle_preview_payload(ctx, conversion, TRIM, tmp_path)
    rows = [row for row in preview['instances'] if row['mesh'] in STOCK_BOUNDS and row.get('view') != 'converted']
    scene = selected_scene(preview, rows)
    for mesh, expected in STOCK_BOUNDS.items():
        points = np.concatenate([scene.verts_stock[a:b] for _, _, a, b in scene.groups[mesh]])
        np.testing.assert_allclose([points.min(0), points.max(0)], expected, atol=NATIVE_TOLERANCE, err_msg=mesh)

    assert preview.get('exhaust_status') == 'Pipe reroute and JBeam correction ready'
    splice, = [row for row in preview['instances'] if row['mesh'] == PIPE and row.get('view') == 'converted']
    preview_points = selected_scene(preview, [splice]).verts_converted
    # 2026-12-03: The original outlet is on the positive-X side at the rear
    # of this pipe. Its mirrored box needs that end across the centreline.
    stock, = [row for row in rows if row['mesh'] == PIPE]
    stock_points = selected_scene(preview, [stock]).verts_stock
    tree = cKDTree(preview_points)
    for centre, reflect in (([-.339798, -1.922509, 1.104283], 1), ([.660949, -.970699, .476476], -1)):
        port = np.linalg.norm(stock_points - centre, axis=1) < .075
        expected = stock_points[port] * [reflect, 1, 1]
        assert len(expected) >= 8
        np.testing.assert_allclose(tree.query(expected)[0], 0, atol=1e-5)
    result = core.build_batch(ctx, conversion, write_zip=False, save_project_config=False)
    output_name, = result.generated_configs
    output = core.output_vehicle_preview_payload(ctx, conversion, output_name, result.unpacked_dir,
                                                 result.generated_daes, tmp_path)
    exported, = [row for row in output['instances'] if row['mesh'] == splice['node']]
    assert not any(row['mesh'] == PIPE for row in output['instances'])
    np.testing.assert_allclose(selected_scene(output, [exported]).verts_converted, preview_points, atol=1e-5)
    bumper, = [row for row in output['instances'] if row['mesh'] == 'percheron_bumper_R']
    points = selected_scene(output, [bumper]).verts_converted
    np.testing.assert_allclose([points.min(0), points.max(0)], STOCK_BOUNDS[bumper['mesh']], atol=NATIVE_TOLERANCE)
