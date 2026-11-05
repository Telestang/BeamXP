"""2026-11-01: Read-only BeamXP material rendering of isolated splice outputs."""

import argparse
import json
import os
import sys
from pathlib import Path
from threading import Event

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vehicle', required=True, choices=['hopper', 'percheron'])
    parser.add_argument('--output', type=Path, default=Path('.tmp/exhaust-splice-poc'))
    args = parser.parse_args()
    out = args.output/args.vehicle
    os.environ['BEAMXP_DATA_DIR'] = str((out/'render-cache').resolve())
    from beamxp import mesh_preview
    from beamxp.texture_preparation import TextureSource, prepare_preview_textures

    report = json.loads((out/'report.json').read_text())
    archive, node, member = report['source_archive'], report['mesh'], report['inputs']['member']
    common = str(Path(archive).parent/'common.zip')
    prepared = prepare_preview_textures(None, (TextureSource(archive, member, (node,)),), Event(),
                                        asset_archives=[common], prepare_glyphs=False)
    assert not prepared['errors'], prepared['errors']
    payload = {'dae_files': [{'path': str(out/'splice.dae'), 'zip': archive, 'dae_path': member}],
               'instances': [{'dae': 0, 'node': node, 'mesh': node, 'matrix': np.eye(4).ravel().tolist()}]}
    scene = mesh_preview.build_scene(payload)
    renderer = mesh_preview.create_renderer()
    try:
        renderer.upload_scene(scene)
        renderer.set_visible(None)
        renderer.textures.state = 'Ignition off'
        for key in renderer.textures.set_materials(prepared['render_materials']):
            assert renderer.textures.upload(key)
        renderer.textures.rebuild()
        assert renderer.textures.fallback_count == 0
        lo, hi = scene.verts_stock.min(0), scene.verts_stock.max(0)
        join_distance = max(.65, report.get('selection', {}).get('selected', {}).get('chord', .25)*2.2)
        yaw, pitch = (0., 1.1) if args.vehicle == 'percheron' else (.7, .55)
        for name, center, distance in [('textured', (lo+hi)/2, np.linalg.norm(hi-lo)*1.3),
                                       ('join-textured', np.array(report['bridge_centers']).mean(0), join_distance)]:
            renderer.render(1100, 800, target=tuple(center), distance=float(distance), yaw=yaw, pitch=pitch,
                            show_stock=True, show_textures=True).save(out/(name+'.png'))
        assert renderer.ctx.error == 'GL_NO_ERROR'
        (out/'render-report.json').write_text(json.dumps({'errors': prepared['errors'],
                                                          'matched_surfaces': len(renderer.textures.matches),
                                                          'fallback_surfaces': renderer.textures.fallback_count,
                                                          'gl_error': renderer.ctx.error}, indent=2))
        print(args.vehicle, 'textured render passed', flush=True)
    finally:
        renderer.ctx.release()


if __name__ == '__main__':
    main()
