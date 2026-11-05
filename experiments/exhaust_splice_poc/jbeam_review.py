"""2026-11-01: Record actual JBeam dependencies; do not invent/install a physics fix."""

import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from beamxp.core.sjson import decode


def main():
    root = Path('.tmp/exhaust-splice-poc')
    for name, part, member, end in [
        ('hopper', 'hopper_exhaust', 'vehicles/hopper/hopper_exhaust.jbeam', 'exh8'),
        ('percheron', 'percheron_downpipe', 'vehicles/percheron/jbeams/mechanical/percheron_exhaust.jbeam', 'exh4'),
    ]:
        report = json.loads((root/name/'report.json').read_text())
        with zipfile.ZipFile(report['source_archive']) as archive:
            document = decode(archive.read(member).decode('utf-8-sig'))
        definition = document[part]
        nodes = {row[0]: row[1:4] for row in definition['nodes'] if isinstance(row, list) and row[0] != 'id'}
        beams = [row for row in definition['beams'] if isinstance(row, list) and row[0] != 'id1:']
        external = [row for row in beams if (row[0] in nodes) != (row[1] in nodes)]
        exhaust = [row for row in beams if any(isinstance(value, dict) and value.get('isExhaust') for value in row[2:])]
        dependents = []
        for other_name, other in document.items():
            if other_name == part:
                continue
            for row in other.get('beams', []):
                if isinstance(row, list) and len(row) >= 2 and any(value in nodes for value in row[:2]):
                    dependents.append({'part': other_name, 'beam': row})
        result = {
            'applied': False, 'part': part, 'source_member': member,
            'engine_reference': 'lua/vehicle/powertrain/combustionEngineThermals.lua/buildExhaustTree',
            'engine_rule': 'isExhaust nodes seed the exhaust graph; isExhaust beams establish connectivity and downstream emitters.',
            'source_nodes': nodes, 'exhaust_beams': exhaust, 'external_attachment_beams': external,
            'dependent_part_beams': dependents,
            'outlet_node_move_required': {'id': end, 'from': nodes[end], 'to': [-nodes[end][0], *nodes[end][1:]]},
            'review': [
                'Retain inlet attachment. Reposition downstream/support nodes to match the partial mesh reroute.',
                'Review external mounting beams against actual counterpart nodes; never swap node-name suffixes blindly.',
                'Keep exhaust graph connectivity and node IDs; moving only visual geometry leaves emitters/deformation on the old route.',
                'Candidate coordinates and mounts require whole-vehicle and in-game validation before a usable conversion.',
            ],
        }
        if name == 'percheron':
            result['review'].append('percheron_exhaust_filter attaches to exh4; the mirrored outlet requires the downstream box to move too, or the reciprocal splice direction.')
        (root/name/'jbeam-review.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(name, 'review saved; no JBeam changed')


if __name__ == '__main__':
    main()
