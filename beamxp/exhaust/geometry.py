"""2026-11-01: Geometry-derived endpoints and cached, validated splice artifacts."""

import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.shape_source import copy_member
from beamxp.core.temporary_work import temporary_directory

from .mesh_io import load, write_dae
from .placement import PipePlacement, transform_mesh
from .splice import combine, intersection_pairs, validation
from .sweep import FaceGraph, authored_loops, select_splice

# 2026-11-09: Version 1 DAEs omit material effects and crash the native importer.
VERSION = 3  # 2026-12-03: Splice fitted geometry and compensate its exported flexbody row.


def endpoint_seeds(mesh):
    graph = FaceGraph(mesh)
    links = np.array([(a, b) for a, b, _ in graph.links])
    weights = np.maximum(np.linalg.norm(graph.face_centers[links[:, 0]]-graph.face_centers[links[:, 1]], axis=1), 1e-8)
    matrix = coo_matrix((weights, (links[:, 0], links[:, 1])), shape=(len(mesh.corners),)*2).tocsr()
    def furthest(start):
        distances = dijkstra(matrix, directed=False, indices=start)
        if not np.isfinite(distances).all():
            raise ValueError('Exhaust geometry contains an unresolved disconnected branch')
        return int(distances.argmax())
    a = furthest(0)
    b = furthest(a)
    return graph.face_centers[[a, b]]


def oriented_seeds(mesh, start, finish):
    ends = endpoint_seeds(mesh)
    costs = [np.linalg.norm(ends[i]-start)+np.linalg.norm(ends[1-i]-finish) for i in (0, 1)]
    if abs(costs[0]-costs[1]) < .01:
        raise ValueError('Exhaust endpoint direction is ambiguous for this geometry')
    return ends if costs[0] < costs[1] else ends[::-1]


def source_path(mesh, inlet, outlet, check):
    graph = FaceGraph(mesh)
    entries = []
    for loop in authored_loops(mesh, mesh.corners[:, :, :3].reshape(-1, 3), check=check):
        check()
        try:
            _, _, indices = graph.delete_beyond(loop, inlet)
        except ValueError:
            continue
        entries.append((len(indices), loop.center))
    entries.sort(key=lambda entry: entry[0])
    if len(entries) < 3:
        raise ValueError('Exhaust has insufficient authored pipe loops')
    centers = np.array([entry[1] for entry in entries])
    # 2026-11-01: End face seeds identify direction only; the authored terminal
    # loop centres, not off-axis triangle centroids, define the mapping path.
    return centers


def prepare_geometry(context, mesh_id, flow_start, flow_finish, check=lambda: None, *, placement=None, fitted=None):
    if placement is None:
        placement = PipePlacement(np.eye(4), np.eye(4), 0., 0., 0.)
    obj = context.objects[mesh_id]
    archive = Path(obj.dae_source_zip or context.source_zip)
    with zipfile.ZipFile(archive) as z:
        info = z.getinfo(obj.dae_path)
        identity = [VERSION, str(archive.resolve()), obj.dae_path, obj.id, info.CRC, info.file_size,
                    list(flow_start), list(flow_finish), placement.source.tolist(), placement.generated.tolist(), placement.pivot]
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        folder = context.project_dir/'exhaust_cache'/key
        # 2026-11-09: Trims share exhaust artifacts. Join the first writer
        # before reading or publishing its complete set of files.
        with preparation_lock(folder.parent, key, check):
            manifest = folder/'report.json'
            if manifest.exists() and (folder/'splice.dae').exists() and (folder/'mapping.npz').exists():
                check()
                report = json.loads(manifest.read_text())
                placement.validate(report['placement_displacement'])
                return folder, report
            folder.mkdir(parents=True, exist_ok=True)
            with temporary_directory(dir=folder) as temporary:
                work = Path(temporary)
                if fitted is None:
                    source = work/'source.dae'
                    with source.open('wb') as output:
                        copy_member(z, obj.dae_path, output, check)
                    fitted = placement.fit(load(source, obj.id))
                original, displacement = fitted
                inlet_seed, outlet_seed = oriented_seeds(original, np.array(flow_start), np.array(flow_finish))
                inlet, outlet, bridge, centers, selection = select_splice(
                    original, inlet_seed, outlet_seed*np.array([-1, 1, 1]), progress=lambda *a, **kw: None, check=check)
                result = combine(inlet, outlet, bridge)
                before, after = validation(original), validation(result)
                for field in ('boundary_edges', 'nonmanifold_edges', 'components'):
                    if after[field] != before[field]:
                        raise ValueError(f'Exhaust splice changes {field}')
                if after['degenerate_faces'] or after['inconsistent_winding_edges'] or not after['finite_attributes']:
                    raise ValueError('Invalid exhaust splice topology')
                if intersection_pairs(bridge, bridge, same=True) or intersection_pairs(bridge, combine(inlet, outlet)):
                    raise ValueError('Exhaust splice intersects retained geometry')
                if not selection['retained_attributes_bitwise_unchanged']:
                    raise ValueError('Exhaust splice changed retained source faces')
                path = source_path(original, inlet_seed, outlet_seed, check)
                name = f'{mesh_id}_xp_exhaust_{key[:16]}'
                write_dae(work/'splice.dae', transform_mesh(result, np.linalg.inv(placement.generated)), name)
                np.savez_compressed(work/'mapping.npz', source_path=path, bridge=centers,
                                    inlet=np.array(selection['inlet_loop']).mean(0),
                                    outlet=np.array(selection['outlet_loop']).mean(0)*[-1, 1, 1])
                report = {'version': VERSION, 'key': key, 'mesh': mesh_id, 'node': name, 'source_node': obj.id,
                          'inlet_seed': inlet_seed.tolist(), 'outlet_seed': outlet_seed.tolist(),
                          'source': before, 'result': after, 'selection': selection,
                          'placement_displacement': displacement, 'generated_matrix': placement.generated.tolist()}
                (work/'report.json').write_text(json.dumps(report, indent=2))
                check()
                for filename in ('splice.dae', 'mapping.npz', 'report.json'):
                    os.replace(work/filename, folder/filename)
            return folder, report
