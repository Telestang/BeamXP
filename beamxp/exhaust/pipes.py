"""2026-11-15: Explicit pipe selections share accepted attachments, geometry and JBeam edits."""

import copy
import json
import pickle
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from beamxp.conversion_preparation import snapshot_key
from beamxp.core.artifact_lock import preparation_lock
from beamxp.core.shape_source import copy_member
from beamxp.core.temporary_work import temporary_directory
from beamxp.jbeam_preparation import PreparedStructure, _atomic_write, _stamp
from beamxp.jbeam_structures import StructurePlan
from beamxp.prepared_build import identity

from .mesh_io import load, write_dae
from .outward import construct_outward
from .outward_uv import map_extension
from .pipe_physics import attachment_ends, plan_outward
from .placement import fitted_placement, transform_mesh
from .settings import entries, reference
from .splice import Mesh, combine, intersection_pairs

VERSION = 2  # 2026-12-03: Fit each selected pipe in its JBeam row's frame.


def crossing_exhaust(context, mesh, nodes, rows, owner, placement, check):
    """2026-11-15: Dispatch engine-connected centre-plane crossings to the existing route."""
    from .outward import ordered_loops
    from .physics import flow_direction
    try:
        start, finish, *_ = flow_direction(nodes, rows, owner)
    except ValueError:
        return False, None
    obj = context.objects[mesh]
    with temporary_directory() as temporary:
        path = Path(temporary)/'source.dae'
        with zipfile.ZipFile(obj.dae_source_zip or context.source_zip) as archive, path.open('wb') as output:
            copy_member(archive, obj.dae_path, output, check)
        fitted = placement.fit(load(path, obj.id))
        try:
            loops = ordered_loops(fitted[0], nodes[start].position, nodes[finish].position, check)
        except ValueError:
            return False, fitted
    centers = np.array([loop.center for loop in loops])
    tolerance = max(float(np.ptp(centers, axis=0).max())*1e-6, 1e-8)
    return bool(np.any(centers[:, 0] < -tolerance) and np.any(centers[:, 0] > tolerance)), fitted


def plans(plan):
    return getattr(plan, 'plans', [plan]) if plan is not None else []


def merge(target, source):
    target.positions.update(source.positions)
    target.before_positions.update(source.before_positions)
    for key, edits in source.edits.items():
        target.edits.setdefault(key, {}).update(edits)
    target.visual_parts.update(source.visual_parts)
    target.decisions.extend(source.decisions)


@dataclass
class PipePlans:
    plans: list
    structure: object
    prepared_structure: object
    seat_bodies: dict

    @property
    def errors(self):
        return [error for plan in self.plans for error in plan.errors]

    def export(self, destination):
        return [plan.export(destination) for plan in self.plans]


def publish(prepared):
    from beamxp.core import sjson
    document = {part: sjson.decode(body)[part] for part, body in prepared.bodies.items()}
    _atomic_write(prepared.directory/'structure.jbeam', sjson.encode_beamng_json(document, indent=2).encode())
    _atomic_write(prepared.directory/'structure.pickle', pickle.dumps(
        (prepared.key, prepared.plan, prepared.bodies, prepared.sources), protocol=5))


def _obstacles(core, context, conversion, config, selected_plans, results, work, check):
    from beamxp.mesh_preview import build_scene
    recipe = {**conversion, 'exhaustReroute': {'enabled': False}}
    payload = core.full_vehicle_preview_payload(context, recipe, config, work, cancel_check=check)
    from .service import _placement_error
    for plan in selected_plans:
        problem = _placement_error(payload, plan)
        if problem:
            raise ValueError(f'{plan.mesh}: {problem}')
    scene = build_scene(payload, work/'geometry')
    check()
    xyz = scene.verts_converted[scene.triangles]
    route = np.concatenate([result.corners[result.regions == 2, :, :3].reshape(-1, 3)
                            for result in results] +
                           [result.corners[result.regions == 3, :, :3].reshape(-1, 3) for result in results])
    lo, hi = route.min(0)-1e-6, route.max(0)+1e-6
    keep = ((xyz.max(1) >= lo) & (xyz.min(1) <= hi)).all(1)
    for plan in selected_plans:
        for start, end, *_ in scene.groups.get(plan.mesh, ()):
            keep[start:end] = False
    xyz = xyz[keep]
    attrs = np.zeros((*xyz.shape[:2], 10)); attrs[:, :, :3] = xyz
    return Mesh(attrs, np.full(len(xyz), '', object), np.zeros(len(xyz), int))


def prepare(core, context, conversion, config, *, inputs, authored, check):
    from beamxp.jbeam_preparation import (
        prepare_config_structure,
        prepare_structure_plan,
    )
    from beamxp.seat_swaps import plan as plan_seats
    from beamxp.source_structure_cache import source_graph_for_config

    from .service import ExhaustPlan, prepare_fitted_exhaust

    selected = core.selected_parts_for_config(context, config)
    _, (nodes, rows, documents, repeated, errors) = source_graph_for_config(core, context, config)
    legacy, pending, owners = [], [], set()
    for entry in entries(conversion.get('exhaustReroute')):
        check()
        mesh = entry['mesh']
        if mesh not in context.objects or any(entry[k] and entry[k] != reference(context, mesh)[k]
                                             for k in ('dae', 'source', 'node')):
            raise ValueError(f'Pipe source no longer matches the vehicle: {mesh}')
        bindings = [r for r in rows if r.section == 'flexbodies' and r.effective.get('mesh') == mesh]
        if not bindings:
            continue
        if len(bindings) != 1:
            raise ValueError(f'Pipe requires one active instance: {mesh}')
        binding = bindings[0]
        owner = binding.part
        if owner in owners or owner in authored or repeated[owner] != 1 or owner in errors:
            raise ValueError(f'Pipe has shared, relocated or unresolved ownership: {mesh}')
        owners.add(owner)
        placement = fitted_placement(core, context, selected, binding, nodes, conversion)
        crossing, fitted = ((True, None) if entry.get('legacyExhaust')
                            else crossing_exhaust(context, mesh, nodes, rows, owner, placement, check))
        if crossing:
            legacy.append(prepare_fitted_exhaust(core, context, conversion, binding, nodes, rows, errors, placement,
                                                 strict=True, check=check, fitted=fitted))
        else:
            visuals = [r for r in rows if r.part == owner and r.section in ('props', 'flexbodies')]
            if len(visuals) != 1:
                raise ValueError(f'Pipe shares its supporting part with other meshes: {mesh}')
            from beamxp.jbeam_structures import _strings
            own = {n for n, node in nodes.items() if node.part == owner}
            supported = {'nodes', 'beams', 'triangles', 'quads', 'flexbodies'}
            for doc in documents.values():
                for section, value in doc.items():
                    if section not in supported and own.intersection(_strings(value)):
                        raise ValueError(f'{mesh}: unsupported node consumer in {section}')
            pending.append((entry, owner, placement, fitted))
    if not pending and not legacy:
        return None
    legacy_structure = StructurePlan()
    for plan in legacy:
        if legacy_structure.required_parts & plan.structure.required_parts:
            raise ValueError('Selected exhaust routes overlap the same JBeam parts')
        merge(legacy_structure, plan.structure)
    provisional = copy.copy(inputs)
    provisional.object_modes = dict(inputs.object_modes)
    for entry, _, _, _ in pending:
        provisional.object_modes[entry['mesh']] = core.MODE_MIRROR
    seats = plan_seats(core, context, config, selected, provisional.object_modes, inputs.structural_sources,
                       inputs.variant_targets[config], authored | legacy_structure.required_parts)
    if owners & seats.keys() or owners & (legacy_structure.required_parts - {p.owner for p in legacy}):
        raise ValueError('Selected pipes overlap a separately managed mechanism')
    baseline = None
    if pending:
        if not core.jbeam_fixes_enabled(conversion):
            raise ValueError('Enable JBeam structures to reroute the selected pipes')
        def planner(*args, **kwargs):
            prepared = prepare_structure_plan(*args, capture_attempts=True, **kwargs)
            prepared.plan.pipe_excluded_parts = set(args[7])
            return prepared

        baseline = prepare_config_structure(core, context, conversion, config, inputs=provisional, selected=selected,
            authored_parts=authored, exhaust_plan=PipePlans(legacy, legacy_structure, None, seats), seat_bodies=seats,
            cancel_check=check, planner=planner)
    if not pending:
        return PipePlans(legacy, legacy_structure, None, seats)
    archives = {context.source_zip, *(obj.dae_source_zip or context.source_zip for obj in context.objects.values())}
    key = identity((VERSION, baseline.key, snapshot_key(context, conversion)[1], [_stamp(path) for path in sorted(archives, key=str)],
                    [(mesh, mode) for mesh, mode in inputs.object_modes.items()],
                    [(entry['mesh'], pose.source.tolist(), pose.generated.tolist(), pose.pivot, pose.slot_path, pose.support_span, pose.percent)
                     for entry, _, pose, _ in pending]))
    folder = context.project_dir/'exhaust_cache'/key
    generated = []
    with preparation_lock(folder.parent, key, check):
        manifest = folder/'pipes.pickle'
        if manifest.is_file():
            try:
                result = pickle.loads(manifest.read_bytes())
                if all((p.directory/name).is_file() for p in result.plans for name in ('splice.dae', 'mapping.npz', 'report.json')):
                    publish(result.prepared_structure)
                    check()
                    return result
            except (OSError, ValueError, AttributeError, EOFError, pickle.UnpicklingError):
                pass
        folder.mkdir(parents=True, exist_ok=True)
        with temporary_directory(dir=folder) as temporary:
            work = Path(temporary)
            meshes = []
            for index, (entry, owner, placement, fitted) in enumerate(pending):
                check()
                mesh = entry['mesh']; obj = context.objects[mesh]
                start, finish, evidence = attachment_ends(core, nodes, rows, owner, baseline.plan, provisional.object_modes)
                if fitted is None:
                    source = work/'source.dae'
                    with zipfile.ZipFile(obj.dae_source_zip or context.source_zip) as archive, source.open('wb') as output:
                        copy_member(archive, obj.dae_path, output, check)
                    fitted = placement.fit(load(source, obj.id))
                original, displacement = fitted
                result, geometry = construct_outward(original, start, finish, check=check)
                map_extension(original, result, geometry)
                path = np.asarray(geometry['source_path'])
                # 2026-11-15: Noncircular terminal fittings need their verified
                # attachment in the mapping path; nearest circular loops alone
                # can incorrectly classify a long terminal box as the inlet.
                geometry['mapping_path'] = np.vstack([path, finish]).tolist() if np.linalg.norm(path[-1]-finish) > 1e-7 else path.tolist()
                structure, physics = plan_outward(core, nodes, rows, owner, geometry, baseline.plan, evidence)
                if physics['errors']:
                    raise ValueError(f"{mesh}: "+'; '.join(physics['errors']))
                structure.decisions.append({'status': 'fixed', 'parts': [owner], 'meshes': [mesh],
                                            'nodes': sorted(structure.positions), 'reason': 'Pipe rerouted between resolved attachments'})
                geometry.update(geometry_only=False, node=f'{mesh}_xp_pipe_{key[:16]}', source_node=obj.id,
                                mesh=mesh, version=VERSION, placement_displacement=displacement,
                                generated_matrix=placement.generated.tolist())
                directory = folder/str(index)
                generated.append(ExhaustPlan(mesh, owner, directory, geometry, structure, physics, placement))
                meshes.append(result)
            obstacles = _obstacles(core, context, conversion, config, legacy+generated, meshes, work, check)
            retained = [transform_mesh(load(p.directory/'splice.dae', p.node), np.asarray(p.geometry['generated_matrix']))
                        for p in legacy]
            for i, (plan, result) in enumerate(zip(generated, meshes)):
                check()
                changed = result.subset(np.flatnonzero(np.isin(result.regions, (2, 3))))
                others = combine(obstacles, *(m for j, m in enumerate(meshes) if j != i), *retained)
                if intersection_pairs(changed, others):
                    raise ValueError(f'{plan.mesh}: rerouted elbow or extension intersects the converted vehicle')
                plan.geometry['obstacles_checked'] = True
                staged = work/str(i)
                staged.mkdir()
                write_dae(staged/'splice.dae', transform_mesh(result, np.linalg.inv(plan.geometry['generated_matrix'])), plan.node)
                np.savez_compressed(staged/'mapping.npz', source_path=np.array(plan.geometry['mapping_path']))
                (staged/'report.json').write_text(json.dumps(plan.geometry, indent=2))
            # 2026-11-15: Validate the complete list before publishing any pipe;
            # failed/cancelled preparations discard their extracted source DAEs.
            check()
            for i, plan in enumerate(generated):
                for filename in ('splice.dae', 'mapping.npz', 'report.json'):
                    _atomic_write(plan.directory/filename, (work/str(i)/filename).read_bytes())
        combined = copy.deepcopy(baseline.plan)
        support = copy.deepcopy(legacy_structure)
        for plan in generated:
            merge(combined, plan.structure)
            merge(support, plan.structure)
        # 2026-11-17: Pipe edits replace provisional whole-pipe positions.
        # Refresh presentation evidence against those final positions.
        from beamxp.jbeam_visual_support import refresh as refresh_visual_support

        combined.visual_support_revision = 0
        refresh_visual_support(core, context, config, selected, inputs.object_modes, inputs.translate_magnitudes,
                               inputs.variant_targets[config], getattr(combined, 'pipe_excluded_parts', set()), combined)
        prepared = PreparedStructure(key, combined,
            {part: combined.rewrite(part, source) for part, source in baseline.sources.items() if part in combined.required_parts},
            baseline.sources, context.project_dir/'prepared'/'jbeam'/key)
        publish(prepared)
        result = PipePlans(legacy+generated, support, prepared, seats)
        check()
        _atomic_write(manifest, pickle.dumps(result, protocol=5))
        return result
