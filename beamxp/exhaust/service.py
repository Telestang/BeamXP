"""2026-11-01: One opt-in exhaust plan for scene preparation and generated builds."""

import copy
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from .settings import normalized, reference


@dataclass
class ExhaustPlan:
    mesh: str
    owner: str
    directory: Path
    geometry: dict
    structure: object
    physics: dict

    @property
    def errors(self):
        return self.physics['errors']

    @property
    def node(self):
        return self.geometry['node']

    def export(self, destination):
        if self.errors:
            raise ValueError('Exhaust reroute cannot be exported: '+'; '.join(self.errors))
        destination.mkdir(parents=True, exist_ok=True)
        path = destination/(self.node+'.dae')
        shutil.copyfile(self.directory/'splice.dae', path)
        return path


def prepare(core, context, conversion, config, *, strict=False, check=lambda: None):
    setting = normalized(conversion.get('exhaustReroute'))
    if not setting['enabled']:
        return None
    mesh = setting['mesh']
    if not mesh:
        if strict:
            raise ValueError('Select a mesh for experimental exhaust rerouting')
        return None
    if mesh not in context.objects or any(setting[key] and setting[key] != reference(context, mesh)[key]
                                          for key in ('dae', 'source', 'node')):
        raise ValueError('The selected exhaust mesh no longer matches this source vehicle')
    import numpy as np

    from beamxp.jbeam_structures import _read_graph

    from .geometry import prepare_geometry
    from .physics import flow_direction, plan_physics

    selected = core.selected_parts_for_config(context, config)
    positions = core.selected_node_positions_for_config(context, config)
    nodes, rows, _, _, errors = _read_graph(core, context, selected, positions)
    bindings = [row for row in rows if row.section == 'flexbodies' and row.effective.get('mesh') == mesh]
    if not bindings:
        return None
    if len(bindings) != 1:
        raise ValueError('Exhaust rerouting requires one active instance of the selected mesh')
    binding = bindings[0]
    # 2026-11-01: Geometry is baked in authored vehicle coordinates. Reject
    # non-identity per-instance placements until preview/export share a bake
    # for them; never silently apply a second translation or reflection.
    unsupported = [key for key in binding.effective if key.startswith(('pos', 'rot', 'scale', 'nodeOffset', 'nodeMove', 'nodeRotate'))]
    if unsupported:
        raise ValueError('Exhaust mesh has unsupported instance placement: '+', '.join(unsupported))
    start, finish, _, _, _ = flow_direction(nodes, rows, binding.part)
    folder, geometry = prepare_geometry(context, mesh, nodes[start].position, nodes[finish].position, check)
    with np.load(folder/'mapping.npz') as archive:
        mapping = dict(archive)
    structure, physics = plan_physics(core, context, nodes, rows, binding.part, mapping,
                                      core.active_part_modes(conversion))
    if binding.part in errors:
        physics['errors'].append('Selected exhaust part could not be completely resolved')
    plan = ExhaustPlan(mesh, binding.part, folder, geometry, structure, physics)
    if strict and plan.errors:
        raise ValueError('Exhaust reroute cannot be exported: '+'; '.join(plan.errors))
    check()
    return plan


def apply_preview(core, context, conversion, payload, check=lambda: None):
    setting = normalized(conversion.get('exhaustReroute'))
    if not setting['enabled']:
        return payload
    payload['exhaust_choices'] = sorted({(row['mesh'], row.get('part', '')) for row in payload['instances']
                                        if row.get('kind') == 'flex' and not row.get('extra') and row.get('view') != 'stock'})
    if not payload.get('target_hand'):
        return payload
    try:
        plan = prepare(core, context, conversion, payload['config_name'], check=check)
    except ValueError as exc:
        payload['exhaust_status'] = 'Exhaust reroute unavailable: '+str(exc)
        return payload
    if plan is None:
        payload['exhaust_status'] = 'Select an active exhaust mesh' if not setting['mesh'] else 'Selected exhaust mesh is inactive in this configuration'
        return payload
    selected = [row for row in payload['instances'] if row['mesh'] == plan.mesh and row.get('view') != 'stock' and not row.get('extra')]
    if len(selected) != 1 or selected[0].get('relocated'):
        payload['exhaust_status'] = 'Exhaust reroute unavailable: unsupported converted placement'
        return payload
    instance = selected[0]
    original = payload['dae_files'][instance['dae']]
    import numpy as np
    if not np.allclose(np.asarray(instance['stock_matrix']).reshape(4, 4), np.eye(4), atol=1e-8):
        payload['exhaust_status'] = 'Exhaust reroute unavailable: mesh is not authored in place'
        return payload
    instance['view'] = 'stock'
    replacement = copy.deepcopy(instance)
    replacement.update(view='converted', dae=len(payload['dae_files']), node=plan.node, node_names=[plan.node],
                       matrix=np.eye(4).ravel().tolist(), stock_matrix=np.eye(4).ravel().tolist(),
                       keep_node_translation=False, mode='skip', preview_mode='exhaustReroute', material_source_node=original.get('node', plan.geometry['source_node']))
    payload['dae_files'].append({**original, 'path': str(plan.directory/'splice.dae')})
    payload['instances'].append(replacement)
    payload['exhaust_status'] = ('Exhaust preview ready; export blocked: '+'; '.join(plan.errors)) if plan.errors else 'Exhaust reroute and JBeam correction ready'
    payload['exhaust_report'] = {'geometry': plan.geometry, 'physics': plan.physics}
    return payload


def write_report(plan, output, config):
    path = output/'exhaust_reroute.report.json'
    reports = json.loads(path.read_text()) if path.exists() else {}
    reports[config] = {'geometry': plan.geometry, 'physics': plan.physics}
    path.write_text(json.dumps(reports, indent=2))
