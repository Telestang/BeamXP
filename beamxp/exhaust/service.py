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
    placement: object = None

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


def prepare(core, context, conversion, config, *, strict=False, check=lambda: None, inputs=None, authored=()):
    setting = normalized(conversion.get('exhaustReroute'))
    if not setting['enabled']:
        return None
    if 'pipes' in setting:
        if inputs is None:
            from beamxp.prepared_build import prepare_inputs
            from beamxp.prepared_support import prepare_support
            inputs, _ = prepare_inputs(core, context, conversion, check)
            return prepare_support(core, context, conversion, config, inputs=inputs, check=check)[1]
        from .pipes import prepare as prepare_pipes
        return prepare_pipes(core, context, conversion, config, inputs=inputs, authored=set(authored), check=check)
    mesh = setting['mesh']
    if not mesh:
        if strict:
            raise ValueError('Select a mesh for experimental exhaust rerouting')
        return None
    if mesh not in context.objects or any(setting[key] and setting[key] != reference(context, mesh)[key]
                                          for key in ('dae', 'source', 'node')):
        raise ValueError('The selected exhaust mesh no longer matches this source vehicle')
    from beamxp.source_structure_cache import source_graph_for_config

    from .placement import fitted_placement

    _, (nodes, rows, _, _, errors) = source_graph_for_config(core, context, config)
    bindings = [row for row in rows if row.section == 'flexbodies' and row.effective.get('mesh') == mesh]
    if not bindings:
        return None
    if len(bindings) != 1:
        raise ValueError('Exhaust rerouting requires one active instance of the selected mesh')
    binding = bindings[0]
    placement = fitted_placement(core, context, core.selected_parts_for_config(context, config), binding, nodes, conversion)
    return prepare_fitted_exhaust(core, context, conversion, binding, nodes, rows, errors, placement, strict, check)


def prepare_fitted_exhaust(core, context, conversion, binding, nodes, rows, errors, placement, strict, check, fitted=None):
    import numpy as np

    from .geometry import prepare_geometry
    from .physics import flow_direction, plan_physics

    mesh = binding.effective['mesh']
    start, finish, _, _, _ = flow_direction(nodes, rows, binding.part)
    folder, geometry = prepare_geometry(context, mesh, nodes[start].position, nodes[finish].position, check,
                                       placement=placement, fitted=fitted)
    with np.load(folder/'mapping.npz') as archive:
        mapping = dict(archive)
    structure, physics = plan_physics(core, context, nodes, rows, binding.part, mapping,
                                      core.active_part_modes(conversion))
    if binding.part in errors:
        physics['errors'].append('Selected exhaust part could not be completely resolved')
    plan = ExhaustPlan(mesh, binding.part, folder, geometry, structure, physics, placement)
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
        payload['exhaust_status'] = 'No selected pipe is active in this configuration'
        return payload
    from .pipes import plans
    for item in plans(plan):
        problem = _placement_error(payload, item)
        if problem:
            payload['exhaust_status'] = 'Pipe reroute unavailable: '+problem
            return payload
    for item in plans(plan):
        _apply_instance(payload, item)
    payload['exhaust_status'] = ('Pipe preview ready; export blocked: '+'; '.join(plan.errors)) if plan.errors else 'Pipe reroute and JBeam correction ready'
    payload['exhaust_report'] = report_for(plan)
    return payload


def _placement_error(payload, plan):
    selected = [row for row in payload['instances'] if row['mesh'] == plan.mesh and row.get('view') != 'stock' and not row.get('extra')]
    if len(selected) != 1 or selected[0].get('relocated'):
        return 'unsupported converted placement'
    instance = selected[0]
    if instance.get('node') and instance['node'] != plan.geometry['source_node']:
        return 'converted placement uses a different source mesh'
    placement = getattr(plan, 'placement', None)
    if placement is not None:
        import numpy as np
        if instance.get('part') != plan.owner or instance.get('slot_path', '') != placement.slot_path:
            return 'converted placement uses a different fitted part or slot'
        # 2026-12-03: The splice was prepared in this exact fitted frame.
        # Another slot can reuse the same shape with a different resolved pose.
        actual = np.asarray(instance['stock_matrix']).reshape(4, 4)
        if not np.allclose(actual, placement.source, rtol=0, atol=1e-12):
            return 'converted placement differs from the fitted pipe'
    return None


def _apply_instance(payload, plan):
    import numpy as np
    instance = next(row for row in payload['instances'] if row['mesh'] == plan.mesh
                    and row.get('view') != 'stock' and not row.get('extra'))
    original = payload['dae_files'][instance['dae']]
    instance['view'] = 'stock'
    replacement = copy.deepcopy(instance)
    matrix = np.asarray(plan.geometry.get('generated_matrix', np.eye(4))).ravel().tolist()
    replacement.update(view='converted', dae=len(payload['dae_files']), node=plan.node, node_names=[plan.node],
                       matrix=matrix, stock_matrix=matrix,
                       keep_node_translation=False, mode='skip', preview_mode='exhaustReroute', material_source_node=original.get('node', plan.geometry['source_node']))
    payload['dae_files'].append({**original, 'path': str(plan.directory/'splice.dae')})
    payload['instances'].append(replacement)
    return payload


def write_report(plan, output, config):
    path = output/'exhaust_reroute.report.json'
    reports = json.loads(path.read_text()) if path.exists() else {}
    reports[config] = report_for(plan)
    path.write_text(json.dumps(reports, indent=2))


def report_for(plan):
    if hasattr(plan, 'plans'):
        return {'pipes': [report_for(item) for item in plan.plans]}
    return {'geometry': plan.geometry, 'physics': plan.physics}
