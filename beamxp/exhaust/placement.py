"""2026-12-03: Fit rerouted geometry in the selected flexbody's vehicle frame."""

from dataclasses import dataclass

import numpy as np

from beamxp.jbeam_structure_bindings import groups_for
from beamxp.jbeam_structure_tolerance import (
    StructureTolerance,
    normalized_symmetry_tolerance_percent,
    row_nodes,
    support_measurement,
)
from beamxp.preview_surfaces import transform_normals


def transform_mesh(mesh, matrix):
    if np.array_equal(matrix, np.eye(4)):
        return mesh
    result = mesh.subset(slice(None))
    corners = result.corners
    corners[:, :, :3] = corners[:, :, :3] @ matrix[:3, :3].T + matrix[:3, 3]
    corners[:, :, 3:6] = transform_normals(corners[:, :, 3:6].reshape(-1, 3), matrix).reshape(-1, 3, 3)
    if np.linalg.det(matrix[:3, :3]) < 0:
        result.corners = corners[:, [0, 2, 1]]
    return result


@dataclass
class PipePlacement:
    source: np.ndarray
    generated: np.ndarray
    support_span: float
    percent: float
    allowance: float
    slot_path: str = ''
    pivot: tuple = (0., 0., 0.)

    def fit(self, mesh):
        matrix = self.source.copy()
        matrix[:3, 3] -= matrix[:3, :3] @ self.pivot
        if np.array_equal(matrix, np.eye(4)):
            return mesh, 0.
        xyz = mesh.corners[:, :, :3].reshape(-1, 3)
        offsets = xyz @ (matrix[:3, :3] - np.eye(3)).T + matrix[:3, 3]
        displacement = float(np.linalg.norm(offsets, axis=1).max())
        self.validate(displacement)
        return transform_mesh(mesh, matrix), displacement

    def validate(self, displacement):
        if not np.isfinite(displacement) or displacement > self.allowance:
            raise ValueError(f'Pipe placement differs by {displacement * 1000:.4g} mm. '
                             f'{self.percent:g}% of its JBeam support allows {self.allowance * 1000:.4g} mm')


def fitted_placement(core, context, selected, binding, nodes, conversion):
    mesh = binding.effective['mesh']
    obj = context.objects[mesh]
    instances = [i for i in core.selected_part_instances(selected) if i.get('part_id') == binding.part]
    if len(instances) != 1:
        raise ValueError(f'Pipe requires one fitted part instance: {mesh}')
    instance = instances[0]
    variables = core.part_instance_variable_scope(selected, instance)
    options = core.part_instance_options(instance, section='flexbodies')
    body = core.part_named_array_for_context(context, binding.part, 'flexbodies') or '[]'
    rows = [row for row in core.iter_resolved_rows(body, variables) if core.flexbody_row_mesh(row) == mesh]
    if len(rows) != 1:
        raise ValueError(f'Pipe requires one fitted flexbody row: {mesh}')
    # 2026-12-03: meshs.lua/processFlexbodies applies the same JBeam row to
    # both shapes. The generated DAE has an identity node, the source may not.
    source = np.asarray(core.flexbody_row_source_matrix(rows[0], options, variables, source_object=obj), dtype=float)
    generated = np.asarray(core.flexbody_row_source_matrix(rows[0], options, variables), dtype=float)
    pivot = ((0., 0., 0.) if core.flexbody_row_needs_node_translation(context, mesh)
             else context.mesh_pivots.get(mesh, (0., 0., 0.)))
    for matrix in (source, generated):
        if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix[:3, :3])) < 1e-12:
            raise ValueError(f'Pipe has a degenerate placement: {mesh}')
    percent = normalized_symmetry_tolerance_percent(conversion.get('structureSymmetryTolerancePercent'))
    measurement = support_measurement(StructureTolerance(percent), nodes, row_nodes(core, groups_for(nodes), binding), 0.)
    return PipePlacement(source, generated, measurement['structureSize'], percent, measurement['tolerance'],
                         instance.get('slot_path', ''), tuple(pivot))
