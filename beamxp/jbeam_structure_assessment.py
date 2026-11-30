"""2026-10-29: Explain final support outcomes without relaxing physical checks."""

from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree

from beamxp.jbeam_structure_bindings import (
    bound_members,
    generated_node_groups,
    groups_for,
)
from beamxp.jbeam_structure_tolerance import support_measurement, support_severity
from beamxp.jbeam_structure_visuals import supported_structure_visual_frame


def visual_only_from_decisions(decisions):
    """2026-11-29: Preview and reports use the final outcome across bindings."""
    supported = {mesh for decision in decisions
                 if decision["status"] in {"fixed", "existing", "rebound", "separate", "prop-visual"}
                 for mesh in decision["meshes"]}
    return {mesh for decision in decisions if decision["status"] == "visual-only"
            for mesh in decision["meshes"]} - supported


def visual_only_meshes(plan):
    return visual_only_from_decisions(plan.decisions)


def assess_support(core, nodes, rows, plan, transform_for, excluded_parts, row_cloud, tolerance,
                   row_correspondence=None, *, generated_groups=None):
    groups = groups_for(nodes)
    generated = generated_node_groups(core, rows) if generated_groups is None else generated_groups
    before = {name: node.position for name, node in nodes.items()}
    after = {**before, **plan.positions}
    by_mesh = defaultdict(list)
    decisions = defaultdict(list)
    for row in rows:
        if row.section in {"props", "flexbodies"}:
            by_mesh[row.effective.get("mesh")].append(row)
    for decision in plan.decisions:
        for mesh in decision["meshes"]:
            decisions[mesh].append(decision)
    preserved = set()
    for mesh, outcomes in decisions.items():
        mesh_rows = by_mesh[mesh]
        physical = [d for d in outcomes if d["status"] in {"fixed", "existing", "rebound", "separate"}]
        transform = transform_for(mesh)
        if not mesh_rows or transform is None or any(row.part in excluded_parts for row in mesh_rows):
            continue
        if not physical and all(row.section == "props" for row in mesh_rows):
            # 2026-10-29: meshs.lua/processProps creates animated visuals with
            # setRefNodes, not flexbody bindings or an independent beam cage.
            # Only shared-frame/rider fallbacks qualify for this classification;
            # unknown controllers, invalid motion and unresolved frames remain
            # explicit failures. The writer still compensates moving frames.
            from beamxp.jbeam_structures import (
                RIDES_ON_MOVED_REASON,
                SHARED_BINDING_REASON,
            )

            if (all(d.get("reason") in {RIDES_ON_MOVED_REASON, SHARED_BINDING_REASON} for d in outcomes)
                    and all(supported_structure_visual_frame(core, "props", row.header, row.effective, before, after)
                            for row in mesh_rows)):
                preserved.add(mesh)
            continue
        if any(row.section != "flexbodies" for row in mesh_rows):
            continue
        if physical and not any(d.get("mirrorDeviations") for d in physical):
            continue
        measurements = []
        for row in mesh_rows:
            original = core.jbeam_group_names(row.effective.get("[group]:"))
            if "[group]:" not in row.header:
                break
            target = plan.edits.get(row.key, {}).get(row.header.index("[group]:"), original)
            if target and tuple(target) != tuple(original) and any(g not in groups for g in target):
                break
            source_names = sorted(bound_members(original, groups, generated))
            target_names = sorted(bound_members(target, groups, generated))
            if not source_names or not target_names:
                break
            cloud = row_cloud(row)
            if cloud is None or not len(cloud):
                break
            points = np.asarray(cloud, dtype=float)[:, :3]
            moved = points.copy()
            moved[:, 0] = transform[0] * moved[:, 0] + transform[1]
            old_distances, old_indices = cKDTree([before[n] for n in source_names]).query(points)
            new_distances, new_indices = cKDTree([after[n] for n in target_names]).query(moved)
            change = float(np.abs(new_distances - old_distances).max())
            correspondence = row_correspondence(row, transform) if row_correspondence else None
            extra = {}
            if correspondence is not None:
                order, offset = correspondence
                spatial = float(np.abs(new_distances - old_distances[order]).max())
                if max(spatial, offset) < change:
                    extra = {"vertexIdentityChange": change, "surfaceOffset": offset,
                             "correspondence": "verified surface symmetry"}
                    change = spatial
            measurements.append({
                "vertices": len(points), "maxDistanceChange": change, **extra,
                **support_measurement(tolerance, nodes, source_names, change),
                "nearestNodes": sorted({source_names[i] for i in old_indices} | {target_names[i] for i in new_indices}),
            })
        else:
            if not measurements:
                continue
            worst = max(measurements, key=support_severity)
            evidence = {**worst, "vertices": sum(m["vertices"] for m in measurements),
                        "maxDistanceChange": round(worst["maxDistanceChange"], 6),
                        "nearestNodes": sorted({n for m in measurements for n in m["nearestNodes"]})}
            if any("surfaceOffset" in m for m in measurements):
                evidence.update(surfaceOffset=max(m.get("surfaceOffset", 0) for m in measurements),
                                correspondence="verified surface symmetry")
            for decision in outcomes:
                # 2026-10-29: Keep complete-group mirror deviations intact.
                # Nearest-node distances provide context, not proof that the
                # engine's multi-node deformation weights are unchanged.
                decision.setdefault("meshSupport", {})[mesh] = evidence
    if preserved:
        for decision in plan.decisions:
            decision["meshes"] = [mesh for mesh in decision["meshes"] if mesh not in preserved]
        plan.decisions = [d for d in plan.decisions if d["meshes"]]
        plan.decisions.extend({"meshes": [mesh], "status": "prop-visual",
                               "reason": "Animated prop retained on verified reference nodes with visual frame compensation."}
                              for mesh in sorted(preserved))
