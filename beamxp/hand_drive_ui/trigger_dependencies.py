"""2026-11-08: Source mesh dependencies of the UI's trigger owner calculation."""

from beamxp import hand_drive_core as core
from beamxp import transform_helpers


def owner_mesh_dependencies(context, selected) -> frozenset[str]:
    # 2026-11-08: Match trigger_owners_for_config/_accumulate_trigger_owner_sources
    # exactly: source declarations in every selected part, including currently
    # skipped/disabled meshes. A visibility resolver or only trigger-declaring
    # parts would miss future edits and controls owned by a different part.
    meshes = set()
    for part_id in sorted({str(part_id) for part_id in selected.get("parts", ())}):
        found = core.part_body_for_context(context, part_id)
        if found is None:
            continue
        for section, reader in (("props", core.prop_row_mesh), ("flexbodies", core.flexbody_row_mesh)):
            array = transform_helpers.extract_named_array(found[0], section)
            for row in core.iter_top_level_rows(array or "[]"):
                mesh = reader(row)
                if mesh and mesh != "mesh":
                    meshes.add(mesh)
    return frozenset(meshes)
