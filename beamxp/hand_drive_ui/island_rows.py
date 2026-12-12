"""Table and preview identities for individually editable mesh islands."""

from copy import deepcopy
from xml.etree.ElementTree import ParseError
from zipfile import BadZipFile

from beamxp import hand_drive_core as core
from beamxp.instance_transforms import edit_target, instance_alias, is_target
from beamxp.island_transforms import active_parents, effective_child_settings
from beamxp.mesh_islands import island_source, mesh_name


def inventories(context, conversion, check):
    meshes = {target.split("@@", 1)[0] for target in active_parents(conversion)}
    islands, errors = {}, {}
    for mesh in sorted(meshes & context.objects.keys()):
        check()
        try:
            islands[mesh] = island_source(context, mesh, check)[2]
        except (ValueError, KeyError, OSError, ParseError, BadZipFile) as exc:
            errors[mesh] = str(exc)
    return islands, errors


def child_settings(app, row_id, *, edit=False):
    parent, key, _name, _ref = app._island_rows[row_id]
    target = edit_target(app, parent)
    base = app.conversion.get("parts", {}).get(app._part_row_mesh_id(parent), {})
    if not edit:
        override = app.conversion.get("instanceTransforms", {}).get(target, {})
        return effective_child_settings({**base, **override} if override else base, key)
    if is_target(target):
        settings = app.conversion.setdefault("instanceTransforms", {}).setdefault(target, {})
        if "islands" not in settings:
            settings["islands"] = deepcopy(base.get("islands", {}))
    else:
        settings = app._part_settings(target)
    return settings.setdefault("islands", {}).setdefault(key, {})


def append_children(app, presentation, row, settings, islands, active, manual):
    from .shared import mode_label, offset_display, yn_label

    parent, mesh = row["row_id"], row["mesh_id"]
    target = edit_target(app, parent)
    logical = instance_alias(target) if target in app.conversion.get("instanceTransforms", {}) else mesh
    for number, island in enumerate(islands, 1):
        name = mesh_name(logical, island.key)
        ref = name + row["side_ref"][len(mesh):]
        iid = parent + "|island|" + island.key
        app._island_rows[iid] = parent, island.key, name, ref
        child = effective_child_settings(settings, island.key)
        mode = child.get("mode", core.MODE_SKIP)
        offsets = [offset_display(mode, child.get("translateOffset" + (axis if axis != "X" else "")),
                                  manual_delta=manual, axis=axis) for axis in "XYZ"]
        presentation.append((iid, f"Island {number}", (
            yn_label(child.get("viewerVisible", True)), yn_label(child.get("viewerSolo")),
            yn_label(active), mode_label(mode), app._texture_correction_display(mode, child), "N/A", "N/A", *offsets)))
