"""2026-11-06: Compact physical mount companions need topology and contact."""
from dataclasses import replace

import numpy as np

from beamxp.hand_drive_ui.recommendation_dependencies import (
    CarrierNomination,
    _mount_companions,
)
from tests.cabin_fixtures import mesh_context
from tests.test_recommendation_cabin import box
from tests.test_recommendation_dependencies import node, row


def fixture():
    shapes = {"host": box((.285, -.03, -.04), (.315, .03, .018)),
              "bracket": box((.29, -.02, .02), (.31, .02, .06)),
              "remote": box((.29, 2., .02), (.31, 2.04, .06))}
    ctx = mesh_context({mesh: tuple(shape.reshape(-1, 3).mean(axis=0)) for mesh, shape in shapes.items()})
    for mesh, shape in shapes.items():
        points = shape.reshape(-1, 3)
        ctx.preview_by_id[mesh]["bounds"] = points.min(axis=0), points.max(axis=0)
    ctx._recommendation_geometry_provider = lambda ids, **_kw: {
        mesh: {"triangles": shapes[mesh]} for mesh in ids if mesh in shapes}
    nodes = {"mount": node("frame", (.3, 0, 0), ("mechanism",))}
    for index, (y, z) in enumerate(((-.1, 0), (.1, 0), (0, .1))):
        for side, x in (("l", .3), ("r", -.3)):
            nodes[f"anchor{index}{side}"] = node("frame", (x, y, z), ("frame",))
    rows = [row("frame", "beams", ("mount", f"anchor{index}l")) for index in range(3)]
    for mesh in ("bracket", "remote"):
        rows.append(row("frame", "flexbodies", mesh=mesh, **{"[group]:": ["frame"]}))
    carriers = (CarrierNomination("mechanism", frozenset({"host"}), frozenset({"mount"}), frozenset({"mount"})),)
    return ctx, nodes, rows, carriers, shapes


def test_compact_companion_follows_source_mount_without_sharing_its_group():
    ctx, nodes, rows, carriers, _ = fixture()
    assert _mount_companions(ctx, nodes, rows, carriers) == {"bracket"}


def test_shared_group_and_surface_proximity_do_not_replace_same_mount_owner():
    ctx, nodes, rows, carriers, _ = fixture()
    rows = [replace(value, part="unrelated") if value.section == "flexbodies" else value for value in rows]
    assert not _mount_companions(ctx, nodes, rows, carriers)


def test_mount_needs_multiple_direct_beam_anchors_in_mesh_binding():
    ctx, nodes, rows, carriers, _ = fixture()
    rows = rows[1:]
    assert not _mount_companions(ctx, nodes, rows, carriers)


def test_mirrored_pose_must_preserve_every_vertex_support_distance():
    ctx, nodes, rows, carriers, _ = fixture()
    nodes = {name: value for name, value in nodes.items() if not name.endswith("r")}
    assert not _mount_companions(ctx, nodes, rows, carriers)


def test_surface_contact_already_available_after_reflection_stays_unchanged():
    ctx, nodes, rows, carriers, shapes = fixture()
    shapes["host"] = np.concatenate([shapes["host"], shapes["host"] * (-1, 1, 1)])
    assert not _mount_companions(ctx, nodes, rows, carriers)


def test_near_mount_without_actual_surface_contact_does_not_follow():
    ctx, nodes, rows, carriers, shapes = fixture()
    shapes["host"] = shapes["host"] + (0, 0, -.03)
    assert not _mount_companions(ctx, nodes, rows, carriers)


def test_missing_geometry_is_not_attachment_evidence():
    ctx, nodes, rows, carriers, shapes = fixture()
    del shapes["bracket"]
    assert not _mount_companions(ctx, nodes, rows, carriers)


def test_every_source_instance_needs_its_own_mount_connection():
    ctx, nodes, rows, carriers, _ = fixture()
    rows.append(row("unrelated", "flexbodies", mesh="bracket", **{"[group]:": ["frame"]}))
    assert not _mount_companions(ctx, nodes, rows, carriers)
