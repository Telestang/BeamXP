"""2026-11-19: Reposition resident trigger boxes without touching mesh assets."""

import numpy as np

from beamxp.mesh_preview import trigger_scene_name


def trigger_edits(core, context, scene, old, new, meshes, delta_changed):
    from beamxp.preview_pose import mesh_transform, shared_delta

    def records(conversion):
        return {core.trigger_position_key(row['id'], row['at']): row
                for row in core.normalized_trigger_modes(conversion.get('triggers'))}

    before, after = records(old), records(new)
    offsets = [core.trigger_offset_map(new, axis) for axis in ('X', 'Y', 'Z')]
    payload = scene.texture_payload
    edits = []
    instance_sources = {mesh.split('@@', 1)[0] for mesh in meshes if '@@' in mesh}
    changed_sources = instance_sources.union(meshes)
    for index, box in enumerate(payload.get('trigger_boxes', ())):
        key = core.trigger_position_key(box['id'], box['at'])
        record = after.get(key)
        follow = box.get('follow') or box.get('pose_follow')
        host = follow.get('host') if follow else None
        action = record['mode'] if record is not None else box.get('action', 'skip')
        if box.get('follow_unresolved') and (record is None or action == 'follow') and (meshes or delta_changed):
            return None
        if action == 'follow':
            # 2026-12-02: The source follows the receiving mesh's fitted row.
            # A change at either end needs a fresh attachment and node frame.
            receiver = follow.get('swap_receiver') if follow else None
            if receiver:
                dependencies = {host, receiver, host.split('@@', 1)[0], receiver.split('@@', 1)[0]}
                if before.get(key) != record or not changed_sources.isdisjoint(dependencies):
                    return None
                continue
            # 2026-11-28: An edit to either tied mesh can invalidate their
            # shared stationary pose. Resolve again when re-enabling Follow too.
            frame_meshes = follow.get('frame_meshes') if follow else None
            if frame_meshes:
                if before.get(key) != record or not changed_sources.isdisjoint(frame_meshes):
                    return None
                continue
            if host in instance_sources or (follow and follow.get('source_mesh') in changed_sources):
                return None
        inherited_move = delta_changed and action == 'translate' and key not in offsets[0]
        following_move = action == 'follow' and (host in meshes or delta_changed)
        if before.get(key) == record and not inherited_move and not following_move:
            continue
        # 2026-11-19: Reset to automatic attribution or a newly discovered
        # Follow attachment still needs its authoritative resolver. Cached
        # authored corners already include events.lua/processTriggers' frame.
        if record is None:
            return None
        name = trigger_scene_name(box['id'], box['at'])
        spans = scene.groups.get(name, ())
        source = box.get('vertices_stock')
        if len(spans) != 1 or not source:
            return None
        start, end = spans[0][2:]
        if end - start != len(source):
            return None
        updated = {k: v for k, v in box.items() if k not in {'follow', 'follow_unresolved'}}
        if follow:
            updated['pose_follow'] = follow
        if action == 'follow':
            if follow is None or follow.get('source_mesh') or record.get('host', host) != host:
                return None
            mode = new.get('parts', {}).get(host, {}).get('mode', 'skip')
            if mode not in {core.MODE_SKIP, core.MODE_TRANSLATE, core.MODE_MIRROR, core.MODE_MIRROR_POSITION}:
                return None
            matrix = mesh_transform(core, context, new, payload, host, mode, np.asarray(follow['matrix']))
            if matrix is None:
                return None
            if host in getattr(scene, 'corrected_geometry_meshes', ()):
                # 2026-11-19: Retain the accepted adoption/region placement
                # when its host is only nudged. The original corrected corners
                # are authoritative; raw authored corners would undo adoption.
                basis = getattr(scene, 'pose_basis', scene)
                original = next((item for item in basis.texture_payload.get('trigger_boxes', ())
                                 if core.trigger_position_key(item['id'], item['at']) == key), {})
                attached = original.get('follow', {})
                if attached.get('host') != host or attached.get('mode') != mode:
                    return None
                previous = np.asarray(attached['transform'])
                if not np.allclose(matrix[:3, :3], previous[:3, :3], atol=1e-12):
                    return None
                vertices = basis.verts_converted[start:end] + matrix[:3, 3] - previous[:3, 3]
            else:
                vertices = np.asarray(source) @ matrix[:3, :3].T + matrix[:3, 3]
            updated['follow'] = {**follow, 'mode': mode, 'transform': matrix.tolist()}
        elif action in {'skip', 'translate', 'mirror'}:
            magnitude = offsets[0].get(key, 0. if action in {'skip', 'mirror'} else shared_delta(core, new, payload))
            if magnitude is None:
                return None
            delta = (core.signed_delta_for_target(payload['target_hand'], magnitude),
                     offsets[1].get(key, 0.), offsets[2].get(key, 0.))
            vertices = core.converted_trigger_corners(source, action, delta)
        else:
            return None
        if not np.isfinite(vertices).all():
            return None
        updated.update(mode=action, action=action, vertices=np.asarray(vertices).tolist())
        edits.append((index, name, (start, end), updated))
    return edits
