"""2026-11-15: Display ordinary mesh edits while physical preparation finishes."""

import copy

from beamxp.core.constants import (
    MODE_MIRROR,
    MODE_MIRROR_POSITION,
    MODE_MIRROR_STRUCTURAL,
    MODE_SKIP,
    MODE_TRANSLATE,
)
from beamxp.plates.settings import without_plate_artwork


def eligible(previous, request):
    if previous is None or request.get('inactive'):
        return False
    before, _payload = previous
    if any(before.get(key) != request.get(key) for key in ('config', 'inactive')):
        return False
    old, new = without_plate_artwork(before['conversion']), without_plate_artwork(request['conversion'])
    if {k: v for k, v in old.items() if k not in {'parts', 'triggers'}} != {k: v for k, v in new.items() if k not in {'parts', 'triggers'}}:
        return False

    from beamxp import hand_drive_core as core
    def part(mesh, value):
        result = {**core.default_part_setting(mesh), **value}
        return {k: v for k, v in result.items() if k not in ('viewerVisible', 'viewerSolo')}

    old_parts, new_parts = old.get('parts', {}), new.get('parts', {})
    changed = set()
    for mesh in old_parts.keys() | new_parts.keys():
        left, right = part(mesh, old_parts.get(mesh, {})), part(mesh, new_parts.get(mesh, {}))
        if left == right:
            continue
        modes = left.pop('mode'), right.pop('mode')
        for key in ('translateOffset', 'translateOffsetY', 'translateOffsetZ'):
            left.pop(key, None)
            right.pop(key, None)
        if (not set(modes) <= {MODE_SKIP, MODE_MIRROR, MODE_TRANSLATE, MODE_MIRROR_POSITION} or left != right
                or right['mirrorSource'] or right['includeChildren']):
            return False
        changed.add(mesh)
    # 2026-11-15: A selected reroute overrides its whole-mesh mode. Editing
    # that mesh or the route list still uses the complete preparation path.
    from beamxp.exhaust.settings import selected_meshes
    # 2026-11-15: Returning to the completed recipe still needs a quick scene
    # when a different, unfinished edit is on screen. Optional selected meshes
    # and trigger actions are rebuilt from the current request by this path.
    return not changed.intersection(selected_meshes(new.get('exhaustReroute')))


def recipe(conversion, previous_payload):
    from beamxp.structural_fallback import with_modes
    fallbacks = tuple(mesh for mesh in previous_payload.get('structural_fallbacks', ())
                      if conversion.get('parts', {}).get(mesh, {}).get('mode') == MODE_MIRROR_STRUCTURAL)
    return with_modes(conversion, fallbacks, MODE_MIRROR), fallbacks


def retain_pipes(payload, previous):
    # 2026-11-15: Keep the last completed pipe geometry during an ordinary
    # mesh edit. Its JBeam/collision checks are pending, never reported ready;
    # the complete scene replaces this display once those checks finish.
    for old in previous.get('instances', ()):
        if old.get('preview_mode') != 'exhaustReroute' or old.get('view') != 'converted':
            continue
        rows = [row for row in payload['instances'] if row['mesh'] == old['mesh']
                and row.get('view') != 'stock' and not row.get('extra')]
        if len(rows) != 1:
            continue
        rows[0]['view'] = 'stock'
        replacement = copy.deepcopy(old)
        replacement['dae'] = len(payload['dae_files'])
        payload['dae_files'].append(dict(previous['dae_files'][old['dae']]))
        payload['instances'].append(replacement)
    payload['physical_preparation_pending'] = True
    return payload
