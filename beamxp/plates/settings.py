"""Project settings which affect only the rendered plate artwork."""

import json
from functools import lru_cache


def without_plate_artwork(conversion):
    # 2026-11-25: The export plate pass applies these fields after vehicle
    # generation. Physical front/rear choices still affect scene assembly.
    result = {k: v for k, v in conversion.items() if k not in {'plate', 'defaultRegistration'}}
    if isinstance(variants := result.get('variants'), dict):
        result['variants'] = {
            name: {k: v for k, v in settings.items() if k not in {'plate', 'registration'}}
            if isinstance(settings, dict) else settings for name, settings in variants.items()
        }
    return result


@lru_cache(maxsize=4)
def layout_snapshot(snapshot):
    if not isinstance(snapshot, str):
        return snapshot
    try:
        view = json.loads(snapshot)
    except ValueError:
        return snapshot
    if not isinstance(view, dict) or not isinstance(view.get('conversion'), dict):
        return snapshot
    view.pop('plate_revision', None)
    view['conversion'] = without_plate_artwork(view['conversion'])
    return json.dumps(view, sort_keys=True)
