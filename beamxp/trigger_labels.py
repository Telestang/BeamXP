"""2026-11-15: Mark reflected controls for presentation-only handed labels."""

from pathlib import Path

from beamxp import transform_helpers
from beamxp.core import sjson
from beamxp.jbeam_structure_visuals import _set_field
from beamxp.jbeam_structures import _table_rows

EXTENSION = 'beamxpTriggerLabels'
MARKER = 'beamxpMirrorLabel'


def mark_reflected_triggers(body, reflected):
    if not reflected:
        return body
    marked = False

    def rewrite(text):
        nonlocal marked
        table = sjson.decode(text)
        changed = False
        for _, header, values, row in _table_rows(table):
            if row.get('id') in reflected:
                _set_field(values, header, MARKER, True)
                changed = True
        marked |= changed
        return sjson.encode_beamng_json(table, indent=2) if changed else text

    body = transform_helpers.replace_array_regions(body, [(name, rewrite) for name in ('triggers2', 'triggers')])
    if not marked:
        return body
    # 2026-11-15: common/jbeam/loader.lua::loadBundle loads GE extensions
    # requested by the selected parts. No global startup script is needed.
    section = transform_helpers.extract_keyed_object(body, 'gameEngineExtensions')
    if section:
        extensions = sjson.decode('{' + section + '}')['gameEngineExtensions']
        extensions[EXTENSION] = True
        return body.replace(section, '"gameEngineExtensions": ' + sjson.encode_beamng_json(extensions), 1)
    section = transform_helpers.extract_named_array(body, 'gameEngineExtensions')
    if section:
        # 2026-11-15: tableSchema.lua consumes ordinary lists as row tables;
        # a dictionary preserves these extension names through that stage.
        extensions = {name: True for name in sjson.decode(section) if isinstance(name, str)}
        extensions[EXTENSION] = True
        return transform_helpers.replace_array_region(body, 'gameEngineExtensions', lambda _: sjson.encode_beamng_json(extensions))
    opening = body.index('{') + 1
    return body[:opening] + '\n"gameEngineExtensions": {"' + EXTENSION + '": true},\n' + body[opening:]


def write_runtime(output_root, output_vehicle_dir):
    # 2026-11-15: This runs after both cold generation and cached materialisation.
    jbeam = output_vehicle_dir / 'jbeam/handdrive_visual_conversion.jbeam'
    if not jbeam.is_file() or f'"{MARKER}"' not in jbeam.read_text(encoding='utf-8'):
        return None
    target = output_root / 'lua/ge/extensions' / (EXTENSION + '.lua')
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((Path(__file__).with_name('runtime') / target.name).read_bytes())
    return target
