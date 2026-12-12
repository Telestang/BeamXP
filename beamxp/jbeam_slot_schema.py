"""2026-11-15: Reject generated slot rows that BeamNG would silently discard."""

from beamxp.core import sjson


def with_legacy_slot_header(table):
    # 2026-12-12: common/jbeam/io.lua::_processSlotsDestructiveLegacy inserts
    # this header when the first Lua table is a data row or a scoped options map.
    if isinstance(table, list) and table:
        first = table[0]
        if isinstance(first, dict) or (isinstance(first, list) and first[:1] != ['type']):
            return [['type', 'default', 'description'], *table]
    return table


def validate_slot_tables(contents):
    # 2026-11-15: common/jbeam/tableSchema.lua/processJbeamTableRow returns -1
    # when a row exceeds headerSize + 1. Slot traversal then loses the entire
    # child branch, including its occupants/cameras. Do not use _table_rows for
    # this check: its diagnostic reader accepts multiple trailing option maps.
    for part, body in sjson.decode(contents).items():
        if not isinstance(body, dict):
            continue
        for section in ('slots', 'slots2'):
            table = body.get(section)
            if not isinstance(table, list) or not table:
                continue
            if section == 'slots':
                table = with_legacy_slot_header(table)
            header = table[0]
            if not isinstance(header, list) or not all(isinstance(key, str) for key in header):
                raise ValueError(f'Generated JBeam {part}.{section} has an invalid table header.')
            for index, values in enumerate(table[1:], 1):
                if isinstance(values, list) and len(values) > len(header) + 1:
                    raise ValueError(
                        f'Generated JBeam {part}.{section} row {index} ({values[0]}) has {len(values)} cells; '
                        f'BeamNG allows at most {len(header) + 1}, including one options cell. '
                        'The game would discard this slot and its attached parts.')
